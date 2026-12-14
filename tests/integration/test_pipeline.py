"""Pipeline integration: real config + regex engine, scripted ML and LLM stages."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from logclf.config import PlatformConfig, Settings, load_config
from logclf.core.exceptions import (
    LLMRequestError,
    LLMResponseError,
    LLMTransientError,
    LLMUnavailableError,
)
from logclf.core.labels import Label
from logclf.core.models import (
    ClassificationResult,
    EscalationReason,
    FallbackReason,
    LLMDecision,
    LogRecord,
    Route,
)
from logclf.inference.pipeline import ClassificationPipeline, build_pipeline, route_summary
from logclf.inference.regex_engine import RegexEngine
from logclf.llm.null_provider import DisabledLLMClassifier
from tests.fakes import FakeEmbedder, FakeLLM, ScriptedClassifier, prediction
from training.train import run_training

pytestmark = pytest.mark.integration

KNOWN = "api-gateway"
REGEX_MSG = "User alice.w logged in successfully from 10.0.0.1"
CONFIDENT = "Thumbnail cache rebuilt for catalog"  # scripted: high confidence
UNSURE = "Something odd happened in the scheduler"  # scripted: low confidence
NOISE = "lorem ipsum dolor"  # scripted: Other

SCRIPT = {
    CONFIDENT: prediction(Label.SYSTEM_NOTIFICATION, 0.92),
    UNSURE: prediction(Label.WARNING, 0.50),
    NOISE: prediction(Label.OTHER, 0.90),
}


def _pipeline(
    config: PlatformConfig,
    llm: FakeLLM | DisabledLLMClassifier | None = None,
    classifier: ScriptedClassifier | None = None,
) -> tuple[ClassificationPipeline, ScriptedClassifier]:
    classifier = classifier or ScriptedClassifier(SCRIPT)
    pipeline = ClassificationPipeline(
        config,
        regex=RegexEngine(config.regex),
        classifier=classifier,
        llm=llm if llm is not None else DisabledLLMClassifier(),
    )
    return pipeline, classifier


async def _one(
    pipeline: ClassificationPipeline, message: str, source: str | None = KNOWN
) -> ClassificationResult:
    return await pipeline.classify(LogRecord(message, source))


# =============================================================================
# Required scenarios
# =============================================================================
async def test_regex_match(platform_config: PlatformConfig) -> None:
    pipeline, classifier = _pipeline(platform_config, FakeLLM())
    result = await _one(pipeline, REGEX_MSG, "anything-even-unknown")

    assert result.route is Route.REGEX
    assert result.label is Label.AUTHENTICATION_EVENT
    assert result.confidence == 1.0
    assert result.rule_id == "auth-login-success"
    assert result.escalation_reasons == ()  # regex is final, even for unknown sources
    assert result.model_version == "test-model"
    assert classifier.calls == []  # ML never ran


async def test_ml_only_path(platform_config: PlatformConfig) -> None:
    llm = FakeLLM()
    pipeline, _ = _pipeline(platform_config, llm)
    result = await _one(pipeline, CONFIDENT)

    assert result.route is Route.ML
    assert result.label is Label.SYSTEM_NOTIFICATION
    assert result.confidence == 0.92
    assert result.ml_label is Label.SYSTEM_NOTIFICATION
    assert result.escalation_reasons == ()
    assert result.llm_provider is None
    assert llm.calls == []


async def test_low_confidence_escalation(platform_config: PlatformConfig) -> None:
    llm = FakeLLM(default_label=Label.CRITICAL_ERROR)
    pipeline, _ = _pipeline(platform_config, llm)
    result = await _one(pipeline, UNSURE)

    assert result.route is Route.LLM
    assert result.label is Label.CRITICAL_ERROR
    assert result.confidence is None  # LLM gives no calibrated probability
    assert result.escalation_reasons == (EscalationReason.LOW_CONFIDENCE,)
    assert (result.ml_label, result.ml_confidence) == (Label.WARNING, 0.5)
    assert result.llm_provider == "fake-llm"
    assert result.llm_reason == "scripted default"
    assert [c.message for c in llm.calls] == [UNSURE]


async def test_unknown_source_escalation(platform_config: PlatformConfig) -> None:
    llm = FakeLLM(default_label=Label.DATABASE_EVENT)
    pipeline, _ = _pipeline(platform_config, llm)
    result = await _one(pipeline, CONFIDENT, "legacy-batch-07")

    assert result.route is Route.LLM
    assert result.label is Label.DATABASE_EVENT
    assert result.escalation_reasons == (EscalationReason.UNKNOWN_SOURCE,)
    assert llm.calls[0].source == "legacy-batch-07"


async def test_missing_source_counts_as_unknown(platform_config: PlatformConfig) -> None:
    pipeline, _ = _pipeline(platform_config, FakeLLM())
    result = await _one(pipeline, CONFIDENT, None)
    assert result.escalation_reasons == (EscalationReason.UNKNOWN_SOURCE,)


async def test_other_label_escalation(platform_config: PlatformConfig) -> None:
    llm = FakeLLM(default_label=Label.SYSTEM_NOTIFICATION)
    pipeline, _ = _pipeline(platform_config, llm)
    result = await _one(pipeline, NOISE)

    assert result.route is Route.LLM
    assert result.escalation_reasons == (EscalationReason.OTHER_LABEL,)
    assert result.ml_label is Label.OTHER


@pytest.mark.parametrize(
    ("message", "source", "expected_label", "reasons"),
    [
        (UNSURE, KNOWN, Label.WARNING, (EscalationReason.LOW_CONFIDENCE,)),  # 0.50 >= 0.40
        (NOISE, KNOWN, Label.UNCLASSIFIED, (EscalationReason.OTHER_LABEL,)),
        (
            CONFIDENT,
            "legacy-batch-07",
            Label.SYSTEM_NOTIFICATION,
            (EscalationReason.UNKNOWN_SOURCE,),
        ),
    ],
)
async def test_fallback_when_llm_unavailable(
    platform_config: PlatformConfig,
    message: str,
    source: str,
    expected_label: Label,
    reasons: tuple[EscalationReason, ...],
) -> None:
    llm = FakeLLM(available=False)
    pipeline, _ = _pipeline(platform_config, llm)
    result = await _one(pipeline, message, source)

    assert result.route is Route.FALLBACK
    assert result.label is expected_label
    assert result.fallback_reason is FallbackReason.LLM_DISABLED
    assert result.escalation_reasons == reasons
    assert llm.calls == []  # never attempted


async def test_fallback_below_min_confidence_is_unclassified(
    platform_config: PlatformConfig,
) -> None:
    classifier = ScriptedClassifier({UNSURE: prediction(Label.WARNING, 0.2)})
    pipeline, _ = _pipeline(platform_config, DisabledLLMClassifier(), classifier)
    result = await _one(pipeline, UNSURE)
    assert (result.route, result.label) == (Route.FALLBACK, Label.UNCLASSIFIED)


# =============================================================================
# LLM failure modes
# =============================================================================
@pytest.mark.parametrize(
    ("behaviour", "expected_reason"),
    [
        (LLMTransientError("timeout after 3 attempts"), FallbackReason.LLM_ERROR),
        (LLMRequestError("401 invalid api key"), FallbackReason.LLM_ERROR),
        (LLMResponseError("label 'Banana' not allowed"), FallbackReason.LLM_INVALID_RESPONSE),
        (LLMUnavailableError("key revoked"), FallbackReason.LLM_DISABLED),
        (RuntimeError("bug in provider layer"), FallbackReason.LLM_ERROR),
        (LLMDecision(Label.UNCLASSIFIED, "unsure", "fake", "m"), FallbackReason.LLM_UNCLASSIFIED),
    ],
)
async def test_llm_failures_fall_back(
    platform_config: PlatformConfig, behaviour: object, expected_reason: FallbackReason
) -> None:
    pipeline, _ = _pipeline(platform_config, FakeLLM({UNSURE: behaviour}))  # type: ignore[dict-item]
    result = await _one(pipeline, UNSURE)

    assert result.route is Route.FALLBACK
    assert result.fallback_reason is expected_reason
    assert result.label is Label.WARNING  # ML label kept (0.50 >= min 0.40)


# =============================================================================
# Batch behaviour
# =============================================================================
async def test_mixed_batch_preserves_order_and_batches_ml(platform_config: PlatformConfig) -> None:
    llm = FakeLLM(default_label=Label.CRITICAL_ERROR)
    pipeline, classifier = _pipeline(platform_config, llm)
    records = [
        LogRecord(UNSURE, KNOWN),
        LogRecord(REGEX_MSG, KNOWN),
        LogRecord("   ", KNOWN),
        LogRecord(CONFIDENT, KNOWN),
        LogRecord(NOISE, KNOWN),
    ]
    results = await pipeline.classify_batch(records)

    assert [r.route for r in results] == [
        Route.LLM,
        Route.REGEX,
        Route.SKIPPED,
        Route.ML,
        Route.LLM,
    ]
    assert results[2].label is Label.UNCLASSIFIED
    assert classifier.calls == [[UNSURE, CONFIDENT, NOISE]]  # one batched ML call
    assert all(r.model_version == "test-model" for r in results)
    assert all(r.latency_ms >= 0 for r in results)


async def test_empty_batch(platform_config: PlatformConfig) -> None:
    pipeline, classifier = _pipeline(platform_config, FakeLLM())
    assert await pipeline.classify_batch([]) == []
    assert classifier.calls == []


async def test_duplicate_logs_share_one_llm_call(platform_config: PlatformConfig) -> None:
    llm = FakeLLM()
    pipeline, _ = _pipeline(platform_config, llm)
    records = [LogRecord(UNSURE, KNOWN)] * 5 + [LogRecord(UNSURE, "API-GATEWAY ")]
    records += [LogRecord(UNSURE, "auth-service")]
    results = await pipeline.classify_batch(records)

    assert len(llm.calls) == 2  # (UNSURE, api-gateway) and (UNSURE, auth-service)
    assert all(r.route is Route.LLM for r in results)


async def test_llm_concurrency_is_capped(platform_config: PlatformConfig) -> None:
    cap = platform_config.llm.concurrency.max_parallel_requests
    script = {f"unsure {i}": prediction(Label.WARNING, 0.3) for i in range(cap * 3)}
    llm = FakeLLM(delay=0.02)
    pipeline, _ = _pipeline(platform_config, llm, ScriptedClassifier(script))
    await pipeline.classify_batch([LogRecord(m, KNOWN) for m in script])

    assert len(llm.calls) == cap * 3
    assert llm.max_in_flight == cap


async def test_llm_latency_reflects_waiting(platform_config: PlatformConfig) -> None:
    llm = FakeLLM(delay=0.05)
    pipeline, _ = _pipeline(platform_config, llm)
    regex_result, llm_result = await pipeline.classify_batch(
        [LogRecord(REGEX_MSG, KNOWN), LogRecord(UNSURE, KNOWN)]
    )
    assert llm_result.latency_ms >= 50
    assert regex_result.latency_ms < llm_result.latency_ms


async def test_route_summary(platform_config: PlatformConfig) -> None:
    pipeline, _ = _pipeline(platform_config, DisabledLLMClassifier())
    results = await pipeline.classify_batch(
        [LogRecord(REGEX_MSG, KNOWN), LogRecord(CONFIDENT, KNOWN), LogRecord(NOISE, None)]
    )
    summary = route_summary(results)
    assert summary["total"] == 3
    assert summary["routes"] == {"regex": 1, "ml": 1, "llm": 0, "fallback": 1, "skipped": 0}
    assert summary["escalated"] == 1
    assert summary["escalation_reasons"] == {"other_label": 1, "unknown_source": 1}
    assert summary["fallback_reasons"] == {"llm_disabled": 1}


# =============================================================================
# Full assembly from configuration with a trained bundle
# =============================================================================
async def test_build_pipeline_with_trained_bundle(
    make_settings: Callable[..., Settings],
    edit_yaml: Callable[..., None],
    tmp_path: Path,
) -> None:
    edit_yaml("model.yaml", lambda d: d["training"].update(samples_per_label=30, other_samples=30))
    config = load_config(make_settings())
    run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path)

    pipeline = build_pipeline(config, embedder=FakeEmbedder())
    results = await pipeline.classify_batch(
        [
            LogRecord(REGEX_MSG, "auth-service"),
            LogRecord("Rolled back order-service from v2.1.0 to v2.0.9", "ci-runner"),
        ]
    )
    assert results[0].route is Route.REGEX
    assert results[1].route in (Route.ML, Route.FALLBACK)
    assert results[1].model_version == config.model.artifacts.active_version
    assert pipeline.llm.provider_name == "disabled"
