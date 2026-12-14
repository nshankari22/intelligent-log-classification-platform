"""Decision policy: escalation triggers (decide) and final-label resolution (finalize)."""

from __future__ import annotations

from typing import Any

import pytest

from logclf.config.schemas import DecisionConfig, FallbackConfig, SourcesConfig
from logclf.core.labels import TARGET_LABELS, Label
from logclf.core.models import EscalationReason, FallbackReason, LLMDecision, Route
from logclf.inference.decision import Decision, decide, finalize
from tests.fakes import prediction

LOW = EscalationReason.LOW_CONFIDENCE
UNKNOWN = EscalationReason.UNKNOWN_SOURCE
OTHER = EscalationReason.OTHER_LABEL

SOURCES = SourcesConfig(known_sources=("api-gateway", "auth-service"))
FALLBACK = FallbackConfig(min_confidence=0.40)


def _decision_cfg(threshold: float = 0.65, **overrides: Any) -> DecisionConfig:
    values: dict[str, Any] = {"confidence_threshold": threshold}
    values.update(overrides)
    return DecisionConfig.model_validate(values)


def _triggers(**flags: bool) -> dict[str, Any]:
    base = {"low_confidence": True, "unknown_source": True, "other_label": True}
    base.update(flags)
    return {"escalate_on": base}


# =============================================================================
# decide(): which triggers fire
# =============================================================================
@pytest.mark.parametrize(
    ("label", "confidence", "source", "expected"),
    [
        # trusted: confident, known source, real label
        (Label.WARNING, 0.90, "api-gateway", ()),
        (Label.API_ACTIVITY, 0.65, "api-gateway", ()),  # exactly at threshold is OK
        # single triggers
        (Label.WARNING, 0.6499, "api-gateway", (LOW,)),
        (Label.WARNING, 0.10, "auth-service", (LOW,)),
        (Label.WARNING, 0.90, "mystery-service", (UNKNOWN,)),
        (Label.WARNING, 0.90, None, (UNKNOWN,)),
        (Label.WARNING, 0.90, "", (UNKNOWN,)),
        (Label.WARNING, 0.90, "   ", (UNKNOWN,)),
        (Label.OTHER, 0.99, "api-gateway", (OTHER,)),
        # combinations keep a fixed order: other, low, unknown
        (Label.OTHER, 0.30, "api-gateway", (OTHER, LOW)),
        (Label.WARNING, 0.30, "mystery", (LOW, UNKNOWN)),
        (Label.OTHER, 0.99, None, (OTHER, UNKNOWN)),
        (Label.OTHER, 0.20, "mystery", (OTHER, LOW, UNKNOWN)),
    ],
)
def test_triggers(
    label: Label,
    confidence: float,
    source: str | None,
    expected: tuple[EscalationReason, ...],
) -> None:
    result = decide(prediction(label, confidence), source, _decision_cfg(), SOURCES)
    assert result.reasons == expected
    assert result.escalate is bool(expected)


def test_known_source_matching_is_case_insensitive_by_default() -> None:
    result = decide(prediction(Label.WARNING, 0.9), "API-Gateway", _decision_cfg(), SOURCES)
    assert not result.escalate


def test_case_sensitive_sources() -> None:
    strict = SourcesConfig(case_sensitive=True, known_sources=("api-gateway",))
    result = decide(prediction(Label.WARNING, 0.9), "API-Gateway", _decision_cfg(), strict)
    assert result.reasons == (UNKNOWN,)


@pytest.mark.parametrize(
    ("flag", "label", "confidence", "source"),
    [
        ("low_confidence", Label.WARNING, 0.1, "api-gateway"),
        ("unknown_source", Label.WARNING, 0.9, "mystery"),
        ("other_label", Label.OTHER, 0.9, "api-gateway"),
    ],
)
def test_each_trigger_can_be_disabled(
    flag: str, label: Label, confidence: float, source: str
) -> None:
    enabled = decide(prediction(label, confidence), source, _decision_cfg(), SOURCES)
    disabled = decide(
        prediction(label, confidence), source, _decision_cfg(**_triggers(**{flag: False})), SOURCES
    )
    assert enabled.escalate
    assert not disabled.escalate


def test_all_triggers_disabled_never_escalates() -> None:
    cfg = _decision_cfg(**_triggers(low_confidence=False, unknown_source=False, other_label=False))
    result = decide(prediction(Label.OTHER, 0.01), None, cfg, SOURCES)
    assert result.reasons == ()


@pytest.mark.parametrize("threshold", [0.0, 0.3, 0.65, 0.99, 1.0])
def test_threshold_boundary(threshold: float) -> None:
    cfg = _decision_cfg(threshold)
    at = decide(prediction(Label.WARNING, threshold), "api-gateway", cfg, SOURCES)
    assert LOW not in at.reasons
    if threshold > 0:
        below = decide(prediction(Label.WARNING, threshold - 1e-6), "api-gateway", cfg, SOURCES)
        assert LOW in below.reasons


def test_threshold_one_escalates_everything_below_certainty() -> None:
    result = decide(prediction(Label.WARNING, 0.9999), "api-gateway", _decision_cfg(1.0), SOURCES)
    assert result.reasons == (LOW,)


def test_per_label_threshold_overrides_global() -> None:
    cfg = _decision_cfg(
        0.65,
        per_label_thresholds={"Critical Error": 0.90, "API Activity": 0.30},
    )
    strict = decide(prediction(Label.CRITICAL_ERROR, 0.80), "api-gateway", cfg, SOURCES)
    lenient = decide(prediction(Label.API_ACTIVITY, 0.40), "api-gateway", cfg, SOURCES)
    default = decide(prediction(Label.WARNING, 0.60), "api-gateway", cfg, SOURCES)
    assert (strict.reasons, strict.threshold) == ((LOW,), 0.90)
    assert (lenient.reasons, lenient.threshold) == ((), 0.30)
    assert (default.reasons, default.threshold) == ((LOW,), 0.65)


@pytest.mark.parametrize("label", TARGET_LABELS)
def test_every_target_label_can_be_trusted(label: Label) -> None:
    assert not decide(prediction(label, 0.95), "api-gateway", _decision_cfg(), SOURCES).escalate


# =============================================================================
# finalize(): final label and route
# =============================================================================
def _escalated(*reasons: EscalationReason) -> Decision:
    return Decision(reasons=reasons, threshold=0.65)


NOT_ESCALATED = Decision(reasons=(), threshold=0.65)


def _llm(label: Label) -> LLMDecision:
    return LLMDecision(label=label, reason="because", provider="fake", model="m")


def test_not_escalated_keeps_ml_label() -> None:
    outcome = finalize(prediction(Label.DATABASE_EVENT, 0.8), NOT_ESCALATED, FALLBACK)
    assert (outcome.label, outcome.route, outcome.confidence) == (
        Label.DATABASE_EVENT,
        Route.ML,
        0.8,
    )
    assert outcome.fallback_reason is None


def test_other_is_never_returned_even_when_not_escalated() -> None:
    outcome = finalize(prediction(Label.OTHER, 0.99), NOT_ESCALATED, FALLBACK)
    assert outcome.label is Label.UNCLASSIFIED


@pytest.mark.parametrize("reasons", [(LOW,), (UNKNOWN,), (OTHER,), (OTHER, LOW, UNKNOWN)])
def test_llm_label_wins_when_escalated(reasons: tuple[EscalationReason, ...]) -> None:
    outcome = finalize(
        prediction(Label.OTHER, 0.3), _escalated(*reasons), FALLBACK, llm=_llm(Label.WARNING)
    )
    assert (outcome.label, outcome.route, outcome.confidence) == (Label.WARNING, Route.LLM, None)


@pytest.mark.parametrize(
    ("ml_label", "confidence", "expected"),
    [
        (Label.WARNING, 0.60, Label.WARNING),  # usable ML label kept
        (Label.WARNING, 0.40, Label.WARNING),  # exactly at min_confidence
        (Label.WARNING, 0.3999, Label.UNCLASSIFIED),  # too unsure
        (Label.OTHER, 0.95, Label.UNCLASSIFIED),  # "Other" never survives
        (Label.CRITICAL_ERROR, 0.99, Label.CRITICAL_ERROR),  # unknown-source only case
    ],
)
@pytest.mark.parametrize(
    "failure",
    [FallbackReason.LLM_DISABLED, FallbackReason.LLM_ERROR, FallbackReason.LLM_INVALID_RESPONSE],
)
def test_fallback_policy(
    ml_label: Label, confidence: float, expected: Label, failure: FallbackReason
) -> None:
    outcome = finalize(
        prediction(ml_label, confidence), _escalated(LOW), FALLBACK, llm_failure=failure
    )
    assert outcome.label is expected
    assert outcome.route is Route.FALLBACK
    assert outcome.confidence == confidence
    assert outcome.fallback_reason is failure


@pytest.mark.parametrize("llm_label", [Label.UNCLASSIFIED, Label.OTHER])
def test_llm_declining_falls_back(llm_label: Label) -> None:
    outcome = finalize(
        prediction(Label.SECURITY_INCIDENT, 0.55), _escalated(LOW), FALLBACK, llm=_llm(llm_label)
    )
    assert outcome.route is Route.FALLBACK
    assert outcome.label is Label.SECURITY_INCIDENT
    assert outcome.fallback_reason is FallbackReason.LLM_UNCLASSIFIED


def test_escalated_without_llm_information_is_a_programming_error() -> None:
    with pytest.raises(ValueError, match="needs an LLM decision or a failure reason"):
        finalize(prediction(Label.WARNING, 0.5), _escalated(LOW), FALLBACK)


def test_fallback_min_confidence_is_configurable() -> None:
    strict = FallbackConfig(min_confidence=0.9)
    outcome = finalize(
        prediction(Label.WARNING, 0.85),
        _escalated(UNKNOWN),
        strict,
        llm_failure=FallbackReason.LLM_DISABLED,
    )
    assert outcome.label is Label.UNCLASSIFIED
