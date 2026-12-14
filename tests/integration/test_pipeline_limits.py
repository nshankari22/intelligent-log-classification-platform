"""Per-request LLM limits (budget, deadline), circuit-open handling and the executor."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from logclf.config import PlatformConfig, Settings, load_config
from logclf.config.schemas import InferenceConfig
from logclf.core.exceptions import LLMUnavailableError
from logclf.core.labels import Label
from logclf.core.models import FallbackReason, LLMDecision, LogRecord, MLPrediction, Route
from logclf.inference.executor import InferenceExecutor
from logclf.inference.pipeline import ClassificationPipeline, LLMLimits
from logclf.inference.regex_engine import RegexEngine
from tests.fakes import FakeLLM, ScriptedClassifier, prediction

pytestmark = pytest.mark.integration

SOURCE = "api-gateway"
UNSURE = [f"unsure event {i}" for i in range(6)]
SCRIPT = {m: prediction(Label.WARNING, 0.30 + i / 100) for i, m in enumerate(UNSURE)}


class DelayedLLM(FakeLLM):
    """FakeLLM with a per-message delay."""

    def __init__(self, delays: dict[str, float], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._delays = delays
        self.cancelled = 0

    async def classify(self, record: LogRecord) -> LLMDecision:
        try:
            await asyncio.sleep(self._delays.get(record.message, 0.0))
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return await super().classify(record)


class SlowClassifier(ScriptedClassifier):
    def __init__(self, seconds: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._seconds = seconds

    def predict(self, messages: Sequence[str]) -> list[MLPrediction]:
        time.sleep(self._seconds)
        return super().predict(messages)


@pytest.fixture
def config(make_settings: Callable[..., Settings]) -> PlatformConfig:
    return load_config(make_settings())


def _pipeline(
    config: PlatformConfig,
    llm: Any,
    classifier: Any = None,
    executor: InferenceExecutor | None = None,
) -> ClassificationPipeline:
    return ClassificationPipeline(
        config,
        regex=RegexEngine(config.regex),
        classifier=classifier or ScriptedClassifier(SCRIPT),
        llm=llm,
        executor=executor,
    )


def _records(messages: list[str] = UNSURE) -> list[LogRecord]:
    return [LogRecord(m, SOURCE) for m in messages]


# =============================================================================
# Limits from configuration
# =============================================================================
def test_limits_come_from_config(
    make_settings: Callable[..., Settings], edit_yaml: Callable[..., None]
) -> None:
    def mutate(d: dict[str, Any]) -> None:
        d["budget"].update(max_calls_per_request=7, max_calls_per_upload=70)
        d.update(request_deadline_seconds=3, upload_deadline_seconds=None)

    edit_yaml("llm.yaml", mutate)
    llm = load_config(make_settings()).llm
    assert LLMLimits.for_requests(llm) == LLMLimits(7, 3.0)
    assert LLMLimits.for_uploads(llm) == LLMLimits(70, None)


async def test_default_limits_are_the_request_limits(
    make_settings: Callable[..., Settings], edit_yaml: Callable[..., None]
) -> None:
    edit_yaml("llm.yaml", lambda d: d["budget"].update(max_calls_per_request=2))
    pipeline = _pipeline(load_config(make_settings()), FakeLLM())
    outcome = await pipeline.run(_records())
    assert (outcome.usage.calls, outcome.usage.budget_skipped) == (2, 4)


async def test_upload_limits_allow_more_calls(config: PlatformConfig) -> None:
    llm = FakeLLM()
    pipeline = _pipeline(config, llm)
    small = await pipeline.run(_records(), limits=LLMLimits(max_calls=1))
    assert small.usage.budget_skipped == 5
    assert [r.fallback_reason for r in small.results].count(FallbackReason.LLM_BUDGET_EXCEEDED) == 5
    big = await pipeline.run(_records(), limits=LLMLimits(max_calls=None))
    assert (big.usage.calls, big.usage.budget_skipped) == (6, 0)


# =============================================================================
# Deadline
# =============================================================================
async def test_deadline_falls_back_for_unanswered_escalations(config: PlatformConfig) -> None:
    fast, slow = UNSURE[:2], UNSURE[2:]
    llm = DelayedLLM(dict.fromkeys(slow, 5.0))
    pipeline = _pipeline(config, llm)

    started = time.perf_counter()
    outcome = await pipeline.run(_records(), limits=LLMLimits(deadline_seconds=0.2))
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0  # did not wait for the 5 s calls
    by_message = dict(zip(UNSURE, outcome.results, strict=True))
    assert all(by_message[m].route is Route.LLM for m in fast)
    for m in slow:
        assert by_message[m].route is Route.FALLBACK
        assert by_message[m].fallback_reason is FallbackReason.LLM_DEADLINE_EXCEEDED
        assert by_message[m].latency_ms == pytest.approx(200, abs=150)
    assert (outcome.usage.calls, outcome.usage.deadline_skipped) == (2, 4)
    assert llm.cancelled == 4  # late calls are cancelled, not left running


async def test_deadline_used_up_by_ml_skips_the_llm(config: PlatformConfig) -> None:
    llm = FakeLLM()
    pipeline = _pipeline(config, llm, classifier=SlowClassifier(0.15, script=SCRIPT))
    outcome = await pipeline.run(_records(), limits=LLMLimits(deadline_seconds=0.05))
    assert llm.calls == []
    assert outcome.usage.deadline_skipped == 6
    assert {r.fallback_reason for r in outcome.results} == {FallbackReason.LLM_DEADLINE_EXCEEDED}


async def test_cache_hits_are_served_even_past_the_deadline(config: PlatformConfig) -> None:
    hit = LLMDecision(Label.DATABASE_EVENT, "cached", "fake-llm", "fake")
    llm = FakeLLM(cached={UNSURE[0]: hit})
    pipeline = _pipeline(config, llm, classifier=SlowClassifier(0.1, script=SCRIPT))
    outcome = await pipeline.run(_records(), limits=LLMLimits(deadline_seconds=0.01))
    assert outcome.results[0].route is Route.LLM
    assert outcome.results[0].llm_cached
    assert (outcome.usage.cache_hits, outcome.usage.deadline_skipped) == (1, 5)


async def test_no_deadline_waits_for_every_call(config: PlatformConfig) -> None:
    llm = DelayedLLM(dict.fromkeys(UNSURE, 0.05))
    outcome = await _pipeline(config, llm).run(_records(), limits=LLMLimits())
    assert all(r.route is Route.LLM for r in outcome.results)


async def test_cancelled_request_cancels_its_llm_calls(config: PlatformConfig) -> None:
    llm = DelayedLLM(dict.fromkeys(UNSURE, 5.0))
    task = asyncio.create_task(_pipeline(config, llm).run(_records(), limits=LLMLimits()))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert llm.cancelled == 4  # the 4 calls holding concurrency slots
    assert llm.in_flight == 0


# =============================================================================
# Circuit breaker outcome
# =============================================================================
async def test_circuit_open_is_reported_separately(config: PlatformConfig) -> None:
    open_error = LLMUnavailableError("circuit open", kind="circuit_open")
    llm = FakeLLM(script=dict.fromkeys(UNSURE[:4], open_error))
    outcome = await _pipeline(config, llm).run(_records())
    reasons = [r.fallback_reason for r in outcome.results]
    assert reasons.count(FallbackReason.LLM_CIRCUIT_OPEN) == 4
    assert (outcome.usage.circuit_rejected, outcome.usage.calls) == (4, 2)
    # 0.30-0.33 < fallback minimum 0.40 -> Unclassified
    assert outcome.results[0].label is Label.UNCLASSIFIED


async def test_other_unavailability_is_still_llm_disabled(config: PlatformConfig) -> None:
    llm = FakeLLM(script={UNSURE[0]: LLMUnavailableError("gone")})
    outcome = await _pipeline(config, llm).run(_records(UNSURE[:1]))
    assert outcome.results[0].fallback_reason is FallbackReason.LLM_DISABLED
    assert outcome.usage.circuit_rejected == 0


# =============================================================================
# Inference executor integration
# =============================================================================
async def test_ml_runs_on_the_executor_in_chunks(
    make_settings: Callable[..., Settings], edit_yaml: Callable[..., None]
) -> None:
    edit_yaml("app.yaml", lambda d: d.setdefault("inference", {}).update(ml_chunk_size=2))
    config = load_config(make_settings())
    executor = InferenceExecutor(config.app.inference)
    executor.start()
    classifier = ScriptedClassifier(SCRIPT)
    outcome = await _pipeline(config, FakeLLM(), classifier, executor).run(_records(UNSURE[:5]))

    assert [len(call) for call in classifier.calls] == [2, 2, 1]
    assert [r.ml_label for r in outcome.results] == [Label.WARNING] * 5
    assert executor.snapshot().completed_jobs == 3
    await executor.shutdown()


async def test_concurrent_requests_get_their_own_usage(config: PlatformConfig) -> None:
    executor = InferenceExecutor(InferenceConfig(embedding_workers=1))
    executor.start()
    llm = DelayedLLM(dict.fromkeys(UNSURE, 0.02))
    pipeline = _pipeline(config, llm, executor=executor)

    a, b = await asyncio.gather(
        pipeline.run(_records(UNSURE[:2])),
        pipeline.run(_records(UNSURE[2:]), limits=LLMLimits(max_calls=1)),
    )
    assert (a.usage.calls, a.usage.budget_skipped) == (2, 0)
    assert (b.usage.calls, b.usage.budget_skipped) == (1, 3)
    assert llm.max_in_flight <= config.llm.concurrency.max_parallel_requests
    await executor.shutdown()
