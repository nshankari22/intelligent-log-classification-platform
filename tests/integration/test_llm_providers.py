"""LLM layer end to end over HTTP: factory -> prompt -> real OpenAI SDK -> mock server.

A mock transport replaces the network, so every test exercises the actual SDK
request/response handling with payloads shaped like each backend's real output.
No real network calls and no real waiting (retry sleeps are recorded, not slept).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from logclf.config import PlatformConfig, Settings, load_config
from logclf.core.exceptions import (
    LLMRequestError,
    LLMResponseError,
    LLMTransientError,
    LLMUnavailableError,
)
from logclf.core.labels import Label
from logclf.core.models import FallbackReason, LogRecord, Route
from logclf.inference.pipeline import ClassificationPipeline
from logclf.inference.regex_engine import RegexEngine
from logclf.llm.cache import LLMDecisionCache
from logclf.llm.classifier import PromptedLLMClassifier
from logclf.llm.factory import build_llm_classifier
from logclf.llm.null_provider import DisabledLLMClassifier
from tests.fakes import ScriptedClassifier, prediction

pytestmark = pytest.mark.integration

MakeSettings = Callable[..., Settings]
Item = httpx2.Response | Callable[[httpx2.Request], httpx2.Response]
RECORD = LogRecord("Scheduler skipped 3 runs of nightly-report", "order-service")
ANSWER = '{"label": "Warning", "reason": "missed scheduled runs"}'


# =============================================================================
# Mock server and realistic payloads
# =============================================================================
class MockServer:
    """Serves queued responses in order (the last one repeats)."""

    def __init__(self, *items: Item) -> None:
        self._items = list(items)
        self.requests: list[httpx2.Request] = []

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        item = self._items.pop(0) if len(self._items) > 1 else self._items[0]
        return item(request) if callable(item) else item

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))

    def body(self, index: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


def _choice(content: str | None, **extra: Any) -> dict[str, Any]:
    return {
        "index": 0,
        "message": {"role": "assistant", "content": content, **extra},
        "logprobs": None,
        "finish_reason": "stop",
    }


def groq_payload(content: str, model: str = "llama-3.3-70b-versatile") -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-5b1c",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [_choice(content)],
            "usage": {
                "queue_time": 0.018,
                "prompt_tokens": 412,
                "prompt_time": 0.021,
                "completion_tokens": 14,
                "completion_time": 0.012,
                "total_tokens": 426,
                "total_time": 0.033,
            },
            "usage_breakdown": None,
            "system_fingerprint": "fp_3f3b593e33",
            "x_groq": {"id": "req_01jx"},
            "service_tier": "on_demand",
        },
    )


def openai_payload(content: str, model: str = "gpt-4o-mini-2024-07-18") -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-AbC",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [_choice(content, refusal=None, annotations=[])],
            "usage": {
                "prompt_tokens": 401,
                "completion_tokens": 12,
                "total_tokens": 413,
                "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
            "service_tier": "default",
            "system_fingerprint": "fp_0aa8d3e20b",
        },
    )


def ollama_payload(content: str, model: str = "llama3.1:8b") -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-417",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "system_fingerprint": "fp_ollama",
            "choices": [_choice(content)],
            "usage": {"prompt_tokens": 380, "completion_tokens": 18, "total_tokens": 398},
        },
    )


def vllm_payload(content: str, model: str) -> httpx2.Response:
    choice = _choice(content, reasoning_content=None, tool_calls=[])
    choice["stop_reason"] = None
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-9f0e",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [choice],
            "usage": {"prompt_tokens": 390, "total_tokens": 402, "completion_tokens": 12},
            "prompt_logprobs": None,
            "kv_transfer_params": None,
        },
    )


def error_payload(
    status: int, message: str, headers: dict[str, str] | None = None
) -> httpx2.Response:
    return httpx2.Response(
        status,
        headers=headers or {},
        json={"error": {"message": message, "type": "invalid_request_error", "code": None}},
    )


def raise_(exc_type: type[Exception], message: str) -> Callable[[httpx2.Request], httpx2.Response]:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise exc_type(message, request=request)  # type: ignore[call-arg]

    return handler


# =============================================================================
# Builders
# =============================================================================
class Sleeps(list[float]):
    async def __call__(self, seconds: float) -> None:
        self.append(seconds)


def _config(make_settings: MakeSettings, provider: str) -> PlatformConfig:
    return load_config(make_settings(llm_provider=provider))


def _llm(
    config: PlatformConfig,
    server: MockServer,
    env: dict[str, str] | None = None,
    sleeps: Sleeps | None = None,
    cache: LLMDecisionCache | None = None,
    use_cache: bool = True,
) -> PromptedLLMClassifier:
    llm = build_llm_classifier(
        config,
        environ=env if env is not None else {"GROQ_API_KEY": "gsk_test_key"},
        http_client=server.client(),
        sleep=sleeps if sleeps is not None else Sleeps(),
        cache=cache,
        use_cache=use_cache,
    )
    assert isinstance(llm, PromptedLLMClassifier)
    return llm


# =============================================================================
# Provider styles
# =============================================================================
async def test_groq_style_response(make_settings: MakeSettings) -> None:
    server = MockServer(groq_payload(ANSWER))
    llm = _llm(_config(make_settings, "groq"), server)
    decision = await llm.classify(RECORD)

    assert (decision.label, decision.reason) == (Label.WARNING, "missed scheduled runs")
    assert (decision.provider, decision.model) == ("groq", "llama-3.3-70b-versatile")
    request = server.requests[0]
    assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer gsk_test_key"
    body = server.body()
    assert body["model"] == "llama-3.3-70b-versatile"
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 150
    assert body["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert RECORD.message in body["messages"][1]["content"]
    assert "Log source: order-service" in body["messages"][1]["content"]


async def test_groq_reasoning_model_answer(make_settings: MakeSettings) -> None:
    content = "<think>\nIt is about missed runs, not a failure.\n</think>\n\n" + ANSWER
    server = MockServer(groq_payload(content, model="deepseek-r1-distill-llama-70b"))
    decision = await _llm(_config(make_settings, "groq"), server).classify(RECORD)
    assert decision.label is Label.WARNING


async def test_openai_style_response(make_settings: MakeSettings) -> None:
    server = MockServer(openai_payload('{"label": "Database Event", "reason": "slow query"}'))
    llm = _llm(_config(make_settings, "openai"), server, env={"OPENAI_API_KEY": "sk-test"})
    decision = await llm.classify(RECORD)

    assert decision.label is Label.DATABASE_EVENT
    assert decision.model == "gpt-4o-mini-2024-07-18"
    assert str(server.requests[0].url) == "https://api.openai.com/v1/chat/completions"
    assert server.requests[0].headers["authorization"] == "Bearer sk-test"


async def test_ollama_compatible_endpoint(make_settings: MakeSettings) -> None:
    fenced = '```json\n{"label": "Resource Usage", "reason": "disk metric"}\n```'
    server = MockServer(ollama_payload(fenced))
    llm = _llm(
        _config(make_settings, "ollama"),
        server,
        env={"OLLAMA_BASE_URL": "http://host.docker.internal:11434/v1"},
    )
    decision = await llm.classify(RECORD)

    assert decision.label is Label.RESOURCE_USAGE
    assert decision.provider == "ollama"
    assert str(server.requests[0].url) == "http://host.docker.internal:11434/v1/chat/completions"
    assert server.requests[0].headers["authorization"] == "Bearer not-needed"  # no key needed


async def test_local_vllm_endpoint(make_settings: MakeSettings) -> None:
    model = "Qwen/Qwen2.5-7B-Instruct"
    server = MockServer(vllm_payload('{"label": "Deployment Event"}', model))
    llm = _llm(_config(make_settings, "vllm"), server, env={"VLLM_MODEL": model})
    decision = await llm.classify(RECORD)

    assert decision.label is Label.DEPLOYMENT_EVENT
    assert decision.model == model
    assert server.body()["model"] == model
    assert str(server.requests[0].url) == "http://localhost:8001/v1/chat/completions"


async def test_json_mode_can_be_disabled(
    make_settings: MakeSettings, edit_yaml: Callable[..., None]
) -> None:
    edit_yaml("llm.yaml", lambda d: d["request"].update(json_mode=False))
    server = MockServer(ollama_payload(ANSWER))
    await _llm(_config(make_settings, "ollama"), server, env={}).classify(RECORD)
    assert "response_format" not in server.body()


# =============================================================================
# Invalid answers (never retried: the model answered, just badly)
# =============================================================================
@pytest.mark.parametrize(
    ("content", "kind"),
    [
        ("Warning", "invalid_json"),
        ('Here you go: {"label": "Warning"}', "invalid_json"),
        ('{"category": "Warning"}', "invalid_schema"),
        ('{"label": "Banana"}', "invalid_label"),
        ('{"label": "Other"}', "invalid_label"),
    ],
)
async def test_invalid_answers(make_settings: MakeSettings, content: str, kind: str) -> None:
    server = MockServer(groq_payload(content))
    with pytest.raises(LLMResponseError) as exc_info:
        await _llm(_config(make_settings, "groq"), server).classify(RECORD)
    assert exc_info.value.kind == kind
    assert len(server.requests) == 1


@pytest.mark.parametrize("payload", [{"choices": []}, {"choices": [_choice(None)]}])
async def test_empty_answers(make_settings: MakeSettings, payload: dict[str, Any]) -> None:
    body = {"id": "x", "object": "chat.completion", "created": 1, "model": "m", **payload}
    server = MockServer(httpx2.Response(200, json=body))
    with pytest.raises(LLMResponseError) as exc_info:
        await _llm(_config(make_settings, "groq"), server).classify(RECORD)
    assert exc_info.value.kind == "empty_response"


# =============================================================================
# Transport failures, retries and error mapping
# =============================================================================
async def test_timeout_is_retried_then_reported(make_settings: MakeSettings) -> None:
    config = _config(make_settings, "groq")
    server = MockServer(raise_(httpx2.ReadTimeout, "read timed out"))
    sleeps = Sleeps()
    with pytest.raises(LLMTransientError) as exc_info:
        await _llm(config, server, sleeps=sleeps).classify(RECORD)

    assert exc_info.value.kind == "timeout"
    assert len(server.requests) == config.llm.retry.max_attempts
    assert len(sleeps) == config.llm.retry.max_attempts - 1
    retry = config.llm.retry
    assert (
        retry.initial_backoff_seconds
        <= sleeps[0]
        <= retry.initial_backoff_seconds + retry.jitter_seconds
    )
    assert sleeps[1] >= 2 * retry.initial_backoff_seconds  # exponential growth


async def test_timeout_then_success(make_settings: MakeSettings) -> None:
    server = MockServer(raise_(httpx2.ConnectTimeout, "connect timed out"), groq_payload(ANSWER))
    decision = await _llm(_config(make_settings, "groq"), server).classify(RECORD)
    assert decision.label is Label.WARNING
    assert len(server.requests) == 2


async def test_rate_limit_honours_retry_after(make_settings: MakeSettings) -> None:
    server = MockServer(
        error_payload(429, "Rate limit reached for model", {"retry-after": "3"}),
        groq_payload(ANSWER),
    )
    sleeps = Sleeps()
    decision = await _llm(_config(make_settings, "groq"), server, sleeps=sleeps).classify(RECORD)
    assert decision.label is Label.WARNING
    assert sleeps[0] >= 3.0


async def test_retry_after_is_capped(make_settings: MakeSettings) -> None:
    config = _config(make_settings, "groq")
    server = MockServer(
        error_payload(429, "slow down", {"retry-after": "600"}), groq_payload(ANSWER)
    )
    sleeps = Sleeps()
    await _llm(config, server, sleeps=sleeps).classify(RECORD)
    assert sleeps[0] <= config.llm.retry.max_backoff_seconds + config.llm.retry.jitter_seconds


@pytest.mark.parametrize("status", [500, 502, 503])
async def test_server_errors_are_retried(make_settings: MakeSettings, status: int) -> None:
    server = MockServer(error_payload(status, "upstream overloaded"), groq_payload(ANSWER))
    decision = await _llm(_config(make_settings, "groq"), server).classify(RECORD)
    assert decision.label is Label.WARNING
    assert len(server.requests) == 2


async def test_authentication_failure(make_settings: MakeSettings) -> None:
    server = MockServer(error_payload(401, "Invalid API Key"))
    with pytest.raises(LLMRequestError) as exc_info:
        await _llm(_config(make_settings, "groq"), server).classify(RECORD)

    assert exc_info.value.kind == "auth"
    assert len(server.requests) == 1  # permanent: not retried
    assert "gsk_test_key" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("status", "kind"),
    [(403, "permission"), (404, "not_found"), (400, "bad_request"), (422, "bad_request")],
)
async def test_permanent_errors_are_not_retried(
    make_settings: MakeSettings, status: int, kind: str
) -> None:
    server = MockServer(error_payload(status, "model 'llama-9' not found"))
    with pytest.raises(LLMRequestError) as exc_info:
        await _llm(_config(make_settings, "groq"), server).classify(RECORD)
    assert exc_info.value.kind == kind
    assert len(server.requests) == 1


async def test_provider_unreachable(make_settings: MakeSettings) -> None:
    config = _config(make_settings, "ollama")
    server = MockServer(raise_(httpx2.ConnectError, "connection refused"))
    with pytest.raises(LLMTransientError) as exc_info:
        await _llm(config, server, env={}).classify(RECORD)

    assert exc_info.value.kind == "connection"
    assert "localhost:11434" in str(exc_info.value)
    assert len(server.requests) == config.llm.retry.max_attempts


async def test_provider_unavailable_without_key_never_calls(make_settings: MakeSettings) -> None:
    llm = build_llm_classifier(_config(make_settings, "groq"), environ={})
    assert isinstance(llm, DisabledLLMClassifier)
    assert llm.available is False


# =============================================================================
# Cache
# =============================================================================
async def test_cache_hit_skips_the_network(make_settings: MakeSettings) -> None:
    server = MockServer(groq_payload(ANSWER))
    llm = _llm(_config(make_settings, "groq"), server)

    first = await llm.classify(RECORD)
    second = await llm.classify(
        LogRecord("  Scheduler skipped 3 runs   of nightly-report", "ORDER-SERVICE")
    )
    assert len(server.requests) == 1
    assert (first.cached, second.cached) == (False, True)
    assert llm.lookup(RECORD) is not None
    stats = llm.cache_stats()
    assert stats is not None
    assert stats.computed == 1
    assert stats.hits == 2


async def test_cache_disabled_always_calls(make_settings: MakeSettings) -> None:
    server = MockServer(groq_payload(ANSWER))
    llm = _llm(_config(make_settings, "groq"), server, use_cache=False)
    await llm.classify(RECORD)
    await llm.classify(RECORD)
    assert len(server.requests) == 2
    assert llm.lookup(RECORD) is None


async def test_cache_invalidation_by_source_ttl_and_clear(make_settings: MakeSettings) -> None:
    clock = [0.0]
    cache = LLMDecisionCache(max_entries=100, ttl_seconds=60, clock=lambda: clock[0])
    server = MockServer(groq_payload(ANSWER))
    llm = _llm(_config(make_settings, "groq"), server, cache=cache)

    await llm.classify(RECORD)
    await llm.classify(LogRecord(RECORD.message, "another-source"))  # source is in the key
    assert len(server.requests) == 2

    clock[0] = 61  # TTL expired
    await llm.classify(RECORD)
    assert len(server.requests) == 3

    cache.clear()
    await llm.classify(RECORD)
    assert len(server.requests) == 4


async def test_cache_invalidated_by_model_and_prompt_changes(
    make_settings: MakeSettings, config_dir: Any
) -> None:
    shared = LLMDecisionCache(max_entries=100, ttl_seconds=3600)
    server = MockServer(ollama_payload(ANSWER))
    base = _config(make_settings, "ollama")

    await _llm(base, server, env={}, cache=shared).classify(RECORD)
    await _llm(base, server, env={}, cache=shared).classify(RECORD)
    assert len(server.requests) == 1  # same model + prompt: shared answer

    await _llm(
        base, server, env={"OLLAMA_BASE_URL": "http://other:11434/v1"}, cache=shared
    ).classify(RECORD)
    assert len(server.requests) == 1  # endpoint is not part of the key: same model/prompt

    other_model = load_config(make_settings(llm_provider="vllm"))
    await _llm(other_model, server, env={}, cache=shared).classify(RECORD)
    assert len(server.requests) == 2  # different provider/model

    prompt = config_dir / "prompts" / "system.txt"
    prompt.write_text(prompt.read_text(encoding="utf-8") + "\nBe concise.\n", encoding="utf-8")
    edited = _config(make_settings, "ollama")
    await _llm(edited, server, env={}, cache=shared).classify(RECORD)
    assert len(server.requests) == 3  # prompt version changed


async def test_failed_calls_are_not_cached(make_settings: MakeSettings) -> None:
    server = MockServer(error_payload(401, "Invalid API Key"), groq_payload(ANSWER))
    llm = _llm(_config(make_settings, "groq"), server)
    with pytest.raises(LLMRequestError):
        await llm.classify(RECORD)
    assert llm.lookup(RECORD) is None
    assert (await llm.classify(RECORD)).label is Label.WARNING


# =============================================================================
# Through the pipeline: routes, budget, cache and fallback
# =============================================================================
UNSURE = {f"odd event {i}": prediction(Label.WARNING, 0.30 + i / 100) for i in range(4)}


def _pipeline(config: PlatformConfig, llm: Any) -> ClassificationPipeline:
    return ClassificationPipeline(
        config, regex=RegexEngine(config.regex), classifier=ScriptedClassifier(UNSURE), llm=llm
    )


async def test_pipeline_uses_llm_answers(make_settings: MakeSettings) -> None:
    config = _config(make_settings, "groq")
    server = MockServer(groq_payload(ANSWER))
    pipeline = _pipeline(config, _llm(config, server))
    outcome = await pipeline.run([LogRecord(m, "api-gateway") for m in UNSURE])

    assert all(r.route is Route.LLM and r.label is Label.WARNING for r in outcome.results)
    assert all(r.llm_provider == "groq" for r in outcome.results)
    assert outcome.usage.calls == 4


async def test_pipeline_budget_and_priority(
    make_settings: MakeSettings, edit_yaml: Callable[..., None]
) -> None:
    edit_yaml("llm.yaml", lambda d: d["budget"].update(max_calls_per_request=2))
    config = _config(make_settings, "groq")
    server = MockServer(groq_payload('{"label": "Critical Error"}'))
    pipeline = _pipeline(config, _llm(config, server))
    records = [LogRecord(m, "api-gateway") for m in UNSURE]  # confidences .30 .31 .32 .33
    outcome = await pipeline.run(records)
    results = outcome.results

    routes = [r.route for r in results]
    assert routes == [Route.LLM, Route.LLM, Route.FALLBACK, Route.FALLBACK]  # least confident first
    assert results[2].fallback_reason is FallbackReason.LLM_BUDGET_EXCEEDED
    assert (outcome.usage.calls, outcome.usage.budget_skipped) == (2, 2)

    # Next request: the two answered logs are cache hits and use no budget.
    second = await pipeline.run(records)
    again = second.results
    assert [r.llm_cached for r in again[:2]] == [True, True]
    assert all(r.route is Route.LLM for r in again)
    assert (second.usage.cache_hits, second.usage.calls) == (2, 2)
    assert len(server.requests) == 4


async def test_pipeline_falls_back_on_provider_errors(make_settings: MakeSettings) -> None:
    config = _config(make_settings, "groq")
    server = MockServer(error_payload(401, "Invalid API Key"))
    pipeline = _pipeline(config, _llm(config, server))
    result = await pipeline.classify(LogRecord("odd event 0", "api-gateway"))
    assert result.route is Route.FALLBACK
    assert result.fallback_reason is FallbackReason.LLM_ERROR
    assert result.label is Label.UNCLASSIFIED  # ML confidence .30 < fallback minimum .40


async def test_pipeline_closes_provider(make_settings: MakeSettings) -> None:
    config = _config(make_settings, "groq")
    pipeline = _pipeline(config, _llm(config, MockServer(groq_payload(ANSWER))))
    await pipeline.aclose()


# =============================================================================
# Circuit breaker over real HTTP failures
# =============================================================================
def _breaker_config(
    make_settings: MakeSettings, edit_yaml: Callable[..., None], cooldown: float = 0.2
) -> PlatformConfig:
    def mutate(d: dict[str, Any]) -> None:
        d["circuit_breaker"].update(failure_threshold=2, cooldown_seconds=cooldown)
        d["retry"].update(max_attempts=1)

    edit_yaml("llm.yaml", mutate)
    return _config(make_settings, "groq")


async def test_circuit_opens_and_stops_calling_the_provider(
    make_settings: MakeSettings, edit_yaml: Callable[..., None]
) -> None:
    config = _breaker_config(make_settings, edit_yaml)
    server = MockServer(raise_(httpx2.ConnectError, "connection refused"))
    llm = _llm(config, server, use_cache=False)

    for _ in range(2):
        with pytest.raises(LLMTransientError):
            await llm.classify(RECORD)
    assert len(server.requests) == 2
    status = llm.status()
    assert status.circuit is not None
    assert status.circuit.state.value == "open"

    with pytest.raises(LLMUnavailableError) as exc_info:
        await llm.classify(RECORD)
    assert exc_info.value.kind == "circuit_open"
    assert len(server.requests) == 2  # no network call while open

    pipeline = _pipeline(config, llm)
    outcome = await pipeline.run([LogRecord(m, "api-gateway") for m in UNSURE])
    assert outcome.usage.circuit_rejected == 4
    assert {r.fallback_reason for r in outcome.results} == {FallbackReason.LLM_CIRCUIT_OPEN}
    assert len(server.requests) == 2


async def test_circuit_recovers_after_cooldown(
    make_settings: MakeSettings, edit_yaml: Callable[..., None]
) -> None:
    config = _breaker_config(make_settings, edit_yaml, cooldown=0.05)
    server = MockServer(
        raise_(httpx2.ConnectError, "down"),
        raise_(httpx2.ConnectError, "down"),
        groq_payload(ANSWER),
    )
    llm = _llm(config, server, use_cache=False)
    for _ in range(2):
        with pytest.raises(LLMTransientError):
            await llm.classify(RECORD)

    await asyncio.sleep(0.06)
    assert llm.status().circuit.state.value == "half_open"  # type: ignore[union-attr]
    assert (await llm.classify(RECORD)).label is Label.WARNING  # the trial call
    assert llm.status().circuit.state.value == "closed"  # type: ignore[union-attr]


async def test_permanent_errors_do_not_open_the_circuit(
    make_settings: MakeSettings, edit_yaml: Callable[..., None]
) -> None:
    config = _breaker_config(make_settings, edit_yaml)
    server = MockServer(error_payload(401, "Invalid API Key"))
    llm = _llm(config, server, use_cache=False)
    for _ in range(4):
        with pytest.raises(LLMRequestError):
            await llm.classify(RECORD)
    assert llm.status().circuit.state.value == "closed"  # type: ignore[union-attr]
    assert len(server.requests) == 4


async def test_status_reports_provider_cache_and_circuit(make_settings: MakeSettings) -> None:
    server = MockServer(groq_payload(ANSWER))
    llm = _llm(_config(make_settings, "groq"), server)
    empty = llm.status().cache  # an empty cache must still be reported (len() == 0)
    assert empty is not None
    assert empty.size == 0
    await llm.classify(RECORD)
    await llm.classify(RECORD)
    status = llm.status()
    assert (status.enabled, status.provider, status.endpoint) == (
        True,
        "groq",
        "api.groq.com",
    )
    assert status.cache is not None
    assert (status.cache.hits, status.cache.computed) == (1, 1)
    assert status.circuit is not None
    assert "gsk_test_key" not in repr(status)


def test_disabled_status_keeps_the_configured_provider(make_settings: MakeSettings) -> None:
    status = build_llm_classifier(_config(make_settings, "groq"), environ={}).status()
    assert (status.enabled, status.provider) == (False, "groq")
    assert status.reason is not None
    assert "GROQ_API_KEY" in status.reason
