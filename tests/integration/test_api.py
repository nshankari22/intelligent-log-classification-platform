"""HTTP API end to end: lifespan, routes, limits, errors, health, CSV, concurrency.

The real application (middleware, error handlers, runtime, executor, pipeline) runs
with injected test components: a scripted ML classifier and a fake or mock-HTTP LLM.
"""

from __future__ import annotations

import asyncio
import csv
import io
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import httpx
import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from logclf.api.main import create_app
from logclf.config import PlatformConfig, Settings, load_config
from logclf.core.exceptions import ExecutorOverloadedError, ModelNotFoundError
from logclf.core.labels import Label
from logclf.core.models import MLPrediction
from logclf.inference.classifier import MLClassifier
from logclf.llm.base import LLMClassifier
from logclf.llm.factory import build_llm_classifier
from tests.fakes import FakeLLM, ScriptedClassifier, prediction

pytestmark = pytest.mark.integration

API = "/api/v1"
KNOWN = "api-gateway"
REGEX_MSG = "User alice.w logged in successfully from 10.0.0.1"
CONFIDENT = "Thumbnail cache rebuilt for catalog"
UNSURE = [f"Scheduler anomaly {i}" for i in range(8)]
SCRIPT = {
    CONFIDENT: prediction(Label.SYSTEM_NOTIFICATION, 0.95),
    **{m: prediction(Label.WARNING, 0.30 + i / 100) for i, m in enumerate(UNSURE)},
}


@pytest.fixture
def config(make_settings: Callable[..., Settings]) -> PlatformConfig:
    return load_config(make_settings())


def _app(
    config: PlatformConfig,
    *,
    classifier: MLClassifier | None = None,
    llm: LLMClassifier | None = None,
    loader: Callable[[PlatformConfig], MLClassifier] | None = None,
    llm_factory: Callable[[PlatformConfig], LLMClassifier] | None = None,
) -> FastAPI:
    the_classifier = classifier or ScriptedClassifier(SCRIPT)
    the_llm = llm or FakeLLM()
    return create_app(
        config,
        classifier_loader=loader or (lambda _: the_classifier),
        llm_factory=llm_factory or (lambda _: the_llm),
        configure_logs=False,
    )


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(config: PlatformConfig, llm: FakeLLM) -> Iterator[TestClient]:
    with TestClient(_app(config, llm=llm)) as test_client:
        yield test_client


def _csv(rows: Sequence[Sequence[str]], header: Sequence[str] = ("source", "log_message")) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode()


def _upload(client: TestClient, data: bytes, name: str = "logs.csv", **params: str) -> Any:
    return client.post(
        f"{API}/classify/csv", files={"file": (name, data, "text/csv")}, params=params
    )


def _error(response: httpx.Response) -> dict[str, Any]:
    body = response.json()
    assert set(body) == {"error"}
    error: dict[str, Any] = body["error"]
    assert error["request_id"] == response.headers["x-request-id"]
    return error


# =============================================================================
# Single and batch classification
# =============================================================================
def test_classify_routes(client: TestClient) -> None:
    regex = client.post(f"{API}/classify", json={"message": REGEX_MSG, "source": KNOWN}).json()
    assert (regex["label"], regex["route"], regex["confidence"]) == (
        "Authentication Event",
        "regex",
        1.0,
    )
    assert regex["rule_id"]

    ml = client.post(f"{API}/classify", json={"message": CONFIDENT, "source": KNOWN}).json()
    assert (ml["label"], ml["route"], ml["escalation_reasons"]) == (
        "System Notification",
        "ml",
        [],
    )
    assert ml["model_version"] == "test-model"

    llm = client.post(f"{API}/classify", json={"message": UNSURE[0], "source": KNOWN}).json()
    assert (llm["label"], llm["route"], llm["llm_provider"]) == ("Warning", "llm", "fake-llm")
    assert llm["escalation_reasons"] == ["low_confidence"]
    assert llm["confidence"] is None


def test_missing_source_is_escalated_as_unknown(client: TestClient) -> None:
    body = client.post(f"{API}/classify", json={"message": CONFIDENT}).json()
    assert body["escalation_reasons"] == ["unknown_source"]
    assert body["route"] == "llm"


def test_empty_message_is_skipped(client: TestClient) -> None:
    body = client.post(f"{API}/classify", json={"message": "   ", "source": KNOWN}).json()
    assert (body["label"], body["route"]) == ("Unclassified", "skipped")


def test_batch_reports_summary_and_usage(client: TestClient) -> None:
    logs = [
        {"message": REGEX_MSG, "source": KNOWN},
        {"message": CONFIDENT, "source": KNOWN},
        {"message": UNSURE[0], "source": KNOWN},
        {"message": UNSURE[0], "source": KNOWN},  # duplicate: one LLM call
        {"message": "", "source": KNOWN},
    ]
    response = client.post(f"{API}/classify/batch", json={"logs": logs})
    assert response.status_code == 200
    body = response.json()
    assert [r["route"] for r in body["results"]] == ["regex", "ml", "llm", "llm", "skipped"]
    assert body["summary"]["routes"] == {
        "regex": 1,
        "ml": 1,
        "llm": 2,
        "fallback": 0,
        "skipped": 1,
    }
    assert body["llm_usage"] == {
        "calls": 1,
        "cache_hits": 0,
        "budget_skipped": 0,
        "deadline_skipped": 0,
        "circuit_rejected": 0,
    }
    assert body["model_version"] == "test-model"
    assert body["duration_ms"] > 0


def test_request_budget_applies_to_batches(
    make_settings: Callable[..., Settings], edit_yaml: Callable[..., None]
) -> None:
    edit_yaml("llm.yaml", lambda d: d["budget"].update(max_calls_per_request=3))
    with TestClient(_app(load_config(make_settings()))) as client:
        logs = [{"message": m, "source": KNOWN} for m in UNSURE]
        body = client.post(f"{API}/classify/batch", json={"logs": logs}).json()
    assert body["llm_usage"]["calls"] == 3
    assert body["llm_usage"]["budget_skipped"] == 5
    assert body["summary"]["fallback_reasons"] == {"llm_budget_exceeded": 5}


# =============================================================================
# Input validation and limits
# =============================================================================
@pytest.mark.parametrize(
    "payload",
    [{}, {"message": 12}, {"message": "x", "extra": 1}, {"message": None}],
)
def test_schema_errors(client: TestClient, payload: dict[str, Any]) -> None:
    response = client.post(f"{API}/classify", json=payload)
    assert response.status_code == 422
    assert _error(response)["code"] == "validation_error"


def test_message_too_long(client: TestClient, config: PlatformConfig) -> None:
    too_long = "x" * (config.app.api.max_message_chars + 1)
    response = client.post(f"{API}/classify", json={"message": too_long})
    assert response.status_code == 422
    error = _error(response)
    assert error["code"] == "message_too_long"
    assert error["details"] == {"indexes": [0]}


def test_source_too_long(client: TestClient, config: PlatformConfig) -> None:
    logs = [{"message": "ok"}, {"message": "ok", "source": "s" * 129}]
    response = client.post(f"{API}/classify/batch", json={"logs": logs})
    assert response.status_code == 422
    assert _error(response)["details"] == {"indexes": [1]}


def test_batch_limits(
    make_settings: Callable[..., Settings], edit_yaml: Callable[..., None]
) -> None:
    edit_yaml("app.yaml", lambda d: d["api"].update(max_batch_size=3))
    with TestClient(_app(load_config(make_settings()))) as client:
        empty = client.post(f"{API}/classify/batch", json={"logs": []})
        big = client.post(f"{API}/classify/batch", json={"logs": [{"message": "m"}] * 4})
    assert empty.status_code == 422
    assert big.status_code == 413
    assert _error(big)["code"] == "batch_too_large"


def test_body_larger_than_limit_is_rejected_before_reading(
    make_settings: Callable[..., Settings], edit_yaml: Callable[..., None]
) -> None:
    edit_yaml("app.yaml", lambda d: d["api"].update(max_upload_mb=0.01))
    with TestClient(_app(load_config(make_settings()))) as client:
        response = client.post(
            f"{API}/classify",
            content=b'{"message": "' + b"a" * 200_000 + b'"}',
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 413
    assert _error(response)["code"] == "payload_too_large"


# =============================================================================
# CSV upload
# =============================================================================
def test_csv_upload_returns_csv(client: TestClient) -> None:
    data = _csv([(KNOWN, REGEX_MSG), (KNOWN, CONFIDENT), ("", UNSURE[1]), (KNOWN, "")])
    response = _upload(client, data, name="prod logs.csv")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert 'filename="prod_logs_classified.csv"' in response.headers["content-disposition"]
    assert response.headers["x-rows"] == "4"
    assert response.headers["x-llm-calls"] == "1"

    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert list(rows[0])[:2] == ["source", "log_message"]
    assert [r["route"] for r in rows] == ["regex", "ml", "llm", "skipped"]
    assert rows[2]["escalation_reasons"] == "low_confidence;unknown_source"
    assert rows[1]["confidence"] == "0.9500"
    assert rows[0]["model_version"] == "test-model"


def test_csv_upload_as_json_keeps_extra_columns_out(client: TestClient) -> None:
    data = _csv([("x1", KNOWN, CONFIDENT)], header=("id", "source", "log_message"))
    response = _upload(client, data, format="json")
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["total"] == 1
    assert body["results"][0]["route"] == "ml"


def test_csv_source_column_is_optional_and_extra_columns_are_echoed(client: TestClient) -> None:
    data = _csv([("7", CONFIDENT)], header=("id", "log_message"))
    rows = list(csv.DictReader(io.StringIO(_upload(client, data).text)))
    assert rows[0]["id"] == "7"
    assert rows[0]["escalation_reasons"] == "unknown_source"


def test_csv_formula_cells_are_neutralised(client: TestClient) -> None:
    data = _csv([(KNOWN, '=HYPERLINK("http://evil")'), ("@SUM(1)", "+cmd")])
    rows = list(csv.DictReader(io.StringIO(_upload(client, data).text)))
    assert rows[0]["log_message"].startswith("'=")
    assert rows[1]["source"] == "'@SUM(1)"
    assert rows[1]["log_message"] == "'+cmd"


def test_csv_uses_upload_budget(
    make_settings: Callable[..., Settings], edit_yaml: Callable[..., None]
) -> None:
    edit_yaml(
        "llm.yaml",
        lambda d: d["budget"].update(max_calls_per_request=1, max_calls_per_upload=5),
    )
    with TestClient(_app(load_config(make_settings()))) as client:
        response = _upload(client, _csv([(KNOWN, m) for m in UNSURE]))
    assert response.headers["x-llm-calls"] == "5"
    assert response.headers["x-llm-budget-skipped"] == "3"


@pytest.mark.parametrize(
    ("data", "code", "status"),
    [
        (b"", "empty_file", 400),
        (b"source,log_message\n", "empty_file", 400),
        (b"source,message\nx,y\n", "missing_column", 400),
        (b"source,log_message,source\na,b,c\n", "duplicate_columns", 400),
        (b"source,log_message\na,b,c\n", "malformed_row", 400),
        ("source,log_message\nx,café\n".encode("latin-1"), "invalid_encoding", 400),
    ],
)
def test_csv_errors(client: TestClient, data: bytes, code: str, status: int) -> None:
    response = _upload(client, data)
    assert response.status_code == status
    assert _error(response)["code"] == code


def test_csv_with_bom_is_accepted(client: TestClient) -> None:
    response = _upload(client, b"\xef\xbb\xbf" + _csv([(KNOWN, CONFIDENT)]))
    assert response.status_code == 200


def test_non_csv_upload_is_rejected(client: TestClient) -> None:
    response = client.post(
        f"{API}/classify/csv", files={"file": ("logs.json", b"{}", "application/json")}
    )
    assert response.status_code == 415
    assert _error(response)["code"] == "unsupported_media_type"


def test_csv_row_and_size_limits(
    make_settings: Callable[..., Settings], edit_yaml: Callable[..., None]
) -> None:
    edit_yaml("app.yaml", lambda d: d["api"].update(max_csv_rows=2, max_upload_mb=0.05))
    with TestClient(_app(load_config(make_settings()))) as client:
        rows = _upload(client, _csv([(KNOWN, "m")] * 3))
        size = _upload(client, _csv([(KNOWN, "x" * 1000)] * 60))
        long_row = _upload(client, _csv([(KNOWN, "x" * 4001)]))
    assert (rows.status_code, _error(rows)["code"]) == (413, "too_many_rows")
    assert (size.status_code, _error(size)["code"]) == (413, "upload_too_large")
    assert (long_row.status_code, _error(long_row)["code"]) == (422, "message_too_long")
    assert _error(long_row)["details"] == {"lines": [2]}


# =============================================================================
# Health, lifecycle and errors
# =============================================================================
def test_health_reports_every_component(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["issues"] == []
    assert body["model"]["loaded"] is True
    assert body["model"]["version"] == "test-model"
    # app.yaml says auto; the scripted model has no recommendation -> fallback
    assert body["decision"] == {
        "threshold": 0.65,
        "source": "fallback",
        "configured": "auto",
        "recommended_threshold": None,
    }
    assert body["embedder"]["loaded"] is True
    executor = body["embedder"]["executor"]
    assert executor["accepting"] is True
    assert executor["workers"] == 1
    assert executor["batching_enabled"] is True
    assert (executor["batch_window_ms"], executor["max_batch_size"]) == (5.0, 64)
    assert executor["max_queue_wait_seconds"] == 2.0
    assert executor["batches"] >= 1  # the warm-up
    assert executor["rejected_requests"] == 0
    for metric in (
        "avg_batch_size",
        "embed_calls_saved_ratio",
        "queue_wait_ms_p95",
        "cost_per_log_ms",
        "utilization",
        "utilization_1m",
    ):
        assert metric in executor
    assert body["llm"]["enabled"] is True
    assert body["llm"]["provider"] == "fake-llm"
    assert body["llm"]["limits"]["max_calls_per_upload"] == 1000
    assert set(body["startup_seconds"]) >= {"model_load", "total"}
    assert client.get("/health/live").json() == {"status": "alive"}
    assert client.get("/health/ready").json()["status"] == "ready"


def test_health_reports_explicit_threshold(make_settings: Callable[..., Settings]) -> None:
    config = load_config(make_settings(confidence_threshold=0.8))
    with TestClient(_app(config)) as client:
        decision = client.get("/health").json()["decision"]
    assert (decision["threshold"], decision["source"], decision["configured"]) == (
        0.8,
        "config",
        0.8,
    )


def test_health_degraded_without_llm_key(config: PlatformConfig) -> None:
    app = _app(config, llm_factory=lambda cfg: build_llm_classifier(cfg, environ={}))
    with TestClient(app) as client:
        body = client.get("/health").json()
        result = client.post(f"{API}/classify", json={"message": UNSURE[0], "source": KNOWN})
    assert body["status"] == "degraded"
    assert body["llm"]["enabled"] is False
    assert body["llm"]["configured"] is True
    assert body["llm"]["provider"] == "groq"
    assert "GROQ_API_KEY" in body["llm"]["reason"]
    assert result.json()["fallback_reason"] == "llm_disabled"


def test_health_with_real_llm_shows_cache_and_circuit(
    config: PlatformConfig, edit_yaml: Callable[..., None], make_settings: Callable[..., Settings]
) -> None:
    def mutate(d: dict[str, Any]) -> None:
        d["circuit_breaker"].update(failure_threshold=2, cooldown_seconds=60)
        d["retry"].update(max_attempts=1)

    edit_yaml("llm.yaml", mutate)
    config = load_config(make_settings())

    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    def factory(cfg: PlatformConfig) -> LLMClassifier:
        return build_llm_classifier(
            cfg,
            environ={"GROQ_API_KEY": "gsk_x"},
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(refuse)),
        )

    with TestClient(_app(config, llm_factory=factory)) as client:
        before = client.get("/health").json()
        # 4 parallel calls are admitted together and all fail -> the circuit opens
        logs = [{"message": m, "source": KNOWN} for m in UNSURE[:4]]
        first = client.post(f"{API}/classify/batch", json={"logs": logs}).json()
        # the next request is short-circuited without touching the provider
        logs = [{"message": m, "source": KNOWN} for m in UNSURE[4:]]
        second = client.post(f"{API}/classify/batch", json={"logs": logs}).json()
        after = client.get("/health").json()

    assert before["llm"]["circuit_breaker"]["state"] == "closed"
    assert before["llm"]["cache"]["size"] == 0
    assert first["llm_usage"]["calls"] == 4
    assert first["summary"]["fallback_reasons"] == {"llm_error": 4}
    assert (second["llm_usage"]["calls"], second["llm_usage"]["circuit_rejected"]) == (0, 4)
    assert second["summary"]["fallback_reasons"] == {"llm_circuit_open": 4}
    assert after["llm"]["circuit_breaker"]["rejected_calls"] == 4
    assert after["status"] == "degraded"
    assert after["llm"]["circuit_breaker"]["state"] == "open"
    assert after["llm"]["circuit_breaker"]["last_failure_kind"] == "connection"
    assert after["llm"]["endpoint"] == "api.groq.com"
    assert "llm circuit open" in " ".join(after["issues"]).lower()


def test_model_load_failure_keeps_the_service_up(config: PlatformConfig) -> None:
    def broken(_: PlatformConfig) -> MLClassifier:
        raise ModelNotFoundError("models/v1 does not exist")

    with TestClient(_app(config, loader=broken)) as client:
        health = client.get("/health")
        ready = client.get("/health/ready")
        live = client.get("/health/live")
        classify = client.post(f"{API}/classify", json={"message": "x"})

    assert health.status_code == 503
    assert health.json()["status"] == "unavailable"
    assert "models/v1 does not exist" in health.json()["model"]["load_error"]
    assert ready.status_code == 503
    assert live.status_code == 200
    assert classify.status_code == 503
    assert _error(classify)["code"] == "model_not_ready"
    assert classify.headers["retry-after"] == "10"


def test_lifespan_closes_llm_and_executor(config: PlatformConfig, llm: FakeLLM) -> None:
    app = _app(config, llm=llm)
    with TestClient(app) as client:
        client.post(f"{API}/classify", json={"message": CONFIDENT, "source": KNOWN})
        runtime = app.state.runtime
        assert runtime.executor.accepting
    assert llm.closed
    assert not runtime.executor.accepting
    assert runtime.pipeline is None
    assert runtime.executor.snapshot().completed_jobs >= 2  # warm-up + request


def test_overloaded_executor_returns_503(client: TestClient, monkeypatch: Any) -> None:
    async def overloaded(*_: Any, **__: Any) -> Any:
        raise ExecutorOverloadedError(
            "Predicted queue wait 3.20s exceeds the 2s budget",
            retry_after_seconds=1.2,
            details={"predicted_wait_seconds": 3.2, "max_queue_wait_seconds": 2.0},
        )

    executor = client.app.state.runtime.executor  # type: ignore[attr-defined]
    monkeypatch.setattr(executor, "map_batched", overloaded)
    response = client.post(f"{API}/classify", json={"message": CONFIDENT, "source": KNOWN})
    assert response.status_code == 503
    error = _error(response)
    assert error["code"] == "overloaded"
    assert error["details"] == {"predicted_wait_seconds": 3.2, "max_queue_wait_seconds": 2.0}
    assert response.headers["retry-after"] == "2"


def test_unexpected_errors_are_hidden(config: PlatformConfig) -> None:
    class Broken(ScriptedClassifier):
        def predict(self, messages: Sequence[str]) -> list[MLPrediction]:
            if messages == ["boom"]:
                raise RuntimeError("secret internal detail")
            return super().predict(messages)

    with TestClient(_app(config, classifier=Broken()), raise_server_exceptions=False) as client:
        response = client.post(f"{API}/classify", json={"message": "boom", "source": KNOWN})
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret" not in response.text


def test_request_ids(client: TestClient) -> None:
    supplied = client.get("/health/live", headers={"X-Request-ID": "trace-123"})
    assert supplied.headers["x-request-id"] == "trace-123"
    generated = client.get("/health/live", headers={"X-Request-ID": "bad id with spaces"})
    assert len(generated.headers["x-request-id"]) == 32
    assert float(generated.headers["x-process-time-ms"]) >= 0


def test_unknown_route_uses_the_error_envelope(client: TestClient) -> None:
    response = client.get(f"{API}/nope")
    assert response.status_code == 404
    assert _error(response)["code"] == "not_found"


def test_openapi_documents_every_endpoint(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {
        f"{API}/classify",
        f"{API}/classify/batch",
        f"{API}/classify/csv",
        "/health",
        "/health/live",
        "/health/ready",
    } <= set(paths)
    assert client.get("/docs").status_code == 200
    assert client.get("/").json()["docs"] == "/docs"


# =============================================================================
# Concurrency
# =============================================================================
async def test_concurrent_requests_respect_executor_and_llm_caps(
    make_settings: Callable[..., Settings], edit_yaml: Callable[..., None]
) -> None:
    edit_yaml("llm.yaml", lambda d: d["concurrency"].update(max_parallel_requests=3))
    config = load_config(make_settings())

    class Tracking(ScriptedClassifier):
        def __init__(self) -> None:
            super().__init__(SCRIPT)
            self.active = 0
            self.max_active = 0

        def predict(self, messages: Sequence[str]) -> list[MLPrediction]:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            time.sleep(0.005)
            self.active -= 1
            return super().predict(messages)

    classifier = Tracking()
    llm = FakeLLM(delay=0.02)
    app = _app(config, classifier=classifier, llm=llm)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

            async def one(i: int) -> httpx.Response:
                logs = [
                    {"message": UNSURE[i % 8], "source": f"unknown-{i}"},  # escalates
                    {"message": CONFIDENT, "source": KNOWN},
                ]
                return await client.post(f"{API}/classify/batch", json={"logs": logs})

            responses = await asyncio.gather(*(one(i) for i in range(40)))
        snapshot = app.state.runtime.executor.snapshot()

    assert all(r.status_code == 200 for r in responses)
    assert classifier.max_active == 1  # one embedding worker
    assert len(classifier.calls) < 40  # concurrent requests were micro-batched
    assert snapshot.avg_requests_per_batch is not None
    assert snapshot.avg_requests_per_batch > 1
    assert llm.max_in_flight <= 3
    assert len(llm.calls) == 40  # one escalation per request (FakeLLM has no cache)
    assert snapshot.failed_jobs == 0
    assert snapshot.rejected_requests == 0


def test_merged_requests_keep_their_own_results(config: PlatformConfig) -> None:
    """Results of micro-batched concurrent requests must never be mixed up."""
    import concurrent.futures

    script = {
        f"distinct message {i}": prediction(Label.WARNING, 0.80 + i / 1000) for i in range(60)
    }

    class Slow(ScriptedClassifier):
        def predict(self, messages: Sequence[str]) -> list[MLPrediction]:
            time.sleep(0.01)
            return super().predict(messages)

    classifier = Slow(script)
    with TestClient(_app(config, classifier=classifier)) as client:

        def one(i: int) -> dict[str, Any]:
            body = {"message": f"distinct message {i}", "source": KNOWN}
            return dict(client.post(f"{API}/classify", json=body).json())

        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
            results = list(pool.map(one, range(60)))

    for i, result in enumerate(results):
        assert result["ml_confidence"] == round(0.80 + i / 1000, 4)
    assert len(classifier.calls) < 60
