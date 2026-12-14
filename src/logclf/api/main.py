"""FastAPI application factory and the ``logclf-serve`` entry point.

Run locally::

    logclf-serve                                   # host/port from LOGCLF_HOST/LOGCLF_PORT
    uvicorn --factory logclf.api.main:create_app   # equivalent

Use a single worker process per container: the LLM cache, circuit breaker and
inference executor are per-process state. Scale out with more containers.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from logclf import __version__
from logclf.api.errors import install_error_handlers
from logclf.api.middleware import RequestContextMiddleware
from logclf.api.routes import classify, health
from logclf.api.runtime import ClassifierLoader, LLMFactory, ServiceRuntime, load_classifier
from logclf.config import PlatformConfig, load_config, load_settings
from logclf.core.logging import configure_logging
from logclf.llm.factory import build_llm_classifier

#: Allowance on top of the CSV size limit for multipart framing and form fields.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024

_DESCRIPTION = """
Classifies log lines with a hybrid pipeline:

1. **Regex rules** for well-known formats (deterministic, instant)
2. **Sentence-BERT embeddings + trained classifier** for everything else
3. **LLM fallback** only when the classifier is unsure, the source is unknown,
   or the prediction is *Other*; with caching, per-request budgets, deadlines
   and a circuit breaker
4. **Safe fallback** when the LLM is disabled or unavailable

Every result reports its `route`, `confidence`, escalation and fallback reasons.
"""


def create_app(
    config: PlatformConfig | None = None,
    *,
    classifier_loader: ClassifierLoader = load_classifier,
    llm_factory: LLMFactory = build_llm_classifier,
    configure_logs: bool = True,
) -> FastAPI:
    """Build the application. Components can be injected for tests."""
    if config is None:
        config = load_config(load_settings())
    settings = config.settings
    if configure_logs:
        configure_logging(settings.log_level, settings.log_json)

    runtime = ServiceRuntime(config, classifier_loader=classifier_loader, llm_factory=llm_factory)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    app = FastAPI(
        title=config.app.app.name,
        version=__version__,
        description=_DESCRIPTION,
        lifespan=lifespan,
        openapi_tags=[
            {"name": "classification", "description": "Classify single logs, batches or CSVs"},
            {"name": "health", "description": "Liveness, readiness and detailed status"},
        ],
    )
    app.state.runtime = runtime
    install_error_handlers(app)
    app.add_middleware(
        RequestContextMiddleware,
        max_body_bytes=config.app.api.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES,
    )
    app.include_router(classify.router, prefix=config.app.app.api_prefix)
    app.include_router(health.router)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, Any]:
        return {
            "name": config.app.app.name,
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "api": config.app.app.api_prefix,
        }

    return app


def run() -> None:
    """Console entry point: ``logclf-serve``."""
    import uvicorn

    settings = load_settings()
    configure_logging(settings.log_level, settings.log_json)
    uvicorn.run(
        "logclf.api.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        workers=1,
        log_config=None,  # keep the structured logging configured above
        access_log=False,  # RequestContextMiddleware writes access lines
        timeout_graceful_shutdown=30,
        proxy_headers=True,
    )
