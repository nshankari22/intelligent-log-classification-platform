"""Operational endpoints (outside the versioned API prefix, as probes expect).

* ``/health``        full status report; 503 while the model is not loaded
* ``/health/live``   liveness: the process is up (never checks dependencies)
* ``/health/ready``  readiness: 200 only when requests can be classified
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from logclf.api.dependencies import RuntimeDep
from logclf.api.schemas import HealthOut

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthOut,
    summary="Service status: model, embedder/executor, LLM provider, circuit and cache",
    responses={503: {"model": HealthOut, "description": "The model is not loaded"}},
)
async def health(runtime: RuntimeDep) -> JSONResponse:
    status_code, body = runtime.health()
    return JSONResponse(HealthOut(**body).model_dump(mode="json"), status_code=status_code)


@router.get("/health/live", summary="Liveness probe")
async def live() -> dict[str, str]:
    return {"status": "alive"}


@router.get(
    "/health/ready",
    summary="Readiness probe",
    responses={503: {"description": "Not ready to classify"}},
)
async def ready(runtime: RuntimeDep) -> JSONResponse:
    if runtime.pipeline is None or not runtime.executor.accepting:
        reason = runtime.load_error or "starting or shutting down"
        return JSONResponse({"status": "not_ready", "reason": reason}, status_code=503)
    return JSONResponse({"status": "ready", "model_version": runtime.pipeline.model_version})
