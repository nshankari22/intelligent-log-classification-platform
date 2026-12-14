"""Classification endpoints.

* ``POST /classify``        one log
* ``POST /classify/batch``  up to ``api.max_batch_size`` logs (JSON)
* ``POST /classify/csv``    CSV upload, answered as CSV (default) or JSON

JSON requests run under the request LLM limits (``llm.budget.max_calls_per_request``,
``llm.request_deadline_seconds``); CSV uploads under the upload limits.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import PurePath
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import Response

from logclf.api.csv_io import parse_csv, render_csv
from logclf.api.dependencies import RuntimeDep
from logclf.api.errors import ApiError
from logclf.api.schemas import BatchIn, BatchOut, ClassificationOut, ErrorOut, LogIn
from logclf.config.schemas import ApiLimits
from logclf.core.models import LogRecord
from logclf.inference.pipeline import BatchOutcome, route_summary

router = APIRouter(tags=["classification"])

_ERRORS: dict[int | str, dict[str, Any]] = {
    413: {"model": ErrorOut, "description": "Too many logs or too large a body"},
    422: {"model": ErrorOut, "description": "Invalid request or a message too long"},
    503: {"model": ErrorOut, "description": "Model not loaded or service overloaded"},
}
_CSV_TYPES = frozenset({"text/csv", "application/csv", "application/vnd.ms-excel", "text/plain"})
_READ_CHUNK = 1024 * 1024


@router.post(
    "/classify",
    response_model=ClassificationOut,
    summary="Classify one log",
    responses=_ERRORS,
)
async def classify_one(body: LogIn, runtime: RuntimeDep) -> ClassificationOut:
    pipeline = runtime.require_pipeline()
    records = _to_records([body], runtime.config.app.api)
    outcome = await pipeline.run(records, limits=runtime.request_limits)
    return ClassificationOut.of(outcome.results[0])


@router.post(
    "/classify/batch",
    response_model=BatchOut,
    summary="Classify a batch of logs",
    responses=_ERRORS,
)
async def classify_batch(body: BatchIn, runtime: RuntimeDep) -> BatchOut:
    pipeline = runtime.require_pipeline()
    limits = runtime.config.app.api
    if len(body.logs) > limits.max_batch_size:
        raise ApiError(
            413,
            "batch_too_large",
            f"{len(body.logs)} logs exceed the batch limit of {limits.max_batch_size}; "
            "split the batch or use the CSV upload",
        )
    records = _to_records(body.logs, limits)
    outcome = await pipeline.run(records, limits=runtime.request_limits)
    return _batch_out(outcome, pipeline.model_version)


@router.post(
    "/classify/csv",
    summary="Classify a CSV file of logs",
    description="Upload a CSV with a `log_message` column and an optional `source` column "
    "(names configurable). Returns the same rows with classification columns appended, "
    "as CSV (default) or as JSON with `format=json`.",
    responses={
        200: {
            "content": {
                "text/csv": {},
                "application/json": {"schema": BatchOut.model_json_schema()},
            },
            "description": "Classified rows",
        },
        400: {"model": ErrorOut, "description": "Malformed CSV"},
        415: {"model": ErrorOut, "description": "Not a CSV file"},
        **_ERRORS,
    },
)
async def classify_csv(
    runtime: RuntimeDep,
    file: Annotated[UploadFile, File(description="CSV file (UTF-8)")],
    output: Annotated[
        Literal["csv", "json"], Query(alias="format", description="Response format")
    ] = "csv",
) -> Response:
    pipeline = runtime.require_pipeline()
    limits = runtime.config.app.api
    _check_csv_type(file)
    data = await _read_limited(file, limits.max_upload_bytes)
    table = parse_csv(data, limits)

    outcome = await pipeline.run(table.records, limits=runtime.upload_limits)
    usage = outcome.usage
    headers = {
        "X-Rows": str(len(outcome.results)),
        "X-LLM-Calls": str(usage.calls),
        "X-LLM-Cache-Hits": str(usage.cache_hits),
        "X-LLM-Budget-Skipped": str(usage.budget_skipped),
        "X-LLM-Deadline-Skipped": str(usage.deadline_skipped),
        "X-LLM-Circuit-Rejected": str(usage.circuit_rejected),
    }
    if output == "json":
        body = _batch_out(outcome, pipeline.model_version).model_dump_json()
        return Response(body, media_type="application/json", headers=headers)

    stem = PurePath(file.filename or "logs.csv").stem or "logs"
    safe_stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)[:100]
    headers["Content-Disposition"] = f'attachment; filename="{safe_stem}_classified.csv"'
    return Response(render_csv(table, outcome.results), media_type="text/csv", headers=headers)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _to_records(items: Sequence[LogIn], limits: ApiLimits) -> list[LogRecord]:
    too_long = [
        i
        for i, item in enumerate(items)
        if len(item.message) > limits.max_message_chars
        or (item.source is not None and len(item.source) > limits.max_source_chars)
    ]
    if too_long:
        raise ApiError(
            422,
            "message_too_long",
            f"{len(too_long)} log(s) exceed {limits.max_message_chars} message characters "
            f"or {limits.max_source_chars} source characters",
            details={"indexes": too_long[:10]},
        )
    return [LogRecord(item.message, (item.source or "").strip() or None) for item in items]


def _batch_out(outcome: BatchOutcome, model_version: str) -> BatchOut:
    return BatchOut.of(outcome, model_version, route_summary(outcome.results))


def _check_csv_type(file: UploadFile) -> None:
    name_ok = (file.filename or "").lower().endswith(".csv")
    type_ok = (file.content_type or "").split(";")[0].strip().lower() in _CSV_TYPES
    if not (name_ok or type_ok):
        raise ApiError(
            415,
            "unsupported_media_type",
            "Upload a .csv file (text/csv)",
            details={"filename": file.filename, "content_type": file.content_type},
        )


async def _read_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read at most ``max_bytes`` (works even without a Content-Length header)."""
    chunks: list[bytes] = []
    size = 0
    while chunk := await file.read(_READ_CHUNK):
        size += len(chunk)
        if size > max_bytes:
            raise ApiError(
                413,
                "upload_too_large",
                f"The file exceeds the upload limit of {max_bytes // (1024 * 1024)} MB",
            )
        chunks.append(chunk)
    return b"".join(chunks)
