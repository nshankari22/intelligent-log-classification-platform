"""CSV upload parsing and result rendering.

Input: UTF-8 (BOM allowed), a header row, a required message column and an optional
source column (names from ``configs/app.yaml``). Other columns are kept and echoed.

Output: the input columns followed by the classification columns. Cells that a
spreadsheet would execute as a formula (starting with ``= + - @`` or a tab/CR) are
prefixed with ``'`` (OWASP CSV-injection guidance), since log text is untrusted.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from logclf.api.errors import ApiError
from logclf.config.schemas import ApiLimits
from logclf.core.models import ClassificationResult, LogRecord

RESULT_COLUMNS = (
    "predicted_label",
    "confidence",
    "route",
    "escalation_reasons",
    "fallback_reason",
    "ml_label",
    "ml_confidence",
    "rule_id",
    "llm_cached",
    "model_version",
)
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_MAX_REPORTED_ROWS = 10


@dataclass(frozen=True)
class CsvTable:
    header: list[str]
    rows: list[dict[str, str]]
    records: list[LogRecord]


def parse_csv(data: bytes, limits: ApiLimits) -> CsvTable:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ApiError(400, "invalid_encoding", "CSV must be UTF-8 encoded") from exc
    if not text.strip():
        raise ApiError(400, "empty_file", "The uploaded CSV is empty")

    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = [name.strip() for name in (reader.fieldnames or [])]
    if not any(header):
        raise ApiError(400, "invalid_csv", "The CSV has no header row")
    duplicates = sorted(name for name, n in Counter(header).items() if n > 1)
    if duplicates:
        raise ApiError(400, "duplicate_columns", f"Duplicate column names: {duplicates}")
    reader.fieldnames = header

    message_col, source_col = limits.csv_message_column, limits.csv_source_column
    if message_col not in header:
        raise ApiError(
            400,
            "missing_column",
            f"Required column {message_col!r} not found",
            details={"required": [message_col], "optional": [source_col], "found": header},
        )
    has_source = source_col in header

    rows: list[dict[str, str]] = []
    records: list[LogRecord] = []
    too_long: list[int] = []
    try:
        for row in reader:
            if None in row:  # more cells than header columns
                raise ApiError(
                    400,
                    "malformed_row",
                    f"Line {reader.line_num} has more fields than the header",
                )
            if len(rows) >= limits.max_csv_rows:
                raise ApiError(
                    413,
                    "too_many_rows",
                    f"The CSV has more than {limits.max_csv_rows} data rows",
                )
            clean = {key: value or "" for key, value in row.items()}
            message = clean[message_col]
            source = clean.get(source_col, "").strip() if has_source else ""
            if len(message) > limits.max_message_chars or len(source) > limits.max_source_chars:
                too_long.append(reader.line_num)
            rows.append(clean)
            records.append(LogRecord(message, source or None))
    except csv.Error as exc:
        raise ApiError(400, "invalid_csv", f"Line {reader.line_num}: {exc}") from exc

    if not rows:
        raise ApiError(400, "empty_file", "The CSV has a header but no data rows")
    if too_long:
        raise ApiError(
            422,
            "message_too_long",
            f"{len(too_long)} row(s) exceed {limits.max_message_chars} message characters "
            f"or {limits.max_source_chars} source characters",
            details={"lines": too_long[:_MAX_REPORTED_ROWS]},
        )
    return CsvTable(header, rows, records)


def render_csv(table: CsvTable, results: Sequence[ClassificationResult]) -> str:
    columns = [c for c in table.header if c not in RESULT_COLUMNS] + list(RESULT_COLUMNS)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row, result in zip(table.rows, results, strict=True):
        cells = {k: _safe_cell(v) for k, v in row.items() if k not in RESULT_COLUMNS}
        cells.update(
            {
                "predicted_label": str(result.label),
                "confidence": "" if result.confidence is None else f"{result.confidence:.4f}",
                "route": result.route.value,
                "escalation_reasons": ";".join(str(r) for r in result.escalation_reasons),
                "fallback_reason": str(result.fallback_reason or ""),
                "ml_label": str(result.ml_label or ""),
                "ml_confidence": ""
                if result.ml_confidence is None
                else f"{result.ml_confidence:.4f}",
                "rule_id": result.rule_id or "",
                "llm_cached": "true" if result.llm_cached else "false",
                "model_version": result.model_version or "",
            }
        )
        writer.writerow(cells)
    return out.getvalue()


def _safe_cell(value: str) -> str:
    return "'" + value if value.startswith(_FORMULA_PREFIXES) else value
