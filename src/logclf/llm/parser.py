"""Strict validation of the LLM's answer.

Accepted input, after removing a leading reasoning block (``<think>...</think>``,
emitted by reasoning models) and an optional single Markdown code fence, must be
**exactly one JSON object**: no prose before or after it. The object must contain a
string ``label`` that is one of the 10 target labels or ``Unclassified``
(case-insensitive); ``reason`` is optional. Anything else raises
:class:`~logclf.core.exceptions.LLMResponseError` with a precise ``kind``:

* ``invalid_json``   - not parseable, or not a JSON object
* ``invalid_schema`` - missing/ill-typed ``label`` or ``reason``
* ``invalid_label``  - a label outside the allowed set (including "Other")
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from logclf.core.exceptions import LLMResponseError
from logclf.core.labels import TARGET_LABELS, Label, try_parse_label

#: Labels the LLM may return.
ALLOWED_LLM_LABELS: frozenset[Label] = frozenset((*TARGET_LABELS, Label.UNCLASSIFIED))

_THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_MAX_REASON_CHARS = 300
_SNIPPET_CHARS = 120


@dataclass(frozen=True, slots=True)
class ParsedAnswer:
    label: Label
    reason: str | None


def parse_response(content: str) -> ParsedAnswer:
    text = _THINK_BLOCK.sub("", content, count=1).strip()
    fenced = _CODE_FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()

    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(
            f"answer is not valid JSON ({exc.msg}): {_snippet(content)}", kind="invalid_json"
        ) from exc
    if not isinstance(data, dict):
        raise LLMResponseError(
            f"answer must be a JSON object, got {type(data).__name__}", kind="invalid_json"
        )

    raw_label = data.get("label")
    if not isinstance(raw_label, str) or not raw_label.strip():
        raise LLMResponseError("answer has no string 'label'", kind="invalid_schema")
    raw_reason = data.get("reason")
    if raw_reason is not None and not isinstance(raw_reason, str):
        raise LLMResponseError("'reason' must be a string", kind="invalid_schema")

    label = try_parse_label(raw_label)
    if label is None or label not in ALLOWED_LLM_LABELS:
        raise LLMResponseError(
            f"label {raw_label.strip()[:60]!r} is not an allowed category", kind="invalid_label"
        )

    reason = raw_reason.strip()[:_MAX_REASON_CHARS] if raw_reason else None
    return ParsedAnswer(label=label, reason=reason or None)


def _snippet(text: str) -> str:
    flat = " ".join(text.split())
    return flat[:_SNIPPET_CHARS] + ("..." if len(flat) > _SNIPPET_CHARS else "")
