from __future__ import annotations

import pytest

from logclf.core.exceptions import LLMResponseError
from logclf.core.labels import TARGET_LABELS, Label
from logclf.llm.parser import ALLOWED_LLM_LABELS, parse_response


@pytest.mark.parametrize(
    ("content", "label", "reason"),
    [
        ('{"label": "Warning", "reason": "retries"}', Label.WARNING, "retries"),
        ('{"label": "warning"}', Label.WARNING, None),  # case-insensitive
        ('  {"label": " Critical Error ", "reason": ""}  ', Label.CRITICAL_ERROR, None),
        ('{"label": "Unclassified", "reason": "no fit"}', Label.UNCLASSIFIED, "no fit"),
        ('```json\n{"label": "API Activity"}\n```', Label.API_ACTIVITY, None),
        ('```\n{"label": "API Activity"}\n```', Label.API_ACTIVITY, None),
        (
            '<think>It mentions a deploy.</think>\n{"label": "Deployment Event"}',
            Label.DEPLOYMENT_EVENT,
            None,
        ),
        ('{"label": "Database Event", "confidence": 0.9}', Label.DATABASE_EVENT, None),
    ],
)
def test_valid_answers(content: str, label: Label, reason: str | None) -> None:
    answer = parse_response(content)
    assert answer.label is label
    assert answer.reason == reason


@pytest.mark.parametrize(
    ("content", "kind"),
    [
        ("Warning", "invalid_json"),
        ("The label is Warning.", "invalid_json"),
        ('Sure! {"label": "Warning"}', "invalid_json"),  # prose before JSON
        ('{"label": "Warning"} hope this helps', "invalid_json"),  # prose after JSON
        ('{"label": "Warning"', "invalid_json"),
        ('["Warning"]', "invalid_json"),
        ('"Warning"', "invalid_json"),
        ("", "invalid_json"),
        ("{}", "invalid_schema"),
        ('{"label": ""}', "invalid_schema"),
        ('{"label": 3}', "invalid_schema"),
        ('{"label": null}', "invalid_schema"),
        ('{"label": "Warning", "reason": 5}', "invalid_schema"),
        ('{"label": "Banana"}', "invalid_label"),
        ('{"label": "Other"}', "invalid_label"),  # training-only label
        ('{"label": "Warning, Critical Error"}', "invalid_label"),
    ],
)
def test_invalid_answers(content: str, kind: str) -> None:
    with pytest.raises(LLMResponseError) as exc_info:
        parse_response(content)
    assert exc_info.value.kind == kind


def test_allowed_labels() -> None:
    assert frozenset(TARGET_LABELS) | {Label.UNCLASSIFIED} == ALLOWED_LLM_LABELS
    assert Label.OTHER not in ALLOWED_LLM_LABELS


def test_reason_is_truncated() -> None:
    answer = parse_response('{"label": "Warning", "reason": "' + "x" * 1000 + '"}')
    assert answer.reason is not None
    assert len(answer.reason) == 300


def test_error_message_contains_short_snippet() -> None:
    with pytest.raises(LLMResponseError, match=r"not valid JSON .*: I think"):
        parse_response("I think this is a warning " + "blah " * 100)
