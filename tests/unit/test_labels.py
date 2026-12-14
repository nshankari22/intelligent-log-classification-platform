from __future__ import annotations

import pytest

from logclf.core.labels import (
    LABEL_DESCRIPTIONS,
    OUTPUT_LABELS,
    TARGET_LABELS,
    TRAINING_LABELS,
    Label,
    parse_label,
    try_parse_label,
)


def test_label_sets_have_expected_sizes() -> None:
    assert len(TARGET_LABELS) == 10
    assert len(TRAINING_LABELS) == 11
    assert len(OUTPUT_LABELS) == 11


def test_other_is_training_only_and_unclassified_is_output_only() -> None:
    assert Label.OTHER in TRAINING_LABELS
    assert Label.OTHER not in OUTPUT_LABELS
    assert Label.UNCLASSIFIED in OUTPUT_LABELS
    assert Label.UNCLASSIFIED not in TRAINING_LABELS


def test_every_target_label_has_a_description() -> None:
    assert set(LABEL_DESCRIPTIONS) == set(TARGET_LABELS)
    assert all(text.strip() for text in LABEL_DESCRIPTIONS.values())


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Critical Error", Label.CRITICAL_ERROR),
        ("critical error", Label.CRITICAL_ERROR),
        ("  API ACTIVITY  ", Label.API_ACTIVITY),
        ("Unclassified", Label.UNCLASSIFIED),
    ],
)
def test_parse_label_is_case_and_whitespace_insensitive(raw: str, expected: Label) -> None:
    assert parse_label(raw) is expected


def test_parse_label_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="Unknown label"):
        parse_label("Banana")


@pytest.mark.parametrize("raw", [None, "", "not a label"])
def test_try_parse_label_returns_none_for_invalid(raw: str | None) -> None:
    assert try_parse_label(raw) is None


def test_label_str_is_its_value() -> None:
    assert str(Label.DATABASE_EVENT) == "Database Event"
