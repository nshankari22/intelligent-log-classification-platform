from __future__ import annotations

import pytest

from logclf.inference.preprocessing import normalize_message


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("IP 10.1.2.3 blocked", "IP <ip> blocked"),
        (
            "request 3f2b8c1e-9a4d-4e2f-8b1a-0c9d8e7f6a5b failed",
            "request <uuid> failed",
        ),
        ("commit 9f8e7d6c5b4a pushed", "commit <id> pushed"),
        ("order 123456 shipped", "order <num> shipped"),
        ("status=502 in 43ms", "status=502 in 43ms"),  # short numbers keep meaning
        ("deadbeef is a word-like hex? deadbeef", "deadbeef is a word-like hex? deadbeef"),
    ],
)
def test_masking(raw: str, expected: str) -> None:
    assert normalize_message(raw, mask_variables=True) == expected


def test_masking_can_be_disabled() -> None:
    assert normalize_message("IP 10.1.2.3 order 123456", mask_variables=False) == (
        "IP 10.1.2.3 order 123456"
    )


def test_whitespace_is_collapsed_and_trimmed() -> None:
    assert normalize_message("  a \t b\n\nc  ", mask_variables=False) == "a b c"


def test_length_is_capped() -> None:
    assert normalize_message("x" * 50, max_chars=10) == "x" * 10
