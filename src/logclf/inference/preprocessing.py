"""Text normalisation applied before embedding, identically in training and inference.

Masking high-cardinality values (IPs, UUIDs, long ids) keeps the embedding focused on
the *wording* of a log line rather than on values that never repeat, which improves
generalisation to unseen messages. The settings are versioned and stored in each
model's metadata so a model is always served with the preprocessing it was trained on.
"""

from __future__ import annotations

import re

#: Bump when the transformation changes; recorded in model metadata.
PREPROCESSING_VERSION = 1

_UUID = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE
)
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
# Hex-like ids: at least 8 chars containing both a digit and a letter a-f.
_HEX_ID = re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{8,}\b", re.IGNORECASE)
_LONG_NUMBER = re.compile(r"\b\d{4,}\b")
_WHITESPACE = re.compile(r"\s+")


def normalize_message(text: str, *, mask_variables: bool = True, max_chars: int = 1000) -> str:
    """Collapse whitespace, optionally mask variable tokens, and cap the length."""
    text = _WHITESPACE.sub(" ", text).strip()
    if mask_variables:
        text = _UUID.sub("<uuid>", text)
        text = _IPV4.sub("<ip>", text)
        text = _HEX_ID.sub("<id>", text)
        text = _LONG_NUMBER.sub("<num>", text)
    return text[:max_chars]
