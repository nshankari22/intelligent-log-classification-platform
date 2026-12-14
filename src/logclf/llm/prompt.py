"""Build chat messages from the prompt templates in ``configs/prompts/``.

* Templates use ``string.Template`` (``$name``), so literal ``{...}`` JSON examples in
  them need no escaping. Placeholders were validated when the config was loaded.
* The log line is untrusted input: it is truncated, and the delimiter markers the
  template wraps it in are neutralised so the text cannot "close" its own block.
* :attr:`PromptBuilder.version` is a hash of everything that shapes the prompt; it is
  part of the LLM cache key, so editing a prompt invalidates cached answers.
"""

from __future__ import annotations

import hashlib
import re
from string import Template

from logclf.config.schemas import PromptTemplates
from logclf.core.labels import LABEL_DESCRIPTIONS, TARGET_LABELS, Label
from logclf.core.models import LogRecord
from logclf.llm.base import ChatMessage

#: Markers used in classify_log.txt around the log text.
_MARKERS = ("<<<LOG", "LOG>>>")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRUNCATION_NOTE = " ...[truncated]"
_MAX_SOURCE_CHARS = 128


class PromptBuilder:
    def __init__(self, templates: PromptTemplates, *, max_message_chars: int) -> None:
        self._system = templates.system.strip()
        self._user = Template(templates.user)
        self._max_message_chars = max_message_chars
        self._labels_text = "\n".join(f"- {label.value}" for label in TARGET_LABELS)
        self._labels_text += f"\n- {Label.UNCLASSIFIED.value} (only if nothing fits)"
        self._descriptions_text = "\n".join(
            f"- {label.value}: {LABEL_DESCRIPTIONS[label]}" for label in TARGET_LABELS
        )
        fingerprint = "\x00".join(
            (self._system, templates.user, self._labels_text, self._descriptions_text)
        )
        self._version = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:12]

    @property
    def version(self) -> str:
        return self._version

    def build(self, record: LogRecord) -> list[ChatMessage]:
        user = self._user.substitute(
            labels=self._labels_text,
            label_descriptions=self._descriptions_text,
            source=sanitize_source(record.source),
            message=sanitize_message(record.message, self._max_message_chars),
        )
        return [ChatMessage("system", self._system), ChatMessage("user", user)]


def sanitize_message(message: str, max_chars: int) -> str:
    text = _CONTROL_CHARS.sub(" ", message).strip()
    for marker in _MARKERS:
        text = text.replace(marker, marker.replace("LOG", "L0G"))
    if len(text) > max_chars:
        text = text[:max_chars] + _TRUNCATION_NOTE
    return text


def sanitize_source(source: str | None) -> str:
    if source is None or not source.strip():
        return "unknown"
    return _CONTROL_CHARS.sub(" ", source).replace("\n", " ").strip()[:_MAX_SOURCE_CHARS]
