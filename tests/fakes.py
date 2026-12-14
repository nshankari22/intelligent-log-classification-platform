"""Deterministic stand-ins for heavy components (no downloads, no network)."""

from __future__ import annotations

import asyncio
import dataclasses
import re
import zlib
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from logclf.core.labels import TRAINING_LABELS, Label
from logclf.core.models import LLMDecision, LogRecord, MLPrediction
from logclf.inference.embedder import Embeddings
from logclf.llm.base import LLMStatus

_TOKEN = re.compile(r"[a-z]+")


class FakeEmbedder:
    """Hashing bag-of-words embedder: similar wording -> similar vectors.

    Good enough for a linear classifier to learn the synthetic labels, so the
    training pipeline can be exercised end to end in well under a second.
    """

    def __init__(self, dimension: int = 64, name: str = "fake/hashing-embedder") -> None:
        self._dimension = dimension
        self._name = name
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: Sequence[str]) -> Embeddings:
        self.calls += 1
        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _TOKEN.findall(text.lower()):
                vectors[row, zlib.crc32(token.encode()) % self._dimension] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=vectors, where=norms > 0)


# -----------------------------------------------------------------------------
# Pipeline test doubles
# -----------------------------------------------------------------------------


def prediction(label: Label, confidence: float) -> MLPrediction:
    """An MLPrediction whose remaining probability mass is spread over other labels."""
    others = [x for x in TRAINING_LABELS if x is not label]
    rest = (1.0 - confidence) / len(others)
    probabilities = dict.fromkeys(others, rest)
    probabilities[label] = confidence
    return MLPrediction(label=label, confidence=confidence, probabilities=probabilities)


class ScriptedClassifier:
    """MLClassifier double: returns a scripted prediction per message."""

    def __init__(
        self,
        script: Mapping[str, MLPrediction] | None = None,
        default: MLPrediction | None = None,
        version: str = "test-model",
    ) -> None:
        self._script = dict(script or {})
        self._default = default or prediction(Label.SYSTEM_NOTIFICATION, 0.95)
        self._version = version
        self.calls: list[list[str]] = []

    @property
    def version(self) -> str:
        return self._version

    def predict(self, messages: Sequence[str]) -> list[MLPrediction]:
        self.calls.append(list(messages))
        return [self._script.get(m, self._default) for m in messages]


LLMBehaviour = LLMDecision | Exception | Callable[[LogRecord], LLMDecision]


class FakeLLM:
    """LLMClassifier double with scripted answers, failures and call tracking."""

    def __init__(
        self,
        script: Mapping[str, LLMBehaviour] | None = None,
        default_label: Label = Label.WARNING,
        available: bool = True,
        delay: float = 0.0,
        provider: str = "fake-llm",
        cached: Mapping[str, LLMDecision] | None = None,
    ) -> None:
        self._script = dict(script or {})
        self._cached = dict(cached or {})
        self.closed = False
        self._default_label = default_label
        self._available = available
        self._delay = delay
        self._provider = provider
        self.calls: list[LogRecord] = []
        self.in_flight = 0
        self.max_in_flight = 0

    @property
    def available(self) -> bool:
        return self._available

    @property
    def provider_name(self) -> str:
        return self._provider

    def lookup(self, record: LogRecord) -> LLMDecision | None:
        hit = self._cached.get(record.message)
        return dataclasses.replace(hit, cached=True) if hit else None

    def status(self) -> LLMStatus:
        return LLMStatus(enabled=self._available, provider=self._provider, model="fake")

    async def aclose(self) -> None:
        self.closed = True

    async def classify(self, record: LogRecord) -> LLMDecision:
        self.calls.append(record)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self._delay:
                await asyncio.sleep(self._delay)
            behaviour = self._script.get(record.message)
            if isinstance(behaviour, Exception):
                raise behaviour
            if callable(behaviour):
                return behaviour(record)
            if isinstance(behaviour, LLMDecision):
                return behaviour
            return LLMDecision(self._default_label, "scripted default", self._provider, "fake")
        finally:
            self.in_flight -= 1
