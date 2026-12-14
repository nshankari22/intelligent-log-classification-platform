"""Stage 2: Sentence-BERT embeddings + trained classifier.

Combines an :class:`~logclf.inference.embedder.Embedder` with a verified
:class:`~logclf.inference.model_store.ModelBundle`. Preprocessing is taken from the
bundle's metadata (not from the current config), so a model is always served
exactly the way it was trained.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from logclf.config import PlatformConfig
from logclf.core.exceptions import ModelCompatibilityError
from logclf.core.models import MLPrediction
from logclf.inference.embedder import Embedder, SentenceTransformerEmbedder
from logclf.inference.model_store import ModelBundle, load_model_bundle
from logclf.inference.preprocessing import PREPROCESSING_VERSION, normalize_message


@runtime_checkable
class MLClassifier(Protocol):
    """What the pipeline needs from the ML stage (allows test doubles)."""

    @property
    def version(self) -> str: ...

    def predict(self, messages: Sequence[str]) -> list[MLPrediction]:
        """Predict one label per message, in order. CPU-bound; call off the event loop."""
        ...


class EmbeddingClassifier:
    """Batch classifier: preprocess -> embed -> predict_proba -> best label."""

    def __init__(self, embedder: Embedder, bundle: ModelBundle) -> None:
        meta = bundle.metadata
        if embedder.name != meta.embedder.name or embedder.dimension != meta.embedder.dimension:
            raise ModelCompatibilityError(
                f"Embedder {embedder.name} ({embedder.dimension}d) does not match model "
                f"{meta.model_version}: {meta.embedder.name} ({meta.embedder.dimension}d)"
            )
        if meta.preprocessing.version != PREPROCESSING_VERSION:
            raise ModelCompatibilityError(
                f"Model {meta.model_version} uses preprocessing v{meta.preprocessing.version}; "
                f"this code implements v{PREPROCESSING_VERSION}"
            )
        self._embedder = embedder
        self._bundle = bundle

    @classmethod
    def load(cls, config: PlatformConfig, embedder: Embedder | None = None) -> EmbeddingClassifier:
        """Load the configured model version (and the real embedder unless one is given)."""
        embedder = embedder or SentenceTransformerEmbedder(config.model.embedder)
        bundle = load_model_bundle(
            config.model_dir,
            expected_embedder=embedder.name,
            embedder_dimension=embedder.dimension,
        )
        return cls(embedder, bundle)

    @property
    def version(self) -> str:
        return self._bundle.version

    @property
    def bundle(self) -> ModelBundle:
        return self._bundle

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    @property
    def recommended_threshold(self) -> float | None:
        """The bundle's recommended confidence threshold (for ``auto`` mode), if any."""
        decision = self._bundle.metadata.decision
        return decision.recommended_threshold if decision else None

    def describe(self) -> dict[str, Any]:
        """Static facts about the loaded model, for ``/health``."""
        meta = self._bundle.metadata
        return {
            "classifier": meta.classifier.type,
            "labels": len(self._bundle.labels),
            "created_at": meta.created_at.isoformat(),
            "embedder": self._embedder.name,
            "embedding_dimension": self._embedder.dimension,
            "metrics": {k: round(v, 4) for k, v in meta.metrics.items()},
        }

    def predict(self, messages: Sequence[str]) -> list[MLPrediction]:
        if not messages:
            return []
        prep = self._bundle.metadata.preprocessing
        texts = [
            normalize_message(m, mask_variables=prep.mask_variables, max_chars=prep.max_chars)
            for m in messages
        ]
        probabilities = self._bundle.predict_proba(self._embedder.encode(texts))
        labels = self._bundle.labels
        best = probabilities.argmax(axis=1)
        return [
            MLPrediction(
                label=labels[int(index)],
                confidence=float(row[index]),
                probabilities={label: float(p) for label, p in zip(labels, row, strict=True)},
            )
            for index, row in zip(best, probabilities, strict=True)
        ]


def top_k(prediction: MLPrediction, k: int = 3) -> list[tuple[str, float]]:
    """The ``k`` most likely labels, for explanations and logging."""
    ranked = sorted(prediction.probabilities.items(), key=lambda kv: kv[1], reverse=True)
    return [(str(label), round(p, 4)) for label, p in ranked[:k]]
