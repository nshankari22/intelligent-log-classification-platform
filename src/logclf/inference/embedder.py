"""Sentence embedding behind a small interface.

Training and inference both go through :class:`Embedder`, so vectors are produced
the same way in both places (no train/serve skew). Tests substitute a cheap
deterministic implementation, so the suite never downloads a model.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from logclf.config.schemas import EmbedderConfig
from logclf.core.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)

Embeddings = NDArray[np.float32]


@runtime_checkable
class Embedder(Protocol):
    """Turns texts into fixed-size float32 vectors."""

    @property
    def name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def encode(self, texts: Sequence[str]) -> Embeddings:
        """Return an array of shape ``(len(texts), dimension)``."""
        ...


class SentenceTransformerEmbedder:
    """Sentence-BERT embedder (default: all-MiniLM-L6-v2, 384 dimensions)."""

    def __init__(self, config: EmbedderConfig) -> None:
        # Imported lazily: torch is heavy and not needed by tests or tooling.
        from sentence_transformers import SentenceTransformer

        device = None if config.device == "auto" else config.device
        logger.info("embedder.loading", model=config.name, device=config.device)
        self._model: SentenceTransformer = SentenceTransformer(config.name, device=device)
        self._config = config
        self._dimension = _embedding_dimension(self._model)
        logger.info("embedder.loaded", model=config.name, dimension=self._dimension)

    @property
    def name(self) -> str:
        return self._config.name

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: Sequence[str]) -> Embeddings:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=self._config.batch_size,
            normalize_embeddings=self._config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def _embedding_dimension(model: SentenceTransformer) -> int:
    # The accessor was renamed across sentence-transformers releases.
    for attr in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        getter = getattr(model, attr, None)
        if callable(getter):
            value = getter()
            if isinstance(value, int):
                return value
    probe = model.encode(["dimension probe"], convert_to_numpy=True)
    return int(np.asarray(probe).shape[1])
