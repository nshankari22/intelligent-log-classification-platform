from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from logclf.core.exceptions import ModelCompatibilityError
from logclf.core.labels import TRAINING_LABELS, Label
from logclf.inference.classifier import EmbeddingClassifier, MLClassifier, top_k
from logclf.inference.embedder import Embeddings
from logclf.inference.model_store import (
    ClassifierInfo,
    DatasetInfo,
    EmbedderInfo,
    ModelMetadata,
    PreprocessingInfo,
    library_versions,
    load_model_bundle,
    utc_now,
    write_model_bundle,
)
from tests.fakes import FakeEmbedder, prediction

# One distinctive phrase per training label; the fake embedder maps them apart.
PHRASES = {label: f"{label.value.lower()} sample event" for label in TRAINING_LABELS}


class RecordingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[str] = []

    def encode(self, texts: Sequence[str]) -> Embeddings:
        self.seen.extend(texts)
        return super().encode(texts)


def _bundle_dir(tmp_path: Path, *, mask: bool, embedder: FakeEmbedder) -> Path:
    texts = [PHRASES[label] for label in TRAINING_LABELS for _ in range(3)]
    y = np.repeat(np.arange(len(TRAINING_LABELS)), 3)
    clf = LogisticRegression(C=10, max_iter=1000).fit(embedder.encode(texts), y)
    meta = ModelMetadata(
        model_version="v-unit",
        created_at=utc_now(),
        labels=[label.value for label in TRAINING_LABELS],
        embedder=EmbedderInfo(
            name=embedder.name, dimension=embedder.dimension, normalize_embeddings=True
        ),
        preprocessing=PreprocessingInfo(version=1, mask_variables=mask, max_chars=1000),
        classifier=ClassifierInfo(type="logistic_regression", params={"C": 10}),
        dataset=DatasetInfo(train_size=1, test_size=1, seed=0, train_sha256="a", test_sha256="b"),
        libraries=library_versions(),
    )
    target = tmp_path / "v-unit"
    write_model_bundle(target, clf, TRAINING_LABELS, meta)
    return target


def _classifier(
    tmp_path: Path, *, mask: bool = False
) -> tuple[EmbeddingClassifier, RecordingEmbedder]:
    embedder = RecordingEmbedder()
    bundle = load_model_bundle(
        _bundle_dir(tmp_path, mask=mask, embedder=embedder), expected_embedder=embedder.name
    )
    embedder.calls = 0  # ignore the calls made while building the bundle
    embedder.seen.clear()
    return EmbeddingClassifier(embedder, bundle), embedder


def test_satisfies_protocol(tmp_path: Path) -> None:
    clf, _ = _classifier(tmp_path)
    assert isinstance(clf, MLClassifier)
    assert clf.version == "v-unit"


def test_batch_prediction(tmp_path: Path) -> None:
    clf, embedder = _classifier(tmp_path)
    messages = [PHRASES[Label.DATABASE_EVENT], PHRASES[Label.OTHER], PHRASES[Label.WARNING]]
    predictions = clf.predict(messages)
    assert [p.label for p in predictions] == [Label.DATABASE_EVENT, Label.OTHER, Label.WARNING]
    assert embedder.calls == 1  # one embedding call for the whole batch
    for p in predictions:
        assert set(p.probabilities) == set(TRAINING_LABELS)
        assert sum(p.probabilities.values()) == pytest.approx(1.0)
        assert p.confidence == pytest.approx(max(p.probabilities.values()))


def test_empty_batch_does_not_embed(tmp_path: Path) -> None:
    clf, embedder = _classifier(tmp_path)
    assert clf.predict([]) == []
    assert embedder.calls == 0


def test_uses_preprocessing_stored_in_the_model(tmp_path: Path) -> None:
    clf, embedder = _classifier(tmp_path, mask=True)
    clf.predict(["IP 10.1.2.3 blocked   twice"])
    assert embedder.seen[-1] == "IP <ip> blocked twice"


def test_rejects_mismatched_embedder(tmp_path: Path) -> None:
    clf, _ = _classifier(tmp_path)
    with pytest.raises(ModelCompatibilityError, match="does not match model"):
        EmbeddingClassifier(FakeEmbedder(dimension=32), clf.bundle)


def test_rejects_unknown_preprocessing_version(tmp_path: Path) -> None:
    clf, embedder = _classifier(tmp_path)
    meta = clf.bundle.metadata.model_copy(
        update={"preprocessing": PreprocessingInfo(version=99, mask_variables=False, max_chars=10)}
    )
    bundle = type(clf.bundle)(clf.bundle.path, meta, clf.bundle.labels, clf.bundle.classifier)
    with pytest.raises(ModelCompatibilityError, match="preprocessing v99"):
        EmbeddingClassifier(embedder, bundle)


def test_top_k() -> None:
    ranked = top_k(prediction(Label.WARNING, 0.7), k=2)
    assert ranked[0] == ("Warning", 0.7)
    assert len(ranked) == 2
