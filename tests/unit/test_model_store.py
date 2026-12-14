from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from logclf.core.exceptions import ModelCompatibilityError, ModelNotFoundError
from logclf.core.labels import TRAINING_LABELS
from logclf.inference.model_store import (
    CLASSIFIER_FILE,
    LABEL_MAPPING_FILE,
    METADATA_FILE,
    ClassifierInfo,
    DatasetInfo,
    EmbedderInfo,
    ModelMetadata,
    PreprocessingInfo,
    library_versions,
    load_model_bundle,
    publish_model_dir,
    staging_dir_for,
    utc_now,
    write_model_bundle,
)

DIM = 8
EMBEDDER = "fake/embedder"


def _classifier(dim: int = DIM, n_classes: int = len(TRAINING_LABELS)) -> LogisticRegression:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n_classes * 5, dim))
    y = np.repeat(np.arange(n_classes), 5)
    return LogisticRegression(max_iter=500).fit(x, y)


def _metadata(**overrides: Any) -> ModelMetadata:
    values: dict[str, Any] = {
        "model_version": "v-test",
        "created_at": utc_now(),
        "labels": [label.value for label in TRAINING_LABELS],
        "embedder": EmbedderInfo(name=EMBEDDER, dimension=DIM, normalize_embeddings=True),
        "preprocessing": PreprocessingInfo(version=1, mask_variables=False, max_chars=1000),
        "classifier": ClassifierInfo(type="logistic_regression", params={}),
        "dataset": DatasetInfo(
            train_size=1, test_size=1, seed=0, train_sha256="x", test_sha256="y"
        ),
        "libraries": library_versions(),
    }
    values.update(overrides)
    return ModelMetadata(**values)


@pytest.fixture
def bundle_dir(tmp_path: Path) -> Path:
    target = tmp_path / "models" / "v-test"
    write_model_bundle(target, _classifier(), TRAINING_LABELS, _metadata())
    return target


def _rewrite_metadata(model_dir: Path, **changes: Any) -> None:
    path = model_dir / METADATA_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_round_trip(bundle_dir: Path) -> None:
    bundle = load_model_bundle(bundle_dir, expected_embedder=EMBEDDER, embedder_dimension=DIM)
    assert bundle.labels == TRAINING_LABELS
    assert bundle.version == "v-test"
    proba = bundle.predict_proba(np.zeros((3, DIM), dtype=np.float32))
    assert proba.shape == (3, len(TRAINING_LABELS))
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert bundle.metadata.artifacts.keys() == {CLASSIFIER_FILE, LABEL_MAPPING_FILE}


def test_label_mapping_file(bundle_dir: Path) -> None:
    mapping = json.loads((bundle_dir / LABEL_MAPPING_FILE).read_text(encoding="utf-8"))
    assert mapping["index_to_label"]["0"] == TRAINING_LABELS[0].value
    assert mapping["label_to_index"]["Other"] == TRAINING_LABELS.index(TRAINING_LABELS[-1])


def test_predict_proba_validates_shape_and_handles_empty(bundle_dir: Path) -> None:
    bundle = load_model_bundle(bundle_dir, expected_embedder=EMBEDDER)
    assert bundle.predict_proba(np.zeros((0, DIM))).shape == (0, len(TRAINING_LABELS))
    with pytest.raises(ValueError, match="expected embeddings of shape"):
        bundle.predict_proba(np.zeros((2, DIM + 1)))


def test_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(ModelNotFoundError, match=r"python -m training\.train"):
        load_model_bundle(tmp_path / "nope", expected_embedder=EMBEDDER)


def test_missing_file(bundle_dir: Path) -> None:
    (bundle_dir / LABEL_MAPPING_FILE).unlink()
    with pytest.raises(ModelNotFoundError, match=r"label_mapping\.json"):
        load_model_bundle(bundle_dir, expected_embedder=EMBEDDER)


def test_wrong_embedder(bundle_dir: Path) -> None:
    with pytest.raises(ModelCompatibilityError, match="trained with embedder"):
        load_model_bundle(bundle_dir, expected_embedder="other/model")


def test_wrong_dimension(bundle_dir: Path) -> None:
    with pytest.raises(ModelCompatibilityError, match="dimension mismatch"):
        load_model_bundle(bundle_dir, expected_embedder=EMBEDDER, embedder_dimension=DIM * 2)


def test_tampered_classifier_detected(bundle_dir: Path) -> None:
    joblib.dump(_classifier(), bundle_dir / CLASSIFIER_FILE, compress=3)
    with pytest.raises(ModelCompatibilityError, match="Checksum mismatch"):
        load_model_bundle(bundle_dir, expected_embedder=EMBEDDER)


def test_unsupported_schema_version(bundle_dir: Path) -> None:
    _rewrite_metadata(bundle_dir, schema_version=99)
    with pytest.raises(ModelCompatibilityError, match="schema_version 99"):
        load_model_bundle(bundle_dir, expected_embedder=EMBEDDER)


def test_label_set_mismatch(bundle_dir: Path) -> None:
    labels = [label.value for label in TRAINING_LABELS][:-1]
    _rewrite_metadata(bundle_dir, labels=labels)
    with pytest.raises(ModelCompatibilityError, match="does not match the platform"):
        load_model_bundle(bundle_dir, expected_embedder=EMBEDDER)


def test_unknown_label(bundle_dir: Path) -> None:
    labels = [label.value for label in TRAINING_LABELS]
    labels[0] = "Banana"
    _rewrite_metadata(bundle_dir, labels=labels)
    with pytest.raises(ModelCompatibilityError, match="unknown label"):
        load_model_bundle(bundle_dir, expected_embedder=EMBEDDER)


def test_classifier_classes_must_match(tmp_path: Path) -> None:
    target = tmp_path / "bad"
    write_model_bundle(target, _classifier(n_classes=5), TRAINING_LABELS, _metadata())
    with pytest.raises(ModelCompatibilityError, match="do not match indices"):
        load_model_bundle(target, expected_embedder=EMBEDDER)


def test_feature_count_must_match_metadata(tmp_path: Path) -> None:
    target = tmp_path / "bad"
    write_model_bundle(target, _classifier(dim=DIM + 3), TRAINING_LABELS, _metadata())
    with pytest.raises(ModelCompatibilityError, match="expects 11 features"):
        load_model_bundle(target, expected_embedder=EMBEDDER)


def test_corrupt_metadata(bundle_dir: Path) -> None:
    (bundle_dir / METADATA_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelCompatibilityError, match="Unreadable model metadata"):
        load_model_bundle(bundle_dir, expected_embedder=EMBEDDER)


def test_publish_is_atomic_and_guards_existing(tmp_path: Path) -> None:
    final = tmp_path / "models" / "v1"
    staging = staging_dir_for(final)
    write_model_bundle(staging, _classifier(), TRAINING_LABELS, _metadata())
    publish_model_dir(staging, final)
    assert (final / CLASSIFIER_FILE).is_file()
    assert not staging.exists()

    second = staging_dir_for(final)
    write_model_bundle(second, _classifier(), TRAINING_LABELS, _metadata(model_version="v1b"))
    with pytest.raises(FileExistsError, match="--force"):
        publish_model_dir(second, final)
    publish_model_dir(second, final, overwrite=True)
    assert json.loads((final / METADATA_FILE).read_text())["model_version"] == "v1b"
    assert sorted(p.name for p in final.parent.iterdir()) == ["v1"]
