"""End-to-end training with a fake embedder: dataset -> model bundle -> reload."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from logclf.config import Settings, load_config
from logclf.core.labels import TRAINING_LABELS
from logclf.inference.model_store import load_model_bundle
from tests.fakes import FakeEmbedder
from training.train import TrainingResult, run_training

pytestmark = pytest.mark.integration

EditYaml = Callable[[str, Callable[[dict[str, Any]], None]], None]

EXPECTED_FILES = {
    "classifier.joblib",
    "label_mapping.json",
    "metadata.json",
    "metrics.json",
    "dataset_stats.json",
    "evaluation/classification_report.json",
    "evaluation/classification_report.csv",
    "evaluation/confusion_matrix.csv",
    "evaluation/confusion_matrix.png",
    "evaluation/per_label_f1.png",
    "evaluation/misclassified_samples.csv",
}


@pytest.fixture
def small_settings(make_settings: Callable[..., Settings], edit_yaml: EditYaml) -> Settings:
    edit_yaml(
        "model.yaml",
        lambda d: d["training"].update(samples_per_label=36, other_samples=30),
    )
    return make_settings()


@pytest.fixture
def trained(small_settings: Settings, tmp_path: Path) -> TrainingResult:
    config = load_config(small_settings)
    return run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path)


def test_bundle_contains_all_artifacts(trained: TrainingResult) -> None:
    written = {
        p.relative_to(trained.model_dir).as_posix()
        for p in trained.model_dir.rglob("*")
        if p.is_file()
    }
    assert written == EXPECTED_FILES


def test_metadata_records_provenance(trained: TrainingResult) -> None:
    meta = json.loads((trained.model_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["embedder"]["name"] == "fake/hashing-embedder"
    assert meta["embedder"]["dimension"] == 64
    assert meta["labels"] == [label.value for label in TRAINING_LABELS]
    assert meta["classifier"]["type"] == "logistic_regression"
    assert meta["dataset"]["split_strategy"] == "template_family"
    assert len(meta["dataset"]["train_sha256"]) == 64
    assert {"scikit-learn", "numpy", "python"} <= set(meta["libraries"])
    assert set(meta["metrics"]) == {
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    }


def test_metrics_are_sane(trained: TrainingResult) -> None:
    m = trained.metrics
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        assert 0.0 <= m[key] <= 1.0
    assert m["accuracy"] > 1 / len(TRAINING_LABELS)  # better than chance
    assert m["samples"] == trained.dataset_stats["splits"]["test"]
    assert len(m["confusion_matrix"]) == len(TRAINING_LABELS)
    assert sum(map(sum, m["confusion_matrix"])) == m["samples"]
    assert "escalation_rate" in m["confidence"]


def test_saved_model_reloads_for_inference(trained: TrainingResult) -> None:
    embedder = FakeEmbedder()
    bundle = load_model_bundle(
        trained.model_dir,
        expected_embedder=embedder.name,
        embedder_dimension=embedder.dimension,
    )
    proba = bundle.predict_proba(embedder.encode(["User u12345 logged in successfully"]))
    assert proba.shape == (1, len(TRAINING_LABELS))
    assert np.isclose(proba.sum(), 1.0)


def test_existing_version_requires_force(small_settings: Settings, tmp_path: Path) -> None:
    config = load_config(small_settings)
    run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path)
    with pytest.raises(FileExistsError, match="--force"):
        run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path)
    result = run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path, force=True)
    assert result.model_dir.is_dir()
    leftovers = [p.name for p in result.model_dir.parent.iterdir() if p.name.startswith(".")]
    assert leftovers == []


def test_reuses_existing_dataset_unless_regenerate(
    small_settings: Settings, tmp_path: Path
) -> None:
    config = load_config(small_settings)
    first = run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path, version="a")
    train_csv = tmp_path / config.model.training.train_path
    mtime = train_csv.stat().st_mtime_ns
    second = run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path, version="b")
    assert train_csv.stat().st_mtime_ns == mtime
    assert first.metadata.dataset.train_sha256 == second.metadata.dataset.train_sha256


def test_export_docs(small_settings: Settings, tmp_path: Path) -> None:
    config = load_config(small_settings)
    docs = tmp_path / "docs"
    run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path, export_docs_dir=docs)
    assert (docs / "images" / "confusion_matrix.png").stat().st_size > 10_000
    assert (docs / "images" / "per_label_f1.png").is_file()
    assert (docs / "results" / "metrics.json").is_file()
    assert (docs / "results" / "classification_report.csv").is_file()


def test_xgboost_backend(
    make_settings: Callable[..., Settings], edit_yaml: EditYaml, tmp_path: Path
) -> None:
    pytest.importorskip("xgboost")

    def to_xgb(d: dict[str, Any]) -> None:
        d["training"].update(samples_per_label=24, other_samples=24)
        d["classifier"]["type"] = "xgboost"
        d["classifier"]["xgboost"]["n_estimators"] = 20

    edit_yaml("model.yaml", to_xgb)
    result = run_training(load_config(make_settings()), embedder=FakeEmbedder(), base_dir=tmp_path)
    assert result.metadata.classifier.type == "xgboost"
    assert result.bundle.labels == TRAINING_LABELS
