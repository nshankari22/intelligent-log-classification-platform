"""Step 7 end to end: training stores a recommendation, auto mode uses it, the
sweep can be recomputed for an existing model, and evaluate.py reports it."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from evaluation.evaluate import evaluate_frame, load_split
from evaluation.threshold_sweep import REPORT_JSON, REPORT_PNG, run_threshold_sweep
from logclf.config import PlatformConfig, Settings, load_config
from logclf.inference.model_store import load_model_bundle
from logclf.inference.pipeline import build_pipeline
from tests.fakes import FakeEmbedder, FakeLLM
from training.train import TrainingResult, run_training

pytestmark = pytest.mark.integration

EditYaml = Callable[[str, Callable[[dict[str, Any]], None]], None]


@pytest.fixture
def sweep_settings(make_settings: Callable[..., Settings], edit_yaml: EditYaml) -> Settings:
    """Small dataset, and a selection the fake embedder's weak model can satisfy."""

    def model(d: dict[str, Any]) -> None:
        d["training"].update(samples_per_label=36, other_samples=30)
        d["threshold_selection"].update(
            folds=3, grid_min=0.05, grid_step=0.05, min_ml_samples=5, target_ml_accuracy=0.0
        )

    edit_yaml("model.yaml", model)
    return make_settings()


@pytest.fixture
def config(sweep_settings: Settings) -> PlatformConfig:
    return load_config(sweep_settings)


@pytest.fixture
def trained(config: PlatformConfig, tmp_path: Path) -> TrainingResult:
    return run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path)


def test_training_stores_a_recommendation(trained: TrainingResult, config: PlatformConfig) -> None:
    info = trained.metadata.decision
    assert info is not None
    # target 0.0 is met everywhere: the lowest grid point wins (fewest LLM calls)
    assert info.recommended_threshold == config.model.threshold_selection.grid_min
    assert info.target_met is True
    assert info.folds == 3
    assert info.oof_samples > 0
    assert info.test_ml_accuracy is not None

    on_disk = json.loads((trained.model_dir / "metadata.json").read_text(encoding="utf-8"))
    assert on_disk["decision"]["recommended_threshold"] == info.recommended_threshold
    report = json.loads((trained.model_dir / "evaluation" / REPORT_JSON).read_text("utf-8"))
    assert len(report["oof_sweep"]) == len(config.model.threshold_selection.grid())
    assert (trained.model_dir / "evaluation" / REPORT_PNG).stat().st_size > 10_000
    # metrics.json analyses the threshold that auto mode will actually use
    assert trained.metrics["threshold"] == {
        "value": info.recommended_threshold,
        "source": "model",
    }
    assert trained.metrics["confidence"]["threshold"] == info.recommended_threshold


def test_auto_pipeline_uses_the_models_recommendation(
    trained: TrainingResult, config: PlatformConfig
) -> None:
    pipeline = build_pipeline(config, embedder=FakeEmbedder(), llm=FakeLLM())
    assert pipeline.decision.source == "model"
    assert pipeline.decision.threshold == trained.metadata.decision.recommended_threshold  # type: ignore[union-attr]


def test_training_without_enough_data_keeps_working(
    make_settings: Callable[..., Settings], edit_yaml: EditYaml, tmp_path: Path
) -> None:
    edit_yaml(
        "model.yaml",
        lambda d: (
            d["training"].update(samples_per_label=36, other_samples=30),
            d["threshold_selection"].update(min_ml_samples=100_000),
        ),
    )
    config = load_config(make_settings())
    result = run_training(config, embedder=FakeEmbedder(), base_dir=tmp_path)
    assert result.metadata.decision is None
    assert result.metrics["threshold"] == {"value": 0.65, "source": "fallback"}
    assert not (result.model_dir / "evaluation" / REPORT_JSON).exists()
    pipeline = build_pipeline(config, embedder=FakeEmbedder(), llm=FakeLLM())
    assert (pipeline.decision.threshold, pipeline.decision.source) == (0.65, "fallback")


def test_recompute_dry_run_does_not_touch_metadata(
    trained: TrainingResult, config: PlatformConfig, tmp_path: Path
) -> None:
    before = (trained.model_dir / "metadata.json").read_bytes()
    report = run_threshold_sweep(
        config, embedder=FakeEmbedder(), target=1.01, write=False, base_dir=tmp_path
    )
    assert report.info.target_met is False  # nothing reaches 101%
    assert (trained.model_dir / "metadata.json").read_bytes() == before


def test_recompute_updates_metadata_atomically(
    trained: TrainingResult, config: PlatformConfig, tmp_path: Path
) -> None:
    export = tmp_path / "docs" / "results"
    report = run_threshold_sweep(
        config, embedder=FakeEmbedder(), target=1.01, base_dir=tmp_path, export_dir=export
    )
    embedder = FakeEmbedder()
    bundle = load_model_bundle(
        trained.model_dir, expected_embedder=embedder.name, embedder_dimension=embedder.dimension
    )
    assert bundle.metadata.decision == report.info  # still loads: checksums unaffected
    assert bundle.metadata.decision.target_met is False  # type: ignore[union-attr]
    assert (export / REPORT_JSON).is_file()
    assert (export / REPORT_PNG).is_file()
    assert not list(trained.model_dir.glob("*.tmp"))


def test_recompute_refuses_a_different_training_split(
    trained: TrainingResult, config: PlatformConfig, tmp_path: Path
) -> None:
    train_csv = tmp_path / config.model.training.train_path
    train_csv.write_text(train_csv.read_text("utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum differs"):
        run_threshold_sweep(config, embedder=FakeEmbedder(), base_dir=tmp_path)


async def test_evaluate_reports_threshold_provenance_and_routes(
    trained: TrainingResult, config: PlatformConfig, tmp_path: Path
) -> None:
    frame = load_split(config, "test", tmp_path)
    report = await evaluate_frame(config, frame, embedder=FakeEmbedder())
    info = trained.metadata.decision
    assert info is not None
    assert report["samples"] == len(frame)
    assert report["threshold"]["value"] == info.recommended_threshold
    assert report["threshold"]["source"] == "model"
    assert report["threshold"]["configured"] == "auto"
    assert report["threshold"]["recommendation"]["target_met"] is True
    assert report["routing"]["threshold_source"] == "model"
    sweep = {row["threshold"] for row in report["routing"]["threshold_sensitivity"]}
    assert info.recommended_threshold in sweep
    assert report["ml_stage"]["samples"] + report["routing"]["routes"].get("regex", 0) <= len(frame)
    assert 0.0 <= report["end_to_end"]["accuracy"] <= 1.0
    assert report["llm"]["enabled"] is False
    assert report["llm"]["usage"]["calls"] == 0
    assert report["model"]["classifier"] == "logistic_regression"


async def test_evaluate_with_llm_counts_calls(
    trained: TrainingResult, config: PlatformConfig, tmp_path: Path
) -> None:
    frame = load_split(config, "test", tmp_path)
    llm = FakeLLM()
    report = await evaluate_frame(config, frame, embedder=FakeEmbedder(), llm=llm, max_llm_calls=3)
    usage = report["llm"]["usage"]
    assert report["llm"]["enabled"] is True
    assert usage["calls"] <= 3
    if report["routing"]["escalation"]["unique_llm_calls"] > 3:
        assert usage["budget_skipped"] > 0
    assert report["llm"]["route_accuracy"] is not None or usage["calls"] == 0
