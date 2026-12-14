"""Step 7: ``confidence_threshold: auto`` - config, resolution and threshold selection."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from evaluation.threshold_sweep import (
    EvalSet,
    SweepPoint,
    choose_threshold,
    eval_set,
    out_of_fold_proba,
    recommend,
    sweep,
)
from logclf.config import PlatformConfig, Settings, load_config
from logclf.config.schemas import (
    ClassifierConfig,
    DecisionConfig,
    SourcesConfig,
    ThresholdSelectionConfig,
)
from logclf.core.exceptions import ConfigError
from logclf.core.labels import TRAINING_LABELS, Label
from logclf.inference.decision import resolve_decision
from logclf.inference.pipeline import ClassificationPipeline
from logclf.inference.regex_engine import RegexEngine
from tests.fakes import FakeLLM, ScriptedClassifier

EditYaml = Callable[[str, Callable[[dict[str, Any]], None]], None]
SOURCES = SourcesConfig(known_sources=("api-gateway", "auth-service"))
W, D = Label.WARNING, Label.DATABASE_EVENT


# =============================================================================
# Configuration
# =============================================================================
def test_auto_is_accepted_and_must_be_resolved() -> None:
    cfg = DecisionConfig(confidence_threshold="auto")
    assert cfg.is_auto
    with pytest.raises(RuntimeError, match="has not been resolved"):
        _ = cfg.numeric_threshold
    with pytest.raises(RuntimeError):
        cfg.threshold_for(Label.WARNING)
    resolved = cfg.with_threshold(0.42)
    assert not resolved.is_auto
    assert resolved.threshold_for(Label.WARNING) == 0.42


@pytest.mark.parametrize("value", ["automatic", "AUTO", "0.5x", ""])
def test_other_strings_are_rejected(value: str) -> None:
    with pytest.raises(ValidationError):
        DecisionConfig(confidence_threshold=value)  # type: ignore[arg-type]


def test_per_label_thresholds_still_apply_in_auto_mode() -> None:
    cfg = DecisionConfig(
        confidence_threshold="auto", per_label_thresholds={Label.CRITICAL_ERROR: 0.9}
    )
    resolved = resolve_decision(cfg, 0.3).config
    assert resolved.threshold_for(Label.CRITICAL_ERROR) == 0.9
    assert resolved.threshold_for(Label.WARNING) == 0.3


def test_env_override_replaces_auto(make_settings: Callable[..., Settings]) -> None:
    cfg = load_config(make_settings(confidence_threshold=0.8)).app.decision
    assert cfg.confidence_threshold == 0.8
    assert resolve_decision(cfg, 0.3).source == "config"


def test_selection_grid() -> None:
    grid = ThresholdSelectionConfig(grid_min=0.2, grid_max=0.3, grid_step=0.05).grid()
    assert grid == [0.2, 0.25, 0.3]
    assert len(ThresholdSelectionConfig().grid()) == 76  # 0.20 .. 0.95 step 0.01


@pytest.mark.parametrize(
    "update",
    [{"folds": 1}, {"grid_step": 0.0}, {"min_ml_samples": 0}, {"target_ml_accuracy": 1.5}],
)
def test_selection_validation(
    make_settings: Callable[..., Settings], edit_yaml: EditYaml, update: dict[str, Any]
) -> None:
    edit_yaml("model.yaml", lambda d: d["threshold_selection"].update(update))
    with pytest.raises(ConfigError, match="threshold_selection"):
        load_config(make_settings())


# =============================================================================
# Resolution: explicit number > model recommendation > fallback
# =============================================================================
@pytest.mark.parametrize(
    ("configured", "recommended", "threshold", "source"),
    [
        (0.7, None, 0.7, "config"),
        (0.7, 0.3, 0.7, "config"),  # an explicit number always wins
        ("auto", 0.3, 0.3, "model"),
        ("auto", None, 0.55, "fallback"),
    ],
)
def test_resolve_decision(
    configured: float | str, recommended: float | None, threshold: float, source: str
) -> None:
    cfg = DecisionConfig.model_validate(
        {"confidence_threshold": configured, "auto_fallback_threshold": 0.55}
    )
    resolved = resolve_decision(cfg, recommended)
    assert (resolved.threshold, resolved.source) == (threshold, source)
    assert not resolved.config.is_auto


class _RecommendingClassifier(ScriptedClassifier):
    def __init__(self, recommended: float | None) -> None:
        super().__init__()
        self.recommended_threshold = recommended


@pytest.mark.parametrize(
    ("configured", "recommended", "expected"),
    [
        ("auto", 0.33, (0.33, "model")),
        ("auto", None, (0.65, "fallback")),
        (0.8, 0.33, (0.8, "config")),
    ],
)
def test_pipeline_resolves_threshold_once(
    platform_config: PlatformConfig,
    configured: float | str,
    recommended: float | None,
    expected: tuple[float, str],
) -> None:
    config = platform_config.model_copy(
        update={
            "app": platform_config.app.model_copy(
                update={
                    "decision": platform_config.app.decision.model_copy(
                        update={"confidence_threshold": configured}
                    )
                }
            )
        }
    )
    pipeline = ClassificationPipeline(
        config,
        regex=RegexEngine(config.regex),
        classifier=_RecommendingClassifier(recommended),
        llm=FakeLLM(),
    )
    assert (pipeline.decision.threshold, pipeline.decision.source) == expected


async def test_pipeline_routes_with_the_resolved_threshold(
    platform_config: PlatformConfig,
) -> None:
    from logclf.core.models import LogRecord, Route
    from tests.fakes import prediction

    classifier = _RecommendingClassifier(0.3)
    classifier._default = prediction(Label.WARNING, 0.5)  # below 0.65, above 0.3
    pipeline = ClassificationPipeline(
        platform_config,
        regex=RegexEngine(platform_config.regex),
        classifier=classifier,
        llm=FakeLLM(),
    )
    result = await pipeline.classify(LogRecord("disk latency is a bit high", "api-gateway"))
    assert result.route is Route.ML  # 0.5 >= recommended 0.3: no escalation


# =============================================================================
# Sweep and selection
# =============================================================================
def _data() -> EvalSet:
    return EvalSet(
        predicted=[W, W, W, W],
        confidence=np.array([0.9, 0.8, 0.5, 0.3]),
        truth=[W.value, W.value, D.value, W.value],
        sources=["api-gateway"] * 4,
    )


def _point(points: list[SweepPoint], threshold: float) -> SweepPoint:
    return next(p for p in points if p.threshold == threshold)


def test_sweep_uses_the_production_decision_policy() -> None:
    points = sweep(_data(), DecisionConfig(), SOURCES, [0.4, 0.5, 0.6, 0.95])
    assert _point(points, 0.4).ml_samples == 3
    assert _point(points, 0.4).ml_accuracy == pytest.approx(0.6667)
    assert _point(points, 0.5).ml_samples == 3  # equal to the threshold is not low
    assert _point(points, 0.6).ml_accuracy == 1.0
    assert _point(points, 0.6).llm_call_rate == 0.5
    empty = _point(points, 0.95)
    assert (empty.ml_samples, empty.ml_accuracy, empty.llm_call_rate) == (0, None, 1.0)


def test_sweep_honours_other_escalation_triggers() -> None:
    data = EvalSet([W, W], np.array([0.99, 0.99]), [W.value, W.value], ["api-gateway", None])
    (point,) = sweep(data, DecisionConfig(), SOURCES, [0.2])
    assert point.ml_samples == 1  # the unknown-source log escalates at any threshold


def test_choose_lowest_threshold_meeting_target() -> None:
    points = sweep(_data(), DecisionConfig(), SOURCES, [0.4, 0.6, 0.85])
    assert choose_threshold(points, 0.9, 1) == (_point(points, 0.6), True)


def test_choose_falls_back_to_most_accurate_when_target_missed() -> None:
    points = sweep(_data(), DecisionConfig(), SOURCES, [0.4, 0.6, 0.85])
    chosen, met = choose_threshold(points, 1.01, 1)
    assert (chosen.threshold, met) == (0.6, False)  # tie on accuracy: lower threshold
    chosen, met = choose_threshold(points, 0.9, 3)  # only 0.4 keeps >= 3 samples
    assert (chosen.threshold, met) == (0.4, False)


def test_choose_requires_enough_ml_samples() -> None:
    points = sweep(_data(), DecisionConfig(), SOURCES, [0.4, 0.6])
    with pytest.raises(ValueError, match="at least 5 ML-routed samples"):
        choose_threshold(points, 0.9, 5)


def test_recommend_reports_oof_choice_and_test_check() -> None:
    selection = ThresholdSelectionConfig(
        grid_min=0.4, grid_max=0.95, grid_step=0.05, min_ml_samples=1, target_ml_accuracy=0.9
    )
    test = EvalSet([W, W], np.array([0.6, 0.7]), [W.value, D.value], ["api-gateway"] * 2)
    report = recommend(
        selection, DecisionConfig(confidence_threshold="auto"), SOURCES, _data(), test
    )
    info = report.info
    assert info.recommended_threshold == 0.55  # first grid point above the 0.5 mistake
    assert info.target_met is True
    assert (info.oof_ml_accuracy, info.oof_llm_call_rate) == (1.0, 0.5)
    assert (info.test_ml_accuracy, info.test_llm_call_rate) == (0.5, 0.0)
    assert info.method == "oof_group_kfold"
    payload = report.to_json()
    assert payload["recommendation"]["recommended_threshold"] == 0.55
    assert len(payload["oof_sweep"]) == len(payload["test_sweep"]) == len(selection.grid())


def test_recommend_without_test_split() -> None:
    selection = ThresholdSelectionConfig(min_ml_samples=1)
    report = recommend(selection, DecisionConfig(), SOURCES, _data())
    assert report.test == []
    assert report.info.test_ml_accuracy is None


# =============================================================================
# Inputs: out-of-fold probabilities and regex exclusion
# =============================================================================
def test_out_of_fold_proba_never_sees_the_held_out_group() -> None:
    rng = np.random.default_rng(0)
    n_classes = len(TRAINING_LABELS)
    # Each group has its own class *and* its own region: OOF must fail on it.
    x = np.concatenate([rng.normal(i * 5, 0.1, size=(6, 4)) for i in range(4)])
    y = np.repeat(np.arange(4), 6).astype(np.int64)
    groups = [f"g{i}" for i in np.repeat(np.arange(4), 6)]
    proba = out_of_fold_proba(
        x, y, groups, ClassifierConfig(), folds=4, seed=0, n_classes=n_classes
    )
    assert proba.shape == (24, n_classes)
    assert np.allclose(proba.sum(axis=1), 1.0)
    # The held-out group's class was absent when it was predicted.
    assert np.all(proba[np.arange(24), y] == 0.0)


def test_out_of_fold_needs_enough_groups() -> None:
    x = np.zeros((4, 2))
    with pytest.raises(ValueError, match="5 folds need at least 5 groups"):
        out_of_fold_proba(
            x,
            np.array([0, 1, 0, 1]),
            ["a", "a", "b", "b"],
            ClassifierConfig(),
            folds=5,
            seed=0,
            n_classes=2,
        )


def test_eval_set_excludes_regex_hits(platform_config: PlatformConfig) -> None:
    frame = pd.DataFrame(
        {
            "message": ["User u42 logged in successfully", "disk latency high"],
            "source": ["auth-service", ""],
            "label": ["User Action", "Warning"],
        }
    )
    proba = np.zeros((2, len(TRAINING_LABELS)))
    proba[:, TRAINING_LABELS.index(Label.WARNING)] = 0.8
    regex = RegexEngine(platform_config.regex)
    assert regex.match(frame["message"][0], "auth-service") is not None  # precondition
    data = eval_set(frame, proba, TRAINING_LABELS, regex)
    assert data.truth == ["Warning"]
    assert data.predicted == [Label.WARNING]
    assert data.sources == [None]  # empty source -> unknown
    assert data.confidence.tolist() == [0.8]
    assert len(eval_set(frame, proba, TRAINING_LABELS, None).truth) == 2
