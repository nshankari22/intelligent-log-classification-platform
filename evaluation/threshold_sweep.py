"""Choose a model's recommended confidence threshold (for ``confidence_threshold: auto``).

Method (nothing here looks at the test split to *choose*):

1. **Out-of-fold predictions on the training split.** The model's classifier type
   and hyper-parameters are refit with GroupKFold over *template families*, so each
   training log is predicted by a model that never saw its event type - the same
   situation as production traffic with new log formats.
2. **Production routing.** Logs a regex rule would catch never reach the ML stage
   and are left out. For every threshold on the grid the real decision policy
   (:func:`logclf.inference.decision.decide`, including unknown-source and "Other"
   escalation and per-label overrides) splits the rest into ML-route and LLM-route.
3. **Selection.** The recommendation is the *lowest* threshold whose ML-route
   accuracy reaches ``target_ml_accuracy`` (with at least ``min_ml_samples``
   ML-routed logs): the fewest LLM calls that still meet the quality bar. If no
   threshold reaches the target, the most accurate one is used and
   ``target_met`` is false.
4. **Held-out check.** The same sweep on the test split (unseen families) shows
   how the choice generalises. It is reported, never used for selection.

Usage::

    python -m evaluation.threshold_sweep                 # active model, write metadata
    python -m evaluation.threshold_sweep --dry-run       # report only
    python -m evaluation.threshold_sweep --target 0.95 --export docs/results
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from logclf.config import PlatformConfig, load_config
from logclf.config.schemas import ClassifierConfig, DecisionConfig, ThresholdSelectionConfig
from logclf.core.labels import Label
from logclf.core.logging import configure_logging, get_logger
from logclf.core.models import MLPrediction
from logclf.inference.decision import decide
from logclf.inference.embedder import Embedder, SentenceTransformerEmbedder
from logclf.inference.model_store import (
    EVALUATION_DIR,
    DecisionInfo,
    ModelMetadata,
    load_model_bundle,
    sha256_file,
    update_decision_info,
    utc_now,
    write_json,
)
from logclf.inference.preprocessing import normalize_message
from logclf.inference.regex_engine import RegexEngine

logger = get_logger(__name__)

METHOD = "oof_group_kfold"
OBJECTIVE = "lowest threshold whose ML-route accuracy >= target_ml_accuracy"
REPORT_JSON = "threshold_sweep.json"
REPORT_PNG = "threshold_sweep.png"


# =============================================================================
# Data structures
# =============================================================================
@dataclass(frozen=True, slots=True)
class SweepPoint:
    threshold: float
    samples: int  # logs that reach the ML stage (regex hits excluded)
    ml_samples: int  # ... of which stay on the ML route
    ml_route_share: float
    ml_accuracy: float | None
    llm_call_rate: float  # share of ML-stage logs escalated


@dataclass(frozen=True)
class ThresholdReport:
    info: DecisionInfo
    oof: list[SweepPoint]
    test: list[SweepPoint]

    def to_json(self) -> dict[str, Any]:
        return {
            "recommendation": self.info.model_dump(mode="json"),
            "oof_sweep": [asdict(p) for p in self.oof],
            "test_sweep": [asdict(p) for p in self.test],
        }


@dataclass(frozen=True)
class EvalSet:
    """Predictions for one split, with what the decision policy needs."""

    predicted: list[Label]
    confidence: NDArray[np.float64]
    truth: list[str]
    sources: list[str | None]


# =============================================================================
# Core (pure / testable)
# =============================================================================
def out_of_fold_proba(
    x: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    groups: Sequence[str],
    classifier: ClassifierConfig,
    *,
    folds: int,
    seed: int,
    n_classes: int,
) -> NDArray[np.float64]:
    """Probabilities for every row from a model that did not see its group."""
    from sklearn.model_selection import GroupKFold

    from training.train import build_classifier

    n_groups = len(set(groups))
    if n_groups < folds:
        raise ValueError(f"{folds} folds need at least {folds} groups, found {n_groups}")
    proba = np.zeros((len(y), n_classes), dtype=np.float64)
    for train_idx, held_idx in GroupKFold(n_splits=folds).split(x, y, groups):
        model = build_classifier(classifier, seed)
        model.fit(x[train_idx], y[train_idx])
        fold_proba = np.asarray(model.predict_proba(x[held_idx]), dtype=np.float64)
        # A class missing from a fold's training part has no column: map by classes_.
        classes = np.asarray(getattr(model, "classes_", np.arange(n_classes)), dtype=int)
        proba[np.ix_(held_idx, classes)] = fold_proba
    return proba


def sweep(
    data: EvalSet,
    decision: DecisionConfig,
    sources_cfg: Any,
    grid: Sequence[float],
) -> list[SweepPoint]:
    """Route every log with the production decision policy at each threshold."""
    total = len(data.predicted)
    points = []
    for threshold in grid:
        policy = decision.with_threshold(threshold)
        kept = correct = 0
        for label, confidence, truth, source in zip(
            data.predicted, data.confidence, data.truth, data.sources, strict=True
        ):
            prediction = MLPrediction(label, float(confidence))
            if not decide(prediction, source, policy, sources_cfg).escalate:
                kept += 1
                correct += int(label.value == truth)
        points.append(
            SweepPoint(
                threshold=round(float(threshold), 4),
                samples=total,
                ml_samples=kept,
                ml_route_share=_r(kept / total) if total else 0.0,
                ml_accuracy=_r(correct / kept) if kept else None,
                llm_call_rate=_r((total - kept) / total) if total else 0.0,
            )
        )
    return points


def choose_threshold(
    points: Sequence[SweepPoint], target: float, min_samples: int
) -> tuple[SweepPoint, bool]:
    """Lowest threshold meeting the target; else the most accurate one (target missed)."""
    eligible = [p for p in points if p.ml_accuracy is not None and p.ml_samples >= min_samples]
    if not eligible:
        raise ValueError(
            f"no threshold leaves at least {min_samples} ML-routed samples; "
            "lower min_ml_samples or widen the grid"
        )
    meeting = [p for p in eligible if p.ml_accuracy is not None and p.ml_accuracy >= target]
    if meeting:
        return min(meeting, key=lambda p: p.threshold), True
    best = max(eligible, key=lambda p: (p.ml_accuracy or 0.0, -p.threshold))
    return best, False


def recommend(
    selection: ThresholdSelectionConfig,
    decision: DecisionConfig,
    sources_cfg: Any,
    oof: EvalSet,
    test: EvalSet | None = None,
) -> ThresholdReport:
    grid = selection.grid()
    oof_points = sweep(oof, decision, sources_cfg, grid)
    chosen, met = choose_threshold(
        oof_points, selection.target_ml_accuracy, selection.min_ml_samples
    )
    test_points = sweep(test, decision, sources_cfg, grid) if test is not None else []
    at_choice = next((p for p in test_points if p.threshold == chosen.threshold), None)
    info = DecisionInfo(
        recommended_threshold=chosen.threshold,
        method=METHOD,
        objective=OBJECTIVE,
        target_ml_accuracy=selection.target_ml_accuracy,
        target_met=met,
        folds=selection.folds,
        oof_samples=chosen.samples,
        oof_ml_accuracy=chosen.ml_accuracy,
        oof_ml_route_share=chosen.ml_route_share,
        oof_llm_call_rate=chosen.llm_call_rate,
        test_ml_accuracy=at_choice.ml_accuracy if at_choice else None,
        test_llm_call_rate=at_choice.llm_call_rate if at_choice else None,
        computed_at=utc_now(),
    )
    if not met:
        logger.warning(
            "threshold.target_not_met",
            target=selection.target_ml_accuracy,
            best_threshold=chosen.threshold,
            best_accuracy=chosen.ml_accuracy,
        )
    return ThresholdReport(info, oof_points, test_points)


def eval_set(
    frame: pd.DataFrame,
    proba: NDArray[np.floating[Any]],
    labels: Sequence[Label],
    regex: RegexEngine | None,
) -> EvalSet:
    """Predictions for the rows that reach the ML stage (regex hits removed)."""
    keep: NDArray[np.bool_] = np.ones(len(frame), dtype=bool)
    if regex is not None:
        keep = np.array(
            [
                regex.match(m, s or None) is None
                for m, s in zip(frame["message"], frame["source"], strict=True)
            ],
            dtype=bool,
        )
    kept_proba = np.asarray(proba, dtype=np.float64)[keep]
    best = kept_proba.argmax(axis=1)
    return EvalSet(
        predicted=[labels[int(i)] for i in best],
        confidence=kept_proba.max(axis=1),
        truth=frame["label"][keep].tolist(),
        sources=[s or None for s in frame["source"][keep]],
    )


def write_report(report: ThresholdReport, out_dir: Path, *, title_suffix: str = "") -> list[Path]:
    from evaluation.plots import plot_threshold_sweep

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / REPORT_JSON
    write_json(json_path, report.to_json())
    png_path = plot_threshold_sweep(
        report.oof,
        report.test,
        recommended=report.info.recommended_threshold,
        target=report.info.target_ml_accuracy,
        path=out_dir / REPORT_PNG,
        title=f"Confidence threshold sweep{title_suffix}",
    )
    return [json_path, png_path]


# =============================================================================
# Recompute for an existing model bundle
# =============================================================================
def run_threshold_sweep(
    config: PlatformConfig,
    *,
    embedder: Embedder | None = None,
    version: str | None = None,
    target: float | None = None,
    write: bool = True,
    export_dir: Path | None = None,
    base_dir: Path = Path(),
) -> ThresholdReport:
    """Recompute (and optionally store) the recommendation for a trained model."""
    version = version or config.model.artifacts.active_version
    model_dir = config.settings.models_dir / version
    embedder = embedder or SentenceTransformerEmbedder(config.model.embedder)
    bundle = load_model_bundle(
        model_dir, expected_embedder=embedder.name, embedder_dimension=embedder.dimension
    )
    meta = bundle.metadata
    training = config.model.training
    train_path, test_path = base_dir / training.train_path, base_dir / training.test_path
    if sha256_file(train_path) != meta.dataset.train_sha256:
        raise ValueError(
            f"{train_path} is not the training split of model {version} (checksum differs); "
            "regenerate it with the model's seed or retrain"
        )

    from training.generate_dataset import read_split
    from training.train import encode_labels

    train_df, test_df = read_split(train_path), read_split(test_path)
    x_train = _embed(train_df["message"], embedder, meta)
    x_test = _embed(test_df["message"], embedder, meta)
    classifier_cfg = ClassifierConfig.model_validate(
        {"type": meta.classifier.type, meta.classifier.type: meta.classifier.params}
    )
    selection = config.model.threshold_selection
    if target is not None:
        selection = selection.model_copy(update={"target_ml_accuracy": target})

    oof_proba = out_of_fold_proba(
        x_train,
        encode_labels(train_df["label"]),
        train_df["family"].tolist(),
        classifier_cfg,
        folds=selection.folds,
        seed=meta.dataset.seed,
        n_classes=len(bundle.labels),
    )
    regex = RegexEngine(config.regex)
    report = recommend(
        selection,
        config.app.decision,
        config.sources,
        eval_set(train_df, oof_proba, bundle.labels, regex),
        eval_set(test_df, bundle.predict_proba(x_test), bundle.labels, regex),
    )
    outputs = write_report(report, model_dir / EVALUATION_DIR, title_suffix=f" | model {version}")
    if export_dir is not None:
        outputs += write_report(report, export_dir, title_suffix=f" | model {version}")
    if write:
        update_decision_info(model_dir, report.info)
    logger.info(
        "threshold.recommended",
        version=version,
        threshold=report.info.recommended_threshold,
        target_met=report.info.target_met,
        oof_ml_accuracy=report.info.oof_ml_accuracy,
        oof_llm_call_rate=report.info.oof_llm_call_rate,
        test_ml_accuracy=report.info.test_ml_accuracy,
        written=write,
    )
    return report


def _embed(messages: pd.Series, embedder: Embedder, meta: ModelMetadata) -> NDArray[np.float32]:
    prep = meta.preprocessing
    texts = [
        normalize_message(m, mask_variables=prep.mask_variables, max_chars=prep.max_chars)
        for m in messages
    ]
    return embedder.encode(texts)


def _r(value: float) -> float:
    return round(float(value), 4)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Recommend a confidence threshold for a model.")
    parser.add_argument("--version", help="model version (default: artifacts.active_version)")
    parser.add_argument("--target", type=float, help="override target_ml_accuracy")
    parser.add_argument("--dry-run", action="store_true", help="do not update metadata.json")
    parser.add_argument("--export", type=Path, metavar="DIR", help="also write the report to DIR")
    args = parser.parse_args(argv)

    configure_logging("INFO")
    report = run_threshold_sweep(
        load_config(),
        version=args.version,
        target=args.target,
        write=not args.dry_run,
        export_dir=args.export,
    )
    print(json.dumps(report.info.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
