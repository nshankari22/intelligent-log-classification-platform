"""Train the embedding classifier and publish a versioned model bundle.

Usage::

    python -m training.train                      # train models/<active_version>
    python -m training.train --version v2         # train a new version
    python -m training.train --force              # replace an existing version
    python -m training.train --regenerate         # rebuild the dataset first
    python -m training.train --export-docs docs   # copy plots/metrics for the README

Pipeline: dataset -> preprocessing -> Sentence-BERT embeddings -> classifier ->
test-set evaluation -> staged bundle -> atomic publish -> reload verification.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from evaluation.metrics import classification_report_dict, compute_metrics
from evaluation.reports import CONFUSION_MATRIX_PNG, PER_LABEL_F1_PNG, write_evaluation_artifacts
from evaluation.threshold_sweep import REPORT_JSON as THRESHOLD_SWEEP_JSON
from evaluation.threshold_sweep import REPORT_PNG as THRESHOLD_SWEEP_PNG
from evaluation.threshold_sweep import (
    ThresholdReport,
    eval_set,
    out_of_fold_proba,
    recommend,
    write_report,
)
from logclf.config import PlatformConfig, load_config
from logclf.config.schemas import ClassifierConfig
from logclf.core.labels import TRAINING_LABELS
from logclf.core.logging import configure_logging, get_logger
from logclf.inference.decision import resolve_decision
from logclf.inference.embedder import Embedder, SentenceTransformerEmbedder
from logclf.inference.model_store import (
    DATASET_STATS_FILE,
    EVALUATION_DIR,
    METRICS_FILE,
    ClassifierInfo,
    DatasetInfo,
    EmbedderInfo,
    ModelBundle,
    ModelMetadata,
    PreprocessingInfo,
    library_versions,
    load_model_bundle,
    publish_model_dir,
    sha256_file,
    staging_dir_for,
    utc_now,
    write_json,
    write_model_bundle,
)
from logclf.inference.preprocessing import PREPROCESSING_VERSION, normalize_message
from logclf.inference.regex_engine import RegexEngine
from training.generate_dataset import generate_and_save, read_split

logger = get_logger(__name__)

LABEL_INDEX: dict[str, int] = {label.value: i for i, label in enumerate(TRAINING_LABELS)}


@dataclass(frozen=True)
class TrainingResult:
    model_dir: Path
    metadata: ModelMetadata
    metrics: dict[str, Any]
    dataset_stats: dict[str, Any]
    bundle: ModelBundle


# -----------------------------------------------------------------------------
# Building blocks
# -----------------------------------------------------------------------------
def build_classifier(config: ClassifierConfig, seed: int) -> Any:
    """Instantiate the configured (unfitted) classifier."""
    params = config.params
    if config.type == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(**params, random_state=seed)
    if config.type == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise RuntimeError("classifier.type=xgboost requires: pip install xgboost") from exc
        return XGBClassifier(
            **params, random_state=seed, objective="multi:softprob", eval_metric="mlogloss"
        )
    raise ValueError(f"Unsupported classifier type: {config.type}")  # pragma: no cover


def embed_messages(
    messages: pd.Series, embedder: Embedder, config: PlatformConfig
) -> NDArray[np.float32]:
    prep = config.model.preprocessing
    texts = [
        normalize_message(m, mask_variables=prep.mask_variables, max_chars=prep.max_chars)
        for m in messages
    ]
    return embedder.encode(texts)


def encode_labels(labels: pd.Series) -> NDArray[np.int64]:
    unknown = sorted(set(labels) - set(LABEL_INDEX))
    if unknown:
        raise ValueError(f"Dataset contains unknown labels: {unknown}")
    encoded: NDArray[np.int64] = labels.map(LABEL_INDEX).to_numpy(dtype=np.int64)
    return encoded


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------
def run_training(
    config: PlatformConfig,
    *,
    embedder: Embedder | None = None,
    version: str | None = None,
    force: bool = False,
    regenerate: bool = False,
    base_dir: Path = Path(),
    export_docs_dir: Path | None = None,
) -> TrainingResult:
    training = config.model.training
    version = version or config.model.artifacts.active_version
    final_dir = config.settings.models_dir / version
    if final_dir.exists() and not force:
        raise FileExistsError(f"{final_dir} already exists; pass --force to replace it")

    # 1. Dataset -----------------------------------------------------------------
    train_path, test_path = base_dir / training.train_path, base_dir / training.test_path
    stats_path = base_dir / training.stats_path
    if regenerate or not (train_path.is_file() and test_path.is_file() and stats_path.is_file()):
        logger.info("training.dataset.generate", seed=training.seed)
        dataset_stats = generate_and_save(config, base_dir).stats
    else:
        dataset_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    train_df, test_df = read_split(train_path), read_split(test_path)
    logger.info("training.dataset.loaded", train=len(train_df), test=len(test_df))

    # 2. Embeddings --------------------------------------------------------------
    embedder = embedder or SentenceTransformerEmbedder(config.model.embedder)
    started = time.perf_counter()
    x_train = embed_messages(train_df["message"], embedder, config)
    x_test = embed_messages(test_df["message"], embedder, config)
    embed_seconds = time.perf_counter() - started
    y_train, y_test = encode_labels(train_df["label"]), encode_labels(test_df["label"])
    logger.info("training.embedded", dimension=embedder.dimension, seconds=round(embed_seconds, 1))

    # 3. Fit ---------------------------------------------------------------------
    classifier = build_classifier(config.model.classifier, training.seed)
    started = time.perf_counter()
    classifier.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - started

    # 4. Evaluate on held-out template families ----------------------------------
    label_names = [label.value for label in TRAINING_LABELS]
    proba = np.asarray(classifier.predict_proba(x_test))
    pred_idx = proba.argmax(axis=1)
    confidence = proba.max(axis=1)
    y_true = [label_names[i] for i in y_test]
    y_pred = [label_names[i] for i in pred_idx]

    # 4b. Recommended confidence threshold: out-of-fold on TRAIN families only
    started = time.perf_counter()
    threshold_report = recommend_threshold(
        config, train_df, test_df, x_train, y_train, proba, seed=training.seed
    )
    threshold_seconds = time.perf_counter() - started
    decision_info = threshold_report.info if threshold_report is not None else None
    resolved = resolve_decision(
        config.app.decision, decision_info.recommended_threshold if decision_info else None
    )

    metrics = compute_metrics(
        y_true,
        y_pred,
        label_names,
        confidences=confidence,
        threshold=resolved.threshold,
        weak_label_f1=training.weak_label_f1,
    )
    train_pred = np.asarray(classifier.predict(x_train))
    metrics["train_accuracy"] = round(float((train_pred == y_train).mean()), 4)
    metrics["timing_seconds"] = {
        "embedding": round(embed_seconds, 2),
        "fit": round(fit_seconds, 2),
        "threshold_selection": round(threshold_seconds, 2),
    }
    metrics["threshold"] = {"value": resolved.threshold, "source": resolved.source}
    report = classification_report_dict(y_true, y_pred, label_names)

    misclassified = test_df.assign(predicted=y_pred, confidence=confidence.round(4))
    misclassified = misclassified[misclassified["label"] != misclassified["predicted"]]
    misclassified = misclassified.sort_values("confidence", ascending=False)[
        ["message", "source", "label", "predicted", "confidence", "family", "template_id"]
    ]

    # 5. Stage, publish, verify ---------------------------------------------------
    metadata = ModelMetadata(
        model_version=version,
        created_at=utc_now(),
        labels=label_names,
        embedder=EmbedderInfo(
            name=embedder.name,
            dimension=embedder.dimension,
            normalize_embeddings=config.model.embedder.normalize_embeddings,
        ),
        preprocessing=PreprocessingInfo(
            version=PREPROCESSING_VERSION,
            mask_variables=config.model.preprocessing.mask_variables,
            max_chars=config.model.preprocessing.max_chars,
        ),
        classifier=ClassifierInfo(
            type=config.model.classifier.type, params=config.model.classifier.params
        ),
        dataset=DatasetInfo(
            train_size=len(train_df),
            test_size=len(test_df),
            seed=training.seed,
            train_sha256=sha256_file(train_path),
            test_sha256=sha256_file(test_path),
        ),
        libraries=library_versions(),
        metrics={
            key: metrics[key]
            for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
        },
        decision=decision_info,
    )

    staging = staging_dir_for(final_dir)
    try:
        metadata = write_model_bundle(staging, classifier, TRAINING_LABELS, metadata)
        write_json(staging / METRICS_FILE, metrics)
        write_json(staging / DATASET_STATS_FILE, dataset_stats)
        write_evaluation_artifacts(
            staging / EVALUATION_DIR,
            metrics,
            report,
            misclassified=misclassified,
            title_suffix=f" | model {version}",
        )
        if threshold_report is not None:
            write_report(
                threshold_report, staging / EVALUATION_DIR, title_suffix=f" | model {version}"
            )
        publish_model_dir(staging, final_dir, overwrite=force)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    bundle = verify_reload(final_dir, embedder, x_test, proba)
    logger.info(
        "training.completed",
        version=version,
        accuracy=metrics["accuracy"],
        macro_f1=metrics["macro_f1"],
        model_dir=str(final_dir),
    )

    if export_docs_dir is not None:
        export_docs(final_dir, export_docs_dir)

    return TrainingResult(
        model_dir=final_dir,
        metadata=metadata,
        metrics=metrics,
        dataset_stats=dataset_stats,
        bundle=bundle,
    )


def recommend_threshold(
    config: PlatformConfig,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    x_train: NDArray[np.float32],
    y_train: NDArray[np.int64],
    test_proba: NDArray[np.float64],
    *,
    seed: int,
) -> ThresholdReport | None:
    """Out-of-fold threshold recommendation, or None when the data cannot support one.

    A model without a recommendation still works: ``confidence_threshold: auto``
    then uses ``auto_fallback_threshold`` (and says so in logs and ``/health``).
    """
    selection = config.model.threshold_selection
    try:
        oof_proba = out_of_fold_proba(
            x_train,
            y_train,
            train_df["family"].tolist(),
            config.model.classifier,
            folds=selection.folds,
            seed=seed,
            n_classes=len(TRAINING_LABELS),
        )
        regex = RegexEngine(config.regex)
        report = recommend(
            selection,
            config.app.decision,
            config.sources,
            eval_set(train_df, oof_proba, TRAINING_LABELS, regex),
            eval_set(test_df, test_proba, TRAINING_LABELS, regex),
        )
    except ValueError as exc:
        logger.warning(
            "training.threshold.skipped",
            reason=str(exc),
            effect="no recommendation stored; 'auto' uses auto_fallback_threshold",
        )
        return None
    info = report.info
    logger.info(
        "training.threshold.recommended",
        threshold=info.recommended_threshold,
        target_met=info.target_met,
        oof_ml_accuracy=info.oof_ml_accuracy,
        oof_llm_call_rate=info.oof_llm_call_rate,
        test_ml_accuracy=info.test_ml_accuracy,
    )
    return report


def verify_reload(
    model_dir: Path,
    embedder: Embedder,
    x_test: NDArray[np.float32],
    expected_proba: NDArray[np.float64],
) -> ModelBundle:
    """Reload through the inference loader and check predictions are identical."""
    bundle = load_model_bundle(
        model_dir, expected_embedder=embedder.name, embedder_dimension=embedder.dimension
    )
    sample = min(len(x_test), 200)
    reloaded = bundle.predict_proba(x_test[:sample])
    if not np.allclose(reloaded, expected_proba[:sample], atol=1e-9):
        raise RuntimeError("Reloaded model produces different probabilities than the trained one")
    if bundle.labels != TRAINING_LABELS:
        raise RuntimeError("Reloaded label order differs from TRAINING_LABELS")
    return bundle


def export_docs(model_dir: Path, docs_dir: Path) -> list[Path]:
    """Copy README-friendly artifacts: plots to docs/images, numbers to docs/results."""
    copies = {
        model_dir / EVALUATION_DIR / CONFUSION_MATRIX_PNG: docs_dir
        / "images"
        / CONFUSION_MATRIX_PNG,
        model_dir / EVALUATION_DIR / PER_LABEL_F1_PNG: docs_dir / "images" / PER_LABEL_F1_PNG,
        model_dir / EVALUATION_DIR / THRESHOLD_SWEEP_PNG: docs_dir / "images" / THRESHOLD_SWEEP_PNG,
        model_dir / EVALUATION_DIR / THRESHOLD_SWEEP_JSON: docs_dir
        / "results"
        / THRESHOLD_SWEEP_JSON,
        model_dir / METRICS_FILE: docs_dir / "results" / METRICS_FILE,
        model_dir / DATASET_STATS_FILE: docs_dir / "results" / DATASET_STATS_FILE,
        model_dir / EVALUATION_DIR / "classification_report.csv": docs_dir
        / "results"
        / "classification_report.csv",
    }
    optional = {THRESHOLD_SWEEP_PNG, THRESHOLD_SWEEP_JSON}  # absent without a recommendation
    copied = []
    for source, target in copies.items():
        if source.name in optional and not source.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(target)
    return copied


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def _print_summary(result: TrainingResult) -> None:
    m = result.metrics
    print(f"\nModel published to {result.model_dir}")
    print(
        f"  accuracy={m['accuracy']:.4f}  macro_precision={m['macro_precision']:.4f}  "
        f"macro_recall={m['macro_recall']:.4f}  macro_f1={m['macro_f1']:.4f}  "
        f"(train_accuracy={m['train_accuracy']:.4f})"
    )
    d = result.metadata.decision
    if d is not None:
        print(
            f"  recommended threshold {d.recommended_threshold} (target_met={d.target_met}): "
            f"oof_ml_accuracy={d.oof_ml_accuracy} oof_llm_call_rate={d.oof_llm_call_rate} "
            f"test_ml_accuracy={d.test_ml_accuracy} test_llm_call_rate={d.test_llm_call_rate}"
        )
    c = m.get("confidence", {})
    if "threshold" in c:
        print(
            f"  at threshold {c['threshold']}: escalation_rate={c['escalation_rate']:.3f}  "
            f"accuracy_above={c['accuracy_above_threshold']}  "
            f"errors_caught={c['errors_caught_by_threshold']}"
        )
    if m["weak_labels"]:
        weak = ", ".join(f"{w['label']} ({w['f1']:.2f})" for w in m["weak_labels"])
        print(f"  weak labels (F1 < {m['weak_label_f1_threshold']}): {weak}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and publish a model bundle.")
    parser.add_argument("--version", help="model version directory (default: active_version)")
    parser.add_argument("--force", action="store_true", help="replace an existing version")
    parser.add_argument("--regenerate", action="store_true", help="regenerate the dataset")
    parser.add_argument(
        "--export-docs", type=Path, metavar="DIR", help="copy plots/metrics into DIR (e.g. docs)"
    )
    args = parser.parse_args(argv)

    config = load_config()
    configure_logging(config.settings.log_level, json_output=config.settings.log_json)
    result = run_training(
        config,
        version=args.version,
        force=args.force,
        regenerate=args.regenerate,
        export_docs_dir=args.export_docs,
    )
    _print_summary(result)


if __name__ == "__main__":
    main()
