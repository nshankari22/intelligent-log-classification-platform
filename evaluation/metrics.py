"""Classification metrics shared by training and the evaluation tools.

Everything returned is plain JSON-serialisable data, so it can be written to
``metrics.json`` as-is and compared across model versions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    *,
    confidences: NDArray[np.floating[Any]] | None = None,
    threshold: float | None = None,
    weak_label_f1: float = 0.85,
    top_confusions: int = 10,
) -> dict[str, Any]:
    """Overall, per-label and confusion metrics for one evaluation run.

    Args:
        y_true / y_pred: label names.
        labels: label order for per-label results and the confusion matrix.
        confidences: max class probability per sample (enables threshold analysis).
        threshold: escalation threshold to analyse (requires ``confidences``).
        weak_label_f1: labels with F1 below this are listed in ``weak_labels``.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    labels = list(labels)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    per_label = {
        label: {
            "precision": _r(precision[i]),
            "recall": _r(recall[i]),
            "f1": _r(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }

    result: dict[str, Any] = {
        "samples": len(y_true),
        "accuracy": _r(accuracy_score(y_true, y_pred)),
        "macro_precision": _r(macro_p),
        "macro_recall": _r(macro_r),
        "macro_f1": _r(macro_f1),
        "weighted_f1": _r(weighted_f1),
        "per_label": per_label,
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "top_confusions": _top_confusions(matrix, labels, top_confusions),
        "weak_labels": sorted(
            (
                {"label": label, "f1": stats["f1"]}
                for label, stats in per_label.items()
                if stats["support"] and stats["f1"] < weak_label_f1
            ),
            key=lambda item: item["f1"],
        ),
        "weak_label_f1_threshold": weak_label_f1,
    }
    if confidences is not None:
        result["confidence"] = confidence_summary(y_true, y_pred, confidences, threshold)
    return result


def confidence_summary(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: NDArray[np.floating[Any]],
    threshold: float | None,
) -> dict[str, Any]:
    """How confidence relates to correctness, and what a threshold would escalate."""
    correct = np.asarray(y_true) == np.asarray(y_pred)
    conf = np.asarray(confidences, dtype=float)
    summary: dict[str, Any] = {
        "mean_confidence_correct": _r(conf[correct].mean()) if correct.any() else None,
        "mean_confidence_wrong": _r(conf[~correct].mean()) if (~correct).any() else None,
    }
    if threshold is not None:
        confident = conf >= threshold
        summary["threshold"] = threshold
        summary["coverage"] = _r(confident.mean())  # share handled by ML alone
        summary["escalation_rate"] = _r(1 - confident.mean())  # share sent to the LLM
        summary["accuracy_above_threshold"] = (
            _r(correct[confident].mean()) if confident.any() else None
        )
        summary["accuracy_below_threshold"] = (
            _r(correct[~confident].mean()) if (~confident).any() else None
        )
        summary["errors_caught_by_threshold"] = (
            _r((~correct & ~confident).sum() / (~correct).sum()) if (~correct).any() else None
        )
    return summary


def classification_report_dict(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> dict[str, Any]:
    report: dict[str, Any] = classification_report(
        y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0
    )
    return report


def _top_confusions(
    matrix: NDArray[np.integer[Any]], labels: list[str], limit: int
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for i, true_label in enumerate(labels):
        row_total = matrix[i].sum()
        for j, predicted in enumerate(labels):
            if i != j and matrix[i, j] > 0:
                pairs.append(
                    {
                        "true": true_label,
                        "predicted": predicted,
                        "count": int(matrix[i, j]),
                        "share_of_true": _r(matrix[i, j] / row_total) if row_total else 0.0,
                    }
                )
    pairs.sort(key=lambda p: int(p["count"]), reverse=True)
    return pairs[:limit]


def _r(value: float | np.floating[Any]) -> float:
    return round(float(value), 4)
