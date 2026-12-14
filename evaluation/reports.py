"""Write evaluation artifacts (JSON, CSV, PNG) to a directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from evaluation.plots import plot_confusion_matrix, plot_per_label_f1

CLASSIFICATION_REPORT_JSON = "classification_report.json"
CLASSIFICATION_REPORT_CSV = "classification_report.csv"
CONFUSION_MATRIX_CSV = "confusion_matrix.csv"
CONFUSION_MATRIX_PNG = "confusion_matrix.png"
PER_LABEL_F1_PNG = "per_label_f1.png"
MISCLASSIFIED_CSV = "misclassified_samples.csv"


def write_evaluation_artifacts(
    out_dir: Path,
    metrics: dict[str, Any],
    report: dict[str, Any],
    *,
    misclassified: pd.DataFrame | None = None,
    title_suffix: str = "",
) -> list[Path]:
    """Write report/matrix files and plots; returns the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels: list[str] = metrics["labels"]
    written: list[Path] = []

    path = out_dir / CLASSIFICATION_REPORT_JSON
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    written.append(path)

    path = out_dir / CLASSIFICATION_REPORT_CSV
    pd.DataFrame(report).transpose().rename_axis("label").to_csv(path, float_format="%.4f")
    written.append(path)

    path = out_dir / CONFUSION_MATRIX_CSV
    pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels).rename_axis(
        "true \\ predicted"
    ).to_csv(path)
    written.append(path)

    subtitle = (
        f"accuracy {metrics['accuracy']:.3f} | macro F1 {metrics['macro_f1']:.3f} | "
        f"n={metrics['samples']}{title_suffix}"
    )
    written.append(
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            labels,
            out_dir / CONFUSION_MATRIX_PNG,
            title="Test-set confusion matrix (unseen template families)",
            subtitle=subtitle,
        )
    )
    written.append(
        plot_per_label_f1(
            metrics["per_label"], out_dir / PER_LABEL_F1_PNG, title="Per-label F1 (test set)"
        )
    )

    if misclassified is not None:
        path = out_dir / MISCLASSIFIED_CSV
        misclassified.to_csv(path, index=False)
        written.append(path)
    return written
