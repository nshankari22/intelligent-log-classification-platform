"""Static plots for evaluation reports (PNG, suitable for the README)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: no display needed (CI, Docker)

import matplotlib.pyplot as plt
import numpy as np


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    labels: Sequence[str],
    path: Path,
    *,
    title: str = "Confusion matrix",
    subtitle: str | None = None,
) -> Path:
    """Row-normalised heat map (recall per true label) annotated with raw counts."""
    counts = np.asarray(matrix, dtype=float)
    row_totals = counts.sum(axis=1, keepdims=True)
    normalised = np.divide(counts, row_totals, out=np.zeros_like(counts), where=row_totals > 0)

    size = max(7.0, 0.75 * len(labels) + 2.5)
    fig, ax = plt.subplots(figsize=(size, size * 0.85), dpi=150)
    image = ax.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Share of true label")

    ax.set_xticks(range(len(labels)), labels=list(labels), rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels=list(labels))
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title if subtitle is None else f"{title}\n{subtitle}", fontsize=11)

    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            if counts[i, j] == 0:
                continue
            ax.text(
                j,
                i,
                f"{int(counts[i, j])}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if normalised[i, j] > 0.55 else "#1f2937",
            )

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", length=0)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_per_label_f1(per_label: dict[str, dict[str, float]], path: Path, *, title: str) -> Path:
    """Horizontal bar chart of per-label F1, lowest first."""
    items = sorted(per_label.items(), key=lambda kv: kv[1]["f1"])
    names = [name for name, _ in items]
    scores = [stats["f1"] for _, stats in items]

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1.5), dpi=150)
    bars = ax.barh(names, scores, color="#3b82f6")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 score (test set)")
    ax.set_title(title, fontsize=11)
    for bar, score in zip(bars, scores, strict=True):
        ax.text(score + 0.01, bar.get_y() + bar.get_height() / 2, f"{score:.2f}", va="center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_threshold_sweep(
    oof: Sequence[Any],
    test: Sequence[Any],
    *,
    recommended: float,
    target: float,
    path: Path,
    title: str = "Confidence threshold sweep",
) -> Path:
    """ML-route accuracy and LLM call rate vs threshold (out-of-fold and test)."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)
    series = [("out-of-fold (selection)", oof, "-"), ("test (held out)", test, "--")]
    for name, points, style in series:
        if not points:
            continue
        xs = [p.threshold for p in points]
        acc = [p.ml_accuracy if p.ml_accuracy is not None else np.nan for p in points]
        calls = [p.llm_call_rate for p in points]
        ax.plot(xs, acc, style, color="#1f6feb", label=f"ML-route accuracy, {name}")
        ax.plot(xs, calls, style, color="#d4761c", label=f"LLM call rate, {name}")
    ax.axhline(target, color="#57606a", linewidth=0.8, linestyle=":")
    ax.text(oof[0].threshold if oof else 0, target + 0.01, f"target {target:.2f}", fontsize=8)
    ax.axvline(recommended, color="#2da44e", linewidth=1.2)
    ax.text(
        recommended + 0.005, 0.03, f"recommended {recommended:.2f}", color="#2da44e", fontsize=8
    )
    ax.set_xlabel("confidence threshold (escalate below)")
    ax.set_ylabel("share")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="center left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
