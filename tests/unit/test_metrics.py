from __future__ import annotations

import json

import numpy as np
import pytest

from evaluation.metrics import compute_metrics, confidence_summary

LABELS = ["A", "B", "C"]
Y_TRUE = ["A", "A", "A", "B", "B", "C"]
Y_PRED = ["A", "A", "B", "B", "B", "A"]


def test_overall_metrics() -> None:
    m = compute_metrics(Y_TRUE, Y_PRED, LABELS)
    assert m["samples"] == 6
    assert m["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert m["per_label"]["A"] == {
        "precision": 0.6667,
        "recall": 0.6667,
        "f1": 0.6667,
        "support": 3,
    }
    assert m["per_label"]["C"]["f1"] == 0.0
    assert m["macro_f1"] == pytest.approx((0.6667 + 0.8 + 0.0) / 3, abs=1e-3)


def test_confusion_matrix_and_top_confusions() -> None:
    m = compute_metrics(Y_TRUE, Y_PRED, LABELS)
    assert m["confusion_matrix"] == [[2, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert {(c["true"], c["predicted"]) for c in m["top_confusions"]} == {("A", "B"), ("C", "A")}


def test_weak_labels_sorted_by_f1() -> None:
    m = compute_metrics(Y_TRUE, Y_PRED, LABELS, weak_label_f1=0.7)
    assert [w["label"] for w in m["weak_labels"]] == ["C", "A"]


def test_result_is_json_serialisable() -> None:
    m = compute_metrics(Y_TRUE, Y_PRED, LABELS, confidences=np.full(6, 0.9), threshold=0.5)
    json.dumps(m)


def test_confidence_summary_at_threshold() -> None:
    y_true = ["A", "A", "B", "B"]
    y_pred = ["A", "B", "B", "A"]
    conf = np.array([0.9, 0.4, 0.8, 0.3])
    s = confidence_summary(y_true, y_pred, conf, threshold=0.5)
    assert s["coverage"] == 0.5
    assert s["escalation_rate"] == 0.5
    assert s["accuracy_above_threshold"] == 1.0
    assert s["accuracy_below_threshold"] == 0.0
    assert s["errors_caught_by_threshold"] == 1.0


def test_length_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        compute_metrics(["A"], ["A", "B"], LABELS)
