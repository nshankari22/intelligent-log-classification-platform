"""Route analysis: where logs go in the hybrid pipeline, and what each route is worth.

Runs the real pipeline (regex -> ML -> decision) over a labelled split with the LLM
stage disabled, so every escalation is visible as the ``fallback`` route. Reports:

* route distribution and escalation reasons
* expected LLM call rate (escalations, and unique calls after de-duplication)
* accuracy per route, and end-to-end accuracy *without* an LLM
* how the call rate and ML-route accuracy move with the confidence threshold

Usage::

    python -m evaluation.route_analysis                 # test split, configured threshold
    python -m evaluation.route_analysis --split all
    python -m evaluation.route_analysis --export docs/results
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from logclf.config import PlatformConfig, load_config
from logclf.core.labels import Label
from logclf.core.logging import configure_logging
from logclf.core.models import ClassificationResult, LogRecord, MLPrediction, Route
from logclf.inference.decision import ResolvedDecision, decide, resolve_decision
from logclf.inference.embedder import Embedder
from logclf.inference.pipeline import build_pipeline, route_summary
from logclf.llm.null_provider import DisabledLLMClassifier
from training.generate_dataset import read_split

DEFAULT_THRESHOLDS = (0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80)
OUTPUT_FILE = "route_analysis_{split}.json"


async def classify_frame(
    config: PlatformConfig, frame: pd.DataFrame, embedder: Embedder | None = None
) -> tuple[list[ClassificationResult], ResolvedDecision]:
    """Classify ``frame``; also return the decision policy the pipeline resolved."""
    pipeline = build_pipeline(config, embedder=embedder, llm=DisabledLLMClassifier("analysis"))
    records = [LogRecord(m, s) for m, s in zip(frame["message"], frame["source"], strict=True)]
    return await pipeline.classify_batch(records), pipeline.decision


def analyse(
    config: PlatformConfig,
    frame: pd.DataFrame,
    results: Sequence[ClassificationResult],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    decision: ResolvedDecision | None = None,
) -> dict[str, Any]:
    """``decision`` is the policy the results were produced with (pipeline.decision)."""
    decision = decision or resolve_decision(config.app.decision, None)
    truth = frame["label"].tolist()
    total = len(results)
    summary = route_summary(results)

    escalated = [r for r in results if r.escalated]
    unique_calls = len(
        {
            (m.strip(), (s or "").strip().casefold())
            for (m, s), r in zip(
                zip(frame["message"], frame["source"], strict=True), results, strict=True
            )
            if r.escalated
        }
    )
    combos = Counter("+".join(str(x) for x in r.escalation_reasons) for r in escalated)

    def accuracy(route: Route) -> dict[str, Any]:
        pairs = [(r, t) for r, t in zip(results, truth, strict=True) if r.route is route]
        correct = sum(1 for r, t in pairs if r.label.value == t)
        return {
            "count": len(pairs),
            "share": _r(len(pairs) / total) if total else 0.0,
            "accuracy": _r(correct / len(pairs)) if pairs else None,
        }

    end_to_end = sum(1 for r, t in zip(results, truth, strict=True) if r.label.value == t)
    target_rows = [(r, t) for r, t in zip(results, truth, strict=True) if t != Label.OTHER.value]
    unclassified = sum(1 for r in results if r.label is Label.UNCLASSIFIED)

    return {
        "samples": total,
        "model_version": results[0].model_version if results else None,
        "threshold": decision.threshold,
        "threshold_source": decision.source,
        "routes": summary["routes"],
        "route_share": {k: _r(v / total) for k, v in summary["routes"].items()} if total else {},
        "escalation": {
            "escalated": len(escalated),
            "llm_call_rate": _r(len(escalated) / total) if total else 0.0,
            "unique_llm_calls": unique_calls,
            "unique_llm_call_rate": _r(unique_calls / total) if total else 0.0,
            "reasons_any": summary["escalation_reasons"],
            "reason_combinations": dict(combos.most_common()),
        },
        "accuracy_by_route": {route.value: accuracy(route) for route in Route},
        "without_llm": {
            "end_to_end_accuracy": _r(end_to_end / total) if total else None,
            "target_label_accuracy": (
                _r(sum(1 for r, t in target_rows if r.label.value == t) / len(target_rows))
                if target_rows
                else None
            ),
            "unclassified_rate": _r(unclassified / total) if total else 0.0,
        },
        "threshold_sensitivity": threshold_sensitivity(
            config, frame, results, thresholds, decision
        ),
    }


def threshold_sensitivity(
    config: PlatformConfig,
    frame: pd.DataFrame,
    results: Sequence[ClassificationResult],
    thresholds: Sequence[float],
    decision: ResolvedDecision | None = None,
) -> list[dict[str, Any]]:
    """Re-run the (pure) decision policy at other thresholds on the same predictions."""
    base = (decision or resolve_decision(config.app.decision, None)).config
    truth = frame["label"].tolist()
    sources = frame["source"].tolist()
    total = len(results)
    rows = []
    for threshold in thresholds:
        decision_cfg = base.with_threshold(threshold)
        kept = correct = escalated = 0
        for result, source, true_label in zip(results, sources, truth, strict=True):
            if result.ml_label is None or result.ml_confidence is None:
                continue  # regex / skipped: unaffected by the threshold
            pred = MLPrediction(result.ml_label, result.ml_confidence)
            if decide(pred, source, decision_cfg, config.sources).escalate:
                escalated += 1
            else:
                kept += 1
                correct += int(result.ml_label.value == true_label)
        rows.append(
            {
                "threshold": threshold,
                "llm_call_rate": _r(escalated / total) if total else 0.0,
                "ml_route_share": _r(kept / total) if total else 0.0,
                "ml_route_accuracy": _r(correct / kept) if kept else None,
            }
        )
    return rows


def _r(value: float) -> float:
    return round(float(value), 4)


def _load_frame(config: PlatformConfig, split: str) -> pd.DataFrame:
    training = config.model.training
    if split == "all":
        return read_split(training.raw_dataset_path)
    return read_split(training.test_path if split == "test" else training.train_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Route distribution and LLM call-rate analysis.")
    parser.add_argument("--split", choices=("test", "train", "all"), default="test")
    parser.add_argument("--export", type=Path, metavar="DIR", help="also write JSON into DIR")
    args = parser.parse_args(argv)

    config = load_config()
    configure_logging("WARNING")
    frame = _load_frame(config, args.split)
    results, decision = asyncio.run(classify_frame(config, frame))
    thresholds = sorted({*DEFAULT_THRESHOLDS, decision.threshold})
    report = {
        "split": args.split,
        **analyse(config, frame, results, thresholds=thresholds, decision=decision),
    }

    name = OUTPUT_FILE.format(split=args.split)
    targets = [config.model_dir / "evaluation" / name]
    if args.export:
        targets.append(args.export / name)
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
