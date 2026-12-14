"""End-to-end evaluation of the hybrid pipeline on a labelled split.

One report answers four questions:

* **ML stage** - how good is the classifier on the logs regex does not catch?
* **Threshold** - which confidence threshold is in force, and where did it come
  from (explicit config, the model's recommendation, or the ``auto`` fallback)?
* **Routing** - which share of logs takes each route, what does each route score,
  and how many LLM calls would a deployment make? (see :mod:`evaluation.route_analysis`)
* **End to end** - final-label accuracy, without an LLM (escalations use the fallback
  policy) or, with ``--with-llm``, through the configured provider.

Usage::

    python -m evaluation.evaluate                          # test split, LLM disabled
    python -m evaluation.evaluate --split all --export docs/results
    python -m evaluation.evaluate --with-llm --max-llm-calls 200
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation.metrics import compute_metrics
from evaluation.route_analysis import DEFAULT_THRESHOLDS, analyse
from logclf.config import PlatformConfig, load_config
from logclf.core.labels import TRAINING_LABELS, Label
from logclf.core.logging import configure_logging, get_logger
from logclf.core.models import ClassificationResult, LogRecord, Route
from logclf.inference.embedder import Embedder
from logclf.inference.pipeline import ClassificationPipeline, LLMLimits, LLMUsage, build_pipeline
from logclf.llm.base import LLMClassifier
from logclf.llm.factory import build_llm_classifier
from logclf.llm.null_provider import DisabledLLMClassifier
from training.generate_dataset import read_split

logger = get_logger(__name__)

OUTPUT_FILE = "evaluation_{split}{suffix}.json"
SPLITS = ("test", "train", "all")


async def evaluate_frame(
    config: PlatformConfig,
    frame: pd.DataFrame,
    *,
    embedder: Embedder | None = None,
    llm: LLMClassifier | None = None,
    max_llm_calls: int | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Run the real pipeline over ``frame`` (columns: message, source, label).

    ``llm=None`` disables the LLM stage, so every escalation is visible as the
    ``fallback`` route. An injected LLM is called with no deadline and at most
    ``max_llm_calls`` calls (None = unlimited).
    """
    stage = llm if llm is not None else DisabledLLMClassifier("evaluation")
    pipeline = build_pipeline(config, embedder=embedder, llm=stage)
    try:
        records = [LogRecord(m, s) for m, s in zip(frame["message"], frame["source"], strict=True)]
        started = time.perf_counter()
        outcome = await pipeline.run(records, limits=LLMLimits(max_calls=max_llm_calls))
        seconds = time.perf_counter() - started
        return build_report(
            config,
            frame,
            outcome.results,
            pipeline,
            usage=outcome.usage,
            llm_enabled=llm is not None,
            seconds=seconds,
            thresholds=thresholds,
        )
    finally:
        await pipeline.aclose()


def build_report(
    config: PlatformConfig,
    frame: pd.DataFrame,
    results: Sequence[ClassificationResult],
    pipeline: ClassificationPipeline,
    *,
    usage: LLMUsage,
    llm_enabled: bool,
    seconds: float,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    truth = frame["label"].tolist()
    decision = pipeline.decision
    classifier = pipeline.classifier
    describe = getattr(classifier, "describe", None)
    recommendation = getattr(getattr(classifier, "bundle", None), "metadata", None)
    recommendation = getattr(recommendation, "decision", None)
    sweep_points = sorted({*thresholds, decision.threshold})

    return {
        "samples": len(results),
        "model": {
            "version": pipeline.model_version,
            **(describe() if callable(describe) else {}),
        },
        "threshold": {
            "value": decision.threshold,
            "source": decision.source,
            "configured": config.app.decision.confidence_threshold,
            "recommendation": (
                recommendation.model_dump(mode="json") if recommendation is not None else None
            ),
        },
        "ml_stage": ml_stage_metrics(results, truth, decision.threshold),
        "routing": analyse(config, frame, results, thresholds=sweep_points, decision=decision),
        "end_to_end": end_to_end_metrics(results, truth),
        "llm": {
            "enabled": llm_enabled,
            "status": _jsonable(asdict(pipeline.llm.status())),
            "usage": asdict(usage),
            "route_accuracy": _route_accuracy(results, truth, Route.LLM),
        },
        "timing": {
            "seconds": round(seconds, 2),
            "logs_per_second": round(len(results) / seconds, 1) if seconds > 0 else None,
        },
    }


def ml_stage_metrics(
    results: Sequence[ClassificationResult], truth: Sequence[str], threshold: float
) -> dict[str, Any] | None:
    """Classifier quality on the logs that reached the ML stage (before escalation)."""
    rows = [
        (r.ml_label.value, r.ml_confidence, t)
        for r, t in zip(results, truth, strict=True)
        if r.ml_label is not None and r.ml_confidence is not None
    ]
    if not rows:
        return None
    predicted, confidence, expected = zip(*rows, strict=True)
    metrics = compute_metrics(
        list(expected),
        list(predicted),
        [label.value for label in TRAINING_LABELS],
        confidences=np.asarray(confidence, dtype=np.float64),
        threshold=threshold,
    )
    metrics.pop("labels", None)
    return metrics


def end_to_end_metrics(
    results: Sequence[ClassificationResult], truth: Sequence[str]
) -> dict[str, Any]:
    """Final labels of the whole pipeline (``Unclassified`` counts as wrong)."""
    predicted = [r.label.value for r in results]
    labels = [label.value for label in TRAINING_LABELS] + [Label.UNCLASSIFIED.value]
    metrics = compute_metrics(list(truth), predicted, labels)
    metrics.pop("labels", None)
    return metrics


def _route_accuracy(
    results: Sequence[ClassificationResult], truth: Sequence[str], route: Route
) -> float | None:
    pairs = [(r, t) for r, t in zip(results, truth, strict=True) if r.route is route]
    if not pairs:
        return None
    return round(sum(1 for r, t in pairs if r.label.value == t) / len(pairs), 4)


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def load_split(config: PlatformConfig, split: str, base_dir: Path = Path()) -> pd.DataFrame:
    training = config.model.training
    paths = {
        "all": training.raw_dataset_path,
        "test": training.test_path,
        "train": training.train_path,
    }
    return read_split(base_dir / paths[split])


def write_outputs(report: dict[str, Any], paths: Sequence[Path]) -> None:
    text = json.dumps(report, indent=2) + "\n"
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the hybrid pipeline on a split.")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument(
        "--with-llm", action="store_true", help="call the configured LLM provider for escalations"
    )
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=None,
        help="cap on LLM calls with --with-llm (default: llm.budget.max_calls_per_upload)",
    )
    parser.add_argument("--export", type=Path, metavar="DIR", help="also write the JSON into DIR")
    args = parser.parse_args(argv)

    config = load_config()
    configure_logging("WARNING")
    llm: LLMClassifier | None = None
    max_calls: int | None = None
    if args.with_llm:
        llm = build_llm_classifier(config, use_cache=False)
        if not llm.status().enabled:
            parser.error(f"--with-llm: the LLM stage is disabled ({llm.status().reason})")
        max_calls = args.max_llm_calls or config.llm.budget.max_calls_per_upload

    frame = load_split(config, args.split)
    report = {
        "split": args.split,
        **asyncio.run(evaluate_frame(config, frame, llm=llm, max_llm_calls=max_calls)),
    }

    name = OUTPUT_FILE.format(split=args.split, suffix="_llm" if args.with_llm else "")
    targets = [config.model_dir / "evaluation" / name]
    if args.export:
        targets.append(args.export / name)
    write_outputs(report, targets)
    print(json.dumps(_headline(report), indent=2))
    print(f"\nFull report: {', '.join(str(p) for p in targets)}")


def _headline(report: dict[str, Any]) -> dict[str, Any]:
    routing = report["routing"]
    ml = report["ml_stage"] or {}
    return {
        "split": report["split"],
        "samples": report["samples"],
        "model_version": report["model"]["version"],
        "threshold": {k: report["threshold"][k] for k in ("value", "source")},
        "ml_stage_accuracy": ml.get("accuracy"),
        "ml_stage_macro_f1": ml.get("macro_f1"),
        "route_share": routing["route_share"],
        "llm_call_rate": routing["escalation"]["llm_call_rate"],
        "unique_llm_call_rate": routing["escalation"]["unique_llm_call_rate"],
        "ml_route_accuracy": routing["accuracy_by_route"]["ml"]["accuracy"],
        "end_to_end_accuracy": report["end_to_end"]["accuracy"],
        "llm": {"enabled": report["llm"]["enabled"], "usage": report["llm"]["usage"]},
        "timing": report["timing"],
    }


if __name__ == "__main__":
    main()
