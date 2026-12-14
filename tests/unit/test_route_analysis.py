from __future__ import annotations

import pandas as pd

from evaluation.route_analysis import analyse
from logclf.config import PlatformConfig
from logclf.core.labels import Label
from logclf.core.models import ClassificationResult, EscalationReason, FallbackReason, Route


def _result(label: Label, route: Route, **kw: object) -> ClassificationResult:
    return ClassificationResult(label=label, confidence=None, route=route, model_version="v", **kw)  # type: ignore[arg-type]


def test_analyse_counts_and_accuracies(platform_config: PlatformConfig) -> None:
    frame = pd.DataFrame(
        {
            "message": ["a", "b", "c", "c", "d"],
            "source": ["api-gateway", "api-gateway", "api-gateway", "api-gateway", "x"],
            "label": ["Warning", "Database Event", "Warning", "Warning", "Other"],
        }
    )
    low = (EscalationReason.LOW_CONFIDENCE,)
    results = [
        _result(Label.WARNING, Route.REGEX, rule_id="r"),
        _result(Label.DATABASE_EVENT, Route.ML, ml_label=Label.DATABASE_EVENT, ml_confidence=0.9),
        _result(
            Label.WARNING,
            Route.FALLBACK,
            escalation_reasons=low,
            fallback_reason=FallbackReason.LLM_DISABLED,
            ml_label=Label.WARNING,
            ml_confidence=0.5,
        ),
        _result(
            Label.WARNING,
            Route.FALLBACK,
            escalation_reasons=low,
            fallback_reason=FallbackReason.LLM_DISABLED,
            ml_label=Label.WARNING,
            ml_confidence=0.5,
        ),
        _result(
            Label.UNCLASSIFIED,
            Route.FALLBACK,
            escalation_reasons=(EscalationReason.OTHER_LABEL, EscalationReason.UNKNOWN_SOURCE),
            fallback_reason=FallbackReason.LLM_DISABLED,
            ml_label=Label.OTHER,
            ml_confidence=0.9,
        ),
    ]
    report = analyse(platform_config, frame, results, thresholds=(0.4, 0.65))

    assert report["routes"]["regex"] == 1
    assert report["escalation"]["escalated"] == 3
    assert report["escalation"]["llm_call_rate"] == 0.6
    assert report["escalation"]["unique_llm_calls"] == 2  # duplicate "c" rows share a call
    assert report["accuracy_by_route"]["ml"]["accuracy"] == 1.0
    assert report["without_llm"]["unclassified_rate"] == 0.2
    sweep = {row["threshold"]: row for row in report["threshold_sensitivity"]}
    assert sweep[0.4]["llm_call_rate"] == 0.2  # only the Other/unknown-source row escalates
    assert sweep[0.65]["llm_call_rate"] == 0.6
