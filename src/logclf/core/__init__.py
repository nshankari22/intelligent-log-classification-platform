"""Framework-independent domain layer: labels, domain types, errors, logging."""

from logclf.core.labels import (
    LABEL_DESCRIPTIONS,
    OUTPUT_LABELS,
    TARGET_LABELS,
    TRAINING_LABELS,
    Label,
    parse_label,
    try_parse_label,
)
from logclf.core.models import (
    ClassificationResult,
    EscalationReason,
    FallbackReason,
    LLMDecision,
    LogRecord,
    MLPrediction,
    Route,
)

__all__ = [
    "LABEL_DESCRIPTIONS",
    "OUTPUT_LABELS",
    "TARGET_LABELS",
    "TRAINING_LABELS",
    "ClassificationResult",
    "EscalationReason",
    "FallbackReason",
    "LLMDecision",
    "Label",
    "LogRecord",
    "MLPrediction",
    "Route",
    "parse_label",
    "try_parse_label",
]
