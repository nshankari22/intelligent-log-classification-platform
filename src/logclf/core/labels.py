"""The label set: the contract shared by regex rules, training data, the model and the LLM.

Labels live in code (not config) because a trained model is bound to an exact label
set: changing it requires retraining, so it must be a reviewed code change. The
model's metadata.json records the labels it was trained on and is checked against
``TRAINING_LABELS`` at load time.
"""

from __future__ import annotations

from enum import Enum


class Label(str, Enum):
    """All labels the platform knows about."""

    AUTHENTICATION_EVENT = "Authentication Event"
    SECURITY_INCIDENT = "Security Incident"
    SYSTEM_NOTIFICATION = "System Notification"
    CRITICAL_ERROR = "Critical Error"
    WARNING = "Warning"
    RESOURCE_USAGE = "Resource Usage"
    API_ACTIVITY = "API Activity"
    DATABASE_EVENT = "Database Event"
    DEPLOYMENT_EVENT = "Deployment Event"
    CONFIGURATION_CHANGE = "Configuration Change"
    # Training-only: noisy / out-of-scope logs. Never returned as a final label.
    OTHER = "Other"
    # Output-only: no stage could assign a label with enough confidence.
    UNCLASSIFIED = "Unclassified"

    def __str__(self) -> str:
        return self.value


#: The 10 business labels a log can finally be assigned.
TARGET_LABELS: tuple[Label, ...] = tuple(
    label for label in Label if label not in (Label.OTHER, Label.UNCLASSIFIED)
)

#: Classes the ML classifier is trained on (targets + "Other").
TRAINING_LABELS: tuple[Label, ...] = (*TARGET_LABELS, Label.OTHER)

#: Labels that may appear in an API response.
OUTPUT_LABELS: tuple[Label, ...] = (*TARGET_LABELS, Label.UNCLASSIFIED)

#: Short definitions, used in the LLM prompt and in the API docs.
LABEL_DESCRIPTIONS: dict[Label, str] = {
    Label.AUTHENTICATION_EVENT: "Logins, logouts, token issuance, MFA and session lifecycle.",
    Label.SECURITY_INCIDENT: "Attacks, intrusions, blocked IPs, privilege abuse, malware.",
    Label.SYSTEM_NOTIFICATION: "Routine status: services started, backups and jobs finished.",
    Label.CRITICAL_ERROR: "Outages, crashes, data loss or failures needing immediate action.",
    Label.WARNING: "Degradation or risk that is not yet a failure: retries, deprecations.",
    Label.RESOURCE_USAGE: "CPU, memory, disk, network or quota consumption measurements.",
    Label.API_ACTIVITY: "HTTP/API requests and responses, rate limits, endpoint traffic.",
    Label.DATABASE_EVENT: "Queries, migrations, replication, connections, locks, indexes.",
    Label.DEPLOYMENT_EVENT: "Releases, rollouts, rollbacks, builds and container scheduling.",
    Label.CONFIGURATION_CHANGE: "Settings, feature flags, secrets or environment changes.",
}

_BY_NORMALISED_NAME: dict[str, Label] = {label.value.casefold(): label for label in Label}


def parse_label(value: str) -> Label:
    """Return the ``Label`` for ``value``, ignoring case and surrounding whitespace.

    Raises:
        ValueError: if ``value`` is not a known label.
    """
    label = _BY_NORMALISED_NAME.get(value.strip().casefold())
    if label is None:
        raise ValueError(f"Unknown label: {value!r}")
    return label


def try_parse_label(value: str | None) -> Label | None:
    """Like :func:`parse_label` but returns ``None`` instead of raising."""
    if value is None:
        return None
    try:
        return parse_label(value)
    except ValueError:
        return None
