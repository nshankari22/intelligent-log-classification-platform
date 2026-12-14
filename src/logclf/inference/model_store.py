"""Versioned model bundles: one directory per model version.

Layout of ``models/<version>/``::

    classifier.joblib      fitted estimator; predicts class *indices*
    label_mapping.json     index -> label name (the estimator never sees label strings)
    metadata.json          provenance + compatibility contract (see ModelMetadata)
    metrics.json           test-set metrics (written by training)
    dataset_stats.json     statistics of the data the model was trained on
    evaluation/            reports and plots (written by training)

Training writes everything into a *staging* directory and publishes it with a
single rename, so a half-written model is never visible to the API.

Loading verifies the contract before the model can serve a request: schema
version, label set, embedder, feature dimension, class order and file checksums.

Security note: joblib files are pickles and can execute code when loaded. Only
load bundles from a directory you control; the checksum detects corruption and
accidental edits, not a deliberate attacker who can also rewrite metadata.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from logclf.core.exceptions import ModelCompatibilityError, ModelNotFoundError
from logclf.core.labels import TRAINING_LABELS, Label, parse_label
from logclf.core.logging import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = 1
CLASSIFIER_FILE = "classifier.joblib"
LABEL_MAPPING_FILE = "label_mapping.json"
METADATA_FILE = "metadata.json"
METRICS_FILE = "metrics.json"
DATASET_STATS_FILE = "dataset_stats.json"
EVALUATION_DIR = "evaluation"
CHECKSUMMED_FILES = (CLASSIFIER_FILE, LABEL_MAPPING_FILE)


# -----------------------------------------------------------------------------
# Metadata schema
# -----------------------------------------------------------------------------
class _Meta(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class EmbedderInfo(_Meta):
    name: str
    dimension: int = Field(gt=0)
    normalize_embeddings: bool


class PreprocessingInfo(_Meta):
    version: int
    mask_variables: bool
    max_chars: int = Field(gt=0)


class ClassifierInfo(_Meta):
    type: str
    params: dict[str, Any]


class DatasetInfo(_Meta):
    train_size: int
    test_size: int
    seed: int
    train_sha256: str
    test_sha256: str
    split_strategy: str = "template_family"


class DecisionInfo(_Meta):
    """Recommended confidence threshold, used by ``confidence_threshold: auto``."""

    recommended_threshold: float = Field(ge=0.0, le=1.0)
    method: str  # e.g. "oof_group_kfold"
    objective: str  # e.g. "lowest threshold with ML-route accuracy >= target"
    target_ml_accuracy: float
    target_met: bool
    folds: int
    oof_samples: int
    oof_ml_accuracy: float | None  # at the recommended threshold
    oof_ml_route_share: float
    oof_llm_call_rate: float
    test_ml_accuracy: float | None = None  # held-out check, never used for selection
    test_llm_call_rate: float | None = None
    computed_at: datetime


class ModelMetadata(_Meta):
    schema_version: int = SCHEMA_VERSION
    model_version: str
    created_at: datetime
    labels: list[str]
    embedder: EmbedderInfo
    preprocessing: PreprocessingInfo
    classifier: ClassifierInfo
    dataset: DatasetInfo
    libraries: dict[str, str]
    metrics: dict[str, float] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)  # file name -> sha256
    decision: DecisionInfo | None = None  # absent in bundles built before Step 7


# -----------------------------------------------------------------------------
# Loaded bundle
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelBundle:
    """A loaded, verified model ready for inference."""

    path: Path
    metadata: ModelMetadata
    labels: tuple[Label, ...]  # labels[i] is the label of class index i
    classifier: Any

    @property
    def version(self) -> str:
        return self.metadata.model_version

    def predict_proba(self, embeddings: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        """Class probabilities, columns ordered like :attr:`labels`."""
        if embeddings.ndim != 2 or embeddings.shape[1] != self.metadata.embedder.dimension:
            raise ValueError(
                f"expected embeddings of shape (n, {self.metadata.embedder.dimension}), "
                f"got {embeddings.shape}"
            )
        if embeddings.shape[0] == 0:
            return np.zeros((0, len(self.labels)), dtype=np.float64)
        return np.asarray(self.classifier.predict_proba(embeddings), dtype=np.float64)


# -----------------------------------------------------------------------------
# Writing
# -----------------------------------------------------------------------------
def write_model_bundle(
    target_dir: Path,
    classifier: Any,
    labels: tuple[Label, ...],
    metadata: ModelMetadata,
) -> ModelMetadata:
    """Write classifier, label mapping and metadata (with checksums) into ``target_dir``.

    Returns the metadata as written (including ``artifacts`` checksums).
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, target_dir / CLASSIFIER_FILE)
    write_json(target_dir / LABEL_MAPPING_FILE, label_mapping(labels))

    artifacts = {name: sha256_file(target_dir / name) for name in CHECKSUMMED_FILES}
    final = metadata.model_copy(update={"artifacts": artifacts, "labels": [str(x) for x in labels]})
    write_json(target_dir / METADATA_FILE, final.model_dump(mode="json"))
    return final


def publish_model_dir(staging_dir: Path, final_dir: Path, *, overwrite: bool = False) -> Path:
    """Move a fully written staging directory to its final location."""
    if final_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Model directory already exists: {final_dir} (use --force to replace it)"
            )
        backup = final_dir.with_name(f".{final_dir.name}.replaced-{_timestamp()}")
        final_dir.rename(backup)
        staging_dir.rename(final_dir)
        shutil.rmtree(backup, ignore_errors=True)
    else:
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir.rename(final_dir)
    return final_dir


def staging_dir_for(final_dir: Path) -> Path:
    return final_dir.with_name(f".staging-{final_dir.name}-{_timestamp()}")


def label_mapping(labels: tuple[Label, ...]) -> dict[str, Any]:
    return {
        "index_to_label": {str(i): str(label) for i, label in enumerate(labels)},
        "label_to_index": {str(label): i for i, label in enumerate(labels)},
    }


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------
def load_model_bundle(
    model_dir: Path,
    *,
    expected_embedder: str,
    embedder_dimension: int | None = None,
) -> ModelBundle:
    """Load and verify a model bundle.

    Args:
        model_dir: ``models/<version>`` directory.
        expected_embedder: embedder name the service is configured with.
        embedder_dimension: dimension of the loaded embedder, if already known.

    Raises:
        ModelNotFoundError: directory or a required file is missing.
        ModelCompatibilityError: the bundle does not match the running code/config.
    """
    if not model_dir.is_dir():
        raise ModelNotFoundError(
            f"Model directory not found: {model_dir} (train one with: python -m training.train)"
        )
    for name in (METADATA_FILE, *CHECKSUMMED_FILES):
        if not (model_dir / name).is_file():
            raise ModelNotFoundError(f"Model file missing: {model_dir / name}")

    metadata = _read_metadata(model_dir / METADATA_FILE)
    labels = _check_labels(metadata, model_dir)
    _check_checksums(metadata, model_dir)

    if metadata.embedder.name != expected_embedder:
        raise ModelCompatibilityError(
            f"Model {metadata.model_version} was trained with embedder "
            f"{metadata.embedder.name!r} but the service is configured with "
            f"{expected_embedder!r}"
        )
    if embedder_dimension is not None and embedder_dimension != metadata.embedder.dimension:
        raise ModelCompatibilityError(
            f"Embedding dimension mismatch: model expects {metadata.embedder.dimension}, "
            f"embedder produces {embedder_dimension}"
        )

    classifier = joblib.load(model_dir / CLASSIFIER_FILE)
    _check_classifier(classifier, metadata, labels)
    _warn_on_library_drift(metadata)

    logger.info(
        "model.loaded",
        version=metadata.model_version,
        classifier=metadata.classifier.type,
        labels=len(labels),
        path=str(model_dir),
    )
    return ModelBundle(path=model_dir, metadata=metadata, labels=labels, classifier=classifier)


def _read_metadata(path: Path) -> ModelMetadata:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelCompatibilityError(f"Unreadable model metadata {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        found = raw.get("schema_version") if isinstance(raw, dict) else None
        raise ModelCompatibilityError(
            f"Unsupported metadata schema_version {found!r} in {path} (expected {SCHEMA_VERSION})"
        )
    try:
        return ModelMetadata.model_validate(raw)
    except ValidationError as exc:
        raise ModelCompatibilityError(f"Invalid model metadata {path}: {exc}") from exc


def _check_labels(metadata: ModelMetadata, model_dir: Path) -> tuple[Label, ...]:
    try:
        labels = tuple(parse_label(name) for name in metadata.labels)
    except ValueError as exc:
        raise ModelCompatibilityError(f"Model uses an unknown label: {exc}") from exc
    if set(labels) != set(TRAINING_LABELS) or len(labels) != len(TRAINING_LABELS):
        raise ModelCompatibilityError(
            f"Model label set {sorted(map(str, labels))} does not match the platform's "
            f"training labels {sorted(map(str, TRAINING_LABELS))}; retrain the model"
        )
    mapping = json.loads((model_dir / LABEL_MAPPING_FILE).read_text(encoding="utf-8"))
    if mapping != label_mapping(labels):
        raise ModelCompatibilityError("label_mapping.json disagrees with metadata.json labels")
    return labels


def _check_checksums(metadata: ModelMetadata, model_dir: Path) -> None:
    for name in CHECKSUMMED_FILES:
        expected = metadata.artifacts.get(name)
        if expected is None:
            raise ModelCompatibilityError(f"metadata.json has no checksum for {name}")
        actual = sha256_file(model_dir / name)
        if actual != expected:
            raise ModelCompatibilityError(
                f"Checksum mismatch for {name}: file was modified after training"
            )


def _check_classifier(classifier: Any, metadata: ModelMetadata, labels: tuple[Label, ...]) -> None:
    if not callable(getattr(classifier, "predict_proba", None)):
        raise ModelCompatibilityError("Classifier artifact has no predict_proba()")
    classes = getattr(classifier, "classes_", None)
    if classes is None or list(np.asarray(classes).tolist()) != list(range(len(labels))):
        raise ModelCompatibilityError(
            f"Classifier classes {classes!r} do not match indices 0..{len(labels) - 1}"
        )
    n_features = getattr(classifier, "n_features_in_", None)
    if n_features is not None and int(n_features) != metadata.embedder.dimension:
        raise ModelCompatibilityError(
            f"Classifier expects {n_features} features, metadata says {metadata.embedder.dimension}"
        )


def _warn_on_library_drift(metadata: ModelMetadata) -> None:
    current = library_versions()
    for name in ("scikit-learn", "xgboost"):
        trained, running = metadata.libraries.get(name), current.get(name)
        if trained and running and trained.split(".")[:2] != running.split(".")[:2]:
            logger.warning(
                "model.library_version_drift",
                library=name,
                trained_with=trained,
                running=running,
            )


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def library_versions() -> dict[str, str]:
    """Versions of the libraries that affect model compatibility."""
    import platform
    from importlib import metadata as importlib_metadata

    versions = {"python": platform.python_version()}
    for dist in ("scikit-learn", "numpy", "joblib", "sentence-transformers", "torch", "xgboost"):
        try:
            versions[dist] = importlib_metadata.version(dist)
        except importlib_metadata.PackageNotFoundError:
            continue
    from logclf import __version__

    versions["logclf"] = __version__
    return versions


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def update_decision_info(model_dir: Path, info: DecisionInfo) -> ModelMetadata:
    """Store a threshold recommendation in an existing bundle's metadata.json.

    metadata.json is not covered by the artifact checksums (it holds them), so this
    does not invalidate the bundle. The file is replaced atomically.
    """
    path = model_dir / METADATA_FILE
    metadata = _read_metadata(path).model_copy(update={"decision": info})
    temporary = path.with_suffix(".json.tmp")
    write_json(temporary, metadata.model_dump(mode="json"))
    os.replace(temporary, path)
    return metadata


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
