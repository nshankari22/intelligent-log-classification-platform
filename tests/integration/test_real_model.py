"""Checks against the real Sentence-BERT model and the trained bundle.

Deselected by default (they load ~90 MB of weights). Run with: pytest -m slow
"""

from __future__ import annotations

import numpy as np
import pytest

from logclf.config import PlatformConfig, Settings, load_config
from logclf.core.labels import Label
from logclf.inference.embedder import Embedder, SentenceTransformerEmbedder
from logclf.inference.model_store import load_model_bundle
from logclf.inference.preprocessing import normalize_message
from tests.conftest import PROJECT_ROOT, REAL_CONFIG_DIR

pytestmark = [pytest.mark.slow, pytest.mark.integration]


@pytest.fixture(scope="module")
def real_config() -> PlatformConfig:
    return load_config(Settings(config_dir=REAL_CONFIG_DIR, models_dir=PROJECT_ROOT / "models"))


@pytest.fixture(scope="module")
def embedder(real_config: PlatformConfig) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(real_config.model.embedder)


def test_embedder_contract(embedder: SentenceTransformerEmbedder) -> None:
    assert isinstance(embedder, Embedder)
    assert embedder.dimension == 384
    vectors = embedder.encode(["disk almost full", "user logged in"])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert embedder.encode([]).shape == (0, 384)


def test_trained_bundle_loads_and_predicts(
    real_config: PlatformConfig, embedder: SentenceTransformerEmbedder
) -> None:
    if not real_config.model_dir.is_dir():
        pytest.skip("no trained model; run: python -m training.train")
    bundle = load_model_bundle(
        real_config.model_dir,
        expected_embedder=embedder.name,
        embedder_dimension=embedder.dimension,
    )
    prep = bundle.metadata.preprocessing
    text = normalize_message(
        "Disk usage reached 97% on volume /data",
        mask_variables=prep.mask_variables,
        max_chars=prep.max_chars,
    )
    proba = bundle.predict_proba(embedder.encode([text]))[0]
    assert bundle.labels[int(proba.argmax())] is Label.RESOURCE_USAGE


async def test_real_pipeline_routes(
    real_config: PlatformConfig, embedder: SentenceTransformerEmbedder
) -> None:
    if not real_config.model_dir.is_dir():
        pytest.skip("no trained model; run: python -m training.train")
    from logclf.core.models import LogRecord, Route
    from logclf.inference.pipeline import build_pipeline

    pipeline = build_pipeline(real_config, embedder=embedder)
    regex, noise = await pipeline.classify_batch(
        [
            LogRecord("Memory usage at 93% on node worker-3", "monitoring-agent"),
            LogRecord("lorem ipsum dolor sit amet 4", "order-service"),
        ]
    )
    assert (regex.route, regex.label) == (Route.REGEX, Label.RESOURCE_USAGE)
    assert noise.route is Route.FALLBACK
    assert noise.label is Label.UNCLASSIFIED


def test_api_boots_with_the_real_model(real_config: PlatformConfig) -> None:
    """Full startup path: executor, real embedder on a worker, torch threads, warm-up."""
    if not real_config.model_dir.is_dir():
        pytest.skip("no trained model; run: python -m training.train")
    from fastapi.testclient import TestClient

    from logclf.api.main import create_app
    from logclf.llm.null_provider import DisabledLLMClassifier

    app = create_app(
        real_config,
        llm_factory=lambda _: DisabledLLMClassifier("tests", provider="groq"),
        configure_logs=False,
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        result = client.post(
            "/api/v1/classify",
            json={"message": "Heap usage climbed to 93% of the limit", "source": "inventory-db"},
        ).json()

    assert health["model"]["loaded"] is True
    assert health["model"]["details"]["embedder"] == real_config.model.embedder.name
    assert health["embedder"]["executor"]["torch_threads"] >= 1
    assert health["startup_seconds"]["warmup"] > 0
    assert result["route"] in {"ml", "fallback"}  # no LLM in this test
    assert result["ml_label"] == "Resource Usage"
