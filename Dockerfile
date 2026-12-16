# syntax=docker/dockerfile:1
#
# API image for the Hybrid Intelligent Log Classification Platform.
#
#   docker build -t logclf .
#   docker run -p 8000:8000 -v "$PWD/models:/app/models:ro" --env-file .env logclf
#
# The trained model bundle is NOT baked in: mount it at /app/models
# (<models>/<version>/classifier.joblib + metadata.json, from `python -m training.train`).
# Without it the service still starts, /health reports "unavailable" and
# classification endpoints return 503.
#
# The Sentence-BERT embedder IS baked in, so the container never downloads at runtime.

ARG PYTHON_VERSION=3.11

# ----------------------------------------------------------------------------- build
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /build

# Dependencies first (cached until requirements.txt changes). CPU-only torch:
# the CUDA build is ~2 GB and the embedder runs on CPU.
COPY requirements.txt ./
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# The package itself.
COPY pyproject.toml README.md LICENSE requirements-dev.txt ./
COPY src ./src
RUN pip install --no-deps .

# Embedder weights; must match embedder.name in configs/model.yaml.
ARG EMBEDDER_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV HF_HOME=/opt/hf
RUN python -c "import sys; from sentence_transformers import SentenceTransformer; SentenceTransformer(sys.argv[1], device='cpu')" "$EMBEDDER_MODEL"

# ----------------------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="logclf" \
      org.opencontainers.image.description="Hybrid log classification API: regex, Sentence-BERT + classifier, LLM fallback" \
      org.opencontainers.image.source="https://github.com/nshankari22/intelligent-log-classification-platform" \
      org.opencontainers.image.licenses="MIT"

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    # Offline by design: drop the "could not reach the Hub" warning and the
    # non-JSON "Loading weights" progress bar from the structured logs.
    HF_HUB_VERBOSITY=error \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    LOGCLF_ENVIRONMENT=production \
    LOGCLF_LOG_JSON=true \
    LOGCLF_HOST=0.0.0.0 \
    LOGCLF_PORT=8000 \
    LOGCLF_CONFIG_DIR=/app/configs \
    LOGCLF_MODELS_DIR=/app/models

# Fixed, non-system ids (uid/gid 10001): predictable for volume permissions and
# outside the range of host system accounts.
RUN groupadd --gid 10001 logclf \
 && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /app \
      --shell /usr/sbin/nologin logclf

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf
COPY configs ./configs
RUN mkdir -p models && chown logclf:logclf models

USER logclf
EXPOSE 8000

# Healthy = ready to classify (model loaded, executor accepting work).
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${LOGCLF_PORT}/health/ready', timeout=4)"

# One worker process per container: cache, circuit breaker and executor are
# per-process state. Scale out with more containers.
CMD ["logclf-serve"]
