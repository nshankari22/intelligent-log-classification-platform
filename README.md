# Hybrid Intelligent Log Classification Platform

[![CI](https://github.com/nshankari22/intelligent-log-classification-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nshankari22/intelligent-log-classification-platform/actions/workflows/ci.yml)
[![Slow tests](https://github.com/nshankari22/intelligent-log-classification-platform/actions/workflows/slow-tests.yml/badge.svg)](https://github.com/nshankari22/intelligent-log-classification-platform/actions/workflows/slow-tests.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![Coverage gate](https://img.shields.io/badge/coverage%20gate-%E2%89%A593.4%25-brightgreen)
![Typed](https://img.shields.io/badge/mypy-strict-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A log classification service that sends each log line through the cheapest stage that can
classify it with confidence: **regex rules → Sentence-BERT embeddings + a trained
classifier → an LLM** for the ambiguous rest, with a safe fallback when the LLM is not
available.

The project is two things at once:

- **A classification system**: 11 operational categories (authentication, security,
  errors, deployments, configuration changes, ...), a reproducible training and
  evaluation pipeline, and a confidence threshold chosen from data rather than by hand.
- **An ML systems engineering exercise**: what it takes to run that model as a
  production-style inference service. That means request batching, admission control,
  LLM budgets and deadlines, caching, a circuit breaker, provider abstraction, health
  probes, typed code, CI and a container.

> **Status.** The service and its operational features are complete and tested. The
> classifier is the next focus: on event types it has never seen it reaches 61%
> accuracy, so most traffic is escalated today (see [Baseline results](#baseline-results)).
> End-to-end numbers with a live LLM provider are not published yet. See the
> [Roadmap](#roadmap).

---

## Contents

- [Architecture](#architecture)
- [Reliability and operations](#reliability-and-operations)
- [LLM provider abstraction](#llm-provider-abstraction)
- [Quick start](#quick-start)
- [API](#api)
- [Deployment with Docker](#deployment-with-docker)
- [Configuration](#configuration)
- [Training and evaluation](#training-and-evaluation)
- [Baseline results](#baseline-results)
- [Project layout](#project-layout)
- [Development](#development)
- [Roadmap](#roadmap)

---

## Architecture

```mermaid
flowchart TD
    A[Log line + source] --> R{"① Regex rules<br/>18 rules"}
    R -- match --> OUT_R["route = regex<br/>confidence 1.0"]
    R -- no match --> M["② Sentence-BERT embedding<br/>+ classifier (batched)"]
    M --> D{"③ Decision policy"}
    D -- "confident and<br/>known source" --> OUT_M["route = ml"]
    D -- "low confidence /<br/>unknown source /<br/>predicted Other" --> L["④ LLM<br/>cache · budget · deadline ·<br/>concurrency cap · circuit breaker"]
    L -- valid answer --> OUT_L["route = llm"]
    L -- "disabled / failing / invalid /<br/>over budget / past deadline" --> F["⑤ Fallback policy"]
    F --> OUT_F["route = fallback<br/>(ML label or Unclassified)"]
```

| Stage | What it does | Cost |
|---|---|---|
| **① Regex** | Deterministic rules ([configs/regex_rules.yaml](configs/regex_rules.yaml)) for well-known, unambiguous formats. Optional per-source scoping. | microseconds |
| **② ML** | `all-MiniLM-L6-v2` (384-dim) embeddings and a logistic regression (or XGBoost) classifier. Runs on a dedicated CPU worker pool that merges concurrent requests into shared embedding batches. | milliseconds |
| **③ Decision** | Escalates when the confidence is below the threshold, when the source is not in [configs/sources.yaml](configs/sources.yaml), or when the prediction is `Other`. Each trigger can be switched off. Per-label thresholds are supported. | free |
| **④ LLM** | Any OpenAI-compatible provider, with a strict JSON contract, and the log text treated as untrusted input in the prompt. | ~100 ms – seconds |
| **⑤ Fallback** | When the LLM cannot answer: keep the ML label if it is reasonably confident, otherwise `Unclassified`. The service never fails a request because the LLM failed. | free |

Every result says **how** it was decided: `route`, `confidence`, `escalation_reasons`,
`fallback_reason`, the ML label and confidence, the LLM provider and whether the answer
came from the cache.

### Labels

`Authentication Event`, `Security Incident`, `System Notification`, `Critical Error`,
`Warning`, `Resource Usage`, `API Activity`, `Database Event`, `Deployment Event`,
`Configuration Change`, `Other`. The pipeline can also return `Unclassified`.

### How the confidence threshold is chosen

The threshold is not tuned by hand. After training,
[evaluation/threshold_sweep.py](evaluation/threshold_sweep.py) collects out-of-fold
predictions on the training split, using `GroupKFold` by *template family* so that every
fold scores event types the model has not seen. It then picks the **lowest threshold
whose ML-route accuracy reaches the target** (90% by default). That is the threshold
with the fewest LLM calls that still meets the quality bar. The recommendation is stored
in the model's `metadata.json`, and the service uses it when
`decision.confidence_threshold: auto`. The test split is only used to report how well
the choice generalises.

---

## Reliability and operations

| Concern | Mechanism | Where |
|---|---|---|
| CPU oversubscription | A fixed-size inference worker pool; torch intra-op threads pinned per worker | [inference/executor.py](src/logclf/inference/executor.py) |
| Throughput under concurrency | Micro-batching: concurrent requests are merged into one embedding call (5 ms window, at most 64 logs) | executor |
| Fairness | Large requests are split into chunks, so one big upload cannot monopolise a worker | [inference/pipeline.py](src/logclf/inference/pipeline.py) |
| Overload | **Admission control**: the queue wait is predicted from a cost model learned from measured batches. Requests over the latency budget get `503` with `Retry-After` instead of queueing | executor |
| LLM cost | Per-request **call budget** (100 per JSON request, 1,000 per CSV upload). When the budget is short, the most useful escalations go first | pipeline |
| LLM latency | Per-request **deadline** for the LLM stage; late answers fall back instead of blocking | pipeline |
| Duplicate work | Identical (message, source) pairs in a batch share one LLM call; a cross-request **TTL cache** is keyed on message, source, provider, model and prompt version | [llm/cache.py](src/logclf/llm/cache.py) |
| Provider outages | **Circuit breaker**: after 5 consecutive transient failures, escalations fall back immediately; a trial call after the cooldown | [llm/circuit_breaker.py](src/logclf/llm/circuit_breaker.py) |
| Transient errors | Retries with exponential backoff and jitter, only for timeouts, connection errors, 429 and 5xx | [llm/openai_compatible.py](src/logclf/llm/openai_compatible.py) |
| Bad LLM output | Strict JSON parsing and validation against the allowed labels; invalid answers fall back | [llm/parser.py](src/logclf/llm/parser.py) |
| Prompt injection | The log text is delimited and declared untrusted in the system prompt; output is restricted to the allowed labels | [configs/prompts/](configs/prompts/) |
| Model/serving skew | The model bundle stores its preprocessing, embedder and label set, plus SHA-256 checksums of its files, and is verified on load. scikit-learn is pinned to the minor version that trained it | [inference/model_store.py](src/logclf/inference/model_store.py) |
| Startup | The model loads off the event loop, then a warm-up prediction. A broken model does not crash the process: `/health` reports why and returns 503 | [api/runtime.py](src/logclf/api/runtime.py) |
| Observability | Structured logs (JSON in production) with request IDs; log text is off by default because it is user data | [core/logging.py](src/logclf/core/logging.py) |
| Probes | `/health/live`, `/health/ready`, and `/health` with model, threshold, executor, LLM, circuit and cache status | [api/routes/health.py](src/logclf/api/routes/health.py) |

---

## LLM provider abstraction

Every supported provider speaks the OpenAI chat-completions API, so one client serves
all of them. Switch providers with one setting; nothing in the code changes.

| Provider | Default model | Needs a key |
|---|---|---|
| `groq` (default) | `llama-3.3-70b-versatile` | `GROQ_API_KEY` |
| `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| `ollama` | `llama3.1:8b` | no |
| `vllm` | `meta-llama/Llama-3.1-8B-Instruct` | optional |
| `custom` | any OpenAI-compatible server (LM Studio, LiteLLM, ...) | optional |

```bash
LOGCLF_LLM_PROVIDER=ollama   # or groq | openai | vllm | custom
```

If the active provider needs a key and none is set, the LLM stage is disabled and
the safe fallback is used. The service still starts and serves. See
[configs/llm.yaml](configs/llm.yaml) for endpoints, retries, budgets, deadlines, the
circuit breaker and the cache.

---

## Quick start

Requirements: Python 3.10+ (or only Docker, see [below](#deployment-with-docker)).

```bash
git clone https://github.com/nshankari22/intelligent-log-classification-platform.git
cd intelligent-log-classification-platform

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m tools.dev install       # CPU-only torch, runtime + dev dependencies

python -m training.train          # synthetic dataset (fixed seed) + model v1 in models/v1/
cp .env.example .env              # optional: add GROQ_API_KEY (or pick another provider)

logclf-serve                      # http://127.0.0.1:8000  ·  Swagger UI at /docs
```

---

## API

Interactive documentation: `http://localhost:8000/docs`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/classify` | one log |
| `POST` | `/api/v1/classify/batch` | up to 500 logs |
| `POST` | `/api/v1/classify/csv` | CSV upload (up to 10,000 rows / 10 MB); returns CSV or JSON |
| `GET` | `/health` · `/health/live` · `/health/ready` | status and probes |

**Classify one log**

```bash
curl -s localhost:8000/api/v1/classify \
  -H 'Content-Type: application/json' \
  -d '{"message": "Disk usage on /var/lib/postgresql reached 91% on db-node-3", "source": "inventory-db"}'
```

```jsonc
{
  "label": "Resource Usage",
  "confidence": 0.83,
  "route": "ml",                     // regex | ml | llm | fallback | skipped
  "escalation_reasons": [],          // low_confidence | unknown_source | other_label
  "fallback_reason": null,           // e.g. llm_disabled, llm_budget_exceeded, llm_circuit_open
  "rule_id": null,
  "ml_label": "Resource Usage",
  "ml_confidence": 0.83,
  "llm_provider": null,
  "llm_reason": null,
  "llm_cached": false,
  "model_version": "v1",
  "latency_ms": 14.2
}
```

*(Values are illustrative.)*

**Batch** returns the results plus a summary (counts per route, label and
escalation/fallback reason) and the request's LLM usage (`calls`, `cache_hits`,
`budget_skipped`, `deadline_skipped`, `circuit_rejected`):

```bash
curl -s localhost:8000/api/v1/classify/batch -H 'Content-Type: application/json' -d '{
  "logs": [
    {"message": "User alice logged in from 10.2.3.4", "source": "auth-service"},
    {"message": "Rolled out payments v2.14.0 to 12/12 pods", "source": "ci-runner"}
  ]}'
```

**CSV upload** needs a `log_message` column and accepts an optional `source` column. It
returns the same rows with classification columns appended. LLM usage is reported in
`X-LLM-*` response headers.

```bash
curl -s -F file=@logs.csv 'localhost:8000/api/v1/classify/csv' -o classified.csv
curl -s -F file=@logs.csv 'localhost:8000/api/v1/classify/csv?format=json'
```

Errors share one shape, `{"error": {"code", "message", "request_id", "details"}}`:
`422` validation, `413` size limits, `400` malformed CSV, `415` not a CSV,
`503` model not ready or overloaded (with `Retry-After`). LLM failures never surface as
errors; they become fallback results.

---

## Deployment with Docker

The image contains the API, the configuration and the embedding model weights, so it
never downloads anything at runtime. It runs as a non-root user and its health check
uses `/health/ready`. **The trained model bundle is not baked in**: it is mounted from
`./models`, so a new model does not require a new image.

```bash
python -m training.train          # once, on the host: writes models/v1/
docker compose up --build         # http://localhost:8000
```

Expected layout of the mounted directory (selected by `artifacts.active_version` or
`LOGCLF_MODEL_VERSION`):

```
models/
└── v1/
    ├── classifier.joblib     # fitted classifier
    ├── metadata.json         # labels, embedder, preprocessing, threshold recommendation, hashes
    ├── label_mapping.json
    └── metrics.json, evaluation/, ...
```

The service runs as uid/gid `10001` and only reads the bundle, so on a Linux host
the files must be readable by others (the default with `umask 022`; otherwise
`chmod -R a+rX models`). Docker Desktop on Windows and macOS needs nothing.

Without a model the container still starts: `/health` returns `503` with
`"status": "unavailable"` and the reason, and the container reports *unhealthy* until a
model is mounted and the service restarted.

**With a local LLM.** The `ollama` profile starts Ollama in a container and pulls the
model on first start:

```bash
LOGCLF_LLM_PROVIDER=ollama docker compose --profile ollama up --build
```

To use Ollama running on the host instead, set
`OLLAMA_COMPOSE_URL=http://host.docker.internal:11434/v1` and leave the profile off.

**Without Compose:**

```bash
docker build -t logclf .
docker run -p 8000:8000 -v "$PWD/models:/app/models:ro" --env-file .env logclf
```

Run **one process per container**. The cache, circuit breaker and inference pool are
per-process state, so scale out by running more containers.

---

## Configuration

Two layers, on purpose:

| Layer | Holds | Files |
|---|---|---|
| **YAML** (versioned with the code) | behaviour: rules, thresholds, providers, limits | [configs/app.yaml](configs/app.yaml), [llm.yaml](configs/llm.yaml), [model.yaml](configs/model.yaml), [regex_rules.yaml](configs/regex_rules.yaml), [sources.yaml](configs/sources.yaml), [prompts/](configs/prompts/) |
| **Environment** (`LOGCLF_*`, `.env`) | the deployment: paths, logging, secrets, a few overrides | [.env.example](.env.example) |

Common overrides: `LOGCLF_CONFIDENCE_THRESHOLD`, `LOGCLF_MODEL_VERSION`,
`LOGCLF_LLM_ENABLED`, `LOGCLF_LLM_PROVIDER`, `LOGCLF_LOG_JSON`. Configuration is
validated at startup, and invalid configuration stops the service before it serves.

---

## Training and evaluation

```bash
python -m training.train                          # dataset + model + threshold + reports
python -m evaluation.evaluate                     # end-to-end on the test split, LLM disabled
python -m evaluation.evaluate --with-llm --max-llm-calls 200   # through the configured provider
python -m evaluation.route_analysis               # route shares and accuracy per route
python -m evaluation.threshold_sweep              # recompute the threshold recommendation
```

- **Data.** [training/generate_dataset.py](training/generate_dataset.py) generates 6,600
  synthetic logs (600 per label) from 390 templates in 130 *families*, with a fixed seed.
  The train/test split is **by family**: 32 families are held out completely, so the test
  set measures generalisation to event types the model has never seen, not memorisation
  of templates.
- **Model bundle.** Training writes `models/<version>/` with the classifier, metadata
  (data hashes, preprocessing, embedder, recommended threshold) and evaluation reports,
  then reloads it through the inference loader to check that predictions are identical.
- **Reports.** Plots and JSON for this README are copied to [docs/](docs/). The weekly
  [slow-tests workflow](.github/workflows/slow-tests.yml) retrains from scratch and checks
  that the metrics reproduce.

---

## Baseline results

> **Baseline snapshot, not final results** (model `v1`, logistic regression, test split
> of 1,620 logs from unseen template families, LLM disabled). These numbers will change
> as the classifier improves and live-LLM evaluations are added. The source of truth is
> [docs/results/](docs/results/).

**Classifier (ML stage)**

| Metric | Value |
|---|---|
| Accuracy | 0.609 |
| Macro F1 | 0.606 |
| Train accuracy | 0.979 |

The gap between train and test accuracy shows the main weakness: the model does not
generalise well to unseen event families. The weakest labels are
`Configuration Change` (F1 0.30), `System Notification` (0.38), `Warning` (0.40) and
`Other` (0.46). The most frequent confusion is `Configuration Change` ↔ `Warning`.

<p>
  <img src="docs/images/per_label_f1.png" width="48%" alt="Per-label F1">
  <img src="docs/images/confusion_matrix.png" width="48%" alt="Confusion matrix">
</p>

**Routing** at the recommended threshold of 0.70:

| Route | Share of logs | Accuracy |
|---|---|---|
| regex | 5.3% | 1.000 |
| ml | 12.0% | 0.959 |
| escalated (LLM; fallback in this run) | 82.7% | 0.320 with the fallback |

The routing works as designed: the logs that regex and the ML stage keep are classified
at 96–100% accuracy, and the uncertain ones are escalated. But because the
classifier is unsure about most unseen event types, **83% of traffic would go to the
LLM**. Raising the share handled by the ML stage is the top priority.

<img src="docs/results/threshold_sweep.png" width="60%" alt="Threshold sweep: ML-route accuracy vs LLM call rate">

**End to end without an LLM**: accuracy 0.433, macro F1 0.463 (escalations that the
fallback cannot label confidently become `Unclassified`, which counts as wrong).
Throughput in the offline evaluation: about 190 logs/s on CPU.

---

## Project layout

```
src/logclf/
  api/          FastAPI app, routes, schemas, errors, middleware, service runtime
  inference/    pipeline, regex engine, embedder, classifier, decision policy, executor
  llm/          provider client, prompt, parser, cache, circuit breaker, factory
  config/       YAML loader, typed schemas, environment settings
  core/         labels, domain models, exceptions, structured logging
training/       synthetic data generation and training
evaluation/     metrics, end-to-end evaluation, route analysis, threshold sweep, plots
configs/        behaviour configuration and LLM prompts
tests/          unit and integration tests (fakes for the embedder and the LLM)
tools/          cross-platform task runner, CI summary
docs/           result plots and JSON shown in this README
```

---

## Development

```bash
python -m tools.dev hooks      # pre-commit: ruff, mypy, hygiene checks on each commit
python -m tools.dev verify     # everything CI checks: ruff, mypy --strict, tests, coverage gate
```

| Command (`make <task>` works too) | Purpose |
|---|---|
| `python -m tools.dev format` | auto-format and fix lint |
| `python -m tools.dev lint` / `typecheck` | ruff / mypy --strict |
| `python -m tools.dev test` | fast suite, no network; writes `reports/junit.xml`, `reports/coverage.xml` |
| `python -m tools.dev test-slow` | tests with the real all-MiniLM-L6-v2 model |
| `python -m tools.dev verify` | everything the fast CI pipeline checks, plus a summary |

**Continuous integration**

- **CI** runs on every push and pull request: ruff, mypy --strict, the test suite on
  Python 3.10 and 3.11 with a coverage gate (≥ 93.4%), and a Docker build with a smoke
  test of the container.
- **Slow tests** run on demand, weekly, or with the `run-slow-tests` PR label. They
  retrain the model from scratch with the real embedder, evaluate it, and check that the
  metrics reproduce [docs/results/metrics.json](docs/results/metrics.json).

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow, quality gates and test
conventions.

---

## Roadmap

1. **Portfolio readiness**: README, license, Docker image and Compose, container check
   in CI. *(this release)*
2. **Live-LLM evaluation**: run the full pipeline with Groq and Ollama, and publish
   accuracy, latency and cost per route.
3. **Classifier quality**: more varied synthetic data for the weak labels, clearer
   boundaries between overlapping labels, XGBoost and embedding improvements. The goal is
   a much larger share of traffic handled by the ML stage.
4. **Demo UI**: paste logs or upload a CSV and see the route and reasons for each result.

## License

[MIT](LICENSE)
