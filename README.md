# Hybrid Intelligent Log Classification Platform

<!-- Replace OWNER/REPO with the GitHub repository path once it is pushed. -->
[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)
[![Slow tests](https://github.com/OWNER/REPO/actions/workflows/slow-tests.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/slow-tests.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![Coverage gate](https://img.shields.io/badge/coverage%20gate-%E2%89%A593.4%25-brightgreen)
![Typed](https://img.shields.io/badge/mypy-strict-blue)

Regex rules → Sentence-BERT embeddings with a classifier → confidence check → LLM
fallback for the ambiguous rest.

(The full README, covering architecture, results and deployment, comes in a later step.)

## Developer workflow

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m tools.dev install    # dependencies (CPU-only torch) + editable package
python -m tools.dev hooks      # pre-commit: ruff, mypy, hygiene checks on each commit
python -m training.train       # dataset (fixed seed) + model v1 with threshold recommendation

python -m tools.dev verify     # all CI gates locally: ruff, mypy, tests, coverage gate
```

| Command (`make <task>` works too) | Purpose |
|---|---|
| `python -m tools.dev format` | auto-format and fix lint |
| `python -m tools.dev lint` / `typecheck` | ruff / mypy --strict |
| `python -m tools.dev test` | fast suite, no network; writes `reports/junit.xml`, `reports/coverage.xml` |
| `python -m tools.dev test-slow` | tests with the real all-MiniLM-L6-v2 model |
| `python -m tools.dev verify` | everything the fast CI pipeline checks, plus a summary |

### Continuous integration

- **CI** runs on every push and pull request: ruff, mypy --strict, and the test suite
  on Python 3.10 and 3.11 with a coverage gate. It uploads `junit.xml`,
  `coverage.xml` and a Markdown summary as artifacts.
- **Slow tests** run on demand, weekly, or with the `run-slow-tests` PR label. They
  retrain the model from scratch with the real embedder, evaluate it, and check that
  the metrics reproduce `docs/results/metrics.json`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow, quality gates and test conventions.
