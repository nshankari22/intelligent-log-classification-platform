# Contributing

Thanks for helping improve the Hybrid Intelligent Log Classification Platform. This
guide covers the local setup, the checks every change must pass, and how to submit it.

## 1. Set up

Requirements: Python 3.10 or newer (CI tests 3.10 and 3.11; the container uses 3.11) and git.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
python -m tools.dev install      # CPU-only torch, runtime + dev dependencies, editable package
python -m tools.dev hooks        # pre-commit git hooks
```

`python -m tools.dev <task>` works everywhere. Where `make` exists, `make <task>` is
the same command (`make help` lists them).

To use the real model locally (the API or the slow tests), train it once. `models/`
and `data/` are generated, not committed:

```bash
python -m training.train          # regenerates the dataset (fixed seed) if missing
```

## 2. Develop

| Task | Command | What it does |
|---|---|---|
| Format | `python -m tools.dev format` | `ruff format` and safe `ruff --fix` |
| Lint | `python -m tools.dev lint` | format check and lint, exactly as in CI |
| Type check | `python -m tools.dev typecheck` | `mypy --strict` over `logclf`, `training`, `evaluation`, `tools` |
| Fast tests | `python -m tools.dev test` | unit and integration tests with fakes; coverage gate; `reports/junit.xml`, `reports/coverage.xml` |
| Slow tests | `python -m tools.dev test-slow` | real `all-MiniLM-L6-v2` and the trained bundle |
| **Everything CI checks** | **`python -m tools.dev verify`** | lint, types, tests and coverage gate, then a summary table |

Pass extra pytest arguments after `--`, for example `python -m tools.dev test -- -k executor -x`.

The pre-commit hooks run ruff (check and format), mypy and basic hygiene checks (line
endings, YAML/TOML syntax, large files, private keys) on each commit. To run them over
everything: `pre-commit run --all-files`.

## 3. Quality gates

A pull request can be merged only when the **CI passed** check is green:

| Gate | Rule |
|---|---|
| Ruff | `ruff format --check` and `ruff check` report nothing |
| Mypy | `mypy --strict` reports nothing |
| Tests | every fast test passes on Python 3.10 and 3.11 |
| Coverage | total line and branch coverage is at least `fail_under` in `pyproject.toml` |

Coverage gate: the baseline was 93.46% when CI was introduced. The gate only moves up.
If your change raises coverage, raise `fail_under` in the same pull request. Never
lower it to make a build pass; add tests instead.

ruff and mypy are pinned in `requirements-dev.txt`, and ruff in `.pre-commit-config.yaml`
too. Upgrade them in a dedicated pull request and fix any new findings there.

## 4. Writing tests

- **Fast tests must not touch the network or real models.** CI sets `HF_HUB_OFFLINE=1`,
  so any download fails. Use the fakes in `tests/fakes.py` (`FakeEmbedder`,
  `ScriptedClassifier`, `FakeLLM`) and mock HTTP transports for provider code.
- Mark tests that need the real model `@pytest.mark.slow`. They are deselected by
  default and run in the slow workflow.
- Mark multi-component tests `@pytest.mark.integration`.
- Tests never read your real environment: `LOGCLF_*` and provider API key variables
  are removed, and configs are copied to a temporary directory (`tests/conftest.py`).
- A bug fix comes with a test that fails without the fix.

## 5. Changing the model or thresholds

- A change to training, the dataset generator or the classifier settings needs a
  retrain (`python -m training.train --force --export-docs docs`). Commit the
  updated `docs/results` and `docs/images` so the slow workflow's reproducibility
  check compares against current numbers.
- `confidence_threshold: auto` uses the model's recommended threshold. Recompute it
  with `python -m evaluation.threshold_sweep --export docs/results`; use `--dry-run`
  to look without writing.
- Report the effect with `python -m evaluation.evaluate --export docs/results`.

## 6. CI pipelines

| Workflow | Runs on | Contents |
|---|---|---|
| `CI` (`.github/workflows/ci.yml`) | every push to `main` and every pull request | lint and type check job; test job on Python 3.10 and 3.11 with coverage gate; uploads `junit.xml`, `coverage.xml` and `summary.md`; aggregate **CI passed** check |
| `Slow tests (real model)` (`slow-tests.yml`) | manual dispatch, weekly, or a PR labelled `run-slow-tests` | regenerates the dataset, retrains v1, evaluates it, runs the slow tests, checks the metrics match `docs/results/metrics.json` (±0.02) |

Each run's summary page shows the test counts, failures, slowest tests and coverage
by directory. The XML reports are attached as artifacts.

## 7. Submitting

1. Branch from `main` (`feat/...`, `fix/...`, `docs/...`).
2. Keep each pull request to one concern. Update docs and configs alongside the code.
3. Run `python -m tools.dev verify` before pushing.
4. Describe what changed, why, and how you tested it. Add the `run-slow-tests`
   label if you touched embeddings, training, the model bundle format or thresholds.
5. Never commit secrets. `.env` is gitignored; `.env.example` documents the variables.

## Security

Please do not open public issues for vulnerabilities. Contact the maintainer privately
with a description and reproduction steps.
