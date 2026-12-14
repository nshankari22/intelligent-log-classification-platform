# Thin aliases for the cross-platform task runner (tools/dev.py), which also works
# where make is not installed (e.g. Windows): python -m tools.dev <task>
PYTHON ?= python
DEV := $(PYTHON) -m tools.dev

.DEFAULT_GOAL := help
.PHONY: help install hooks format lint typecheck test test-slow summary verify clean

help:  ## list tasks
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-11s %s\\n", $$1, $$2}'

install:  ## runtime + dev dependencies (CPU-only torch), editable package
	$(DEV) install
hooks:  ## install pre-commit git hooks
	$(DEV) hooks
format:  ## ruff format + autofix
	$(DEV) format
lint:  ## ruff format --check + ruff check
	$(DEV) lint
typecheck:  ## mypy --strict
	$(DEV) typecheck
test:  ## fast tests + coverage gate (reports/junit.xml, reports/coverage.xml)
	$(DEV) test
test-slow:  ## real all-MiniLM-L6-v2 tests (needs a trained model)
	$(DEV) test-slow
summary:  ## markdown summary of the last test run
	$(DEV) summary
verify:  ## every gate the fast CI pipeline runs
	$(DEV) verify
clean:  ## remove caches and reports
	$(DEV) clean
