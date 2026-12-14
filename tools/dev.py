"""Cross-platform task runner: the same commands locally (Windows/macOS/Linux) and in CI.

Usage::

    python -m tools.dev install       # runtime + dev deps (CPU-only torch), editable package
    python -m tools.dev hooks         # install the pre-commit git hooks
    python -m tools.dev format        # ruff format + ruff --fix
    python -m tools.dev lint          # ruff format --check + ruff check
    python -m tools.dev typecheck     # mypy (strict)
    python -m tools.dev test [-- ARGS]  # fast suite + coverage gate + junit/coverage XML
    python -m tools.dev test-slow     # real all-MiniLM-L6-v2 tests (needs models/<version>)
    python -m tools.dev verify        # everything CI's fast pipeline checks, then a summary
    python -m tools.dev clean         # remove caches and reports

``make <task>`` is an alias for the same commands where ``make`` exists.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
JUNIT = REPORTS / "junit.xml"
COVERAGE_XML = REPORTS / "coverage.xml"
SUMMARY = REPORTS / "summary.md"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PY = sys.executable

#: Fast tests must never download models: fail loudly instead of silently going online.
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def run(cmd: Sequence[str], *, env: dict[str, str] | None = None) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    merged = {**os.environ, "PYTHONUTF8": "1", **(env or {})}
    return subprocess.call(list(cmd), cwd=ROOT, env=merged)  # noqa: S603 - fixed argv


# --------------------------------------------------------------------- tasks --
def install(_: list[str]) -> int:
    """Install CPU-only torch first (a CUDA build is ~2 GB and not needed), then the rest."""
    uv = shutil.which("uv")
    pip = [uv, "pip", "install", "--python", PY] if uv else [PY, "-m", "pip", "install"]
    if importlib.util.find_spec("torch") is None:
        code = run([*pip, "torch", "--index-url", TORCH_CPU_INDEX])
        if code:
            return code
    return run([*pip, "-e", ".[dev]"])


def hooks(_: list[str]) -> int:
    return run([PY, "-m", "pre_commit", "install", "--install-hooks"])


def fmt(_: list[str]) -> int:
    return run([PY, "-m", "ruff", "format", "."]) or run([PY, "-m", "ruff", "check", "--fix", "."])


def lint(_: list[str]) -> int:
    code = run([PY, "-m", "ruff", "format", "--check", "--diff", "."])
    return run([PY, "-m", "ruff", "check", "."]) or code


def typecheck(_: list[str]) -> int:
    return run([PY, "-m", "mypy"])


def test(extra: list[str]) -> int:
    """Fast suite, as CI runs it: coverage gate from pyproject, JUnit + Cobertura XML."""
    REPORTS.mkdir(exist_ok=True)
    return run(
        [
            PY,
            "-m",
            "pytest",
            "-m",
            "not slow",
            f"--junitxml={JUNIT}",
            "--cov",
            "--cov-report=term",
            f"--cov-report=xml:{COVERAGE_XML}",
            *extra,
        ],
        env=OFFLINE,
    )


def test_slow(extra: list[str]) -> int:
    REPORTS.mkdir(exist_ok=True)
    return run(
        [PY, "-m", "pytest", "-m", "slow", f"--junitxml={REPORTS / 'junit-slow.xml'}", *extra]
    )


def summary(_: list[str]) -> int:
    SUMMARY.unlink(missing_ok=True)
    code = run(
        [
            PY,
            "-m",
            "tools.ci_summary",
            "--junit",
            str(JUNIT),
            "--coverage",
            str(COVERAGE_XML),
            "--output",
            str(SUMMARY),
        ]
    )
    if not code and SUMMARY.is_file():
        print(SUMMARY.read_text(encoding="utf-8"))
    return code


def verify(extra: list[str], *, fail_fast: bool = False) -> int:
    """Run every quality gate (not stopping at the first failure) and report each."""
    steps: list[tuple[str, Callable[[list[str]], int]]] = [
        ("lint (ruff)", lint),
        ("type check (mypy)", typecheck),
        ("tests + coverage gate", test),
    ]
    results: list[tuple[str, int, float]] = []
    for name, step in steps:
        started = time.perf_counter()
        code = step(extra if step is test else [])
        results.append((name, code, time.perf_counter() - started))
        if code and fail_fast:
            break
    if JUNIT.is_file():
        summary([])
    print("\nQuality gates")
    for name, code, seconds in results:
        print(f"  {'PASS' if code == 0 else 'FAIL'}  {name:<24} {seconds:6.1f} s")
    failed = [name for name, code, _ in results if code]
    print("\nverify: " + ("all gates passed" if not failed else f"FAILED: {', '.join(failed)}"))
    return 1 if failed else 0


def clean(_: list[str]) -> int:
    for name in (".pytest_cache", ".mypy_cache", ".ruff_cache", "htmlcov", "reports"):
        shutil.rmtree(ROOT / name, ignore_errors=True)
    for path in (ROOT / ".coverage", ROOT / "coverage.xml"):
        path.unlink(missing_ok=True)
    for cache in ROOT.rglob("__pycache__"):
        if ".venv" not in cache.parts:
            shutil.rmtree(cache, ignore_errors=True)
    print("cleaned")
    return 0


TASKS: dict[str, Callable[[list[str]], int]] = {
    "install": install,
    "hooks": hooks,
    "format": fmt,
    "lint": lint,
    "typecheck": typecheck,
    "test": test,
    "test-slow": test_slow,
    "summary": summary,
    "verify": verify,
    "clean": clean,
}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # Windows consoles default to cp1252
            stream.reconfigure(errors="replace")
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        index = argv.index("--")
        argv, extra = argv[:index], argv[index + 1 :]
    parser = argparse.ArgumentParser(prog="python -m tools.dev", description=__doc__)
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument("--fail-fast", action="store_true", help="verify: stop at first failure")
    args = parser.parse_args(argv)
    if args.task == "verify":
        return verify(extra, fail_fast=args.fail_fast)
    return TASKS[args.task](extra)


if __name__ == "__main__":
    raise SystemExit(main())
