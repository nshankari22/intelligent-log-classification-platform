"""Render a Markdown test summary from JUnit XML and Cobertura coverage XML.

Used by CI (appended to ``$GITHUB_STEP_SUMMARY`` and uploaded as an artifact)
and by ``python -m tools.dev verify`` locally, so both show the same report.

Usage::

    python -m tools.ci_summary --junit reports/junit.xml --coverage reports/coverage.xml
    python -m tools.ci_summary --junit reports/junit.xml --output reports/summary.md
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import xml.etree.ElementTree as ET  # parses reports written by our own tooling
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


@dataclass(frozen=True)
class Failure:
    test: str
    kind: str  # failure | error
    message: str


@dataclass
class TestTotals:
    tests: int = 0
    failures: int = 0
    errors: int = 0
    skipped: int = 0
    seconds: float = 0.0
    failed: list[Failure] = field(default_factory=list)
    slowest: list[tuple[float, str]] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return self.tests - self.failures - self.errors - self.skipped

    @property
    def ok(self) -> bool:
        return self.failures == 0 and self.errors == 0


@dataclass(frozen=True)
class Coverage:
    percent: float  # lines + branches, the number coverage.py reports and gates on
    line_percent: float
    branch_percent: float | None
    packages: list[tuple[str, float]]


def read_junit(paths: Sequence[Path], slowest: int = 5) -> TestTotals:
    totals = TestTotals()
    timings: list[tuple[float, str]] = []
    for path in paths:
        root = ET.parse(path).getroot()  # noqa: S314 - trusted, locally generated file
        for case in root.iter("testcase"):
            totals.tests += 1
            seconds = float(case.get("time") or 0.0)
            totals.seconds += seconds
            name = f"{case.get('classname', '')}::{case.get('name', '')}"
            timings.append((seconds, name))
            if case.find("skipped") is not None:
                totals.skipped += 1
            for kind in ("failure", "error"):
                node = case.find(kind)
                if node is not None:
                    if kind == "failure":
                        totals.failures += 1
                    else:
                        totals.errors += 1
                    message = (node.get("message") or "").strip().splitlines()
                    totals.failed.append(Failure(name, kind, message[0] if message else ""))
    totals.slowest = sorted(timings, reverse=True)[:slowest]
    return totals


def read_coverage(path: Path) -> Coverage:
    root = ET.parse(path).getroot()  # noqa: S314 - trusted, locally generated file
    lines_valid = int(root.get("lines-valid", 0))
    lines_covered = int(root.get("lines-covered", 0))
    branches_valid = int(root.get("branches-valid", 0))
    branches_covered = int(root.get("branches-covered", 0))
    total = lines_valid + branches_valid
    percent = 100.0 * (lines_covered + branches_covered) / total if total else 100.0
    packages = _by_directory(root, base=path.parent)
    return Coverage(
        percent=percent,
        line_percent=100.0 * lines_covered / lines_valid if lines_valid else 100.0,
        branch_percent=100.0 * branches_covered / branches_valid if branches_valid else None,
        packages=packages,
    )


def _by_directory(root: ET.Element, base: Path) -> list[tuple[str, float]]:
    """Line coverage per source directory.

    With several source roots, Cobertura package names are ambiguous ("." can be
    training/, evaluation/ and tools/ at once), so files are resolved against the
    <source> roots and grouped by their real directory.
    """
    sources = [Path(s.text or "") for s in root.iter("source")]
    totals: dict[str, list[int]] = {}
    for cls in root.iter("class"):
        filename = Path(cls.get("filename") or "")
        directory = _resolve(filename, sources, base).parent.as_posix()
        lines = cls.findall("./lines/line")
        bucket = totals.setdefault(directory, [0, 0])
        bucket[0] += len(lines)
        bucket[1] += sum(1 for line in lines if int(line.get("hits", 0)) > 0)
    return [
        (directory, 100.0 * covered / valid if valid else 100.0)
        for directory, (valid, covered) in totals.items()
    ]


def _resolve(filename: Path, sources: Sequence[Path], base: Path) -> Path:
    for source in sources:
        for anchor in (Path(), base, base.parent):
            if (anchor / source / filename).is_file():
                return source / filename
    return filename


def coverage_gate(pyproject: Path = PYPROJECT) -> float | None:
    """``[tool.coverage.report] fail_under`` (regex: tomllib needs Python 3.11)."""
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"^fail_under\s*=\s*([0-9.]+)", text, flags=re.MULTILINE)
    return float(match.group(1)) if match else None


def render(
    tests: TestTotals | None,
    coverage: Coverage | None,
    *,
    title: str = "Test summary",
    gate: float | None = None,
) -> str:
    out = [f"## {title}", ""]
    if tests is not None:
        status = "✅ passed" if tests.ok else "❌ failed"
        out += [
            f"**Tests {status}** - {tests.passed} passed, {tests.failures} failed, "
            f"{tests.errors} errors, {tests.skipped} skipped "
            f"({tests.tests} total, {tests.seconds:.1f} s in tests)",
            "",
        ]
        if tests.failed:
            out += ["| Failed test | Kind | Message |", "|---|---|---|"]
            out += [f"| `{f.test}` | {f.kind} | {_cell(f.message)} |" for f in tests.failed[:50]]
            out.append("")
        if tests.slowest:
            out += ["<details><summary>Slowest tests</summary>", ""]
            out += ["| Seconds | Test |", "|---:|---|"]
            out += [f"| {s:.2f} | `{name}` |" for s, name in tests.slowest]
            out += ["", "</details>", ""]
    if coverage is not None:
        verdict = ""
        if gate is not None:
            verdict = (
                f" (gate {gate:.2f}%: ✅)"
                if coverage.percent >= gate
                else f" (gate {gate:.2f}%: ❌)"
            )
        branch = (
            f", branches {coverage.branch_percent:.2f}%"
            if coverage.branch_percent is not None
            else ""
        )
        out += [
            f"**Coverage {coverage.percent:.2f}%**{verdict} - lines "
            f"{coverage.line_percent:.2f}%{branch}",
            "",
        ]
        if coverage.packages:
            out += ["<details><summary>Line coverage by directory</summary>", ""]
            out += ["| Directory | Lines |", "|---|---:|"]
            out += [f"| `{name}` | {pct:.1f}% |" for name, pct in sorted(coverage.packages)]
            out += ["", "</details>", ""]
    return "\n".join(out).rstrip() + "\n"


def _cell(text: str, limit: int = 160) -> str:
    text = text.replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--junit", type=Path, action="append", default=[], help="JUnit XML")
    parser.add_argument("--coverage", type=Path, help="Cobertura XML (coverage xml)")
    parser.add_argument("--title", default="Test summary")
    parser.add_argument("--output", type=Path, help="append to this file instead of stdout")
    args = parser.parse_args(argv)

    junit = [p for p in args.junit if p.is_file()]
    tests = read_junit(junit) if junit else None
    coverage = read_coverage(args.coverage) if args.coverage and args.coverage.is_file() else None
    text = render(tests, coverage, title=args.title, gate=coverage_gate())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(text)
    else:
        if isinstance(sys.stdout, io.TextIOWrapper):  # Windows consoles: avoid cp1252 errors
            sys.stdout.reconfigure(errors="replace")
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
