"""CI test summary: JUnit + Cobertura XML -> Markdown."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.ci_summary import coverage_gate, main, read_coverage, read_junit, render

JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="logclf" tests="4">
  <testcase classname="tests.unit.test_a" name="test_ok" time="0.5"/>
  <testcase classname="tests.unit.test_a" name="test_slow" time="2.25"/>
  <testcase classname="tests.unit.test_b" name="test_bad" time="0.1">
    <failure message="assert 1 == 2&#10;more detail">trace</failure>
  </testcase>
  <testcase classname="tests.unit.test_b" name="test_skip" time="0.0">
    <skipped message="no model"/>
  </testcase>
</testsuite></testsuites>
"""

COVERAGE = """<?xml version="1.0" ?>
<coverage line-rate="0.9" branch-rate="0.75" lines-valid="100" lines-covered="90"
          branches-valid="20" branches-covered="15">
  <sources><source>pkg_src</source><source>tools_src</source></sources>
  <packages>
    <package name=".">
      <classes>
        <class filename="main.py"><lines>
          <line number="1" hits="1"/><line number="2" hits="0"/>
        </lines></class>
        <class filename="cli.py"><lines><line number="1" hits="3"/></lines></class>
        <class filename="ghost.py"><lines><line number="1" hits="0"/></lines></class>
      </classes>
    </package>
  </packages>
</coverage>
"""


@pytest.fixture
def reports(tmp_path: Path) -> tuple[Path, Path]:
    # "." is ambiguous between the two source roots: resolve files on disk.
    for source, name in (("pkg_src", "main.py"), ("tools_src", "cli.py")):
        (tmp_path / source).mkdir()
        (tmp_path / source / name).write_text("", encoding="utf-8")
    junit, coverage = tmp_path / "junit.xml", tmp_path / "coverage.xml"
    junit.write_text(JUNIT, encoding="utf-8")
    coverage.write_text(COVERAGE, encoding="utf-8")
    return junit, coverage


def test_read_junit(reports: tuple[Path, Path]) -> None:
    totals = read_junit([reports[0]], slowest=2)
    assert (totals.tests, totals.passed, totals.failures, totals.skipped) == (4, 2, 1, 1)
    assert not totals.ok
    assert totals.seconds == pytest.approx(2.85)
    assert totals.failed[0].message == "assert 1 == 2"  # first line only
    assert totals.slowest[0] == (2.25, "tests.unit.test_a::test_slow")
    assert len(totals.slowest) == 2


def test_read_coverage_matches_coverage_py_total(reports: tuple[Path, Path]) -> None:
    cov = read_coverage(reports[1])
    assert cov.percent == pytest.approx(100 * 105 / 120)  # lines + branches, like coverage.py
    assert cov.line_percent == 90.0
    assert cov.branch_percent == 75.0
    assert sorted(cov.packages) == [(".", 0.0), ("pkg_src", 50.0), ("tools_src", 100.0)]


def test_render(reports: tuple[Path, Path]) -> None:
    text = render(read_junit([reports[0]]), read_coverage(reports[1]), title="T", gate=80.0)
    assert text.startswith("## T\n")
    assert "❌ failed" in text
    assert "`tests.unit.test_b::test_bad` | failure | assert 1 == 2" in text
    assert "**Coverage 87.50%** (gate 80.00%: ✅)" in text
    assert "gate 90.00%: ❌" in render(None, read_coverage(reports[1]), gate=90.0)


def test_render_escapes_table_cells(tmp_path: Path) -> None:
    junit = tmp_path / "j.xml"
    junit.write_text(
        '<testsuite><testcase classname="c" name="n"><error message="a|b"/></testcase></testsuite>',
        encoding="utf-8",
    )
    text = render(read_junit([junit]), None)
    assert "a\\|b" in text
    assert "1 errors" in text


def test_coverage_gate(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[tool.coverage.report]\nfail_under = 91.5\n", encoding="utf-8")
    assert coverage_gate(pyproject) == 91.5
    assert coverage_gate(tmp_path / "missing.toml") is None
    assert coverage_gate() is not None  # the repository's own gate


def test_main_appends_to_output(reports: tuple[Path, Path], tmp_path: Path) -> None:
    out = tmp_path / "out" / "summary.md"
    args = ["--junit", str(reports[0]), "--coverage", str(reports[1]), "--output", str(out)]
    assert main(args) == 0
    assert main(args) == 0
    assert out.read_text(encoding="utf-8").count("## Test summary") == 2


def test_main_tolerates_missing_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--junit", str(tmp_path / "nope.xml")]) == 0
    assert capsys.readouterr().out == "## Test summary\n"
