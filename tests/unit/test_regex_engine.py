from __future__ import annotations

from typing import Any

import pytest

from logclf.config import PlatformConfig
from logclf.config.schemas import RegexRulesConfig
from logclf.core.labels import Label
from logclf.inference.regex_engine import RegexEngine


def _rules(*rules: dict[str, Any]) -> RegexRulesConfig:
    return RegexRulesConfig.model_validate({"rules": list(rules)})


def _rule(rule_id: str, label: str, pattern: str, **extra: Any) -> dict[str, Any]:
    return {"id": rule_id, "label": label, "pattern": pattern, **extra}


def test_first_match_wins() -> None:
    engine = RegexEngine(
        _rules(
            _rule("first", "Warning", r"disk"),
            _rule("second", "Warning", r"disk full"),
        )
    )
    match = engine.match("disk full on node-1")
    assert match is not None
    assert match.rule_id == "first"


def test_no_match_returns_none() -> None:
    assert RegexEngine(_rules(_rule("r", "Warning", r"^disk"))).match("nothing here") is None


def test_disabled_rules_are_skipped() -> None:
    engine = RegexEngine(
        _rules(
            _rule("off", "Critical Error", r"disk", enabled=False),
            _rule("on", "Warning", r"disk"),
        )
    )
    assert len(engine) == 1
    assert engine.rule_ids == ("on",)
    match = engine.match("disk")
    assert match is not None
    assert match.label is Label.WARNING


def test_case_sensitivity_per_rule() -> None:
    engine = RegexEngine(
        _rules(
            _rule("strict", "API Activity", r"^GET ", ignore_case=False),
            _rule("loose", "Warning", r"retry"),
        )
    )
    assert engine.match("get /x") is None
    assert engine.match("GET /x") is not None
    assert engine.match("RETRY soon") is not None


@pytest.mark.parametrize(
    ("source", "matches"),
    [
        ("edge-firewall", True),
        ("EDGE-FIREWALL ", True),
        ("api-gateway", False),
        (None, False),
    ],
)
def test_source_scoped_rule(source: str | None, matches: bool) -> None:
    engine = RegexEngine(
        _rules(_rule("scoped", "Security Incident", r"blocked", sources=["edge-firewall"]))
    )
    assert (engine.match("IP blocked", source) is not None) is matches


def test_shipped_rules_match_their_own_examples(platform_config: PlatformConfig) -> None:
    engine = RegexEngine(platform_config.regex)
    for rule in platform_config.regex.rules:
        for example in rule.examples:
            match = engine.match(example, None)
            assert match is not None, example
            assert match.label is rule.label, (example, match.rule_id)
        for counter in rule.counter_examples:
            match = engine.match(counter, None)
            assert match is None or match.rule_id != rule.id, counter
