"""Stage 1: deterministic regex rules.

Rules come from ``configs/regex_rules.yaml`` (already validated: patterns compile,
examples match, no cross-label shadowing). They are compiled once; matching is a
linear scan in file order and the first match wins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from logclf.config.schemas import RegexRule, RegexRulesConfig
from logclf.core.labels import Label


@dataclass(frozen=True, slots=True)
class RegexMatch:
    rule_id: str
    label: Label


@dataclass(frozen=True, slots=True)
class _CompiledRule:
    rule: RegexRule
    pattern: re.Pattern[str]
    sources: frozenset[str] | None  # casefolded; None = applies to every source


class RegexEngine:
    """First-match-wins rule engine."""

    def __init__(self, rules: RegexRulesConfig) -> None:
        self._rules: tuple[_CompiledRule, ...] = tuple(
            _CompiledRule(
                rule=rule,
                pattern=rule.compile(),
                sources=(
                    frozenset(s.strip().casefold() for s in rule.sources)
                    if rule.sources is not None
                    else None
                ),
            )
            for rule in rules.rules
            if rule.enabled
        )

    def __len__(self) -> int:
        return len(self._rules)

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(compiled.rule.id for compiled in self._rules)

    def match(self, message: str, source: str | None = None) -> RegexMatch | None:
        """Return the first rule matching ``message`` (and ``source``, if the rule is scoped)."""
        normalised_source = source.strip().casefold() if source else None
        for compiled in self._rules:
            if compiled.sources is not None and normalised_source not in compiled.sources:
                continue
            if compiled.pattern.search(message):
                return RegexMatch(rule_id=compiled.rule.id, label=compiled.rule.label)
        return None
