from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from logclf.config import PlatformConfig, Settings, load_config
from logclf.config.schemas import ClassifierConfig, DecisionConfig, SourcesConfig
from logclf.core.exceptions import ConfigError
from logclf.core.labels import TARGET_LABELS, Label

EditYaml = Callable[[str, Callable[[dict[str, Any]], None]], None]
MakeSettings = Callable[..., Settings]


# -----------------------------------------------------------------------------
# The shipped configuration
# -----------------------------------------------------------------------------
def test_shipped_configs_load(platform_config: PlatformConfig) -> None:
    cfg = platform_config
    assert cfg.model.embedder.name == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg.model.classifier.type == "logistic_regression"
    assert cfg.llm.active_provider in cfg.llm.providers
    assert {"groq", "openai", "ollama", "custom"} <= set(cfg.llm.providers)
    assert cfg.app.decision.confidence_threshold == "auto"  # model recommendation
    assert cfg.app.decision.is_auto
    assert 0.0 < cfg.app.decision.auto_fallback_threshold < 1.0
    assert cfg.model.threshold_selection.grid()[0] == cfg.model.threshold_selection.grid_min
    assert cfg.regex.rules, "expected at least one regex rule"
    assert "$message" in cfg.prompts.user
    assert cfg.prompts.system.strip()


def test_every_target_label_has_at_least_one_regex_rule(platform_config: PlatformConfig) -> None:
    covered = {rule.label for rule in platform_config.regex.rules}
    assert covered == set(TARGET_LABELS)


def test_every_regex_rule_documents_examples(platform_config: PlatformConfig) -> None:
    undocumented = [rule.id for rule in platform_config.regex.rules if not rule.examples]
    assert not undocumented, f"rules without examples: {undocumented}"


def test_model_dir_combines_models_dir_and_version(
    make_settings: MakeSettings, tmp_path: Path
) -> None:
    cfg = load_config(make_settings(models_dir=tmp_path / "m"))
    assert cfg.model_dir == tmp_path / "m" / cfg.model.artifacts.active_version


def test_config_is_immutable(platform_config: PlatformConfig) -> None:
    with pytest.raises(ValueError, match="frozen"):
        platform_config.app.decision.confidence_threshold = 0.1  # type: ignore[misc]


# -----------------------------------------------------------------------------
# Environment overrides
# -----------------------------------------------------------------------------
def test_overrides_are_applied(make_settings: MakeSettings) -> None:
    cfg = load_config(
        make_settings(
            confidence_threshold=0.9,
            model_version="v7",
            llm_enabled=False,
            llm_provider="ollama",
        )
    )
    assert cfg.app.decision.confidence_threshold == 0.9
    assert cfg.model.artifacts.active_version == "v7"
    assert cfg.llm.enabled is False
    assert cfg.llm.active_provider == "ollama"
    assert cfg.llm.provider.requires_api_key is False


def test_unknown_provider_override_fails_fast(make_settings: MakeSettings) -> None:
    with pytest.raises(ConfigError, match=r"llm\.yaml.*active_provider 'nope'"):
        load_config(make_settings(llm_provider="nope"))


# -----------------------------------------------------------------------------
# File-level errors
# -----------------------------------------------------------------------------
def test_missing_config_dir(make_settings: MakeSettings, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Config directory not found"):
        load_config(make_settings(config_dir=tmp_path / "nowhere"))


def test_missing_file(make_settings: MakeSettings, config_dir: Path) -> None:
    (config_dir / "sources.yaml").unlink()
    with pytest.raises(ConfigError, match=r"Config file not found: .*sources\.yaml"):
        load_config(make_settings())


def test_invalid_yaml(make_settings: MakeSettings, config_dir: Path) -> None:
    (config_dir / "app.yaml").write_text("decision: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"app\.yaml: invalid YAML"):
        load_config(make_settings())


def test_top_level_must_be_mapping(make_settings: MakeSettings, config_dir: Path) -> None:
    (config_dir / "model.yaml").write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="top level must be a mapping"):
        load_config(make_settings())


def test_typo_in_key_is_rejected(make_settings: MakeSettings, edit_yaml: EditYaml) -> None:
    edit_yaml("app.yaml", lambda d: d["decision"].update(confidense_threshold=0.5))
    with pytest.raises(ConfigError, match=r"app\.yaml: decision\.confidense_threshold"):
        load_config(make_settings())


@pytest.mark.parametrize("value", [-0.1, 1.5])
def test_threshold_out_of_range(
    make_settings: MakeSettings, edit_yaml: EditYaml, value: float
) -> None:
    edit_yaml("app.yaml", lambda d: d["decision"].update(confidence_threshold=value))
    with pytest.raises(ConfigError, match="confidence_threshold"):
        load_config(make_settings())


# -----------------------------------------------------------------------------
# Regex rules
# -----------------------------------------------------------------------------
def _rule(**overrides: Any) -> dict[str, Any]:
    rule: dict[str, Any] = {
        "id": "test-rule",
        "label": "Warning",
        "pattern": r"^disk nearly full\b",
        "examples": ["disk nearly full on node-1"],
    }
    rule.update(overrides)
    return rule


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        (_rule(pattern="([unclosed"), "invalid pattern"),
        (_rule(label="Other"), "must map to a target label"),
        (_rule(label="Unclassified"), "must map to a target label"),
        (_rule(label="Not A Label"), "label"),
        (_rule(examples=["something else"]), "does not match its examples"),
        (_rule(counter_examples=["disk nearly full again"]), "matches its counter_examples"),
        (_rule(id="Bad ID!"), "id"),
    ],
)
def test_invalid_rules_are_rejected(
    make_settings: MakeSettings, edit_yaml: EditYaml, rule: dict[str, Any], message: str
) -> None:
    edit_yaml("regex_rules.yaml", lambda d: d.update(rules=[rule]))
    with pytest.raises(ConfigError, match=re.escape("regex_rules.yaml")) as exc_info:
        load_config(make_settings())
    assert message in str(exc_info.value)


def test_duplicate_rule_ids(make_settings: MakeSettings, edit_yaml: EditYaml) -> None:
    edit_yaml("regex_rules.yaml", lambda d: d.update(rules=[_rule(), _rule()]))
    with pytest.raises(ConfigError, match="duplicate rule ids"):
        load_config(make_settings())


def test_shadowed_example_with_different_label(
    make_settings: MakeSettings, edit_yaml: EditYaml
) -> None:
    greedy = _rule(id="greedy", label="Critical Error", pattern="disk", examples=["disk"])
    later = _rule(id="later")
    edit_yaml("regex_rules.yaml", lambda d: d.update(rules=[greedy, later]))
    with pytest.raises(ConfigError, match=r"'greedy' .* shadows example"):
        load_config(make_settings())


def test_disabled_rule_does_not_shadow(make_settings: MakeSettings, edit_yaml: EditYaml) -> None:
    greedy = _rule(
        id="greedy", label="Critical Error", pattern="disk", examples=["disk"], enabled=False
    )
    edit_yaml("regex_rules.yaml", lambda d: d.update(rules=[greedy, _rule(id="later")]))
    assert len(load_config(make_settings()).regex.rules) == 2


def test_case_sensitivity_flag(make_settings: MakeSettings, edit_yaml: EditYaml) -> None:
    strict = _rule(
        ignore_case=False, examples=["disk nearly full"], counter_examples=["DISK NEARLY FULL"]
    )
    edit_yaml("regex_rules.yaml", lambda d: d.update(rules=[strict]))
    (rule,) = load_config(make_settings()).regex.rules
    assert rule.compile().search("DISK NEARLY FULL") is None


# -----------------------------------------------------------------------------
# Decision / model / llm / sources schemas
# -----------------------------------------------------------------------------
def test_per_label_threshold_lookup() -> None:
    decision = DecisionConfig(
        confidence_threshold=0.6, per_label_thresholds={Label.CRITICAL_ERROR: 0.85}
    )
    assert decision.threshold_for(Label.CRITICAL_ERROR) == 0.85
    assert decision.threshold_for(Label.WARNING) == 0.6


def test_per_label_threshold_rejects_non_target_labels(
    make_settings: MakeSettings, edit_yaml: EditYaml
) -> None:
    edit_yaml("app.yaml", lambda d: d["decision"].update(per_label_thresholds={"Other": 0.5}))
    with pytest.raises(ConfigError, match="only allowed for target labels"):
        load_config(make_settings())


def test_classifier_params_follow_selected_type() -> None:
    cfg = ClassifierConfig(type="xgboost", logistic_regression={"C": 1}, xgboost={"max_depth": 3})
    assert cfg.params == {"max_depth": 3}


def test_unsafe_model_version_in_yaml(make_settings: MakeSettings, edit_yaml: EditYaml) -> None:
    edit_yaml("model.yaml", lambda d: d["artifacts"].update(active_version="../outside"))
    with pytest.raises(ConfigError, match=r"model\.yaml: artifacts\.active_version"):
        load_config(make_settings())


def test_provider_requiring_key_needs_key_env(
    make_settings: MakeSettings, edit_yaml: EditYaml
) -> None:
    edit_yaml("llm.yaml", lambda d: d["providers"]["groq"].pop("api_key_env"))
    with pytest.raises(ConfigError, match="api_key_env is not set"):
        load_config(make_settings())


def test_retry_backoff_must_be_ordered(make_settings: MakeSettings, edit_yaml: EditYaml) -> None:
    edit_yaml(
        "llm.yaml",
        lambda d: d["retry"].update(initial_backoff_seconds=5, max_backoff_seconds=1),
    )
    with pytest.raises(ConfigError, match="max_backoff_seconds"):
        load_config(make_settings())


@pytest.mark.parametrize(
    ("case_sensitive", "source", "known"),
    [
        (False, "API-Gateway", True),
        (False, "  api-gateway ", True),
        (True, "API-Gateway", False),
        (True, "api-gateway", True),
        (False, "mystery-service", False),
        (False, "", False),
        (False, None, False),
    ],
)
def test_source_matching(case_sensitive: bool, source: str | None, known: bool) -> None:
    sources = SourcesConfig(case_sensitive=case_sensitive, known_sources=("api-gateway",))
    assert sources.is_known(source) is known


# -----------------------------------------------------------------------------
# Prompt templates
# -----------------------------------------------------------------------------
def test_prompt_with_unknown_placeholder(make_settings: MakeSettings, config_dir: Path) -> None:
    (config_dir / "prompts" / "classify_log.txt").write_text("$message $secret", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"unknown placeholders \['secret'\]"):
        load_config(make_settings())


def test_prompt_without_message_placeholder(make_settings: MakeSettings, config_dir: Path) -> None:
    (config_dir / "prompts" / "classify_log.txt").write_text("Classify: $source", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing required placeholders"):
        load_config(make_settings())


def test_prompt_with_invalid_dollar(make_settings: MakeSettings, config_dir: Path) -> None:
    (config_dir / "prompts" / "classify_log.txt").write_text("$message costs $5", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"classify_log\.txt:1: invalid '\$' usage"):
        load_config(make_settings())


def test_prompt_path_must_stay_inside_config_dir(
    make_settings: MakeSettings, edit_yaml: EditYaml
) -> None:
    edit_yaml("llm.yaml", lambda d: d["prompt"].update(user_prompt_file="../../secrets.txt"))
    with pytest.raises(ConfigError, match="must be inside the config dir"):
        load_config(make_settings())


def test_empty_prompt_file(make_settings: MakeSettings, config_dir: Path) -> None:
    (config_dir / "prompts" / "system.txt").write_text("   \n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Prompt file is empty"):
        load_config(make_settings())
