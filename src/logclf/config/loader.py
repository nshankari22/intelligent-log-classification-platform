"""Load, override and validate all configuration into one immutable object.

Flow::

    Settings (env / .env) ──┐
                            ├─► raw YAML dicts ─► apply env overrides ─► validate ─► PlatformConfig
    configs/*.yaml ─────────┘                                                ▲
    configs/prompts/*.txt ───────────────────────────────────────────────────┘

Overrides are merged into the raw data *before* validation, so an override is
checked exactly like a YAML value (e.g. ``LOGCLF_LLM_PROVIDER=typo`` fails fast).
Any problem raises :class:`~logclf.core.exceptions.ConfigError` naming the file.
"""

from __future__ import annotations

import string
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from logclf.config.schemas import (
    AppConfig,
    LLMConfig,
    ModelConfig,
    PromptTemplates,
    RegexRulesConfig,
    SourcesConfig,
)
from logclf.config.settings import Settings, load_settings
from logclf.core.exceptions import ConfigError

APP_FILE = "app.yaml"
REGEX_FILE = "regex_rules.yaml"
MODEL_FILE = "model.yaml"
LLM_FILE = "llm.yaml"
SOURCES_FILE = "sources.yaml"

#: Placeholders the user prompt template may use (string.Template syntax: $name).
PROMPT_PLACEHOLDERS = frozenset({"labels", "label_descriptions", "source", "message"})
REQUIRED_PROMPT_PLACEHOLDERS = frozenset({"message"})

_SchemaT = TypeVar("_SchemaT", bound=BaseModel)


class PlatformConfig(BaseModel):
    """Everything the application needs, validated and frozen."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    settings: Settings
    config_dir: Path
    app: AppConfig
    regex: RegexRulesConfig
    model: ModelConfig
    llm: LLMConfig
    sources: SourcesConfig
    prompts: PromptTemplates

    @property
    def model_dir(self) -> Path:
        """Directory of the active model version."""
        return self.settings.models_dir / self.model.artifacts.active_version


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------
def load_config(settings: Settings | None = None) -> PlatformConfig:
    """Read every config file, apply environment overrides and validate."""
    settings = settings if settings is not None else load_settings()
    config_dir = settings.config_dir
    if not config_dir.is_dir():
        raise ConfigError(
            f"Config directory not found: {config_dir.resolve()} "
            "(set LOGCLF_CONFIG_DIR or run from the project root)"
        )

    raw_app = _read_yaml(config_dir / APP_FILE)
    raw_model = _read_yaml(config_dir / MODEL_FILE)
    raw_llm = _read_yaml(config_dir / LLM_FILE)
    _apply_overrides(settings, raw_app, raw_model, raw_llm)

    app = _validate(AppConfig, raw_app, config_dir / APP_FILE)
    model = _validate(ModelConfig, raw_model, config_dir / MODEL_FILE)
    llm = _validate(LLMConfig, raw_llm, config_dir / LLM_FILE)
    regex = _validate(
        RegexRulesConfig, _read_yaml(config_dir / REGEX_FILE), config_dir / REGEX_FILE
    )
    sources = _validate(
        SourcesConfig, _read_yaml(config_dir / SOURCES_FILE), config_dir / SOURCES_FILE
    )
    prompts = PromptTemplates(
        system=_read_prompt(config_dir, llm.prompt.system_prompt_file, check_placeholders=False),
        user=_read_prompt(config_dir, llm.prompt.user_prompt_file, check_placeholders=True),
    )

    return PlatformConfig(
        settings=settings,
        config_dir=config_dir,
        app=app,
        regex=regex,
        model=model,
        llm=llm,
        sources=sources,
        prompts=prompts,
    )


@lru_cache(maxsize=1)
def get_config() -> PlatformConfig:
    """Process-wide cached configuration (used by the API). Tests use ``load_config``."""
    return load_config()


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def _validate(schema: type[_SchemaT], data: dict[str, Any], path: Path) -> _SchemaT:
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ConfigError(f"{path}: {problems}") from exc


def _apply_overrides(
    settings: Settings,
    raw_app: dict[str, Any],
    raw_model: dict[str, Any],
    raw_llm: dict[str, Any],
) -> None:
    """Merge explicit LOGCLF_* overrides into the raw YAML data (in place)."""
    if settings.confidence_threshold is not None:
        raw_app.setdefault("decision", {})["confidence_threshold"] = settings.confidence_threshold
    if settings.model_version is not None:
        raw_model.setdefault("artifacts", {})["active_version"] = settings.model_version
    if settings.llm_enabled is not None:
        raw_llm["enabled"] = settings.llm_enabled
    if settings.llm_provider is not None:
        raw_llm["active_provider"] = settings.llm_provider


def _read_prompt(config_dir: Path, relative: Path, *, check_placeholders: bool) -> str:
    base = config_dir.resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ConfigError(f"Prompt file must be inside the config dir: {relative}")
    if not path.is_file():
        raise ConfigError(f"Prompt file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ConfigError(f"Prompt file is empty: {path}")

    if check_placeholders:
        used = _template_placeholders(text, path)
        unknown = used - PROMPT_PLACEHOLDERS
        if unknown:
            raise ConfigError(
                f"{path}: unknown placeholders {sorted(unknown)}; "
                f"allowed: {sorted(PROMPT_PLACEHOLDERS)}"
            )
        missing = REQUIRED_PROMPT_PLACEHOLDERS - used
        if missing:
            raise ConfigError(f"{path}: missing required placeholders {sorted(missing)}")
    return text


def _template_placeholders(text: str, path: Path) -> set[str]:
    names: set[str] = set()
    for match in string.Template.pattern.finditer(text):
        if match.group("invalid") is not None:
            line = text.count("\n", 0, match.start()) + 1
            raise ConfigError(f"{path}:{line}: invalid '$' usage (write $$ for a literal $)")
        name = match.group("named") or match.group("braced")
        if name:
            names.add(name)
    return names


# Exposed for tests and tooling.
__all__ = [
    "PROMPT_PLACEHOLDERS",
    "PlatformConfig",
    "get_config",
    "load_config",
]
