from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from logclf.config.settings import Environment, Settings, load_settings


def test_defaults() -> None:
    settings = Settings()
    assert settings.environment is Environment.DEVELOPMENT
    assert settings.log_level == "INFO"
    assert settings.config_dir == Path("configs")
    assert settings.confidence_threshold is None
    assert settings.llm_provider is None


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGCLF_LOG_LEVEL", "debug")
    monkeypatch.setenv("LOGCLF_CONFIDENCE_THRESHOLD", "0.8")
    monkeypatch.setenv("LOGCLF_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LOGCLF_LOG_JSON", "true")
    settings = Settings()
    assert settings.log_level == "DEBUG"
    assert settings.confidence_threshold == 0.8
    assert settings.llm_provider == "ollama"
    assert settings.log_json is True


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LOGCLF_CONFIDENCE_THRESHOLD", "1.5"),
        ("LOGCLF_LOG_LEVEL", "LOUD"),
        ("LOGCLF_MODEL_VERSION", "../../etc"),
        ("LOGCLF_ENVIRONMENT", "staging-ish"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_blank_optional_overrides_mean_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGCLF_LLM_PROVIDER", "   ")
    assert Settings().llm_provider is None


def test_load_settings_exports_env_file_without_overriding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROQ_API_KEY=from-file\nLOGCLF_LOG_LEVEL=WARNING\nLOGCLF_LLM_PROVIDER=openai\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LOGCLF_LLM_PROVIDER", "ollama")  # already set: must win

    settings = load_settings(env_file)

    assert os.environ["GROQ_API_KEY"] == "from-file"  # visible to the provider layer
    assert settings.log_level == "WARNING"
    assert settings.llm_provider == "ollama"


def test_load_settings_ignores_missing_or_disabled_env_file(tmp_path: Path) -> None:
    assert load_settings(tmp_path / "does-not-exist.env").log_level == "INFO"
    assert load_settings(None).log_level == "INFO"
