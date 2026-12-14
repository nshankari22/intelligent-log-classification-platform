"""Shared test fixtures.

Tests never read the developer's real environment: every ``LOGCLF_*`` and provider
key variable is removed, and configs are copied to a temporary directory so a test
can modify them freely.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import structlog
import yaml

from logclf.config import PlatformConfig, Settings, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_CONFIG_DIR = PROJECT_ROOT / "configs"

_ISOLATED_ENV_PREFIXES = ("LOGCLF_",)
_ISOLATED_ENV_NAMES = (
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "OLLAMA_BASE_URL",
    "CUSTOM_LLM_BASE_URL",
    "CUSTOM_LLM_API_KEY",
    "CUSTOM_LLM_MODEL",
    "VLLM_BASE_URL",
    "VLLM_MODEL",
    "VLLM_API_KEY",
)


@pytest.fixture(autouse=True, scope="session")
def _plain_tracebacks() -> None:
    """Tests that do not configure logging get structlog's dev defaults, which render
    exceptions with rich *including local variables*: seconds per logged error (and
    order-dependent timings). Production logging (configure_logging) formats
    tracebacks as plain text already; make the unconfigured default match it."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.dev.ConsoleRenderer(
                colors=False, exception_formatter=structlog.dev.plain_traceback
            ),
        ]
    )


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(_ISOLATED_ENV_PREFIXES) or name in _ISOLATED_ENV_NAMES:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    """A private, writable copy of the real ``configs/`` directory."""
    target = tmp_path / "configs"
    shutil.copytree(REAL_CONFIG_DIR, target)
    return target


@pytest.fixture
def make_settings(config_dir: Path, tmp_path: Path) -> Callable[..., Settings]:
    """Build Settings pointing at the temporary config/model dirs."""

    def _make(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "config_dir": config_dir,
            "models_dir": tmp_path / "models",
            "environment": "test",
        }
        values.update(overrides)
        return Settings(**values)

    return _make


@pytest.fixture
def platform_config(make_settings: Callable[..., Settings]) -> PlatformConfig:
    return load_config(make_settings())


@pytest.fixture
def edit_yaml(config_dir: Path) -> Callable[[str, Callable[[dict[str, Any]], None]], None]:
    """Load a YAML file from the temp config dir, mutate it in place, write it back."""

    def _edit(filename: str, mutate: Callable[[dict[str, Any]], None]) -> None:
        path = config_dir / filename
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        mutate(data)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    return _edit
