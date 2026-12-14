"""Process-level settings from environment variables and an optional ``.env`` file.

Two configuration layers exist on purpose:

* **YAML files** in ``configs/`` describe *behaviour* (rules, thresholds, providers)
  and are versioned with the code.
* **Settings** (this module) describe *the deployment*: where the files are, log
  format, secrets, and a few explicit overrides of YAML values. Precedence is
  environment variable > ``.env`` file > default.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Environment(str, Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"
    TEST = "test"


class Settings(BaseSettings):
    """Deployment settings. Every field can be set as ``LOGCLF_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(
        env_prefix="LOGCLF_",
        extra="ignore",
        frozen=True,
    )

    environment: Environment = Environment.DEVELOPMENT
    log_level: LogLevel = "INFO"
    log_json: bool = False

    config_dir: Path = Path("configs")
    models_dir: Path = Path("models")

    # HTTP server (logclf-serve). Docker sets LOGCLF_HOST=0.0.0.0.
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)

    # Optional overrides of YAML values (None = keep the YAML value).
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    model_version: str | None = Field(default=None, pattern=r"^[\w.-]+$")
    llm_enabled: bool | None = None
    llm_provider: str | None = None

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @field_validator("llm_provider", "model_version", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


def load_settings(env_file: str | Path | None = ".env") -> Settings:
    """Load settings, first exporting ``env_file`` (if it exists) into ``os.environ``.

    Exporting is deliberate: provider API keys are referenced *by variable name*
    from ``configs/llm.yaml`` (e.g. ``GROQ_API_KEY``), so they must be visible in
    the process environment, not only inside this Settings object. Variables that
    are already set are never overwritten. Pass ``env_file=None`` to skip the file
    (tests do this so a developer's local ``.env`` cannot leak into them).
    """
    if env_file is not None and Path(env_file).is_file():
        load_dotenv(env_file, override=False, encoding="utf-8")
    return Settings()
