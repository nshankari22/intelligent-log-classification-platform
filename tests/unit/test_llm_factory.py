from __future__ import annotations

from collections.abc import Callable

import pytest

from logclf.config import Settings, load_config
from logclf.llm.classifier import PromptedLLMClassifier
from logclf.llm.factory import build_llm_classifier, resolve_provider
from logclf.llm.null_provider import DisabledLLMClassifier
from logclf.llm.openai_compatible import OpenAICompatibleProvider

MakeSettings = Callable[..., Settings]


def test_groq_needs_a_key(make_settings: MakeSettings) -> None:
    config = load_config(make_settings(llm_provider="groq"))
    resolved = resolve_provider(config.llm, {})
    assert resolved.usable is False
    assert resolved.reason == "GROQ_API_KEY is not set"
    assert isinstance(build_llm_classifier(config, environ={}), DisabledLLMClassifier)


def test_blank_key_counts_as_missing(make_settings: MakeSettings) -> None:
    config = load_config(make_settings(llm_provider="openai"))
    assert resolve_provider(config.llm, {"OPENAI_API_KEY": "  "}).usable is False


def test_disabled_in_config_wins(make_settings: MakeSettings) -> None:
    config = load_config(make_settings(llm_enabled=False))
    resolved = resolve_provider(config.llm, {"GROQ_API_KEY": "gsk_x"})
    assert (resolved.usable, resolved.reason) == (False, "disabled in configuration")


def test_groq_with_key(make_settings: MakeSettings) -> None:
    config = load_config(make_settings(llm_provider="groq"))
    llm = build_llm_classifier(config, environ={"GROQ_API_KEY": "gsk_secret"})
    assert isinstance(llm, PromptedLLMClassifier)
    assert llm.available
    assert llm.provider_name == "groq"
    assert llm.model == "llama-3.3-70b-versatile"
    assert llm.cache is not None


@pytest.mark.parametrize(
    ("provider", "env", "base_url", "model"),
    [
        ("ollama", {}, "http://localhost:11434/v1", "llama3.1:8b"),
        (
            "ollama",
            {"OLLAMA_BASE_URL": "http://host.docker.internal:11434/v1"},
            "http://host.docker.internal:11434/v1",
            "llama3.1:8b",
        ),
        (
            "vllm",
            {"VLLM_MODEL": "Qwen/Qwen2.5-7B-Instruct"},
            "http://localhost:8001/v1",
            "Qwen/Qwen2.5-7B-Instruct",
        ),
        (
            "custom",
            {"CUSTOM_LLM_BASE_URL": "http://llm:9000/v1"},
            "http://llm:9000/v1",
            "local-model",
        ),
    ],
)
def test_keyless_providers_and_env_overrides(
    make_settings: MakeSettings, provider: str, env: dict[str, str], base_url: str, model: str
) -> None:
    config = load_config(make_settings(llm_provider=provider))
    resolved = resolve_provider(config.llm, env)
    assert resolved.usable
    assert (resolved.base_url, resolved.model) == (base_url, model)


def test_key_is_never_in_repr(make_settings: MakeSettings) -> None:
    config = load_config(make_settings(llm_provider="groq"))
    resolved = resolve_provider(config.llm, {"GROQ_API_KEY": "gsk_super_secret"})
    assert "gsk_super_secret" not in repr(resolved)


def test_cache_can_be_disabled(make_settings: MakeSettings, edit_yaml: Callable[..., None]) -> None:
    edit_yaml("llm.yaml", lambda d: d["cache"].update(enabled=False))
    config = load_config(make_settings(llm_provider="ollama"))
    llm = build_llm_classifier(config, environ={})
    assert isinstance(llm, PromptedLLMClassifier)
    assert llm.cache is None


def test_provider_satisfies_protocol() -> None:
    from logclf.config.schemas import LLMRequestConfig, RetryConfig
    from logclf.llm.base import LLMProvider

    provider = OpenAICompatibleProvider(
        name="x",
        base_url="http://localhost:1/v1",
        model="m",
        api_key=None,
        request=LLMRequestConfig(),
        retry=RetryConfig(),
    )
    assert isinstance(provider, LLMProvider)
