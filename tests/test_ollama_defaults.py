"""Local Ollama defaults stay aligned with .env.example, Compose and the LangChain models."""

from pathlib import Path

import pytest
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.core.config import Settings
from app.rag import providers

ROOT = Path(__file__).resolve().parents[1]
LLM_KEYS = (
    "OLLAMA_BASE_URL",
    "LLM_MODEL",
    "LLM_TEMPERATURE",
    "LLM_TIMEOUT_SECONDS",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMENSIONS",
)


def _settings_without_env(monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in LLM_KEYS:
        monkeypatch.delenv(name, raising=False)
    return Settings(_env_file=None)


def _env_example() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in (ROOT / ".env.example").read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key] = value
    return values


def test_code_defaults_are_local_ollama_models(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings_without_env(monkeypatch)
    assert settings.OLLAMA_BASE_URL == "http://localhost:11434"
    assert settings.LLM_MODEL == "qwen3:4b"
    assert settings.EMBEDDING_MODEL == "nomic-embed-text"
    assert settings.EMBEDDING_DIMENSIONS == 768


def test_env_example_matches_ollama_model_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings_without_env(monkeypatch)
    example = _env_example()
    assert example["OLLAMA_BASE_URL"] == "http://ollama:11434"
    assert example["LLM_MODEL"] == settings.LLM_MODEL
    assert example["EMBEDDING_MODEL"] == settings.EMBEDDING_MODEL
    assert int(example["EMBEDDING_DIMENSIONS"]) == settings.EMBEDDING_DIMENSIONS
    assert float(example["LLM_TEMPERATURE"]) == settings.LLM_TEMPERATURE
    assert "LLM_PROVIDER_BASE_URL" not in example
    assert "LLM_API_KEY" not in example


def test_compose_pulls_the_env_model_names() -> None:
    compose = (ROOT / "docker-compose.yml").read_text()
    assert "ollama-pull:" in compose
    assert 'ollama pull "$$LLM_MODEL"' in compose
    assert 'ollama pull "$$EMBEDDING_MODEL"' in compose
    assert "condition: service_completed_successfully" in compose


def test_compose_points_api_and_worker_at_the_ollama_service() -> None:
    compose = (ROOT / "docker-compose.yml").read_text()
    assert compose.count("OLLAMA_BASE_URL: ${OLLAMA_BASE_URL:-http://ollama:11434}") == 2


def test_chat_model_uses_settings_and_disables_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(providers, "settings", _settings_without_env(monkeypatch))
    model = providers.get_chat_model()
    assert isinstance(model, ChatOllama)
    assert model.model == "qwen3:4b"
    assert model.base_url == "http://localhost:11434"
    assert model.temperature == 0.2
    assert model.reasoning is False
    assert model.client_kwargs == {"timeout": 90.0}


def test_embeddings_use_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(providers, "settings", _settings_without_env(monkeypatch))
    embeddings = providers.get_embeddings()
    assert isinstance(embeddings, OllamaEmbeddings)
    assert embeddings.model == "nomic-embed-text"
    assert embeddings.base_url == "http://localhost:11434"
