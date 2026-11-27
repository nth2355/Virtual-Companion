"""Verify isolated settings sources, validation, and secret masking."""

import os
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from config.settings import Settings


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in tuple(os.environ):
        if name.lower() in Settings.model_fields:
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def test_defaults_without_api_key() -> None:
    settings = Settings()
    assert settings.llm_provider == "gemini"
    assert settings.llm_model is None
    assert settings.gemini_api_key is None
    assert settings.request_timeout == 30
    assert settings.log_level == "INFO"


def test_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "test-provider")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-secret")
    monkeypatch.setenv("REQUEST_TIMEOUT", "12.5")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    settings = Settings()
    assert settings.llm_provider == "test-provider"
    assert settings.llm_model == "test-model"
    assert isinstance(settings.gemini_api_key, SecretStr)
    assert settings.gemini_api_key.get_secret_value() == "dummy-secret"
    assert settings.request_timeout == 12.5
    assert settings.log_level == "DEBUG"


def test_dotenv_and_environment_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".env").write_text(
        "LLM_PROVIDER=file-provider\nLLM_MODEL=mô-hình\n"
        "GEMINI_API_KEY=dummy-file-key\nREQUEST_TIMEOUT=15\nLOG_LEVEL=WARNING\n",
        encoding="utf-8",
    )
    settings = Settings()
    assert settings.llm_provider == "file-provider"
    assert settings.llm_model == "mô-hình"
    assert settings.request_timeout == 15
    assert settings.log_level == "WARNING"
    assert settings.gemini_api_key is not None
    monkeypatch.setenv("LLM_PROVIDER", "environment-provider")
    assert Settings().llm_provider == "environment-provider"
    assert Settings(llm_provider="argument-provider").llm_provider == "argument-provider"


def test_dotenv_can_be_disabled(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("REQUEST_TIMEOUT=-1\n", encoding="utf-8")
    assert Settings(_env_file=None).request_timeout == 30


def test_blank_optional_environment_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    settings = Settings()
    assert settings.llm_model is None
    assert settings.gemini_api_key is None


@pytest.mark.parametrize("timeout", ["0", "-1", "invalid", "nan", "inf"])
def test_invalid_timeout(timeout: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REQUEST_TIMEOUT", timeout)
    with pytest.raises(ValidationError, match="request_timeout"):
        Settings()


@pytest.mark.parametrize("level", ["TRACE", "info", "INVALID"])
def test_invalid_log_level(level: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", level)
    with pytest.raises(ValidationError, match="log_level"):
        Settings()


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
def test_supported_log_levels(level: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", level)
    assert Settings().log_level == level


def test_secret_is_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "dummy-private-key"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    settings = Settings()
    for representation in (repr(settings), str(settings), settings.model_dump_json()):
        assert secret not in representation
        assert "**********" in representation
