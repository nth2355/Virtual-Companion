"""Load and validate application settings on demand."""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from config.defaults import (
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LOG_LEVEL,
    DEFAULT_REQUEST_TIMEOUT,
)


class Settings(BaseSettings):
    """Read configuration from arguments, environment, and a dotenv file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        hide_input_in_errors=True,
    )

    llm_provider: str = DEFAULT_LLM_PROVIDER
    llm_model: str | None = DEFAULT_LLM_MODEL
    gemini_api_key: SecretStr | None = None
    request_timeout: float = Field(
        default=DEFAULT_REQUEST_TIMEOUT, gt=0, allow_inf_nan=False
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = DEFAULT_LOG_LEVEL
