"""Manual live test: opt in with RUN_GEMINI_INTEGRATION=1; one request only."""

import asyncio
import os

import pytest

from config.settings import Settings
from providers.llm_provider import GeminiProvider
from shared.enums import MessageRole
from shared.exceptions import ProviderError
from shared.schemas import Message


@pytest.mark.skipif(
    os.getenv("RUN_GEMINI_INTEGRATION") != "1",
    reason="Live Gemini test requires explicit opt-in.",
)
def test_live_vietnamese_reply() -> None:
    settings = Settings()
    if not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value().strip():
        pytest.skip("GEMINI_API_KEY is not configured.")
    if not settings.llm_model:
        pytest.fail("LLM_MODEL must be configured.", pytrace=False)

    async def request() -> str:
        async with GeminiProvider(settings) as provider:
            return await provider.generate([
                Message(role=MessageRole.USER, content="Xin chào! Bạn có thể chào tôi bằng tiếng Việt không?"),
            ])

    try:
        reply = asyncio.run(request())
    except ProviderError as exc:
        # Do not print the chained SDK exception, which may contain remote data.
        details = exc.diagnostic.to_json() if exc.diagnostic else "Safe diagnostics unavailable."
        pytest.fail(details, pytrace=False)
    assert isinstance(reply, str) and reply.strip()
