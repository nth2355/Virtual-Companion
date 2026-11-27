"""Verify structural contracts with local asynchronous mocks."""

import asyncio
from typing import Sequence

from shared.enums import MessageRole
from shared.interfaces import LLMProvider, STTProvider, TTSProvider
from shared.schemas import Message


def test_llm_protocol() -> None:
    messages = [Message(role=MessageRole.USER, content="Hello")]

    class MockLLM:
        async def generate(self, messages: Sequence[Message]) -> str:
            return messages[-1].content

    provider: LLMProvider = MockLLM()
    assert isinstance(provider, LLMProvider)
    assert asyncio.run(provider.generate(messages)) == "Hello"


def test_stt_protocol() -> None:
    class MockSTT:
        async def transcribe(self, audio: bytes) -> str:
            assert audio == b"test input"
            return "Recognized text"

    provider: STTProvider = MockSTT()
    assert isinstance(provider, STTProvider)
    assert asyncio.run(provider.transcribe(b"test input")) == "Recognized text"


def test_tts_protocol() -> None:
    class MockTTS:
        async def synthesize(self, text: str) -> bytes:
            assert text == "Hello"
            return b"test output"

    provider: TTSProvider = MockTTS()
    assert isinstance(provider, TTSProvider)
    assert asyncio.run(provider.synthesize("Hello")) == b"test output"


def test_missing_methods_do_not_satisfy_protocols() -> None:
    for protocol in (LLMProvider, STTProvider, TTSProvider):
        assert not isinstance(object(), protocol)
