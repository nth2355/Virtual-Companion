"""Define provider-independent asynchronous contracts."""

from typing import Protocol, Sequence, runtime_checkable

from shared.schemas import Message


@runtime_checkable
class LLMProvider(Protocol):
    """Contract for text response generation."""

    async def generate(self, messages: Sequence[Message]) -> str:
        """Return reply text for the supplied conversation messages."""
        ...


@runtime_checkable
class STTProvider(Protocol):
    """Contract for non-streaming speech recognition."""

    async def transcribe(self, audio: bytes) -> str:
        """Return recognized text from bytes containing valid WAV audio."""
        ...


@runtime_checkable
class TTSProvider(Protocol):
    """Contract for non-streaming speech synthesis."""

    async def synthesize(self, text: str) -> bytes:
        """Return valid WAV audio bytes synthesized from the supplied text."""
        ...
