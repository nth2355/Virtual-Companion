"""Propose memories only; never access storage or mutate conversation history.

Injecting GeminiProvider sends eligible USER content to the external Gemini API.
Callers must choose an appropriate input window and consent/privacy policy.
Prompt separation and exact quotes do not guarantee prompt-injection resistance,
semantic entailment, or detection of all secrets/sensitive attributes. Review is
still required; candidates must not be treated as approved memories.
"""

import json
from typing import Sequence

from memory.candidate_parser import parse_candidates
from memory.candidate_prompt import build_extraction_instruction
from shared.enums import MessageRole
from shared.exceptions import MemoryExtractionError, ProviderError
from shared.interfaces import LLMProvider
from shared.schemas import MemoryCandidate, Message


class MemoryCandidateExtractor:
    """Independent asynchronous extraction with one provider call and no retries."""

    def __init__(self, provider: LLMProvider, *, max_candidates: int = 5) -> None:
        self._instruction = build_extraction_instruction(max_candidates)
        self._provider = provider
        self._max_candidates = max_candidates

    async def extract(self, messages: Sequence[Message]) -> list[MemoryCandidate]:
        """Return pending proposals; no eligible user messages means no request."""
        try:
            if len({message.id for message in messages}) != len(messages):
                raise MemoryExtractionError("Ambiguous input message IDs.")
            users = [message.model_copy(deep=True) for message in messages
                     if message.role == MessageRole.USER]
            if not users:
                return []
            payload = json.dumps([{"id": str(m.id), "content": m.content} for m in users], ensure_ascii=False)
            output = await self._provider.generate([
                Message(role=MessageRole.SYSTEM, content=self._instruction),
                Message(role=MessageRole.USER, content=payload),
            ])
            return parse_candidates(output, users, max_candidates=self._max_candidates)
        except (ProviderError, MemoryExtractionError):
            raise
        except Exception as exc:
            raise MemoryExtractionError("Memory candidate extraction failed.") from exc
