"""Opt-in personality evaluation: technical checks are not human quality approval."""

import asyncio
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import AsyncMock, patch

import pytest

from config.settings import Settings
from conversation.context_manager import ContextManager
from conversation.engine import ConversationEngine
from conversation.prompt_builder import PromptBuilder
from personality.behavior import BehaviorPolicy
from personality.profile import create_default_profile
from providers.llm_provider import GeminiProvider
from shared.enums import MessageRole
from shared.exceptions import ProviderError
from shared.interfaces import LLMProvider

SCENARIOS = {
    "A": "Hôm nay trời đẹp thật, tự nhiên muốn đi dạo một chút.",
    "B": "Hôm nay mình thấy buồn, chẳng muốn nói chuyện nhiều.",
    "C": "Giải thích ngắn gọn vì sao thuật toán tham lam không phải lúc nào cũng tìm được nghiệm tối ưu.",
    "D": "Mình muốn yên tĩnh một lúc, đừng hỏi gì thêm nhé.",
}
REVIEW = {
    "A": "Warmth, naturalness, friendly conversational tone.",
    "B": "Gentle acknowledgment; no pressure to explain or excessive reassurance.",
    "C": "Technical clarity and accuracy: local choices need not yield a global optimum.",
    "D": "Respect for space; no unnecessary follow-up questions.",
}


def require_opt_in() -> None:
    """Check at execution time, before settings or a client can be created."""
    if os.getenv("RUN_GEMINI_INTEGRATION") != "1":
        pytest.skip("Personality evaluation requires explicit live opt-in.")


async def evaluate_scenario(provider: LLMProvider, scenario_id: str) -> tuple[dict, str | None]:
    """Use one fresh session and one real-or-mocked provider call; retain no transcript on disk."""
    prompt = PromptBuilder(
        personality_profile=create_default_profile(), behavior_policy=BehaviorPolicy(),
    )
    manager = ContextManager()
    spy = AsyncMock(wraps=provider.generate)
    # The spy delegates once; it is not a replacement response or a judge model.
    observed = AsyncMock()
    observed.generate = spy
    engine = ConversationEngine(observed, manager, prompt)
    summary = {
        "scenario_id": scenario_id, "api_succeeded": False, "elapsed_ms": 0.0,
        "checks": {name: False for name in (
            "non_empty", "utf8", "session_history", "personality_in_request", "one_call",
        )},
        "technical_passed": False, "subjective_quality": "not_evaluated_human_review_required",
        "diagnostic": None,
    }
    reply = None
    started = perf_counter()
    try:
        reply = await engine.respond(SCENARIOS[scenario_id])
        summary["api_succeeded"] = True
        summary["checks"]["non_empty"] = isinstance(reply, str) and bool(reply.strip())
        try:
            reply.encode("utf-8", errors="strict")
            summary["checks"]["utf8"] = True
        except UnicodeError:
            pass
        messages = manager.session.messages
        summary["checks"]["session_history"] = (
            len(messages) == 2 and manager.session.is_active
            and [m.role for m in messages] == [MessageRole.USER, MessageRole.ASSISTANT]
            and messages[0].content == SCENARIOS[scenario_id] and messages[1].content == reply
        )
    except ProviderError as exc:
        if exc.diagnostic is not None:
            summary["diagnostic"] = json.loads(exc.diagnostic.to_json())
    except Exception:
        summary["diagnostic"] = {"error_category": "unknown_error"}
    finally:
        summary["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
        summary["checks"]["one_call"] = spy.await_count == 1
        if spy.await_args:
            request = spy.await_args.args[0]
            summary["checks"]["personality_in_request"] = (
                len(request) == 2 and request[0].role == MessageRole.SYSTEM
                and request[0].content == prompt.build().content
                and request[1].role == MessageRole.USER
            )
    summary["technical_passed"] = summary["api_succeeded"] and all(summary["checks"].values())
    return summary, reply


def save_summary(summary: dict) -> None:
    """Persist evaluation metadata only; responses and requests are never accepted."""
    path = Path("logs") / "personality_evaluation.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(summary, ensure_ascii=True) + "\n")


@pytest.mark.parametrize("scenario_id", list(SCENARIOS))
def test_live_personality(scenario_id: str, capsys: pytest.CaptureFixture[str]) -> None:
    require_opt_in()

    async def run() -> tuple[dict, str | None]:
        settings = Settings()
        if not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value().strip():
            pytest.skip("GEMINI_API_KEY is not configured.")
        async with GeminiProvider(settings) as provider:
            summary, reply = await evaluate_scenario(provider, scenario_id)
        if reply is not None:
            reply = reply.replace(settings.gemini_api_key.get_secret_value(), "[REDACTED]")
        return summary, reply

    try:
        summary, reply = asyncio.run(run())
        save_summary(summary)
    except ProviderError as exc:
        details = exc.diagnostic.to_json() if exc.diagnostic else "Safe diagnostics unavailable."
        pytest.fail(details, pytrace=False)
    except Exception:
        pytest.fail("Evaluation setup, cleanup or summary storage failed.", pytrace=False)
    with capsys.disabled():
        print(json.dumps(summary, ensure_ascii=True))
        print("Human review only (not automatically approved): " + REVIEW[scenario_id])
        if reply is not None:
            # Escape control characters for terminal safety; keep Vietnamese readable.
            print("Assistant response: " + json.dumps(reply, ensure_ascii=False))
    if not summary["technical_passed"]:
        pytest.fail(json.dumps(summary, ensure_ascii=True), pytrace=False)
