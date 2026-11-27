"""Offline checks for the live evaluation harness; never construct a real client."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from tests.integration import test_personality_live as evaluation
from shared.exceptions import ProviderError


def test_evaluation_metadata_and_independent_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    provider = AsyncMock()
    provider.generate.return_value = "Private test response"
    for scenario_id in evaluation.SCENARIOS:
        summary, reply = asyncio.run(evaluation.evaluate_scenario(provider, scenario_id))
        assert summary["technical_passed"]
        assert all(summary["checks"].values())
        assert summary["elapsed_ms"] >= 0
        assert summary["subjective_quality"] == "not_evaluated_human_review_required"
        assert reply == "Private test response"
        evaluation.save_summary(summary)
    assert provider.generate.await_count == 4
    for call in provider.generate.await_args_list:
        assert len(call.args[0]) == 2
        assert "Core traits:" in call.args[0][0].content
    persisted = (tmp_path / "logs/personality_evaluation.jsonl").read_text(encoding="utf-8")
    assert "Private test response" not in persisted
    assert len(persisted.splitlines()) == 4
    assert all(json.loads(line)["api_succeeded"] for line in persisted.splitlines())


@pytest.mark.parametrize("response", ["", "\ud800"])
def test_invalid_response_fails_technical_checks(response: str) -> None:
    provider = AsyncMock()
    provider.generate.return_value = response
    summary, _ = asyncio.run(evaluation.evaluate_scenario(provider, "A"))
    assert not summary["technical_passed"]
    provider.generate.assert_awaited_once()


def test_failure_no_retry_or_secret_leak() -> None:
    provider = AsyncMock()
    provider.generate.side_effect = ProviderError("private secret")
    summary, reply = asyncio.run(evaluation.evaluate_scenario(provider, "B"))
    assert not summary["api_succeeded"]
    assert reply is None
    assert "private secret" not in json.dumps(summary)
    provider.generate.assert_awaited_once()


@pytest.mark.parametrize("opt_in", [None, "0", "true"])
def test_no_opt_in_skips_before_client_creation(opt_in: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUN_GEMINI_INTEGRATION", raising=False)
    if opt_in is not None:
        monkeypatch.setenv("RUN_GEMINI_INTEGRATION", opt_in)
    with patch.object(evaluation, "GeminiProvider") as factory:
        with pytest.raises(pytest.skip.Exception):
            evaluation.test_live_personality("A", None)
        factory.assert_not_called()


def test_explicit_opt_in_gate_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUN_GEMINI_INTEGRATION", "1")
    evaluation.require_opt_in()
