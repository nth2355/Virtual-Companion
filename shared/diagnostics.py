"""Serialize and persist allowlisted provider failure diagnostics."""

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
from typing import Literal

ErrorCategory = Literal[
    "total_timeout", "http_timeout", "authentication_error", "rate_limit_error",
    "model_or_resource_error", "server_error", "network_error", "response_error",
    "unknown_error",
]
Operation = Literal["initialize", "convert_messages", "generate", "extract_response", "close"]


@dataclass(frozen=True)
class ProviderDiagnostic:
    """Safe structured facts; never accept exception messages or payloads."""

    provider: Literal["gemini"]
    error_category: ErrorCategory
    exception_type: str
    http_status: int | None
    operation: Operation
    elapsed_ms: float
    configured_timeout_ms: float

    def to_json(self) -> str:
        """Serialize only the explicitly declared diagnostic fields."""
        return json.dumps(asdict(self), ensure_ascii=True, allow_nan=False)


class _QuietFileHandler(logging.FileHandler):
    """Do not expose logging internals if a filesystem write fails."""

    def handleError(self, record: logging.LogRecord) -> None:
        pass


def persist_diagnostic(diagnostic: ProviderDiagnostic) -> None:
    """Append one JSON event under logs; logging must never break the caller."""
    try:
        path = Path("logs") / "provider_diagnostics.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        # A private logger avoids root handlers, propagation, and duplicate events.
        logger = logging.Logger("virtual_companion.diagnostics", logging.ERROR)
        logger.propagate = False
        handler = _QuietFileHandler(path, encoding="utf-8")
        try:
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(handler)
            logger.error(diagnostic.to_json())
        finally:
            handler.close()
    except Exception:
        # Preserve the application error even when serialization or logging fails.
        pass
