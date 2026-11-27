"""Define application exceptions."""

from shared.diagnostics import ProviderDiagnostic


class VirtualCompanionError(Exception):
    """Base exception for application-defined errors."""


class ConfigurationError(VirtualCompanionError):
    """Indicate invalid application configuration."""


class ProviderError(VirtualCompanionError):
    """Indicate a provider connection or response failure."""

    diagnostic: ProviderDiagnostic | None = None


class AudioProcessingError(VirtualCompanionError):
    """Indicate an audio processing failure."""


class ConversationError(VirtualCompanionError):
    """Indicate a conversation processing failure."""


class MemoryStorageError(VirtualCompanionError):
    """Indicate persistence failure or conflicting/corrupt stored data."""


class MemoryExtractionError(VirtualCompanionError):
    """Indicate invalid extraction input, output, or unsupported evidence."""
