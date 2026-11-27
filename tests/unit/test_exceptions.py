"""Verify exception inheritance, catching, and preserved messages."""

import pytest

from shared.exceptions import (
    AudioProcessingError,
    ConfigurationError,
    ConversationError,
    ProviderError,
    VirtualCompanionError,
)


@pytest.mark.parametrize("error_type", [
    VirtualCompanionError, ConfigurationError, ProviderError,
    AudioProcessingError, ConversationError,
])
def test_exception_hierarchy_and_message(
    error_type: type[VirtualCompanionError],
) -> None:
    assert issubclass(error_type, VirtualCompanionError)
    assert issubclass(error_type, Exception)
    with pytest.raises(error_type) as captured:
        raise error_type("Operation failed")
    assert str(captured.value) == "Operation failed"
    with pytest.raises(VirtualCompanionError):
        raise error_type("Catch through base class")
