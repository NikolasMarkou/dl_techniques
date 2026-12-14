"""Shared fixtures for the ``signal_processing`` layer tests."""

import pytest


@pytest.fixture
def cleared_warn_once_registry():
    """Clear ``utils.logger.warn_once``'s process-wide registry.

    The helper is keyed by message text for the whole process, so a test that
    asserts a warning was emitted has to start from an empty registry and put
    back what it found.
    """
    from dl_techniques.utils import logger as logger_module

    previous = set(logger_module._WARNED)
    logger_module._WARNED.clear()
    yield logger_module._WARNED
    logger_module._WARNED.clear()
    logger_module._WARNED.update(previous)
