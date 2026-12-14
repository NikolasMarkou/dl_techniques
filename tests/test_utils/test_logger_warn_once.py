"""``warn_once`` -- caller advice that does not repeat on every rebuild.

A layer constructed through ``from_config`` or ``clone_model`` is built again
for every rebuild, so a plain ``logger.warning`` in a constructor fires once
per layer instance and trains the reader to ignore it. The helper keys on the
message text and logs it once per process; a genuinely different condition
still warns.
"""

import logging

from dl_techniques.utils.logger import warn_once


def test_a_message_warns_once(caplog):
    message = "warn_once test: a unique message that no other test emits"
    with caplog.at_level(logging.WARNING, logger="dl"):
        warn_once(message)
        warn_once(message)
        warn_once(message)
    records = [r for r in caplog.records if r.getMessage() == message]
    assert len(records) == 1, [r.getMessage() for r in caplog.records]
    assert records[0].levelname == "WARNING"


def test_a_different_message_still_warns(caplog):
    first = "warn_once test: first distinct message"
    second = "warn_once test: second distinct message"
    with caplog.at_level(logging.WARNING, logger="dl"):
        warn_once(first)
        warn_once(second)
        warn_once(first)
    messages = [r.getMessage() for r in caplog.records]
    assert messages.count(first) == 1
    assert messages.count(second) == 1


def test_a_repeated_message_is_silent_after_the_first_call(caplog):
    message = "warn_once test: a message that must stay silent afterwards"
    with caplog.at_level(logging.WARNING, logger="dl"):
        warn_once(message)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dl"):
        warn_once(message)
    assert not [r for r in caplog.records if r.getMessage() == message]
