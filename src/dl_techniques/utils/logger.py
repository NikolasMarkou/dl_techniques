import logging

# ---------------------------------------------------------------------
# setup logger
# ---------------------------------------------------------------------

LOGGER_FORMAT = \
    "%(asctime)s %(levelname)-4s %(filename)s:%(funcName)s:%(lineno)s] " \
    "%(message)s"

logging.basicConfig(level=logging.INFO,
                    format=LOGGER_FORMAT)
logging.getLogger("dl").setLevel(logging.INFO)
logger = logging.getLogger("dl")

# ---------------------------------------------------------------------

#: Messages already emitted by :func:`warn_once`, keyed by the message itself.
_WARNED: set = set()


def warn_once(message: str) -> None:
    """Log ``message`` at WARNING the first time it is seen in this process.

    Advice to a CALLER (a configuration that is legal but lossy) belongs here
    rather than in a plain ``logger.warning``: a layer built through
    ``from_config`` or ``clone_model`` is constructed again for every rebuild,
    and a warning that fires on every construction is noise that trains the
    reader to ignore it. Keyed by the message, so a genuinely different
    condition still warns.

    :param message: The full warning text.
    :type message: str
    """
    if message in _WARNED:
        return
    _WARNED.add(message)
    logger.warning(message)

# ---------------------------------------------------------------------

