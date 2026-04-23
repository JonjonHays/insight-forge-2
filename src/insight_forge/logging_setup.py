"""insight_forge.logging_setup - one-line logging configuration.

Why a dedicated module?
-----------------------
The Python ``logging`` module is *globally* configured. If two callers each
call ``logging.basicConfig`` with different parameters, only the first one
wins, and the loser silently has no effect. Centralizing setup here gives us
one well-known entry point to keep that from happening, and keeps log format
consistent between the CLI scripts, the Streamlit app, and notebooks.

Usage
-----
At the top of any *entry point* (CLI script, ``streamlit_app.py``, a notebook
cell), call ``configure_logging()`` once. Library modules should never call
it - they just do ``logger = logging.getLogger(__name__)`` and let the entry
point decide formatting.

Further reading
---------------
- Logging HOWTO: https://docs.python.org/3/howto/logging.html
- "Don't use the root logger" rationale:
  https://docs.python.org/3/howto/logging.html#advanced-logging-tutorial
"""
from __future__ import annotations

import logging
import os
from typing import Optional


_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(level: Optional[str] = None) -> None:
    """Configure root logger with a sensible default format.

    Parameters
    ----------
    level
        Either a string (``"DEBUG"``, ``"INFO"``, ...) or ``None``. When
        ``None`` we read the ``INSIGHT_FORGE_LOG_LEVEL`` env var, defaulting
        to ``"INFO"``. Letting env vars override is a 12-factor habit.
    """
    chosen = (level or os.getenv("INSIGHT_FORGE_LOG_LEVEL") or "INFO").upper()
    numeric_level = getattr(logging, chosen, logging.INFO)

    logging.basicConfig(
        level=numeric_level,
        format=_DEFAULT_FORMAT,
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Quiet down a couple of noisy third-party loggers; bump them back up
    # individually if you're debugging that subsystem.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
