"""Stop-command detection for chat messages."""

from __future__ import annotations

import re

# A message consisting of the single word "Стоп" (or "stop"), optional punctuation.
_STOP_RE = re.compile(r"^\s*(стоп|stop)[\s.!?,;:—–-]*$", re.IGNORECASE)


def is_stop_command(text: str) -> bool:
    """True when the message is the single stop word."""
    return bool(text and _STOP_RE.match(text))
