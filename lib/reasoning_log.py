"""Reasoning & response logs — persist agent reports to timestamped files.

Instead of streaming reasoning to a separate MAX chat, each reasoning message
and each final response report is written to its own text file under
`data/log/`, named by date and time.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger

LOGS_DIR = Path(__file__).resolve().parent.parent / "data" / "log"


def save_report(text: str, kind: str) -> Optional[str]:
    """Write one report to a timestamped text file in data/log/.

    Returns the file path on success, or None if there was nothing to save.
    """
    if not text:
        return None
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        path = LOGS_DIR / f"{kind}_{stamp}.txt"
        path.write_text(text, encoding="utf-8")
        return str(path)
    except Exception as e:
        logger.error(f"Failed to save {kind} log: {e}")
        return None


def save_reasoning(thought: str) -> Optional[str]:
    """Save a reasoning message to its own file in data/log/."""
    return save_report(thought, "reasoning")


def save_response(response: str) -> Optional[str]:
    """Save a final agent response/report to its own file in data/log/."""
    return save_report(response, "response")
