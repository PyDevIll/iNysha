"""Notification sounds — play short WAV cues through the Windows audio system.

Used for the "message delivered" cue that plays as the agent sends its request
to the cloud LLM. Playback is non-blocking (``winsound`` async mode).

NOTE: ``winsound`` only plays uncompressed PCM WAV files. MP3 is not
supported, so ``data/sounds/delivered-message-sound.mp3`` must be converted to
``data/sounds/delivered-message-sound.wav``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from loguru import logger

SOUNDS_DIR = Path(__file__).resolve().parent.parent / "data" / "sounds"
DELIVERED_SOUND = SOUNDS_DIR / "delivered-message-sound.wav"

try:
    import winsound

    _HAS_WINSOUND = True
except ImportError:  # non-Windows
    winsound = None  # type: ignore
    _HAS_WINSOUND = False


def play_sound(path: Optional[Path] = None) -> bool:
    """Play a WAV file asynchronously (non-blocking). Windows only.

    Requires an uncompressed PCM WAV; MP3 is not supported by winsound.
    Returns True if playback started, False otherwise.
    """
    target = Path(path) if path else DELIVERED_SOUND
    if not _HAS_WINSOUND:
        logger.warning("winsound unavailable — cannot play notification sound")
        return False
    if not target.exists():
        hint = ""
        if target.with_suffix(".mp3").exists():
            hint = " (found .mp3 — convert it to WAV/PCM)"
        logger.warning(f"Sound file not found: {target}{hint}")
        return False
    try:
        winsound.PlaySound(str(target), winsound.SND_FILENAME | winsound.SND_ASYNC)
        return True
    except Exception as e:
        logger.error(f"Failed to play sound {target}: {e}")
        return False


def play_delivered_sound() -> bool:
    """Play the 'message delivered' cue."""
    return play_sound(DELIVERED_SOUND)
