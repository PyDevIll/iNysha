"""Emotion markers — parse the agent's emotionally-tagged reply.

The system prompt asks the agent to wrap each emotional fragment of its final
reply in markers:

    [emotion:смех]Привет![/emotion][emotion:сердитость]А вот и нет![/emotion]

`parse_emotions()` returns the fragments with their emotion labels (1..N).
`strip_markers()` returns the same text without markers, for the messenger and
for saved reports.
"""

from __future__ import annotations

import re
from typing import List, Tuple

EMOTION_RE = re.compile(
    r"\[emotion:\s*(.*?)\s*\](.*?)\[/emotion\]",
    re.DOTALL | re.IGNORECASE,
)
DEFAULT_EMOTION = "нейтрально"


def parse_emotions(text: str) -> List[Tuple[str, str]]:
    """Split an agent response into (emotion, fragment) pairs, in order.

    Text outside markers is kept as a neutral fragment, so nothing is lost.
    Falls back to a single default-emotion fragment when no markers are present.
    """
    if not text:
        return []
    fragments: List[Tuple[str, str]] = []
    pos = 0
    for m in EMOTION_RE.finditer(text):
        gap = text[pos:m.start()].strip()
        if gap:
            fragments.append((DEFAULT_EMOTION, gap))
        emotion = m.group(1).strip() or DEFAULT_EMOTION
        fragment = m.group(2).strip()
        if fragment:
            fragments.append((emotion, fragment))
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        fragments.append((DEFAULT_EMOTION, tail))
    return fragments


def strip_markers(text: str) -> str:
    """Remove emotion markers, keeping the inner text (with spacing preserved)."""
    if not text:
        return ""
    spaced = EMOTION_RE.sub(lambda m: m.group(2) + " ", text)
    spaced = re.sub(r"[ \t]+", " ", spaced)
    return spaced.strip()
