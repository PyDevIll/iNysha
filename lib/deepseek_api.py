"""Shared DeepSeek API configuration for the agent and vision tools.

Uses the available ``deepseek-harness`` client with per-agent API key override
(``DEEPSEEK_API_KEY_<NAME>`` → ``DEEPSEEK_API_KEY``) and an endpoint from
``DEEPSEEK_API_ENDPOINT`` (falling back to the public DeepSeek API).
"""

from __future__ import annotations

import os
from typing import Optional

from deepseek_harness import DeepSeekHarness, DEEPSEEK_FLASH

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_VISION_MODEL = DEEPSEEK_FLASH


def get_deepseek_api_key(name: Optional[str] = None) -> str:
    """Resolve the DeepSeek API key for an agent name (or the default key)."""
    candidates = []
    if name:
        candidates.append(f"DEEPSEEK_API_KEY_{name}")
    candidates.append("DEEPSEEK_API_KEY")
    for key in candidates:
        value = os.environ.get(key)
        if value:
            return value
    raise ValueError(
        "DeepSeek API key is not set (expected DEEPSEEK_API_KEY"
        + (f" or DEEPSEEK_API_KEY_{name}" if name else "")
        + ")"
    )


def get_deepseek_base_url(override: Optional[str] = None) -> str:
    """Resolve the DeepSeek API base URL."""
    return (
        override
        or os.environ.get("DEEPSEEK_API_ENDPOINT")
        or os.environ.get("DEEPSEEK_BASE_URL")
        or DEFAULT_DEEPSEEK_BASE_URL
    )


def make_deepseek_client(
    name: Optional[str] = None,
    base_url: Optional[str] = None,
) -> DeepSeekHarness:
    """Build a ``DeepSeekHarness`` client from the available API env/config."""
    return DeepSeekHarness(
        api_key=get_deepseek_api_key(name),
        base_url=get_deepseek_base_url(base_url),
    )
