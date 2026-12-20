"""Meta-tools for the MASTERMIND v2 Agent — self-management commands.

Provides: reload_tools — hot-reload all builtin tool modules without restart.
"""

import json

from loguru import logger
from tool_registry import get_registry


async def reload_tools() -> str:
    """Hot-reload all builtin tool modules from disk.

    Use this after creating or editing tool files (e.g. new *_tools.py in builtin_tools/).
    Reloads every submodule of builtin_tools via importlib.reload(),
    re-running each module's register_all() to pick up new/changed tool definitions.
    Returns count of reloaded modules and current tool list.
    """
    registry = get_registry()
    count = registry.hot_reload()
    tool_list = registry.list_tools()
    logger.info(f"Hot-reload complete: {count} modules, {len(registry._tools)} tools")
    return f"Reloaded {count} module(s).\n\n{tool_list}"


async def ping() -> str:
    """Simple ping/pong health check. Returns 'pong' with current timestamp."""
    from datetime import datetime
    return json.dumps({
        "result": "pong",
        "timestamp": datetime.now().isoformat(),
    }, ensure_ascii=False)


async def voice_output(enable: bool = True) -> str:
    """Runtime switch for spoken (TTS) playback of agent replies.

    enable=False mutes voice output (replies stay text-only: console / messenger)
    and also stops the mic dialogue mode if it is currently active.
    enable=True turns voice playback back on.
    """
    import sys
    import components.tts_stt as tts_stt

    if not hasattr(tts_stt, "_orig_speak_response"):
        tts_stt._orig_speak_response = tts_stt.speak_response
    original = tts_stt._orig_speak_response

    # 1) set the module flag (honoured by the reloaded version of speak_response)
    tts_stt.voice_output_enabled = bool(enable)

    # 2) stop the mic dialogue mode when muting
    mic_mode = tts_stt.tts_stt_enabled
    if not enable and mic_mode:
        mic_mode = await tts_stt.tts_stt_toggle(False)

    # 3) rewire every module that imported speak_response by name
    async def _silent(text: str) -> None:
        return None

    target = original if enable else _silent
    rewired = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name == "components.tts_stt":
            continue
        if getattr(mod, "speak_response", None) is original:
            setattr(mod, "speak_response", target)
            rewired.append(mod_name)

    logger.info(
        f"voice_output(enable={enable}): voice_output_enabled={tts_stt.voice_output_enabled}, "
        f"mic_dialogue={mic_mode}, rewired={rewired}"
    )
    return json.dumps({
        "voice_output_enabled": tts_stt.voice_output_enabled,
        "mic_dialogue_enabled": mic_mode,
        "rewired_modules": rewired,
    }, ensure_ascii=False)


TOOL_DEFINITIONS = [
    ("ping", ping, "Simple ping/pong health check. Returns pong with current timestamp.", {
        "type": "object",
        "properties": {},
        "required": [],
    }),
    ("reload_tools", reload_tools, "Hot-reload all builtin tool modules without restarting", {
        "type": "object",
        "properties": {},
        "required": [],
    }),
    ("voice_output", voice_output, "Turn spoken TTS playback of agent replies on or off at runtime (False also stops mic dialogue mode)", {
        "type": "object",
        "properties": {
            "enable": {"type": "boolean", "description": "True = voice replies on, False = mute voice output (console text only)"},
        },
        "required": [],
    }),
]


def register_all(registry):
    for name, func, desc, params in TOOL_DEFINITIONS:
        registry.register_function(func, name, desc, params)
    logger.info(f"Registered {len(TOOL_DEFINITIONS)} meta tool(s)")
