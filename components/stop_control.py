"""'Стоп' command — interrupt current agent work and give a short report."""

from __future__ import annotations

from loguru import logger

from app import get_agent
from components.tts_stt import speak_plain
from lib.chat_window import add_bot_message
from lib.reasoning_log import save_response


def build_stop_report(agent, was_running: bool) -> str:
    """Build a short Russian report about work done and difficulties met."""
    if not was_running:
        return "Сейчас я ничего не делаю — останавливать нечего."
    events = list(getattr(agent, "run_events", []) or [])
    ok_tools = []
    difficulties = []
    for ev in events:
        tool = ev.get("tool") or "?"
        status = ev.get("status") or "?"
        if status == "ok":
            if tool not in ok_tools:
                ok_tools.append(tool)
        else:
            detail = ev.get("detail") or status
            difficulties.append(f"{tool}: {detail}")
    parts = []
    if ok_tools:
        parts.append("Успела вызвать: " + ", ".join(ok_tools) + ".")
    else:
        parts.append("Инструменты ещё не вызывала — работа была на этапе рассуждений.")
    if difficulties:
        unique = []
        for d in difficulties:
            if d not in unique:
                unique.append(d)
        parts.append("Затруднения: " + "; ".join(unique[:3]) + ".")
    return "Так, стоп. " + " ".join(parts)


async def handle_stop_command() -> None:
    """Cancel the active agent run and report briefly (chat + voice)."""
    agent = get_agent()
    was_running = False
    if agent is not None:
        was_running = await agent.cancel_current_run()
        logger.info(f"Stop command handled (was_running={was_running})")
    else:
        logger.warning("Stop command: agent is not initialized")
    report = build_stop_report(agent, was_running)
    add_bot_message(report)
    save_response(report)
    await speak_plain(report)
