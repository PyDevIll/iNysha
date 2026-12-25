"""Slash-command handling shared by the console and the chat window."""

from __future__ import annotations

HELP_TEXT = """Справка по командам:

Консоль (stdin):
  /p <текст>  — отправить запрос агенту (prompt)
  /v          — вкл/выкл голосовой диалог (push-to-talk: удерживай V, чтобы говорить)
  /l          — вкл/выкл live-режим (экран + микрофон; push-to-talk V; голосовой диалог выключается)
  /h          — показать эту справку

Чат (поле ввода в окне чата):
  /v          — вкл/выкл голосовой диалог (push-to-talk: удерживай V)
  /l          — вкл/выкл live-режим (push-to-talk: удерживай V)
  /h          — показать эту справку
  Стоп        — прервать текущую работу агента и озвучить короткий отчёт
  /p          — не нужен: любое сообщение в чате уже отправляется агенту

В /v и /l: удерживай клавишу V, чтобы говорить; отпусти — речь уйдёт на распознавание.
В live после 5 минут тишины Делирия сама один раз реагирует на экран; без твоего голосового ответа не повторяет.
В консоли остановить агента можно командой: /p стоп
"""


def is_slash_command(text: str) -> bool:
    return bool(text and text.lstrip().startswith("/"))


def command_name(text: str) -> str:
    return text.strip().split(" ", 1)[0].lower()


async def run_slash_command(text: str) -> str:
    """Execute /h (/help), /v, /l and return the response text."""
    cmd = command_name(text)
    if cmd in ("/h", "/help"):
        return HELP_TEXT
    if cmd == "/v":
        from components.tts_stt import tts_stt_toggle

        on = await tts_stt_toggle()
        return f"Голосовой диалог (TTS-STT): {'включён' if on else 'выключен'}."
    if cmd == "/l":
        from components.tts_stt import tts_stt_toggle
        from components.live import live_toggle

        await tts_stt_toggle(False)
        on = await live_toggle()
        return f"Live-режим (экран + микрофон): {'включён' if on else 'выключен'}."
    if cmd == "/p":
        return "Команда /p нужна только в консоли. В чате просто напиши сообщение без /p."
    return f"Неизвестная команда: {cmd}. Введи /h для справки."


async def process_chat_command(text: str) -> None:
    """Run a slash command from the chat window and show the result in chat."""
    from lib.chat_window import add_bot_message

    output = await run_slash_command(text)
    if output:
        add_bot_message(output)
