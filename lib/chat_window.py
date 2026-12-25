"""Separate chat window (Tkinter Toplevel): input field + scrolling history.

- User messages are shown in green, bot messages in red.
- Background is chromakey blue.
- History lives only in memory (lost when the app stops).
- Runs on the shared Tk thread (``lib/tk_host.py``) as its own Toplevel window.
"""

from __future__ import annotations

import queue
import threading
from typing import Optional

from loguru import logger

from lib.tk_host import host
from lib.stop_words import is_stop_command

WINDOW_TITLE = "Делирия Фора — чат"
WINDOW_SIZE = "640x720"
BG_COLOR = "#0000FF"        # chromakey blue
USER_COLOR = "#00FF00"      # green
BOT_COLOR = "#FF3333"       # red
INPUT_FG = "#FFFFFF"
FONT_FAMILY = "Crystal"
FONT_SIZE = 14


class _ChatWindow:
    def __init__(self) -> None:
        self._queue: "queue.Queue" = queue.Queue()
        self._lock = threading.Lock()
        self._started = False
        self._loop = None
        self._request_queue = None
        self._stop_handler = None
        self._command_handler = None

    def configure(self, request_queue=None, loop=None, stop_handler=None, command_handler=None) -> None:
        self._request_queue = request_queue
        self._loop = loop
        self._stop_handler = stop_handler
        self._command_handler = command_handler

    def ensure(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        host.submit(self._build)

    def add_message(self, sender: str, text: str) -> None:
        self.ensure()
        self._queue.put(("message", sender, text))

    def _send(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self._queue.put(("message", "user", text))
        if is_stop_command(text):
            if self._loop is not None and self._stop_handler is not None:
                try:
                    self._loop.call_soon_threadsafe(self._stop_handler)
                except Exception as e:
                    logger.error(f"Chat window: failed to trigger stop handler: {e}")
            else:
                logger.warning("Chat window: stop handler is not configured")
            return
        if text.startswith("/"):
            if self._loop is not None and self._command_handler is not None:
                try:
                    self._loop.call_soon_threadsafe(self._command_handler, text)
                except Exception as e:
                    logger.error(f"Chat window: failed to trigger command handler: {e}")
            else:
                logger.warning("Chat window: command handler is not configured")
            return
        if self._request_queue is not None and self._loop is not None:
            payload = {"type": "user", "prompt": text}
            try:
                self._loop.call_soon_threadsafe(self._request_queue.put_nowait, payload)
            except Exception as e:
                logger.error(f"Chat window: failed to queue user message: {e}")
        else:
            logger.warning("Chat window: request queue is not configured")

    def _build(self) -> None:
        try:
            import tkinter as tk
        except Exception as e:
            logger.error(f"Tkinter unavailable: {e}")
            return
        if host.root is None:
            logger.error("Chat window: Tk root is not available")
            return
        try:
            win = tk.Toplevel(host.root)
            win.title(WINDOW_TITLE)
            win.geometry(f"{WINDOW_SIZE}+600+40")
            win.configure(bg=BG_COLOR)

            chat = tk.Text(
                win,
                bg=BG_COLOR,
                fg=INPUT_FG,
                font=(FONT_FAMILY, FONT_SIZE),
                wrap="word",
                state="disabled",
                relief="flat",
                padx=10,
                pady=10,
            )
            chat.pack(fill="both", expand=True)
            chat.tag_config("user", foreground=USER_COLOR)
            chat.tag_config("bot", foreground=BOT_COLOR)

            entry = tk.Entry(
                win,
                bg=BG_COLOR,
                fg=INPUT_FG,
                insertbackground=INPUT_FG,
                font=(FONT_FAMILY, FONT_SIZE),
                relief="flat",
            )
            entry.pack(fill="x", padx=10, pady=10)
            entry.focus_set()

            def _append(sender: str, text: str) -> None:
                tag = "user" if sender == "user" else "bot"
                label = "Ты" if sender == "user" else "Делирия"
                chat.configure(state="normal")
                chat.insert("end", f"{label}: {text}\n", tag)
                chat.see("end")
                chat.configure(state="disabled")

            def _on_send(event=None) -> None:
                value = entry.get()
                entry.delete(0, "end")
                self._send(value)

            def _chat_copy(event=None):
                try:
                    selected = chat.get("sel.first", "sel.last")
                except tk.TclError:
                    return "break"
                win.clipboard_clear()
                win.clipboard_append(selected)
                return "break"

            def _entry_copy(event=None):
                try:
                    selected = entry.selection_get()
                except tk.TclError:
                    return "break"
                win.clipboard_clear()
                win.clipboard_append(selected)
                return "break"

            def _entry_paste(event=None):
                try:
                    text = win.clipboard_get()
                except tk.TclError:
                    return "break"
                try:
                    if entry.selection_present():
                        entry.delete("sel.first", "sel.last")
                    entry.insert("insert", text)
                except tk.TclError:
                    pass
                return "break"

            def _entry_cut(event=None):
                _entry_copy()
                try:
                    entry.delete("sel.first", "sel.last")
                except tk.TclError:
                    pass
                return "break"

            def _entry_select_all(event=None):
                entry.selection_range(0, "end")
                entry.icursor("end")
                return "break"

            chat.bind("<Control-c>", _chat_copy)
            chat.bind("<Control-C>", _chat_copy)
            entry.bind("<Return>", _on_send)
            entry.bind("<Control-c>", _entry_copy)
            entry.bind("<Control-C>", _entry_copy)
            entry.bind("<Control-v>", _entry_paste)
            entry.bind("<Control-V>", _entry_paste)
            entry.bind("<Control-x>", _entry_cut)
            entry.bind("<Control-X>", _entry_cut)
            entry.bind("<Control-a>", _entry_select_all)
            entry.bind("<Control-A>", _entry_select_all)

            def _poll() -> None:
                try:
                    while True:
                        item = self._queue.get_nowait()
                        if item[0] == "message":
                            _, sender, text = item
                            _append(sender, text)
                except queue.Empty:
                    pass
                win.after(50, _poll)

            win.after(50, _poll)
        except Exception as e:
            logger.error(f"Chat window failed: {e}")


_window = _ChatWindow()


def init_chat_window(request_queue=None, loop=None, stop_handler=None, command_handler=None) -> None:
    """Configure the input bridge/command handlers and open the chat window."""
    _window.configure(request_queue, loop, stop_handler, command_handler)
    _window.ensure()


def add_message(sender: str, text: str) -> None:
    """Add a message to the chat window ('user' or 'bot')."""
    if text:
        _window.add_message(sender, text)


def add_user_message(text: str) -> None:
    add_message("user", text)


def add_bot_message(text: str) -> None:
    add_message("bot", text)
