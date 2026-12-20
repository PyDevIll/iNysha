"""Single Tkinter thread hosting multiple Toplevel windows.

Creating several ``tk.Tk()`` roots in different threads is unreliable because
Tkinter is not thread-safe. This module owns one hidden root in a daemon thread
and lets other modules create their own ``Toplevel`` windows on that thread via
``host.submit(fn)``.
"""

from __future__ import annotations

import queue
import threading
from typing import Callable, Optional

from loguru import logger


class _TkHost:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._tasks: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._ready = threading.Event()
        self.root = None

    def ensure(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
        self._ready.wait(timeout=10)

    def submit(self, fn: Callable[[], None]) -> None:
        """Schedule ``fn`` to run on the Tk thread (non-blocking)."""
        self.ensure()
        self._tasks.put(fn)

    def _run(self) -> None:
        try:
            import tkinter as tk
        except Exception as e:
            logger.error(f"Tkinter unavailable: {e}")
            self._ready.set()
            return
        try:
            root = tk.Tk()
            root.withdraw()  # hidden root; windows are Toplevels
            self.root = root
            self._ready.set()

            def poll() -> None:
                try:
                    while True:
                        fn = self._tasks.get_nowait()
                        try:
                            fn()
                        except Exception as e:
                            logger.error(f"Tk task failed: {e}")
                except queue.Empty:
                    pass
                root.after(50, poll)

            root.after(50, poll)
            root.mainloop()
        except Exception as e:
            logger.error(f"Tk host failed: {e}")
            self._ready.set()


host = _TkHost()
