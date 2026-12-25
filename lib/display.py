"""Emotion display window (Tkinter Toplevel + Pillow + imageio-ffmpeg).

Shows the agent's current emotion as an mp4 clip from ``data/Emotion/``
(fallback: text label) and, optionally, images. The window lives on the shared
Tk thread from ``lib/tk_host.py`` and is driven through a thread-safe queue, so
it never blocks the asyncio event loop.

Emotion clips are matched by the emotion spectrum in their filename, e.g.
``"Смех, шутка, веселье. Вариант 1.mp4"``.
"""

from __future__ import annotations

import queue
import random
import re
import threading
import time
import warnings
from pathlib import Path
from typing import Optional, Union

from loguru import logger

from lib.tk_host import host

# imageio-ffmpeg warns when its output was resized by ffmpeg; harmless.
warnings.filterwarnings("ignore", message="The frame size for reading.*")

DOWNLOADS_DIR = Path(__file__).resolve().parent.parent / "data" / "downloads"
EMOTION_DIR = Path(__file__).resolve().parent.parent / "data" / "Emotion"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
WINDOW_TITLE = "Делирия Фора"
WINDOW_SIZE = "520x260"
EMOTION_BG = "#00FF00"   # green chromakey background
MAX_SIZE = (900, 700)
VIDEO_WIDTH = 480

_VARIANT_RE = re.compile(r"[.,]?\s*(вариант|версия)\s*\d+\s*$", re.IGNORECASE)

# Extra synonyms so free-form agent emotions still map to a clip spectrum.
# Keys must match the spectra present in data/Emotion/ (absent ones are removed).
_ALIASES = {
    "успех": ["успех", "позер", "позёр", "like a boss", "горд", "надмен", "триумф", "босс", "крут", "самоувер", "высокомер"],
    "дизлайк": ["дизлайк", "разочаров", "разочар", "уныл", "тоск", "не понрав", "негатив", "фу"],
    "игра": ["игр", "злая шутка", "издев", "издёв", "насмеш", "подкол", "ирон", "сарказм", "язвит", "тролл", "глумл", "зубоскал"],
    "интерес": ["интерес", "восхищ", "восторг", "нежн", "любопыт", "вниман", "умилен", "заинтерес"],
    "находка": ["находк", "жадн", "жадюг", "ценное предложение", "ценн", "выгод", "нажив", "халяв", "добыч", "сокровищ", "прибыл", "барыш"],
    "нейтрально": ["нейтрал", "скук", "скучн", "безразлич", "спокой", "равнодуш", "апати", "пофиг"],
    "сердитость": ["сердит", "обид", "ворч", "злост", "зл", "гнев", "ярост", "бешен", "агр"],
    "смех": ["смех", "смеш", "шутк", "весел", "радост", "хохот", "хихик", "улыб", "забав", "рж"],
    "сюрприз": ["сюрприз", "удивл", "испуг", "шок", "неожид", "изумл", "ошелом"],
    "недовольство": ["недовол", "раздраж", "возмущ", "досад", "неприят", "ворч", "брюзг", "негодован"],
    "хитрость": ["хитр", "злорад", "замыс", "жуль", "плут", "лукав", "ковар", "обман"],
}

_emotion_groups: Optional[dict] = None
_emotion_groups_lock = threading.Lock()


def _normalize(text: str) -> str:
    return text.lower().replace("ё", "е").strip()


def _get_emotion_groups() -> dict:
    global _emotion_groups
    with _emotion_groups_lock:
        if _emotion_groups is not None:
            return _emotion_groups
        groups: dict = {}
        if EMOTION_DIR.exists():
            for f in EMOTION_DIR.iterdir():
                if f.suffix.lower() != ".mp4":
                    continue
                base = _VARIANT_RE.sub("", f.stem).strip()
                norm = _normalize(base)
                parts = [p.strip() for p in re.split(r"[,.]", base) if p.strip()]
                keywords = set()
                for p in parts:
                    np = _normalize(p)
                    keywords.add(np)
                    for w in re.split(r"\s+", np):
                        if len(w) >= 3:
                            keywords.add(w)
                g = groups.setdefault(norm, {"keywords": set(), "files": []})
                g["keywords"].update(keywords)
                g["files"].append(f)
        _emotion_groups = groups
        return groups


def pick_emotion_clip(emotion: str) -> Optional[Path]:
    """Pick the mp4 whose filename emotion spectrum best matches `emotion`."""
    groups = _get_emotion_groups()
    if not groups:
        return None
    emo = _normalize(emotion or "")
    best_base = None
    best_score = 0
    emo_words = [w for w in re.split(r"[^0-9a-zA-Zа-яА-Я]+", emo) if len(w) >= 3]

    for base, data in groups.items():
        score = 0
        kws = data["keywords"]
        for kw in kws:
            if kw and kw in emo:
                score += 5 if " " in kw else 3
        for anchor, aliases in _ALIASES.items():
            if anchor in base:
                for a in aliases:
                    if a in emo:
                        score += 4
        for ew in emo_words:
            ew_stem = ew[:4]
            for kw in kws:
                if " " in kw:
                    continue
                if kw.startswith(ew_stem) or ew.startswith(kw[:4]):
                    score += 1
        if score > best_score:
            best_score = score
            best_base = base

    if best_base is None or best_score == 0:
        for base in groups:
            if "нейтрально" in base:
                best_base = base
                break
        if best_base is None:
            best_base = random.choice(list(groups))
    return random.choice(groups[best_base]["files"])


class _DisplayWindow:
    """Emotion window updated from other threads via a queue."""

    def __init__(self) -> None:
        self._queue: "queue.Queue" = queue.Queue()
        self._lock = threading.Lock()
        self._started = False
        self._win = None
        self._label = None
        self._photo = None  # keep a reference to the current PhotoImage
        self._video_gen = None
        self._video_after_id = None
        self._video_event: Optional[threading.Event] = None
        self._video_token = 0
        self._sticky_until = 0.0  # keep a shown image instead of emotion clips until then

    def ensure(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        host.submit(self._build)

    def set_text(self, text: str) -> None:
        self.ensure()
        self._queue.put(("text", text))

    def set_image(self, path: Union[str, Path], sticky: bool = False, duration: float = 45.0) -> None:
        self.ensure()
        self._queue.put(("image", str(path), bool(sticky), float(duration)))

    def play_emotion(self, emotion: str) -> threading.Event:
        """Start the emotion clip; returns an Event set when playback ends."""
        self.ensure()
        event = threading.Event()
        self._queue.put(("emotion", emotion, event))
        return event

    def _build(self) -> None:
        try:
            import tkinter as tk
        except Exception as e:
            logger.error(f"Tkinter unavailable: {e}")
            return
        try:
            win = tk.Toplevel(host.root)
            win.title(WINDOW_TITLE)
            win.geometry(f"{WINDOW_SIZE}+40+40")
            win.configure(bg=EMOTION_BG)
            label = tk.Label(
                win,
                text="",
                font=("Segoe UI", 22),
                wraplength=480,
                justify="center",
                bg=EMOTION_BG,
                fg="#000000",
            )
            label.pack(expand=True, fill="both")
            self._win = win
            self._label = label

            def cancel_after() -> None:
                if self._video_after_id is not None:
                    try:
                        win.after_cancel(self._video_after_id)
                    except Exception:
                        pass
                    self._video_after_id = None

            def stop_current() -> None:
                self._video_token += 1
                cancel_after()
                if self._video_gen is not None:
                    try:
                        self._video_gen.close()
                    except Exception:
                        pass
                    self._video_gen = None
                if self._video_event is not None:
                    self._video_event.set()
                    self._video_event = None

            def show_text(text: str) -> None:
                self._photo = None
                try:
                    win.geometry(WINDOW_SIZE)
                except Exception:
                    pass
                label.config(image="", text=text)

            def set_image_widget(path: str) -> None:
                try:
                    from PIL import Image, ImageTk

                    img = Image.open(path)
                    img.thumbnail(MAX_SIZE)
                    self._photo = ImageTk.PhotoImage(img)
                    label.config(image=self._photo, text="")
                    w, h = img.size
                    try:
                        win.geometry(f"{max(int(w), 200)}x{max(int(h), 200)}")
                    except Exception:
                        pass
                except Exception as e:
                    logger.error(f"Failed to load image {path}: {e}")

            def start_video(path: Path, event: threading.Event, emotion: str) -> None:
                try:
                    import imageio_ffmpeg
                except Exception as e:
                    logger.warning(f"Video playback unavailable: {e}")
                    show_text(emotion)
                    event.set()
                    return
                try:
                    gen = imageio_ffmpeg.read_frames(
                        str(path),
                        pix_fmt="rgb24",
                        output_params=["-vf", f"scale={VIDEO_WIDTH}:-2"],
                    )
                    meta = next(gen)
                except Exception as e:
                    logger.error(f"Failed to start video {path.name}: {e}")
                    show_text(emotion)
                    event.set()
                    return
                try:
                    from PIL import Image, ImageTk
                except Exception as e:
                    logger.warning(f"Pillow/ImageTk unavailable: {e}")
                    show_text(emotion)
                    event.set()
                    try:
                        gen.close()
                    except Exception:
                        pass
                    return

                size = meta["size"]
                fps = float(meta.get("fps") or 30.0)
                self._video_gen = gen
                self._video_event = event
                token = self._video_token
                try:
                    win.geometry(f"{size[0]}x{size[1]}")
                except Exception:
                    pass
                started = time.monotonic()
                frame_idx = 0

                def finish() -> None:
                    cancel_after()
                    if self._video_gen is not None:
                        try:
                            self._video_gen.close()
                        except Exception:
                            pass
                        self._video_gen = None
                    if self._video_event is not None:
                        self._video_event.set()
                        self._video_event = None

                def step() -> None:
                    nonlocal frame_idx
                    if token != self._video_token:
                        return
                    try:
                        frame = next(gen)
                    except StopIteration:
                        self._video_after_id = None
                        finish()
                        return
                    except Exception as e:
                        logger.error(f"Video frame error {path.name}: {e}")
                        self._video_after_id = None
                        finish()
                        return
                    try:
                        img = Image.frombytes("RGB", size, frame)
                        self._photo = ImageTk.PhotoImage(img)
                        label.config(image=self._photo, text="")
                    except Exception as e:
                        logger.error(f"Video display error: {e}")
                    frame_idx += 1
                    delay = started + frame_idx / fps - time.monotonic()
                    self._video_after_id = win.after(max(1, int(delay * 1000)), step)

                step()

            def poll() -> None:
                try:
                    while True:
                        item = self._queue.get_nowait()
                        kind = item[0]
                        if kind == "text":
                            stop_current()
                            self._sticky_until = 0.0
                            show_text(item[1])
                        elif kind == "image":
                            stop_current()
                            _, path, sticky, duration = item
                            self._sticky_until = time.monotonic() + duration if sticky else 0.0
                            set_image_widget(path)
                        elif kind == "emotion":
                            _, emotion, event = item
                            if self._sticky_until > time.monotonic():
                                # Keep a generated/shown image visible while the reply is voiced.
                                event.set()
                                continue
                            self._sticky_until = 0.0
                            stop_current()
                            path = pick_emotion_clip(emotion)
                            if path is None:
                                show_text(emotion)
                                event.set()
                            else:
                                start_video(path, event, emotion)
                except queue.Empty:
                    pass
                win.after(50, poll)

            win.after(50, poll)
        except Exception as e:
            logger.error(f"Display window failed: {e}")


_window = _DisplayWindow()


def init_display() -> None:
    """Create/show the emotion display window."""
    _window.ensure()


def show_emotion(text: str) -> None:
    """Update the window with the current emotion label (text mode)."""
    _window.set_text(text)


def play_emotion(emotion: str) -> threading.Event:
    """Play the mp4 clip matching `emotion`; Event is set when it finishes."""
    return _window.play_emotion(emotion)


def show_image(path: Union[str, Path], sticky: bool = False, duration: float = 45.0) -> None:
    """Display an image in the window.

    With ``sticky=True`` the image stays visible for ``duration`` seconds even
    while TTS reply fragments would normally switch the window to emotion clips.
    """
    _window.set_image(path, sticky=sticky, duration=duration)


def pick_random_download() -> Optional[Path]:
    """Return a random image path from data/downloads/, or None."""
    if not DOWNLOADS_DIR.exists():
        logger.warning(f"Downloads dir not found: {DOWNLOADS_DIR}")
        return None
    images = [f for f in DOWNLOADS_DIR.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    if not images:
        logger.warning("No images in data/downloads/")
        return None
    return random.choice(images)


def show_random_download() -> bool:
    """Show a random image from data/downloads/ in the window."""
    p = pick_random_download()
    if p is None:
        return False
    logger.info(f"Showing image: {p.name}")
    show_image(p)
    return True
