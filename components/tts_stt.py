import asyncio
from time import time
import re

from app import get_request_queue, get_agent
from lib.tts_rest_services import (
    synthesize_tts, play_audio, stt_transcriber, stt_start, stt_stop,
)
from lib.reasoning_log import save_response
from lib.emotions import parse_emotions, strip_markers
from lib.display import play_emotion
from lib.chat_window import add_user_message, add_bot_message

# |---------- TTS - STT Dialogue code -----------|
# |                                              |

tts_stt_enabled = False
stt_listen_task = None


async def input_from_mic():
    global tts_stt_enabled
    try:
        async for next_phrase in stt_transcriber():
            if next_phrase:
                request_queue = get_request_queue()
                await request_queue.put({"type": "tts", "text": "[Local mic]: " + next_phrase})

    except asyncio.CancelledError:
        print("Mic listening task cancelled")
    except Exception as e:
        raise e


async def tts_stt_toggle(force_on_off = None):
    global tts_stt_enabled, stt_listen_task
    tts_stt_enabled = not tts_stt_enabled
    if force_on_off is not None:
        tts_stt_enabled = force_on_off

    if tts_stt_enabled:
        stt_start(push_to_talk=True)
        stt_listen_task = asyncio.create_task(input_from_mic())
    else:
        if stt_listen_task:
            stt_listen_task.cancel()
            try:
                await stt_listen_task  # wait for it to finish
            except asyncio.CancelledError:
                pass
            stt_listen_task = None

        stt_stop()

    return tts_stt_enabled


def _sanitize_for_tts(text: str) -> str:
    """
    Очищает текст от символов, которые не озвучиваются или ломают синтез речи:
    - удаляет маркдаун-символы (*, _, `, ~, #, >, +, -, =, |, [], {}, () и т.д.)
    - заменяет слэши, обратные слэши, звёздочки, подчёркивания на пробелы
    - удаляет эмодзи и прочие непечатные символы
    - сохраняет буквы, цифры, пробелы и базовую пунктуацию (.,!?;:'-–—)
    - схлопывает множественные пробелы в один
    """
    # Оставляем только буквы, цифры, пробелы, и разрешённые знаки препинания
    allowed = r"[^a-zA-Zа-яА-ЯёЁ0-9\s\.\,\!\?\;\:\'\-\–\—]"
    cleaned = re.sub(allowed, " ", text)
    # Удаляем множественные пробелы
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


MAX_TTS_CHARS = 3000

# Background playback queue: responses are spoken in order, without blocking
# the caller (worker / MAX loop) while the audio plays.
_tts_queue: asyncio.Queue = asyncio.Queue()
_tts_player_task = None

# Runtime switch: when False, agent replies are NOT voiced aloud (text/console only).
voice_output_enabled = True


async def _tts_player_loop() -> None:
    while True:
        emotion, text, synth_task = await _tts_queue.get()
        try:
            # Show the emotion clip first (if any); voice the text only after it ends.
            if emotion:
                video_done = play_emotion(emotion)
                if video_done is not None:
                    await asyncio.to_thread(video_done.wait, 30)
            audio_data = await synth_task
            print("Speaking!")
            await play_audio(audio_data)
            print("Speaking done")
        except Exception as e:
            print(f"TTS playback error: {e}")
            if not synth_task.done():
                synth_task.cancel()
        finally:
            _tts_queue.task_done()


def _ensure_tts_player() -> None:
    global _tts_player_task
    if _tts_player_task is None or _tts_player_task.done():
        _tts_player_task = asyncio.create_task(_tts_player_loop())


async def speak_response(text: str) -> None:
    """Queue an agent response to be voiced fragment by fragment (non-blocking).

    The response is split by emotion markers; each fragment is spoken in order
    and its emotion is shown in the display window. The voice stays unchanged.
    """
    if not text or not voice_output_enabled:
        return
    fragments = parse_emotions(text)
    if not fragments:
        return
    _ensure_tts_player()
    for emotion, fragment in fragments:
        sanitized = _sanitize_for_tts(fragment)
        if not sanitized:
            continue
        if len(sanitized) > MAX_TTS_CHARS:
            sanitized = sanitized[:MAX_TTS_CHARS] + "..."
        # Start TTS generation right now (in parallel with the emotion clip).
        synth_task = asyncio.create_task(synthesize_tts(sanitized))
        await _tts_queue.put((emotion, sanitized, synth_task))


async def speak_plain(text: str) -> None:
    """Queue plain speech without an emotion clip (short service reports)."""
    if not text or not voice_output_enabled:
        return
    sanitized = _sanitize_for_tts(text)
    if not sanitized:
        return
    if len(sanitized) > MAX_TTS_CHARS:
        sanitized = sanitized[:MAX_TTS_CHARS] + "..."
    _ensure_tts_player()
    synth_task = asyncio.create_task(synthesize_tts(sanitized))
    await _tts_queue.put((None, sanitized, synth_task))


async def process_voice_input(text):
    # async def reasoning_callback(thought):
    #     print(" > ...", thought)

    agent = get_agent()
    response_text = await agent.run_with_crash_recovery(
        initial_user_request=text
        # reasoning_callback=reasoning_callback,
    )

    clean = strip_markers(response_text)
    display_text = text
    if display_text.startswith("[Local mic]: "):
        display_text = display_text[len("[Local mic]: "):]
    add_user_message(display_text)
    add_bot_message(clean)
    await speak_response(response_text)
    save_response(clean)

# |                                                |
# |---------- / TTS - STT Dialogue code -----------|
