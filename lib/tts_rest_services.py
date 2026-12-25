import httpx
import os
import sys
import array
import wave
import asyncio
import ctypes
from pathlib import Path
from time import time

import atexit


TTS_RATE = 48000
STT_RATE = 8000
STT_LISTEN_TIME = 3     # seconds between spoken phrases
STT_MAX_AUDIO_QUEUE_LEN = 10

stt_audio_queue = []
stt_last_request_time = time()
stt_audio_stream = None
stt_listen_task = None

# Push-to-talk (PTT): microphone records only while the V key is held.
PTT_KEY_VK = 0x56       # virtual-key code for 'V'
PTT_POLL_INTERVAL = 0.03
PTT_MIN_FRAMES = 3      # ~0.18 sec minimum utterance
PTT_MAX_FRAMES = 500    # ~30 sec cap; send early if held longer
push_to_talk_enabled = False
ptt_key_down = False
stt_flush_requested = False
ptt_watcher_task = None


def _is_v_key_down() -> bool:
    """Return True while the V key is held (Windows global key state)."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(PTT_KEY_VK) & 0x8000)
    except Exception:
        return False


async def _ptt_watcher():
    """Track V key press/release and force STT flush on release."""
    global ptt_key_down, stt_flush_requested
    was_down = _is_v_key_down()
    try:
        while True:
            down = _is_v_key_down()
            if down and not was_down:
                ptt_key_down = True
                stt_flush_requested = False
                print("[PTT]: V pressed — recording...")
            elif not down and was_down:
                ptt_key_down = False
                stt_flush_requested = True
                print("[PTT]: V released — sending to STT")
            was_down = down
            await asyncio.sleep(PTT_POLL_INTERVAL)
    except asyncio.CancelledError:
        print("PTT watcher cancelled")
        raise

def _audio_stats(pcm: bytes) -> tuple[int, int]:
    """Return (RMS, peak) of 16-bit mono PCM samples."""
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    if not samples:
        return 0, 0
    peak = max(max(samples), -min(samples))
    rms = int((sum(s * s for s in samples) / len(samples)) ** 0.5)
    return rms, peak


def _save_stt_debug_wav(pcm: bytes) -> None:
    """Save the last recorded utterance to data/log/last_ptt.wav for diagnostics."""
    try:
        out_dir = Path(__file__).resolve().parent.parent / "data" / "log"
        out_dir.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_dir / "last_ptt.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(STT_RATE)
            w.writeframes(pcm)
    except Exception as e:
        print(f"[STT]: Failed to save debug wav: {e}")


def stt_collect_for_transcribing(audio_bytes):
    global stt_last_request_time
    stt_last_request_time = time()
    pcm = b''.join(audio_bytes)
    stt_audio_queue.append(pcm)
    rms, peak = _audio_stats(pcm)
    duration = len(pcm) / (STT_RATE * 2)
    print(
        f"Audio for STT appended to queue. Size = {len(stt_audio_queue)} | "
        f"{duration:.2f}s, RMS={rms}, peak={peak}"
    )
    _save_stt_debug_wav(pcm)


# |----------------|
# |--- Speaking ---|
# |----------------|

async def _tts_synthesizer(
        text: str,
        lang: str = 'ru-RU',
        speed: float = 1.2,
        format: str = 'lpcm',

    ):
    api_key = os.environ.get("YANDEX_SPEECH_API_KEY", "")
    url = 'https://tts.api.cloud.yandex.net/speech/v1/tts:synthesize'
    data = {
        'text': text,
        'lang': lang,
        'voice': 'jane', #'marina' 'friendly', 'alena', 'good'
        'emotion': 'evil',
        'format': format,
        'sampleRateHertz': TTS_RATE,
        'speed': speed
    }
    headers = {
        "Authorization": f"Api-Key {api_key}",
    }

    async with httpx.AsyncClient() as client:
        async with client.stream("POST", url, headers=headers, data=data) as response:
            if response.status_code != 200:
                # Read the error body (if any) before raising
                error_body = await response.aread()
                raise RuntimeError(
                    f"Invalid response received: code: {response.status_code}, "
                    f"message: {error_body.decode()}"
                )

            # Yield audio chunks as they arrive
            async for chunk in response.aiter_bytes():
                yield chunk
    print("Finished synthesizing")


def play_pydub(chunk, rate):
    """Play raw 16-bit mono PCM through the shared PyAudio instance.

    Avoids pydub.playback, which needs simpleaudio or ffplay (neither is
    available here). PyAudio is already a dependency for microphone input.
    """
    if chunk:
        print("Playing...")
        stream = audio.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=rate,
            output=True,
        )
        try:
            stream.write(chunk)
        finally:
            stream.stop_stream()
            stream.close()
        print("Playing done")


async def synthesize_tts(text: str) -> bytes:
    """Synthesize text to raw 16-bit mono PCM bytes (no playback)."""
    audio_data = b""
    async for audio_chunk in _tts_synthesizer(text):
        audio_data += audio_chunk
    return audio_data


async def play_audio(audio_data: bytes) -> None:
    """Play raw PCM bytes through the local audio device."""
    try:
        await asyncio.to_thread(play_pydub, audio_data, TTS_RATE)
    except asyncio.CancelledError:
        print("TTS Speaker: cancelled")
    except (OSError, IOError):
        print("TTS Speaker: stream closed, stopping")
    except Exception as e:
        print(f"TTS Speaker: unexpected error: {e}")


async def tts_speak(text):
    print("TTS started!")

    print("Озвучиваемый текст:", text)
    audio_data = await synthesize_tts(text)
    print("TTS ended")
    print('Speaking!')
    await play_audio(audio_data)
    print('Speaking done')


# |----------------|
# |-- Listening ---|
# |----------------|

import webrtcvad
import collections
import pyaudio

# Настройки потокового распознавания.
FORMAT = pyaudio.paInt16
CHANNELS = 1
FRAME_MS = 30
FRAME_SIZE = int(STT_RATE * FRAME_MS / 1000)
FRAME_BYTES = FRAME_SIZE * 2
MINIMAL_VOICE_FRAMES = 10

audio = pyaudio.PyAudio()

def _transcribe_yandex_bytes(
    audio_bytes: bytes,
    lang: str = "ru-RU",
):
    """Send raw audio bytes to Yandex SpeechKit STT API and return result."""
    url = "https://stt.api.cloud.yandex.net/speech/v1/stt:recognize"
    api_key = os.environ.get("YANDEX_SPEECH_API_KEY", "")
    if not api_key:
        return {"ok": False, "error": "YANDEX_SPEECH_API_KEY env var not set"}
    params = {
        "topic": "general",
        "lang": lang,
        "format": "lpcm",
        "sampleRateHertz": STT_RATE,
        "rawResults": True,
        "literature_text": True
    }
    headers = {
        "Authorization": f"Api-Key {api_key}",
        "Content-Type": "audio/x-pcm;bit=16;rate=8000"  # Правильный MIME-тип
    }
    try:
        with httpx.Client() as client:
            resp = client.post(
                url,
                params=params,
                headers=headers,
                content=audio_bytes,
                timeout=120.0,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("result", "")
            if not text:
                return {"ok": False, "error": "Empty recognition result"}
            return {
                "ok": True,
                "text": text,
                "language": lang,
                "model": "yandex-speechkit-stt",
            }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def stt_listen_and_collect(speech_callback):
    vad = webrtcvad.Vad(3)
    last_frames = collections.deque(maxlen=10)
    voice_frames = []
    voice_frames_count = 0
    voice_started = False
    stream = stt_audio_stream
    long_speech = False     # whether the speech is long enough
    speech_cooldown = 0.3   # seconds for quiet endings
    last_voice_frame_time = time()

    # PTT buffer: raw mic frames captured while V is held.
    ptt_frames = []
    ptt_callback_fired = False

    while True:
        try:
            # Use asyncio.to_thread, but catch CancelledError explicitly
            data = await asyncio.to_thread(stream.read, FRAME_BYTES)
        except asyncio.CancelledError:
            print("STT listener cancelled")
            break
        except (OSError, IOError) as e:
            print("STT listener: stream closed, stopping")
            break
        except Exception as e:
            print(f"STT listener: unexpected error: {e}")
            break

        # Убедимся, что кадр имеет правильный размер
        if len(data) != FRAME_BYTES * 2:
            print(f"STT listener: invalid frame size {len(data)}, skipping")
            continue

        # Push-to-talk: record raw audio only while V is held, send on release.
        # VAD is not required here — PTT already gives explicit speech bounds.
        if push_to_talk_enabled:
            if ptt_key_down:
                ptt_frames.append(data)
                if speech_callback and not ptt_callback_fired and len(ptt_frames) >= PTT_MIN_FRAMES:
                    ptt_callback_fired = True
                    speech_callback(len(ptt_frames))
                if len(ptt_frames) >= PTT_MAX_FRAMES:
                    print("[PTT]: Max length reached — sending to STT")
                    stt_collect_for_transcribing(ptt_frames)
                    ptt_frames.clear()
                    ptt_callback_fired = False
            else:
                if len(ptt_frames) >= PTT_MIN_FRAMES:
                    print("Voice frames captured (PTT release)", len(ptt_frames))
                    stt_collect_for_transcribing(ptt_frames)
                elif ptt_frames:
                    print(f"[PTT]: Utterance too short ({len(ptt_frames)} frames), skipped")
                ptt_frames.clear()
                ptt_callback_fired = False
            continue

        # Обработка VAD
        is_speech = vad.is_speech(data, STT_RATE, FRAME_SIZE)

        if is_speech:
            if not voice_started:
                voice_frames.append(b''.join(last_frames))
            voice_started = True
            voice_frames.append(data)
            voice_frames_count += 1
            # --- long speech reaction ---
            if speech_callback:
                if voice_frames_count >= MINIMAL_VOICE_FRAMES:
                    speech_callback(voice_frames_count)
            # ----------------------------
            last_voice_frame_time = time()

            print("", end="\r")
            print("VOICE", voice_frames_count, end='')
        else:
            if voice_started:
                if voice_frames_count >= MINIMAL_VOICE_FRAMES:
                    long_speech = True
                    last_frames.clear()
                else:
                    if long_speech:
                        last_frames.clear()
                        print("Short piece appended to speech")
                    else:
                        print("No record - too short")
            voice_started = False

        if long_speech:
            if (time() - last_voice_frame_time) >= speech_cooldown:
                print("Voice frames captured", voice_frames_count)
                stt_collect_for_transcribing(voice_frames)
                long_speech = False
                voice_frames.clear()
                voice_frames_count = 0
                last_frames.clear()
            else:
                print("Cooldown... speak on")

        last_frames.append(data)


def stt_start_audio_stream():
    global stt_audio_stream
    try:
        info = audio.get_default_input_device_info()
        print(
            f"[STT]: Input device: {info.get('name')} "
            f"(index {info.get('index')}, default rate {info.get('defaultSampleRate')})"
        )
    except Exception as e:
        print(f"[STT]: Could not read default input device info: {e}")
    print("Chunk size:", FRAME_BYTES)
    stt_audio_stream = audio.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=STT_RATE,
        input=True,
        frames_per_buffer=FRAME_BYTES
    )


def stt_stop_audio_stream():
    global stt_audio_stream
    if stt_audio_stream:
        try:
            stt_audio_stream.stop_stream()
            stt_audio_stream.close()
        except Exception as e:
            print(f"Error closing stream: {e}")
        finally:
            stt_audio_stream = None


async def stt_transcriber():
    global stt_last_request_time, stt_flush_requested
    while True:
        # Poll faster in PTT mode so a released utterance is processed quickly.
        await asyncio.sleep(0.3 if push_to_talk_enabled else 1)
        if len(stt_audio_queue) > 0:
            if  stt_flush_requested or ((time() - stt_last_request_time) >= STT_LISTEN_TIME) or (len(stt_audio_queue) > STT_MAX_AUDIO_QUEUE_LEN):
                stt_flush_requested = False
                print('Send collected audio for transcription')
                audio_bytes = b''.join(stt_audio_queue)
                stt_audio_queue.clear()
                # play_pydub(audio_bytes, STT_RATE)
                stt_result = _transcribe_yandex_bytes(audio_bytes)
                print(stt_result)
                if not stt_result.get("text"):
                    print(
                        "[STT]: Пустой результат распознавания. Проверь микрофон "
                        "(последняя запись сохранена в data/log/last_ptt.wav) — "
                        "возможно, в запись попала тишина или выбрано не то устройство ввода."
                    )
                yield stt_result.get("text")


def stt_start(speech_callback = None, push_to_talk: bool = True):
    global stt_listen_task, ptt_watcher_task
    global push_to_talk_enabled, ptt_key_down, stt_flush_requested
    push_to_talk_enabled = push_to_talk
    ptt_key_down = False
    stt_flush_requested = False
    stt_audio_queue.clear()
    stt_start_audio_stream()
    stt_listen_task = asyncio.create_task(stt_listen_and_collect(speech_callback))
    if push_to_talk:
        ptt_watcher_task = asyncio.create_task(_ptt_watcher())


def stt_stop():
    global stt_audio_stream, stt_listen_task, ptt_watcher_task
    global push_to_talk_enabled, ptt_key_down, stt_flush_requested
    stt_stop_audio_stream()
    stt_audio_queue.clear()
    if stt_listen_task and not stt_listen_task.done():
        stt_listen_task.cancel()
    stt_listen_task = None
    if ptt_watcher_task and not ptt_watcher_task.done():
        ptt_watcher_task.cancel()
    ptt_watcher_task = None
    push_to_talk_enabled = False
    ptt_key_down = False
    stt_flush_requested = False


atexit.register(audio.terminate)
