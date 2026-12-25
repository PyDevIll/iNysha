import asyncio
from builtin_tools.vision_tools import analyze_dynamic_scene
from lib.tts_rest_services import stt_transcriber, stt_start, stt_stop
from components.tts_stt import speak_response
from lib.reasoning_log import save_response
from lib.emotions import strip_markers
from lib.chat_window import add_bot_message
from app import get_request_queue, get_agent

from time import time


live_checker_task = None
update_audio_task = None
update_vision_task = None

live_enabled = False
last_scene_update_time = time()
SCENE_MINIMAL_UPDATE_PERIOD = 30    # seconds
SCENE_MONITOR = 2
IDLE_REACTION_PERIOD = 5 * 60       # seconds of silence before Deliria reacts on her own

last_voice_activity_time = time()
idle_reaction_done = False          # don't repeat an idle reaction until the user speaks again
idle_scene_pending = False          # waiting for fresh vision to send the idle scene

# scene data for LLM
live_scene_request: dict = None


def _mark_voice_activity():
    """Reset the silence timer and allow a future idle reaction again."""
    global last_voice_activity_time, idle_reaction_done, idle_scene_pending
    last_voice_activity_time = time()
    idle_reaction_done = False
    idle_scene_pending = False


async def update_live_audio():
    global live_scene_request
    try:
        async for next_phrase in stt_transcriber():
            if next_phrase:
                _mark_voice_activity()
                live_scene_request["audio_transcription"] += f'.\n{next_phrase}'
                print("[Audio]: Speech captured: ", next_phrase)

    except asyncio.CancelledError:
        print("Mic listening task cancelled")
    except Exception as e:
        raise e


async def update_live_vision():
    global live_scene_request
    print("[Vision]: Started scene capturing and analysis")
    try:
        live_scene_request["vision_analysis"] = await analyze_dynamic_scene(monitor=SCENE_MONITOR, num_frames=5)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        print(f"[Vision]: Scene analysis failed: {e}")
        live_scene_request["vision_analysis"] = f"[Vision analysis failed: {e}]"
    print("[Vision]: Scene analysis done")


def _clear_live_scene():
    global live_scene_request
    live_scene_request = {
        'audio_transcription': '',
        'vision_analysis': '',
    }


def _live_scene_is_ready():
    _scene_is_ready = live_scene_request["audio_transcription"] and len(live_scene_request["vision_analysis"]) > 10
    _scene_is_ready = (_scene_is_ready and (time() - last_scene_update_time) > SCENE_MINIMAL_UPDATE_PERIOD)
    return _scene_is_ready


def _live_scene_request_to_str():
    _llm_request = [
        "# [Live scene]",
        "## [Local mic]:",
        live_scene_request['audio_transcription'],
        "---\n",
        "## [Vision]:",
        live_scene_request['vision_analysis'],
        "---\n"
    ]
    return '\n'.join(_llm_request)


def _live_idle_request_to_str():
    _llm_request = [
        "# [Live scene — idle]",
        "Пользователь уже 5 минут молчит и не говорил с тобой голосом.",
        "Прояви инициативу самостоятельно, без его реплики: коротко отреагируй на то, что сейчас происходит на экране.",
        "Если пользователь не ответит голосом, не повторяй эту реакцию.",
        "---\n",
        "## [Local mic]:",
        "(тишина)",
        "---\n",
        "## [Vision]:",
        live_scene_request['vision_analysis'],
        "---\n"
    ]
    return '\n'.join(_llm_request)


# --- Live scene checker and sender to LLM ---
async def live_scene_checker():
    global last_scene_update_time, update_vision_task, idle_reaction_done, idle_scene_pending
    while True:
        await asyncio.sleep(1)

        # After 5 minutes of silence let Deliria react on her own — once,
        # until the user speaks to her by voice again.
        if (
            not idle_reaction_done
            and not idle_scene_pending
            and (time() - last_voice_activity_time) >= IDLE_REACTION_PERIOD
        ):
            idle_reaction_done = True
            idle_scene_pending = True
            print("[Live]: 5 minutes of silence — preparing autonomous reaction")
            _clear_live_scene()
            if not update_vision_task or update_vision_task.done():
                update_vision_task = asyncio.create_task(update_live_vision())

        if idle_scene_pending:
            if len(live_scene_request.get('vision_analysis') or "") > 10:
                idle_scene_pending = False
                last_scene_update_time = time()
                llm_request = _live_idle_request_to_str()
                print("[Live]: Idle scene is sent to LLM: ", repr(llm_request[:100]), "...")
                _clear_live_scene()
                request_queue = get_request_queue()
                await request_queue.put({"type": "live", "scene": llm_request})
            else:
                print("[Live]: Waiting for idle vision analysis...")
            continue

        if _live_scene_is_ready():
            print("[Live]: Scene is ready")
            last_scene_update_time = time()
            llm_request = _live_scene_request_to_str()
            print("[Live]: ", llm_request)
            _clear_live_scene()
            # send request to LLM
            request_queue = get_request_queue()
            await request_queue.put({"type": "live", "scene": llm_request})
        else:
            print("[Live]: Scene is not ready")


# --- Trigger to start vision analysis ---
# only sync!
def _start_speech_callback(voice_frames_count):
    global update_vision_task
    _mark_voice_activity()
    if not update_vision_task or update_vision_task.done():
        print("[Audio]: Vision analysis triggered with voice", f"({voice_frames_count})")
        update_vision_task = asyncio.create_task(update_live_vision())


def start_live():
    global live_enabled, live_checker_task, update_audio_task
    global last_voice_activity_time, idle_reaction_done, idle_scene_pending
    _clear_live_scene()
    last_voice_activity_time = time()
    idle_reaction_done = False
    idle_scene_pending = False
    live_checker_task = asyncio.create_task(live_scene_checker())
    update_audio_task = asyncio.create_task(update_live_audio())
    live_enabled = True
    stt_start(speech_callback=_start_speech_callback, push_to_talk=True)


async def stop_live():
    global live_enabled, live_checker_task, update_audio_task, update_vision_task
    global idle_reaction_done, idle_scene_pending
    if update_vision_task:
        update_vision_task.cancel()
        try:
            await update_vision_task
        except asyncio.CancelledError:
            pass
        update_vision_task = None

    if update_audio_task:
        update_audio_task.cancel()
        try:
            await update_audio_task
        except asyncio.CancelledError:
            pass
        update_audio_task = None

    if live_checker_task:
        live_checker_task.cancel()
        try:
            await live_checker_task
        except asyncio.CancelledError:
            pass
        live_checker_task = None

    _clear_live_scene()
    idle_reaction_done = False
    idle_scene_pending = False
    live_enabled = False
    stt_stop()


async def live_toggle():
    global live_enabled
    live_enabled = not live_enabled
    if live_enabled:
        start_live()
    else:
        await stop_live()
    return live_enabled


async def process_live_scene(scene_text):
    print("[Live]: Scene is sent to LLM: ", repr(scene_text[:100]), "...")
    agent = get_agent()
    response_text = await agent.run_with_crash_recovery(
        initial_user_request=scene_text
        # reasoning_callback=reasoning_callback,
    )

    if response_text:
        clean = strip_markers(response_text)
        add_bot_message(clean)
        await speak_response(response_text)
        save_response(clean)
