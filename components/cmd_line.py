from app import get_agent
from components.tts_stt import speak_response
from lib.reasoning_log import save_reasoning, save_response
from lib.emotions import strip_markers
from lib.chat_window import add_bot_message

async def process_command_prompt(text: str) -> None:
    async def reasoning_callback(thought):
        save_reasoning(thought)
        # print(" > ...", thought)  # disabled: reasoning is saved to data/log/ instead

    agent = get_agent()
    response_text = await agent.run_with_crash_recovery(
        initial_user_request="[Command prompt]: \n" + text,
        reasoning_callback=reasoning_callback
    )
    clean = strip_markers(response_text)
    print(" >", clean)
    add_bot_message(clean)
    await speak_response(response_text)
    save_response(clean)
