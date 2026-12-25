# AGENTS.md

Async Python agent ("iНюша" / `DELIRIA`) with an OpenAI-compatible tool-calling loop. No tests, lint, CI, or build system — verification is running the app or exercising tools.

## Run

- Entry point: `python main.py` (loads `.env`, then `app.start_app()`). Needs a populated `.env`; the app cannot start without API keys.
- Windows + Python 3.12 venv at `.venv` (`pip install -r requirements.txt`).
- `requirements.txt` is incomplete: `main.py:1` imports `truststore`, and `builtin_tools/fs_tools.py` lazily imports `docxpy` — neither is listed. Install them manually if missing.

## Required `.env` keys

`DEEPSEEK_API_KEY` (main LLM + vision; per-agent override `DEEPSEEK_API_KEY_<NAME>`), `DEEPSEEK_API_ENDPOINT` (vision), `YANDEX_SPEECH_API_KEY` (TTS/STT only), `TAVILY_API_KEY`, `MAX_BOT_TOKEN`. `.env` is gitignored — never commit it or hardcode keys.

## Wiring

- `main.py` -> `app.start_app()` starts: sequential request `worker()`, MAX deferred-reply loop, FastAPI webhook on `0.0.0.0:8000` (`POST /max-webhook`), and stdin command loop.
- `agent.py` runs the loop (max 15 iterations). Tools execute in parallel with a 120s per-tool timeout. LLM calls go through `deepseek-harness` (`DeepSeekHarness`, a sync wrapper around `openai.OpenAI`; called via `asyncio.to_thread`), canonical model `deepseek-flash` (`deepseek-v4-flash` is a legacy alias). `lib/deepseek_api.py::make_deepseek_client()` resolves `DEEPSEEK_API_KEY_<NAME>` → `DEEPSEEK_API_KEY` and `DEEPSEEK_API_ENDPOINT` (fallback `https://api.deepseek.com`); both the agent and vision (`builtin_tools/vision_tools.py`, `deepseek-flash` multimodal) use it. Only voice (TTS/STT) uses Yandex.
- `tool_registry.py` is a singleton (`get_registry()` auto-registers builtins on first access). `reload_tools` hot-reloads `builtin_tools` submodules + package `__init__.py` without restart.
- `context_manager.py` `ContextPool`: 4-layer memory, auto LLM compression via a helper agent, emergency save every 5 messages to `data/emergency_save.json`, crash recovery on init.
- Circular-import pattern: `components/*` import `app` at module level; `app.py` imports components lazily **inside functions**. Keep it that way.
- Incoming MAX attachments auto-download to `data/downloads/`.
- If the agent already sent a reply via `max_send_message` / `max_send_voice` / `max_send_file`, the final answer is not sent again: `components/max.py` checks `agent.executed_tools` (populated in `agent.py`).
- Local replies (`/p`, `/v` voice dialogue, live mode) are voiced via Yandex TTS: `components/tts_stt.py::speak_response()` splits the reply by `[emotion:...]...[/emotion]` markers (`lib/emotions.py`), starts TTS synthesis immediately for every fragment, and a background player task shows the emotion clip then voices the text only after the clip ends. MAX replies are text-only and send `strip_markers()` text. Playback uses `lib/tts_rest_services.py::play_pydub()` (PyAudio, not pydub/simpleaudio).
- Image generation: `builtin_tools/image_tools.py::yandex_image_generate` calls the OpenAI-compatible Yandex endpoint `https://ai.api.cloud.yandex.net/v1/images/generations` (`Authorization: Bearer <key>`, `OpenAI-Project: <folder>`) with model `art://<folder>/aliceai-image-art-3.0/latest`, saves the JPEG to `data/downloads/yandex_art_<timestamp>.jpg`, and calls `lib/display.py::show_image(path, sticky=True, duration=45)` — sticky images stay on screen while TTS reply fragments are voiced. Folder ID is discovered via `/v1/models`; env overrides: `YANDEX_ART_API_KEY`/`YANDEX_IMAGE_API_KEY`, `YANDEX_ART_FOLDER_ID`, `YANDEX_ART_MODEL`.
- `/v` and `/l` use push-to-talk on the Windows **V** key (`GetAsyncKeyState` in `lib/tts_rest_services.py`): hold V to record, release to flush STT. In live mode, after 5 minutes without user voice (`IDLE_REACTION_PERIOD` in `components/live.py`) Deliria sends one autonomous scene reaction; it does not repeat until the user speaks by voice again.
- GUI windows all live on one shared Tk thread (`lib/tk_host.py`, hidden `Tk()` root + `Toplevel`s) — do NOT create separate `tk.Tk()` roots in threads.
- At startup `app.py` calls `lib/display.py::init_display()`, opening the emotion window (green chromakey background `#00FF00`). `play_emotion(emotion)` picks an mp4 from `data/Emotion/` by the emotion spectrum in its filename (`pick_emotion_clip()`), plays it with `imageio-ffmpeg` + Pillow, and returns a `threading.Event` set when the clip ends; text fallback is `show_emotion()`, images via `show_image()`.
- `lib/chat_window.py` provides a separate Tkinter chat window (input field + scrolling history, in-memory only, chromakey-blue background, user green / bot red): `init_chat_window(request_queue, loop, stop_handler, command_handler)` at startup; `add_bot_message()` / `add_user_message()` feed it; input is pushed to `request_queue` as `{"type": "user"}`; `/`-prefixed input goes to `components/commands.py::process_chat_command()`.
- A single-word message `Стоп`/`stop` in the chat window (or `/p стоп`) triggers `components/stop_control.py::handle_stop_command()`: cancels the active agent run via `Agent.cancel_current_run()`, cleans up dangling tool calls, and reports work/difficulties in chat + TTS (`speak_plain()`).
- A "message delivered" cue plays at the start of each agent run, just before the cloud LLM request: `lib/sounds.py::play_delivered_sound()` plays `data/sounds/delivered-message-sound.wav` (uncompressed PCM WAV via `winsound`; MP3 is not supported).
- Reasoning and final-response reports are not sent to the MAX reasoning chat; `lib/reasoning_log.py::save_reasoning()` / `save_response()` write each one to its own timestamped `data/log/<kind>_<date>_<time>.txt`.

## Adding a tool

1. Write an `async def` with kwargs matching the JSON schema; return plain values (no `{"ok":...}` wrapper).
2. Append a `(name, func, description, params)` tuple to the module-level `TOOL_DEFINITIONS` list at the bottom of the file.
3. `register_all(registry)` iterates `TOOL_DEFINITIONS` via `registry.register_function(...)`.
4. New modules must be added to `builtin_tools/__init__.py::register_all`. Prefer adding to an existing module so `reload_tools` picks it up without restart.
5. Schema params with defaults must NOT be in `required`.

## Runtime CLI (stdin)

`/p <text>` prompt the agent, `/v` toggle voice dialogue (push-to-talk on V), `/l` toggle live screen+mic mode (push-to-talk on V; one autonomous reaction after 5 min silence), `/h` / `/help` show help. Slash commands `/h`, `/v`, `/l` also work from the chat window.

## Gotchas

- `.gitignore` covers `.env`, `.aider*`, `data/log/`. `data/`, `__pycache__/`, `.idea/`, `failed_context.json`, `failed_messages.json`, `invalid_messages.json` are untracked — do not `git add` them.
- On LLM/validation failure the agent dumps full context JSON into the repo root (`failed_context.json`, `failed_messages.json`, `invalid_messages.json`).
- All logs live in `data/log/`: loguru's `agent.log` (1 MB rotation, 7-day retention) plus timestamped `reasoning_*.txt` / `response_*.txt` reports.
- `deepseek-v4-flash` emits its chain-of-thought directly into `content` unless `extra_body={"thinking": {"type": "enabled"/"disabled"}}` is passed (agent.py `llm_request`). Keep that `extra_body` uncommented so reasoning lands in `reasoning_content` (saved to `data/log/`) and doesn't leak into spoken/sent replies.
- `system_prompts/*.md` are the live system prompt loaded at startup, not docs. `system_prompts/core.md` instructs the agent to wrap its reply in `[emotion:...]...[/emotion]` markers. `system_prompts/extended.md` also contains an architecture map but is partly stale (old project root, hot-reload notes).
- Windows-only runtime pieces: `mss` screenshots, `PyAudio`/`webrtcvad` mic, `exec_shell` (cmd.exe + `chcp 65001`), UTF-8 forced via `PYTHONUTF8`.
- `builtin_tools/additional_tools.py::exec_shell` uses `stdin=DEVNULL`, prepends the venv Python dir to PATH, and kills the whole process tree (`taskkill /F /T`) on timeout/cancel — plain `proc.kill()` leaves grandchildren holding pipes and hangs `proc.wait()`.
- `main.py` calls `truststore.inject_into_ssl()` and prints SSL debug lines at import — expected, not an error.
- `lib/scheduler.py` resolves its own `DATA_DIR` to `lib/data`, while the rest of the app uses repo-root `data/`.
