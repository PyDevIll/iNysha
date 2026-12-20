"""MASTERMIND v2 — Core async agent loop. ContextPool v3 integrated."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger
from lib.deepseek_api import DEEPSEEK_FLASH, make_deepseek_client

from context_manager import ContextPool
from tool_registry import get_registry
from lib.sounds import play_delivered_sound

LLM_MAX_OUTPUT_TOKENS = 30000
LLM_MODEL = DEEPSEEK_FLASH  # canonical DeepSeek id ("deepseek-v4-flash" is a legacy alias)

def construct_history(prompts_list: list[tuple[str, Optional[str]]]) -> list[dict]:
    """Build base prompt messages from text/file tuples."""
    composed = []
    for prompt_text, prompt_file in prompts_list:
        content = prompt_text
        if prompt_file:
            try:
                fp = Path(prompt_file)
                if not fp.is_absolute():
                    fp = Path(__file__).resolve().parent / fp
                content += fp.read_text(encoding='utf-8')
            except Exception:
                logger.warning(f"File {prompt_file} not loaded")
        content += "\n\n---\n\n"
        composed.append({
            "role": "system",
            "name": "Deliria",
            "content": content,
        })
    return composed


def validate_message_sequence(messages: list[dict]) -> None:
    """
    Check that every tool message has a preceding assistant message
    with a tool_calls entry that includes its tool_call_id.
    Raises ValueError with details if invalid.
    """
    tool_call_ids = set()
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tool_call_ids.add(tc["id"])
        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            if tc_id not in tool_call_ids:
                prev = messages[i-1] if i > 0 else None
                if prev and prev.get("role") == "assistant" and prev.get("tool_calls"):
                    ids_in_prev = {tc["id"] for tc in prev["tool_calls"]}
                    if tc_id in ids_in_prev:
                        continue
                raise ValueError(
                    f"Orphaned tool message at index {i} with tool_call_id={tc_id}. "
                    f"Preceding message: {prev} (if any)."
                )


def _classify_tool_result(result) -> tuple[str, str]:
    """Return ("ok"|"error", short_detail) for a tool result string."""
    if not isinstance(result, str):
        return "ok", ""
    s = result.strip()
    low = s.lower()
    if low.startswith("error"):
        return "error", s[:160]
    if s.startswith("{") and s.endswith("}"):
        try:
            data = json.loads(s)
            if isinstance(data, dict):
                if data.get("error"):
                    return "error", str(data["error"])[:160]
                rc = data.get("returncode")
                if rc not in (None, 0):
                    detail = (data.get("stderr") or data.get("stdout") or "").strip()
                    return "error", (detail or f"returncode {rc}")[:160]
        except Exception:
            pass
    if "timeout" in low and "exceeded" in low:
        return "error", s[:160]
    return "ok", ""


class Agent:
    """Async reasoning agent with hot-reload tools, crash recovery, and layered context."""

    def __init__(
        self,
        name: str = "MASTERMIND",
        system_prompt: str = "",
        base_prompts: Optional[list] = None,
        last_memory: Optional[list] = None,
        use_tools: bool = True,
        save_history: bool = True,
        base_url: Optional[str] = None,
    ):
        self.name = name
        self._client = make_deepseek_client(name=self.name, base_url=base_url)
        self._system_prompt = {"role": "system", "name": "Creator", "content": system_prompt}
        self._base_prompts = base_prompts or []
        self._last_memory = last_memory or []
        self._use_tools = use_tools
        self._save_history = save_history
        self._helper_agent: Optional[Agent] = None
        self.messages = ContextPool()
        self.executed_tools: set = set()
        self.run_events: list[dict] = []
        self._active_task: Optional[asyncio.Task] = None
        self._cancelled_by_user: bool = False
        self._run_finished: Optional[asyncio.Event] = None

        # Load last memory into context (from previous compression)
        if self._last_memory:
            self.messages.assign_messages(construct_history(self._last_memory))

        logger.info(f"Agent '{name}' initialized ({LLM_MODEL}), "
                     f"crash recovery: {self.messages.length > 0}")

    def add_helper_agent(self, helper: Agent) -> None:
        self._helper_agent = helper

    @property
    def registry(self):
        """Get the current global tool registry (always up‑to‑date)."""
        return get_registry()

    async def _execute_single_tool(self, tool_call, user_request: str = "") -> dict:
        """Execute one tool call and return the result message."""
        func_name = tool_call.function.name
        self.executed_tools.add(func_name)
        registry = get_registry()   # always live
        logger.debug(f"_execute_single_tool: '{func_name}' | registry v{registry._version} | tools: {len(registry._tools)}")
        if func_name not in registry._tools:
            logger.error(f"_execute_single_tool: '{func_name}' NOT in registry._tools! Available: {sorted(registry._tools.keys())}")
        try:
            args = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error for {func_name}: {e}")
            self.run_events.append({
                "tool": func_name, "status": "error", "detail": f"invalid JSON: {e}"[:160],
            })
            return {
                "tool_call_id": tool_call.id,
                "role": "tool",
                "name": func_name,
                "content": f"Error: invalid JSON arguments — {e}",
            }

        logger.info(f"Tool: {func_name}({json.dumps(args, ensure_ascii=False)[:200]})")
        try:
            result = await asyncio.wait_for(
                registry.call_tool(func_name, **args),
                timeout=120.0  # 2-minute timeout per tool
            )
        except asyncio.TimeoutError:
            logger.error(f"Tool '{func_name}' timed out after 120s")
            self.run_events.append({
                "tool": func_name, "status": "timeout", "detail": "timeout >120s",
            })
            return {
                "tool_call_id": tool_call.id,
                "role": "tool",
                "name": func_name,
                "content": f"Error: tool '{func_name}' timed out (>120s). "
                           f"Try narrowing the search scope.",
            }
        except asyncio.CancelledError:
            logger.info(f"Tool '{func_name}' interrupted by user command 'Стоп'")
            self.run_events.append({
                "tool": func_name, "status": "cancelled", "detail": "прервано командой Стоп",
            })
            raise
        except Exception as e:
            logger.error(f"Tool '{func_name}' failed: {e}")
            self.run_events.append({
                "tool": func_name, "status": "error", "detail": str(e)[:160],
            })
            return {
                "tool_call_id": tool_call.id,
                "role": "tool",
                "name": func_name,
                "content": f"Error: {e}",
            }

        status, detail = _classify_tool_result(result)
        self.run_events.append({"tool": func_name, "status": status, "detail": detail})
        return {
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": func_name,
            "content": result,
        }

    async def _execute_tools_parallel(self, tool_calls, user_request: str = "") -> list[dict]:
        """Execute multiple tool calls concurrently."""
        tasks = [self._execute_single_tool(tc, user_request) for tc in tool_calls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        output = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                output.append({
                    "tool_call_id": tool_calls[i].id,
                    "role": "tool",
                    "name": tool_calls[i].function.name,
                    "content": f"Error: {result}",
                })
            else:
                output.append(result)
        return output

    def _build_messages_for_llm(self) -> list[dict]:
        """Build full message list with all memory layers.

        Order (DeepSeek cache-optimized):
          system → base_prompts → persistent → compressed → masked → sliding window

        Critical: every assistant message MUST have non-empty content OR tool_calls.
        """
        self.messages.log_state("STATE AT build_messages_for_llm")
        messages: list[dict] = []

        # Layer 0: System prompt (static → prefix-cached by DeepSeek)
        messages.append(self._system_prompt)

        # Layer 1: Base prompts (tool definitions, guidelines — static)
        if self._base_prompts:
            messages.extend(construct_history(self._base_prompts))

        # Layer 2: Persistent memory (key facts across sessions)
        persistent = self.messages._persistent.as_context_string()
        if persistent:
            messages.append({
                "role": "user",
                "name": "MASTERMIND",
                "content": persistent,
            })

        # Layer 3: Compressed history (structured summaries from _compressed_dicts)
        logger.debug(f"Adding {len(self.messages._compressed_dicts)} compressed entries to context")
        for comp_dict in self.messages._compressed_dicts:
            # Build a single assistant message from the structured sections
            content_parts = []
            if comp_dict.get("facts"):
                content_parts.append(f"**Key Facts:**\n{comp_dict['facts']}")
            if comp_dict.get("tool_results"):
                content_parts.append(f"**Tool Results:**\n{comp_dict['tool_results']}")
            if comp_dict.get("decisions"):
                content_parts.append(f"**Decisions:**\n{comp_dict['decisions']}")
            if not content_parts and comp_dict.get("raw_text"):
                content_parts.append(comp_dict["raw_text"])
            if not content_parts:
                content_parts.append("[No structured summary]")
            content = "\n\n".join(content_parts)
            messages.append({
                "role": "assistant",
                "content": content,
                "time": comp_dict.get("timestamp", ""),
            })

        # Layer 4: Masked observations (old tool outputs replaced with [MASKED: ...])
        for entry in self.messages.masked_entries:
            d = {"role": entry.role, "content": entry.content}
            if entry.tool_name:
                d["name"] = entry.tool_name
            if entry.tool_call_id:
                d["tool_call_id"] = entry.tool_call_id
            if entry.tool_calls:
                d["tool_calls"] = entry.tool_calls
            if entry.reasoning:
                d["reasoning_content"] = entry.reasoning
            # Safety: ensure assistant messages always have content or tool_calls
            if entry.role == "assistant" and not d.get("content") and not d.get("tool_calls"):
                if entry.reasoning:
                    d["content"] = f"[Thought: {entry.reasoning.split(chr(10))[0][:200]}]"
                else:
                    d["content"] = "[No content]"
            messages.append(d)


        # Layer 5: Sliding window – last N entries from the master log.
        for entry in self.messages.sliding_window:
            messages.append(self.messages._entry_to_openai_dict(entry))


        # ---- NORMALISE: fix orphaned tool messages ----
        # Convert any tool message that is not immediately preceded by an assistant
        # with a matching tool_call_id into a user message.
        fixed_messages = []
        active_tool_call_ids = set()
        for msg in messages:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    active_tool_call_ids.add(tc["id"])
                fixed_messages.append(msg)
            elif role == "tool":
                tc_id = msg.get("tool_call_id")
                if tc_id and tc_id in active_tool_call_ids:
                    # This tool message is valid; keep as tool.
                    active_tool_call_ids.discard(tc_id)
                    fixed_messages.append(msg)
                else:
                    # Orphaned tool message – convert to user
                    new_msg = {
                        "role": "user",
                        "content": f"[Tool result from {msg.get('name', 'unknown')}]:\n{msg.get('content', '')}"
                    }
                    fixed_messages.append(new_msg)
            else:
                fixed_messages.append(msg)

        # Validate the sequence (now should pass)
        try:
            validate_message_sequence(fixed_messages)
        except ValueError as e:
            logger.error(f"Message sequence validation failed: {e}")
            import json
            with open("invalid_messages.json", "w", encoding='utf-8') as f:
                json.dump(fixed_messages, f, indent=2, default=str)
            raise

        return fixed_messages

    async def llm_request(self, enable_reasoning) -> dict:
        """Make an async LLM API call with layered context."""
        messages = self._build_messages_for_llm()

        ctx_len = sum(len(m.get("content", "") or "") + len(m.get("reasoning_content", "") or "")
                      for m in messages)
        est_tokens = ctx_len // 3
        logger.info(f"LLM request: {len(messages)} msgs, ~{est_tokens} tokens")

        registry = get_registry()   # always live
        tools = registry.get_openai_tools() if self._use_tools else []
        if tools:
            logger.debug(f"llm_request: passing {len(tools)} tools to API: {[t['function']['name'] for t in tools]}")

        try:
            # deepseek-harness is synchronous; run it off the event loop.
            result = await asyncio.to_thread(
                self._client.chat,
                model=LLM_MODEL,
                messages=messages,
                tools=tools or None,
                max_tokens=LLM_MAX_OUTPUT_TOKENS,
                temperature=1.0,
                extra_body={
                    "thinking": {
                        "type": "enabled" if enable_reasoning else "disabled"
                    }
                },
            )
        except Exception as e:
            logger.exception(f"LLM API call failed: {e}")
            import json
            with open("failed_messages.json", "w", encoding="utf-8") as f:
                json.dump(messages, f, indent=2, default=str)
            raise

        if not result or not result.get("message"):
            logger.error(f"LLM response has no message: {result}")
            raise ValueError(f"Invalid LLM response: {result}")

        if result.get("salvage"):
            logger.info(
                f"deepseek-harness salvaged tool calls from content "
                f"(pattern={result['salvage'].get('pattern')})"
            )
        if result.get("usage"):
            logger.debug(f"deepseek-harness usage: {result['usage']}")

        return {
            "choices": [
                {
                    "message": result["message"],
                    "finish_reason": result.get("finish_reason"),
                }
            ],
            "usage": result.get("usage"),
        }

    async def run(self, initial_user_request: str = "", reasoning_callback=None) -> str:
        """Main agent entry point. Runs the loop in an interruptible child task."""
        self.run_events = []
        self._cancelled_by_user = False
        self._run_finished = asyncio.Event()
        runner = asyncio.create_task(self._run_impl(initial_user_request, reasoning_callback))
        self._active_task = runner
        try:
            return await runner
        except asyncio.CancelledError:
            self._cleanup_dangling_tool_calls()
            if self._cancelled_by_user:
                logger.info("Agent run cancelled by user command 'Стоп'")
                return ""
            raise
        finally:
            self._active_task = None
            try:
                self._run_finished.set()
            except Exception:
                pass

    async def cancel_current_run(self) -> bool:
        """Interrupt the current run (stop reasoning/code work). True if it was active."""
        runner = self._active_task
        if runner is None or runner.done():
            return False
        self._cancelled_by_user = True
        runner.cancel()
        try:
            await asyncio.gather(runner, return_exceptions=True)
        except Exception:
            pass
        if self._run_finished is not None:
            try:
                await asyncio.wait_for(self._run_finished.wait(), timeout=3.0)
            except Exception:
                pass
        return True

    def _cleanup_dangling_tool_calls(self) -> None:
        """Append synthetic tool results for tool_calls interrupted before answers."""
        try:
            entries = self.messages._all_entries
        except Exception:
            return
        answered: set = set()
        idx = len(entries) - 1
        pending_calls = None
        while idx >= 0:
            e = entries[idx]
            if e.role == "tool" and e.tool_call_id:
                answered.add(e.tool_call_id)
                idx -= 1
                continue
            if e.role == "assistant" and e.tool_calls:
                pending_calls = e.tool_calls
            break
        if not pending_calls:
            return
        for tc in pending_calls:
            tc_id = tc.get("id")
            if tc_id and tc_id not in answered:
                name = (tc.get("function") or {}).get("name", "")
                try:
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": name,
                        "content": "Cancelled by user command 'Стоп'.",
                    }, save=False)
                except Exception as e:
                    logger.error(f"Failed to clean dangling tool call {tc_id}: {e}")

    async def _run_impl(self, initial_user_request: str = "", reasoning_callback=None) -> str:
        """
        Main agent loop.
        Returns final response text.
        reasoning_callback: async callable(thought_text) for live reasoning output.
        """
        max_iterations = 100
        iteration = 0
        enable_reasoning = bool(reasoning_callback)
        self.executed_tools = set()

        # Add user message to context
        if initial_user_request:
            self.messages.append({
                "role": "user",
                "name": "User",
                "content": initial_user_request,
            }, save=True)

        # Proactive compression: if context overflowed before LLM call, compress now
        if self.messages.overflow and self._helper_agent:
            logger.warning(
                f"Overflow before LLM request ({self.messages.get_context_length()} tokens) — "
                "starting background compression"
            )
            self.messages.start_background_compression(self._helper_agent)

        # Audible "message delivered" cue as the request goes to the cloud LLM
        play_delivered_sound()

        while iteration < max_iterations:
            iteration += 1

            # Check for new tools (hot-reload) – always use live registry
            registry = get_registry()
            if registry.version > 0:
                logger.debug(f"Registry v{registry.version}, {len(registry.tool_names)} tools ready")

            try:
                response = await self.llm_request(enable_reasoning)
            except Exception as e:
                logger.exception(f"LLM request failed at iteration {iteration}")
                self.messages.log_state("FAILED LLM REQUEST")
                import json
                with open("failed_context.json", "w", encoding='utf-8') as f:
                    json.dump([self.messages._entry_to_dict(e) for e in self.messages._all_entries], f, indent=2,
                              default=str)
                raise

            choice = response["choices"][0]
            message = choice["message"]

            # Extract reasoning if present
            reasoning = message.get("reasoning_content", "")
            if reasoning and reasoning_callback:
                await reasoning_callback(reasoning)

            has_tool_calls = bool(message.get("tool_calls"))
            logger.debug(f"run: has_tool_calls={has_tool_calls}, message keys={list(message.keys())}")
            logger.debug("run: about to call append_assistant_message")
            self.messages.append_assistant_message(message, self._save_history, has_tool_calls)

            if has_tool_calls:
                tool_calls_raw = message["tool_calls"]
                # Convert dicts to objects for compatibility
                tool_call_objects = []
                for tc in tool_calls_raw:
                    class ToolCallObj:
                        pass
                    obj = ToolCallObj()
                    obj.id = tc["id"]
                    obj.function = type('fn', (), {})()
                    obj.function.name = tc["function"]["name"]
                    obj.function.arguments = tc["function"]["arguments"]
                    tool_call_objects.append(obj)

                # Execute tools in parallel
                tool_results = await self._execute_tools_parallel(
                    tool_call_objects, initial_user_request
                )

                for result in tool_results:
                    self.messages.append(result, save=True)

                # Check if context overflowed — trigger compression
                if self.messages.overflow and self._helper_agent:
                    logger.info("Context overflow after tools – starting background compression")
                    self.messages.start_background_compression(self._helper_agent)
            else:
                # Final response — no tool calls
                content = message.get("content", "")
                logger.info(f"Agent finished in {iteration} iterations, "
                           f"context: {self.messages.length} msgs, "
                           f"~{self.messages.get_context_length()} tokens")
                return content

        logger.warning(f"Max iterations ({max_iterations}) reached")
        return "Max iterations reached without final response."

    async def run_with_crash_recovery(self, initial_user_request: str = "", reasoning_callback=None) -> str:
        """Run agent with crash recovery."""
        try:
            return await self.run(initial_user_request, reasoning_callback)
        except Exception as e:
            logger.exception(f"Agent crashed: {e}")
            self.messages._emergency_save()
            raise


def NOW() -> str:
    return datetime.now().strftime("%d.%m.%Y, %H:%M")
