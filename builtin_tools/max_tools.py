"""MAX Messenger tools for MASTERMIND v2.

Provides agent‑accessible tools for:
- Sending files from the filesystem to MAX chats
- Downloading files from MAX chats by token or CDN URL
- Generating TTS audio and sending as voice message
- Sending plain text messages
"""

from __future__ import annotations

from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from lib.elevenlabs_tts import synthesize_to_file
from lib.max_bot import delivery_error, sent_message


#: Транспортная ошибка MAX API — повтор в том же ходе бессмысленен и только
#: блокирует очередь запросов. Текст попадает в tool-результат, который видит
#: модель, поэтому формулировка — прямое указание, что делать.
_DELIVERY_HINT = (
    "Отправка не удалась на уровне транспорта MAX API (таймаут/сеть/блокировка). "
    "Это не проблема текста: переформулировка и повторная отправка в этом же ходе "
    "не помогут и только держат очередь. Не повторяй вызов."
)


def _delivery_failure(reason: Optional[str]) -> dict[str, Any]:
    """Единый вид ошибки доставки для всех MAX-инструментов."""
    return {
        "ok": False,
        "error": reason or "send failed",
        "retry_same_turn": False,
        "hint": _DELIVERY_HINT,
    }


def _format_timestamp(value: Any) -> str:
    """MAX timestamp (ms) -> local ``YYYY-MM-DD HH:MM:SS``."""
    try:
        ts = int(value)
    except (TypeError, ValueError):
        return "unknown time"
    if ts <= 0:
        return "unknown time"
    return datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d %H:%M:%S")


def _attachment_meta(attachment: dict[str, Any]) -> dict[str, Any]:
    """Attachment with its payload, minus UI-only keyboards."""
    return {
        "type": attachment.get("type"),
        "payload": attachment.get("payload") or {},
    }


def _format_attachment_meta(attachment: dict[str, Any]) -> str:
    payload = attachment.get("payload") or {}
    parts = [f"type={attachment.get('type') or 'unknown'}"]
    for key in ("filename", "size", "mime_type", "content_type", "url", "token"):
        value = payload.get(key)
        if value not in (None, ""):
            parts.append(f"{key}={value}")
    return "- " + " | ".join(parts)


def _format_message_line(
    message: dict[str, Any],
    text_limit: Optional[int] = 200,
    with_attachments: bool = True,
) -> str:
    """Human-readable one-line message summary with mid and date/time."""
    body = message.get("body") or {}
    sender = message.get("sender") or {}
    sender_name = sender.get("name") or sender.get("first_name") or "Unknown"
    mid = body.get("mid") or message.get("mid") or "?"
    text = body.get("text") or ""
    if text_limit is not None and len(text) > text_limit:
        text = text[:text_limit] + "…"

    line = (
        f"[{_format_timestamp(message.get('timestamp'))}] "
        f"mid={mid} | {sender_name}: {text}"
    )
    if with_attachments:
        types = [
            attachment.get("type")
            for attachment in body.get("attachments") or []
            if attachment.get("type") and attachment.get("type") != "inline_keyboard"
        ]
        if types:
            line += f" | attachments={','.join(types)}"
    return line


# ----------------------------------------------------------------------
# Existing tools: max_send_file, max_download_file, max_send_voice
# (keep them as they are; included here for completeness)
# ----------------------------------------------------------------------

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


async def _send_image_attachment(
    chat_id: int, path: Path, caption: str = ""
) -> Optional[dict[str, Any]]:
    """Отправить картинку как вложение-фото (превью), а не как документ.

    MAX требует свой путь загрузки для изображений:
    ``POST /uploads?type=image`` -> CDN возвращает ``{"photos": {"0": {"token": ...}}}``;
    затем ``POST /messages`` с attachment ``{"type": "image", "payload": {"token", "photo_id": 0}}``.
    Возвращает ``None``, если отправить не удалось, — тогда вызывающий
    откатывается на обычный документ.
    """
    import asyncio
    import os

    import httpx

    token = os.environ.get("MAX_BOT_TOKEN", "")
    if not token:
        return None

    data = await asyncio.to_thread(path.read_bytes)
    mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"

    try:
        async with httpx.AsyncClient(
            base_url="https://botapi.max.ru",
            headers={"Authorization": token},
            timeout=30.0,
        ) as client:
            info_resp = await client.post("/uploads", params={"type": "image"})
            info_resp.raise_for_status()
            upload_url = info_resp.json().get("url")
            if not upload_url:
                return None

        await asyncio.sleep(1)

        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as cdn:
            cdn_resp = await cdn.post(
                upload_url, files={"data": (path.name, data, mime)}
            )
            cdn_resp.raise_for_status()

        try:
            photo_token = cdn_resp.json()["photos"]["0"]["token"]
        except (KeyError, ValueError):
            return None

        payload: dict[str, Any] = {
            "text": caption or "",
            "attachments": [
                {"type": "image", "payload": {"token": photo_token, "photo_id": 0}}
            ],
        }
        async with httpx.AsyncClient(
            base_url="https://botapi.max.ru",
            headers={"Authorization": token},
            timeout=30.0,
        ) as client:
            send_resp = await client.post(
                "/messages", params={"chat_id": chat_id}, json=payload
            )
            send_resp.raise_for_status()
            message = sent_message(send_resp.json())
        if message:
            return {"ok": True, "result": message}
        return None
    except Exception as e:  # noqa: BLE001 — падать нельзя, есть фолбэк
        logger.warning(f"MAX tool: image attachment failed, fallback to document: {e}")
        return None

async def max_send_file(
    absolute_path: str,
    chat_id: str,
    caption: str = "",
) -> dict[str, Any]:
    """Send a file from the local filesystem to a MAX chat.

    Args:
        absolute_path: Absolute path to the file on the filesystem.
        chat_id: MAX chat ID (numeric string).
        caption: Optional caption for the document.

    Returns:
        dict: {"ok": True, "result": {...}} on success,
              {"ok": False, "error": "..."} on failure.
    """
    if not absolute_path:
        return {"ok": False, "error": "absolute_path is required"}

    path = Path(absolute_path).resolve()
    if not path.exists():
        return {"ok": False, "error": f"File not found: {absolute_path}"}
    if not path.is_file():
        return {"ok": False, "error": f"Not a regular file: {absolute_path}"}

    bot = _get_bot_from_registry()
    if bot is None:
        return {"ok": False, "error": "MAX bot not available"}

    # Images should arrive as inline previews, not downloadable documents.
    # MAX image upload: /uploads?type=image -> CDN returns {"photos":{"0":{"token":...}}}
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}:
        image_result = await _send_image_attachment(int(chat_id), path, caption)
        if image_result is not None:
            return image_result

    logger.info(f"MAX tool: sending file {path} to chat_id={chat_id}")
    result = await bot.send_document(int(chat_id), str(path), caption=caption)
    if result.get("ok"):
        return result
    reason = delivery_error(result, "document send failed")
    logger.warning(f"MAX tool: send file to chat_id={chat_id} failed: {reason}")
    return _delivery_failure(reason)


async def max_download_file(
    file_token: str,
    destination_dir: str,
    url: Optional[str] = None,
) -> dict[str, Any]:
    """Download a file from a MAX chat by file token (or CDN URL) to a local directory.

    Args:
        file_token: MAX file token (obtained from message attachment).
        destination_dir: Directory to save the downloaded file.
        url: Optional CDN URL (from attachment payload). If provided, bot.download_file
             will download directly from CDN without API authentication.

    Returns:
        dict: {"ok": True, "path": "...", "file_name": "..."} on success,
              {"ok": False, "error": "..."} on failure.
    """
    if not file_token:
        return {"ok": False, "error": "file_token is required"}
    if not destination_dir:
        return {"ok": False, "error": "destination_dir is required"}

    dest = Path(destination_dir).resolve()
    if not dest.exists():
        return {"ok": False, "error": f"Destination directory not found: {destination_dir}"}
    if not dest.is_dir():
        return {"ok": False, "error": f"Destination is not a directory: {destination_dir}"}

    bot = _get_bot_from_registry()
    if bot is None:
        return {"ok": False, "error": "MAX bot not available"}

    logger.info(f"MAX tool: downloading file_token={file_token} to {dest} (url={'provided' if url else 'none'})")
    result = await bot.download_file(file_token, str(dest), url=url)
    return result


async def max_send_voice(
    text: str,
    chat_id: str,
    lang: str = "ru",
    caption: str = "",
) -> dict[str, Any]:
    """Generate TTS audio with ElevenLabs and send it as a MAX voice message.

    ⚠️ TTS‑READINESS: 'text' should be plain speech — no code, no URLs, no
    excessive markup.  ElevenLabs auto-detects the language; ``lang`` is kept
    for backward compatibility and is not sent to the API.

    Args:
        text: Text to speak.
        chat_id: MAX chat ID (numeric string)
        lang: Language hint (unused; ElevenLabs auto-detects)
        caption: Optional caption for the voice message

    Returns:
        dict: {"ok": True, "result": {...}} on success
    """
    text = (text or "").strip()
    if not text:
        return {"ok": False, "error": "text is required"}

    # Step 1: Generate TTS audio with ElevenLabs.
    tts_result = await synthesize_to_file(text)
    if not tts_result.get("ok"):
        return tts_result

    audio_path = Path(tts_result["path"])

    # Step 2: Get bot instance
    bot = _get_bot_from_registry()
    if bot is None:
        with suppress(OSError):
            audio_path.unlink(missing_ok=True)
        return {"ok": False, "error": "MAX bot not available"}

    # Step 3: Send as voice.  The generated file is temporary; remove it after
    # the upload/send completes.
    try:
        send_result = await bot.send_voice(
            chat_id=int(chat_id),
            voice_path=str(audio_path),
            caption=caption if caption else None,
        )
    except Exception as exc:
        logger.exception("MAX voice send failed")
        return _delivery_failure(str(exc))
    finally:
        with suppress(OSError):
            audio_path.unlink(missing_ok=True)

    if send_result.get("ok"):
        logger.info(
            f"Voice sent to chat {chat_id} via ElevenLabs "
            f"({tts_result.get('voice_id')}): {text[:50]!r}..."
        )
        _mark_chat_replied(chat_id)
        return send_result

    reason = delivery_error(send_result, "voice send failed")
    logger.warning(f"MAX tool: send voice to chat_id={chat_id} failed: {reason}")
    return _delivery_failure(reason)


# ----------------------------------------------------------------------
# NEW TOOL: max_send_message
# ----------------------------------------------------------------------

async def max_send_message(
    chat_id: str,
    text: str,
    format: str = "markdown",  # "markdown" or "plain"
) -> dict[str, Any]:
    """Send a plain text message to a MAX chat.

    Use this to send a text message to any chat by its numeric ID.

    Args:
        chat_id: MAX chat ID (numeric string, e.g., "123456789").
        text: The message text to send.
        format: "markdown" (default) or "plain". If Markdown, MAX will render bold, italic, etc.

    Returns:
        dict: {"ok": True, "result": {...}} on success,
              {"ok": False, "error": "..."} on failure.
    """
    if not chat_id:
        return {"ok": False, "error": "chat_id is required"}
    if not text:
        return {"ok": False, "error": "text is required"}

    bot = _get_bot_from_registry()
    if bot is None:
        return {"ok": False, "error": "MAX bot not available"}

    # Если ход пришёл из комментария канала, POST /messages создал бы новый
    # пост. Модель может по привычке вызвать max_send_message — отправляем
    # такой вызов комментарием под тем же постом.
    current_post_id = _current_post_id(chat_id)
    if current_post_id:
        logger.info(
            "MAX tool: max_send_message в треде комментариев -> "
            f"комментарий к post_id={current_post_id}"
        )
        result = await max_send_comment_reply(
            text, post_id=current_post_id, format=format
        )
        if isinstance(result, dict):
            result.setdefault("delivered_as", "comment")
        return result

    # Prepare extra parameters
    extra = {}
    if format == "markdown":
        extra["format"] = "markdown"

    logger.info(f"MAX tool: sending message to chat_id={chat_id}: {text[:50]}...")
    result = await bot._api.send_message_to_chat(int(chat_id), text, extra)
    message = sent_message(result)
    if message:
        _mark_chat_replied(chat_id)
        return {"ok": True, "result": message}
    reason = delivery_error(result)
    logger.warning(f"MAX tool: send to chat_id={chat_id} failed: {reason}")
    return _delivery_failure(reason)


async def max_send_comment_reply(
    text: str,
    post_id: Optional[str] = None,
    format: str = "markdown",
) -> dict[str, Any]:
    """Send a comment under a MAX channel post.

    Use this when the incoming message header contains ``channel_comment=true``.
    A comment has no attachments; for files/voice use a normal chat
    (``max_send_file`` / ``max_send_voice``).

    Args:
        text: Comment text.
        post_id: Optional. Prefer omitting it: the current ``comment_created``
            turn already knows its post, and the default is exactly that post.
            Provide it only to target another post explicitly.
        format: "markdown" (default) or "plain".

    Returns:
        dict: {"ok": True, "result": {...}} on success,
              {"ok": False, "error": "..."} on failure.
    """
    if not text:
        return {"ok": False, "error": "text is required"}

    try:
        from server.context import get_request_context

        ctx = get_request_context()
    except Exception:
        ctx = None

    current_post_id = (
        str(ctx.post_id) if ctx is not None and ctx.post_id else None
    )
    requested = str(post_id).strip() if post_id else ""
    if requested and current_post_id and requested != current_post_id:
        return {
            "ok": False,
            "error": (
                "post_id does not match the current comment thread; "
                "omit it to reply under the post this comment belongs to"
            ),
        }
    target_post_id = requested or current_post_id
    if not target_post_id:
        return {
            "ok": False,
            "error": (
                "not in a channel comment turn; post_id is required "
                "(use max_send_message for a regular chat)"
            ),
        }

    bot = _get_bot_from_registry()
    if bot is None:
        return {"ok": False, "error": "MAX bot not available"}

    extra: dict[str, Any] = {}
    if format == "markdown":
        extra["format"] = "markdown"

    logger.info(
        f"MAX tool: comment to post_id={target_post_id}: {text[:50]}..."
    )
    result = await bot._api.send_comment_to_post(target_post_id, text, extra)
    message = sent_message(result)
    if message:
        # Единственный writer — _mark_chat_replied(). Помечаем канал только
        # когда ответили в текущем треде; явный комментарий под чужим постом
        # не должен подавлять финальный ответ хода.
        if (
            ctx is not None
            and ctx.chat_id
            and current_post_id
            and target_post_id == current_post_id
        ):
            _mark_chat_replied(ctx.chat_id)
        return {"ok": True, "result": message, "delivered_as": "comment"}
    reason = delivery_error(result)
    logger.warning(
        f"MAX tool: comment to post_id={target_post_id} failed: {reason}"
    )
    return _delivery_failure(reason)


async def max_get_messages(
    chat_id: str,
    count: int = 10,
) -> dict[str, Any]:
    """Retrieve last N messages from a MAX chat by chat ID.

    Args:
        chat_id: MAX chat ID (numeric string, e.g., "123456789").
        count: Number of recent messages to fetch (default 10, max 50).

    Returns:
        dict with:
            ok: bool
            messages: list of messages (each with text, sender, timestamp, etc.)
            error: optional error description.
    """
    if not chat_id:
        return {"ok": False, "error": "chat_id is required"}
    if count < 1 or count > 50:
        count = min(max(count, 1), 50)

    bot = _get_bot_from_registry()
    if bot is None:
        return {"ok": False, "error": "MAX bot not available"}

    try:
        messages = await bot._api.get_messages(int(chat_id), count=count)
        if not messages:
            return {"ok": True, "messages": [], "text": "No messages found."}
        lines = [_format_message_line(msg) for msg in messages]
        text = "\n".join(lines)
        return {"ok": True, "messages": messages, "text": text}
    except Exception as e:
        logger.error(f"get_messages error: {e}")
        return {"ok": False, "error": str(e)}


async def max_get_post(
    post_id: str,
    download_attachments: bool = False,
) -> dict[str, Any]:
    """Read a channel post by its ``post_id`` (mid) from a comment header.

    Use it to see the post text and its attachments when the automatic
    ``[Post under discussion]`` block is missing, truncated or out of context.
    Comments themselves have no attachments; files/images on the post can be
    downloaded by setting ``download_attachments=True``.

    Args:
        post_id: ``mid`` of the post (the ``post_id=...`` value in the header).
        download_attachments: If true, download post attachments into the
            instance downloads directory and return local paths.
    """
    post_id = str(post_id or "").strip()
    if not post_id:
        return {"ok": False, "error": "post_id is required"}

    bot = _get_bot_from_registry()
    if bot is None:
        return {"ok": False, "error": "MAX bot not available"}

    try:
        message = await bot.get_message(post_id)
    except Exception as exc:
        logger.error(f"get_post error: {exc}")
        return {"ok": False, "error": str(exc)}
    if not message:
        return {
            "ok": False,
            "error": f"post {post_id} not found or not accessible",
        }

    body = message.get("body") or {}
    attachments = [
        _attachment_meta(attachment)
        for attachment in body.get("attachments") or []
        if attachment.get("type") != "inline_keyboard"
    ]

    text = _format_message_line(
        message, text_limit=None, with_attachments=False
    )
    if attachments:
        text += "\n[Attachments]\n" + "\n".join(
            _format_attachment_meta(attachment)
            for attachment in attachments
        )

    downloaded: list[dict[str, Any]] = []
    if download_attachments:
        from server import config as app_config

        for attachment in attachments:
            att_type = attachment.get("type")
            payload = attachment.get("payload") or {}
            if att_type not in ("image", "video", "file", "audio"):
                continue
            token = payload.get("token") or ""
            url = payload.get("url")
            if not token and not url:
                continue
            limit = (
                app_config.MAX_AUDIO_MAX_BYTES
                if att_type == "audio"
                else app_config.MAX_ATTACHMENT_MAX_BYTES
            )
            result = await bot.download_file(
                token,
                str(app_config.DOWNLOADS_DIR),
                url=url,
                max_bytes=limit,
            )
            if result.get("ok"):
                downloaded.append(
                    {
                        "type": att_type,
                        "path": result.get("path"),
                        "file_name": result.get("file_name"),
                    }
                )
            else:
                downloaded.append(
                    {
                        "type": att_type,
                        "error": result.get("error") or "download failed",
                    }
                )
        if downloaded:
            text += "\n[Downloaded attachments]\n" + "\n".join(
                (
                    f"- {item['path']} | type={item['type']}"
                    if item.get("path")
                    else f"- {item['type']} | error={item.get('error')}"
                )
                for item in downloaded
            )

    return {
        "ok": True,
        "post_id": post_id,
        "message": message,
        "attachments": attachments,
        "downloaded": downloaded,
        "text": text,
    }


async def max_get_comments(
    post_id: str,
    count: int = 50,
) -> dict[str, Any]:
    """Read top-level comments under a channel post by its ``post_id`` (mid).

    MAX has no comment threads: every comment under a post is top-level.
    Each line contains the comment ``mid``, sender and date/time.

    Args:
        post_id: ``mid`` of the channel post.
        count: Number of comments to fetch (1-100, default 50).
    """
    post_id = str(post_id or "").strip()
    if not post_id:
        return {"ok": False, "error": "post_id is required"}
    count = min(max(int(count), 1), 100)

    bot = _get_bot_from_registry()
    if bot is None:
        return {"ok": False, "error": "MAX bot not available"}

    try:
        comments = await bot.get_comments(post_id, count=count)
    except Exception as exc:
        logger.error(f"get_comments error: {exc}")
        return {"ok": False, "error": str(exc)}

    if not comments:
        return {"ok": True, "comments": [], "text": "No comments found."}
    text = "\n".join(
        _format_message_line(comment, with_attachments=False)
        for comment in comments
    )
    return {
        "ok": True,
        "post_id": post_id,
        "comments": comments,
        "count": len(comments),
        "text": text,
    }
# ----------------------------------------------------------------------
# Helper
# ----------------------------------------------------------------------

def _get_bot_from_registry():
    from tool_registry import get_registry
    registry = get_registry()
    bot = registry.get_bot()
    if bot is None:
        logger.error("MAX bot not found in registry")
    return bot


async def max_mark_replied(
    chat_id: Optional[str] = None,
    reason: str = "",
) -> dict[str, Any]:
    """Mark a MAX chat (or channel comment thread) as answered without sending.

    The worker sends the agent's final text through ``MaxReply.send_text``, which
    skips any chat already present in ``ctx.sent_chats``. This tool only adds the
    chat to that set, so the final reply is suppressed and no message/comment is
    posted. Useful for channel/group noise and untrusted sources, where replying
    would bounce back as a new webhook and create a loop.

    In a channel comment turn the header carries both ``chat_id`` (the channel)
    and ``post_id``. Omit ``chat_id`` to use the current chat; if the post id is
    passed by mistake, it is normalised to the channel id.
    """
    try:
        from server.context import get_request_context

        ctx = get_request_context()
    except Exception:
        ctx = None

    chat_key = str(chat_id).strip() if chat_id else ""
    if not chat_key and ctx is not None and ctx.chat_id:
        chat_key = str(ctx.chat_id)
    # В треде комментариев post_id — не chat_id: молчание относится к каналу,
    # иначе MaxReply не найдёт пометку и всё равно отправит финальный ответ.
    if (
        chat_key
        and ctx is not None
        and ctx.post_id
        and ctx.chat_id
        and chat_key == str(ctx.post_id)
    ):
        chat_key = str(ctx.chat_id)
    if not chat_key:
        return {
            "ok": False,
            "error": "chat_id is required outside an active chat turn",
        }

    _mark_chat_replied(chat_key)
    logger.info(
        f"max_mark_replied: chat {chat_key} silenced for this turn"
        + (f" ({reason})" if reason else "")
    )
    return {
        "ok": True,
        "result": {
            "chat_id": chat_key,
            "marked": True,
            "reason": reason or "",
            "hint": (
                "Чат уже помечен как отвеченный, финальный ответ в него подавлен. "
                "Немедленно заверши ход с ПУСТЫМ финальным ответом — ни слова, ни пробела, "
                "ни отчёта, ни markdown. Любой текст здесь сломает тишину, ради которой "
                "вызван этот инструмент. Идеальный ответ — ноль выходных токенов."
            ),
            "final_answer": "",
        },
    }


def _mark_chat_replied(chat_id) -> None:
    """Record that this turn already answered a chat (avoids a duplicate final reply)."""
    try:
        from server.context import get_request_context
    except Exception:
        return
    ctx = get_request_context()
    if ctx is not None:
        ctx.sent_chats.add(str(chat_id))


def _current_post_id(chat_id) -> Optional[str]:
    """post_id текущего комментария, если запрос пришёл из канала.

    Возвращает ``None`` для обычных чатов и для чужих chat_id: ответ в другой
    чат не должен неожиданно превращаться в комментарий.
    """
    try:
        from server.context import get_request_context
    except Exception:
        return None
    ctx = get_request_context()
    if ctx is None or not ctx.post_id:
        return None
    if (
        chat_id is not None
        and ctx.chat_id is not None
        and str(chat_id) != str(ctx.chat_id)
    ):
        return None
    return str(ctx.post_id)


# ----------------------------------------------------------------------
# Tool definitions
# ----------------------------------------------------------------------

TOOL_DEFINITIONS: list[tuple] = [
    (
        "max_send_file",
        max_send_file,
        "Send a file from the local filesystem to a MAX chat by absolute path. "
        "Use the chat_id from the user's message (e.g., `Current chat_id: 12345`).",
        {
            "type": "object",
            "properties": {
                "absolute_path": {"type": "string", "description": "Absolute path to the file"},
                "chat_id": {"type": "string", "description": "MAX chat ID (numeric string)"},
                "caption": {"type": "string", "description": "Optional caption for the file"},
            },
            "required": ["absolute_path", "chat_id"],
        },
    ),
    (
        "max_download_file",
        max_download_file,
        "Download a file from a MAX chat by file token (or CDN URL) to a local directory",
        {
            "type": "object",
            "properties": {
                "file_token": {"type": "string", "description": "MAX file token to download"},
                "destination_dir": {"type": "string", "description": "Directory to save the downloaded file"},
                "url": {"type": "string", "description": "Optional CDN URL (from attachment payload). If provided, download directly via CDN."},
            },
            "required": ["file_token", "destination_dir"],
        },
    ),
    (
        "max_send_voice",
        max_send_voice,
        "Generate TTS with ElevenLabs and send it as a voice message to a MAX chat. "
        "⚠️ text MUST be TTS‑ready: no code, no URLs, no excessive markup. "
        "ElevenLabs auto-detects the language.",
        {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to speak. Plain speech only.",
                },
                "chat_id": {
                    "type": "string",
                    "description": "MAX chat ID (numeric string)",
                },
                "lang": {
                    "type": "string",
                    "description": "Language hint (unused; ElevenLabs auto-detects)",
                },
                "caption": {
                    "type": "string",
                    "description": "Optional caption for the voice message",
                },
            },
            "required": ["text", "chat_id"],
        },
    ),
    # NEW: max_send_message
    (
        "max_send_message",
        max_send_message,
        "Send a plain text message to a MAX chat by chat ID. Use markdown formatting by default.",
        {
            "type": "object",
            "properties": {
                "chat_id": {
                    "type": "string",
                    "description": "MAX chat ID (numeric string, e.g., '123456789')",
                },
                "text": {
                    "type": "string",
                    "description": "The message text to send.",
                },
                "format": {
                    "type": "string",
                    "description": "Format: 'markdown' (default) or 'plain'.",
                    "enum": ["markdown", "plain"],
                },
            },
            "required": ["chat_id", "text"],
        },
    ),
    (
        "max_send_comment_reply",
        max_send_comment_reply,
        "Send a text comment under a MAX channel post. Use it when the incoming "
        "message header contains `channel_comment=true`: a comment reply must go to "
        "POST /messages/{post_id}/comments, not to the channel as a new post. "
        "`post_id` is optional — PREFER OMITTING IT so the current comment's post is "
        "used automatically; pass it only to target another post explicitly. "
        "Comments cannot carry attachments.",
        {
            "type": "object",
            "properties": {
                "post_id": {
                    "type": "string",
                    "description": "Optional. Prefer omitting: defaults to the post of the current comment_created turn. Provide only to target another post explicitly.",
                },
                "text": {
                    "type": "string",
                    "description": "The comment text to send.",
                },
                "format": {
                    "type": "string",
                    "description": "Format: 'markdown' (default) or 'plain'.",
                    "enum": ["markdown", "plain"],
                },
            },
            "required": ["text"],
        },
    ),
    (
        "max_mark_replied",
        max_mark_replied,
        "Mark a MAX chat or channel comment thread as already answered for the current turn "
        "WITHOUT sending anything. The worker's final reply is then suppressed for that chat "
        "(including the final comment under the current post). Use it when the incoming message "
        "needs no visible answer (channel/group noise, service banners, untrusted sources). "
        "Omit `chat_id` to use the current chat/thread. The mark lives only for the current turn.",
        {
            "type": "object",
            "properties": {
                "chat_id": {
                    "type": "string",
                    "description": "Optional MAX chat ID to silence (numeric string, may be negative for channels). Omit to use the current chat; in a comment thread this is the channel id, not post_id.",
                },
                "reason": {
                    "type": "string",
                    "description": "Optional short reason, logged for diagnostics",
                },
            },
        },
    ),
    (
        "max_get_messages",
        max_get_messages,
        "Retrieve the last N messages from a MAX chat by chat ID. "
        "Each line contains the message mid, sender, date/time and text. "
        "Useful for catching up on conversation history or analyzing recent activity.",
        {
            "type": "object",
            "properties": {
                "chat_id": {
                    "type": "string",
                    "description": "MAX chat ID (numeric string, e.g., '123456789')",
                },
                "count": {
                    "type": "integer",
                    "description": "Number of recent messages to fetch (1–50, default 10)",
                    "minimum": 1,
                    "maximum": 50,
                },
            },
            "required": ["chat_id"],
        },
    ),
    (
        "max_get_post",
        max_get_post,
        "Read a channel post by its `post_id` (mid) from a `comment_created` header. "
        "Returns the full post text, date/time, sender and attachments. Use it when the "
        "automatic `[Post under discussion]` block is missing or you need the post's "
        "attachment URLs/tokens. Set `download_attachments=true` to save files locally.",
        {
            "type": "object",
            "properties": {
                "post_id": {
                    "type": "string",
                    "description": "mid of the channel post (the `post_id=...` value in the header)",
                },
                "download_attachments": {
                    "type": "boolean",
                    "description": "Download post attachments into the instance downloads directory (default false)",
                },
            },
            "required": ["post_id"],
        },
    ),
    (
        "max_get_comments",
        max_get_comments,
        "Read top-level comments under a channel post by `post_id` (mid). "
        "MAX has no comment threads; all comments are top-level. "
        "Each line contains the comment mid, sender, date/time and text.",
        {
            "type": "object",
            "properties": {
                "post_id": {
                    "type": "string",
                    "description": "mid of the channel post",
                },
                "count": {
                    "type": "integer",
                    "description": "Number of comments to fetch (1–100, default 50)",
                    "minimum": 1,
                    "maximum": 100,
                },
            },
            "required": ["post_id"],
        },
    ),
]


def register_all(registry) -> None:
    """Register all MAX tools with the given registry."""
    for name, func, desc, params in TOOL_DEFINITIONS:
        registry.register_function(func, name, desc, params)
    logger.info(f"Registered {len(TOOL_DEFINITIONS)} MAX tools")
