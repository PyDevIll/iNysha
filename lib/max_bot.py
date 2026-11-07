"""Async MAX bot with reasoning-to-separate-chat for MASTERMIND v2."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Callable, Awaitable, Any, Dict, List, Union

import truststore

truststore.inject_into_ssl()

import httpx
from loguru import logger
import hashlib
import mimetypes
import urllib.parse

# ---------- Constants ----------
MAX_API_URL = "https://platform-api2.max.ru"
RETRY_INTERVAL = 5  # seconds
LONG_POLL_TIMEOUT = 30  # seconds

# Bodies carry private message text and (for uploads) signed tokens, so the
# DEBUG line only previews them; the full value is one TRACE level deeper.
_LOG_PREVIEW_CHARS = 200


def _brief(value: Any, limit: int = _LOG_PREVIEW_CHARS) -> str:
    """Short, secret-safe rendering of a request/response field for a log."""
    text = value if isinstance(value, str) else repr(value)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return f"{text[:limit]}…({len(text)} chars)"


def _mask_secret(token: Any) -> str:
    """Never log an upload token itself — only its length."""
    return f"<set len={len(str(token or ''))}>"


_SECRET_KEYS = frozenset(
    {"token", "access_token", "auth_token", "refresh_token", "secret",
     "password", "api_key", "bot_token"}
)


def _redact(value: Any, depth: int = 0) -> Any:
    """Recursively hide credential fields inside a request/response payload.

    Upload tokens travel inside ``attachments[].payload.token``, so previewing
    a body is not enough — the field itself must go before the text is cut.
    """
    if depth > 6:
        return value
    if isinstance(value, dict):
        return {
            key: (
                _mask_secret(val)
                if str(key).lower() in _SECRET_KEYS
                else _redact(val, depth + 1)
            )
            for key, val in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item, depth + 1) for item in value]
    return value




def sent_message(response: Dict[str, Any]) -> Dict[str, Any]:
    """Extract ``message`` from a ``POST /messages`` response, or ``{}``."""
    if not isinstance(response, dict) or response.get("ok") is False:
        return {}
    return response.get("message") or {}


def delivery_error(response: Dict[str, Any], default: str = "send failed") -> str:
    """Pull the real failure reason out of a ``POST /messages`` response."""
    if isinstance(response, dict) and response.get("error"):
        return str(response["error"])
    return default


def _safe_filename_from_token(token: str, content_type: str = "") -> str:
    """
    Generate a safe filename from a token, avoiding path separators and invalid chars.
    """
    # Если токен содержит path-разделители — берём последний сегмент
    if "/" in token:
        token = token.split("/")[-1]
    if "\\" in token:
        token = token.split("\\")[-1]

    # Удаляем недопустимые символы для Windows/Linux
    # Разрешены: буквы, цифры, точка, дефис, подчёркивание
    import re
    safe = re.sub(r'[^a-zA-Z0-9_.\-]', '', token)
    if not safe:
        # Если после очистки ничего не осталось — берём хеш
        safe = hashlib.md5(token.encode()).hexdigest()[:8]

    # Добавляем расширение из Content-Type
    ext = ""
    if content_type:
        content_type = content_type.split(';')[0].strip()
        if content_type:
            ext = mimetypes.guess_extension(content_type)
            if not ext:
                # fallback по типу
                if "image/" in content_type:
                    ext = ".jpg" if "jpeg" in content_type or "jpg" in content_type else ".png"
                elif "audio/" in content_type:
                    ext = ".ogg" if "ogg" in content_type else ".mp3" if "mpeg" in content_type else ".wav"
                elif "video/" in content_type:
                    ext = ".mp4"
                else:
                    ext = ".bin"
    return safe + ext


# ---------- Attachment Helpers (matching TypeScript helpers) ----------
class Attachment:
    """Base class for MAX attachments."""
    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError("Attachment not implemented.")


class MediaAttachment(Attachment):
    """Attachment with a token (uploaded file)."""
    def __init__(self, token: Optional[str] = None):
        self.token = token

    @property
    def payload(self) -> Dict[str, Any]:
        return {"token": self.token}


class ImageAttachment(MediaAttachment):
    """Image attachment."""
    def __init__(
        self,
        token: Optional[str] = None,
        url: Optional[str] = None,
        photos: Optional[Dict[str, Dict[str, str]]] = None,
    ):
        super().__init__(token)
        self.url = url
        self.photos = photos

    @property
    def payload(self) -> Dict[str, Any]:
        if self.token:
            return {"token": self.token}
        if self.url:
            return {"url": self.url}
        return {"photos": self.photos or {}}

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "image", "payload": self.payload}


class VideoAttachment(MediaAttachment):
    """Video attachment."""
    def to_dict(self) -> Dict[str, Any]:
        return {"type": "video", "payload": self.payload}


class AudioAttachment(MediaAttachment):
    """Audio attachment."""
    def to_dict(self) -> Dict[str, Any]:
        return {"type": "audio", "payload": self.payload}


class FileAttachment(MediaAttachment):
    """File attachment."""
    def to_dict(self) -> Dict[str, Any]:
        return {"type": "file", "payload": self.payload}


class StickerAttachment(Attachment):
    """Sticker attachment."""
    def __init__(self, code: str):
        self.code = code

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "sticker", "payload": {"code": self.code}}


class LocationAttachment(Attachment):
    """Location attachment."""
    def __init__(self, latitude: float, longitude: float):
        self.latitude = latitude
        self.longitude = longitude

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "location",
            "latitude": self.latitude,
            "longitude": self.longitude,
        }


class ShareAttachment(Attachment):
    """Share attachment."""
    def __init__(self, url: Optional[str] = None, token: Optional[str] = None):
        self.url = url
        self.token = token

    def to_dict(self) -> Dict[str, Any]:
        payload = {}
        if self.url:
            payload["url"] = self.url
        if self.token:
            payload["token"] = self.token
        return {"type": "share", "payload": payload}


def inline_keyboard(buttons: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Create an inline keyboard attachment."""
    return {
        "type": "inline_keyboard",
        "payload": {"buttons": buttons},
    }


# ---------- Button Helpers ----------
def callback_button(text: str, payload: str, intent: Optional[str] = None) -> Dict[str, Any]:
    """Create a callback button."""
    button: Dict[str, Any] = {"type": "callback", "text": text, "payload": payload}
    if intent:
        button["intent"] = intent
    return button


def link_button(text: str, url: str) -> Dict[str, Any]:
    """Create a link button."""
    return {"type": "link", "text": text, "url": url}


def request_contact_button(text: str) -> Dict[str, Any]:
    """Create a request contact button."""
    return {"type": "request_contact", "text": text}


def request_geo_location_button(text: str, quick: bool = False) -> Dict[str, Any]:
    """Create a request geo location button."""
    return {"type": "request_geo_location", "text": text, "quick": quick}


def chat_button(
    text: str,
    chat_title: str,
    chat_description: Optional[str] = None,
    start_payload: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a chat button."""
    button: Dict[str, Any] = {
        "type": "chat",
        "text": text,
        "chat_title": chat_title,
    }
    if chat_description:
        button["chat_description"] = chat_description
    if start_payload:
        button["start_payload"] = start_payload
    return button


# ---------- Context Class (matching TypeScript Context) ----------
class Context:
    """
    MAX bot context - wraps an update and provides convenient methods.
    Matches the TypeScript Context class interface.
    """

    def __init__(self, update: Dict[str, Any], api: "MAXBotApi", bot_info: Optional[Dict[str, Any]] = None):
        self.update = update
        self.api = api
        self.bot_info = bot_info
        self.match: Optional[re.Match] = None

    @property
    def update_type(self) -> Optional[str]:
        return self.update.get("update_type")

    @property
    def chat_id(self) -> Optional[int]:
        """Get chat ID from the update."""
        return self.update.get("chat_id")

    @property
    def user_id(self) -> Optional[int]:
        """Get user ID from the update (if available)."""
        # For message_created, we need to fetch the message to get sender
        if self.update_type == "message_created":
            # We'll fetch on demand
            return None
        return self.update.get("user_id")

    @property
    def message(self) -> Optional[Dict[str, Any]]:
        """Get the message from the update (for message_created)."""
        if self.update_type == "message_created":
            # The update contains chat_id, we need to fetch the actual message
            return self.update.get("message")
        return None

    @property
    def start_payload(self) -> Optional[str]:
        """Get start payload for bot_started updates."""
        if self.update_type == "bot_started":
            return self.update.get("payload")
        return None

    def has(self, *filters: Union[str, Callable]) -> bool:
        """Check if update matches any filter."""
        for filter_item in filters:
            if isinstance(filter_item, str):
                if filter_item == self.update_type:
                    return True
            elif callable(filter_item):
                if filter_item(self.update):
                    return True
        return False

    async def reply(self, text: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Reply to the current chat."""
        chat_id = self.chat_id
        if chat_id is None:
            raise ValueError("No chat_id available for reply")
        return await self.api.send_message_to_chat(chat_id, text, extra)

    async def send_message_to_user(self, user_id: int, text: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Send a message to a specific user."""
        return await self.api.send_message_to_user(user_id, text, extra)

    async def get_messages(self, count: int = 10, from_time: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get messages from the current chat."""
        chat_id = self.chat_id
        if chat_id is None:
            raise ValueError("No chat_id available")
        return await self.api.get_messages(chat_id, count=count, from_time=from_time)

    async def get_chat(self) -> Optional[Dict[str, Any]]:
        """Get chat information."""
        chat_id = self.chat_id
        if chat_id is None:
            raise ValueError("No chat_id available")
        return await self.api.get_chat(chat_id)


# ---------- MAX Bot API Client ----------
class MAXBotApi:
    """Low-level MAX API client."""

    def __init__(self, token: str, base_url: str = MAX_API_URL):
        self.token = token
        self.base_url = base_url
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "Authorization": self.token,
                    "Content-Type": "application/json",
                },
                timeout=70.0,
                verify=True
            )
        return self._client

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        query: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        client = await self._get_client()
        logger.debug(
            f"[_request] {method} {path} query={_brief(_redact(query))} "
            f"body={_brief(_redact(body))}"
        )
        logger.trace(
            f"[_request] full query={_redact(query)} body={_redact(body)}"
        )
        try:
            response = await client.request(
                method=method,
                url=path,
                params=query,
                json=body,
            )
            logger.debug(
                f"[_request] response status={response.status_code} "
                f"body={_brief(response.text, 300)}"
            )
            logger.trace(f"[_request] full response={response.text}")
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            logger.debug(f"MAX API timeout: {method} {path}")
            return {"ok": False, "error": "timeout"}
        except Exception as e:
            logger.error(f"MAX API error: {method} {path} - {e}")
            return {"ok": False, "error": str(e)}

    # ---------- Bot API ----------
    async def get_my_info(self) -> Dict[str, Any]:
        """Get bot information."""
        return await self._request("GET", "/me")

    async def edit_my_info(self, **kwargs) -> Dict[str, Any]:
        """Edit bot information."""
        return await self._request("PATCH", "/me", body=kwargs)

    # ---------- Chat API ----------
    async def get_all_chats(self, **kwargs) -> Dict[str, Any]:
        """Get all chats."""
        return await self._request("GET", "/chats", query=kwargs)

    async def get_chat(self, chat_id: int) -> Optional[Dict[str, Any]]:
        """Get chat by ID."""
        result = await self._request("GET", f"/chats/{chat_id}")
        return result.get("chat") if result.get("ok") else None

    async def get_chat_by_link(self, link: str) -> Optional[Dict[str, Any]]:
        """Get chat by link."""
        result = await self._request("GET", "/chats/by-link", query={"chat_link": link})
        return result.get("chat") if result.get("ok") else None

    # ---------- Message API ----------
    async def send_message_to_chat(self, chat_id: int, text: str, extra: Optional[Dict] = None) -> Dict:
        """POST /messages to a chat.

        Returns the raw API response: ``{"message": {...}}`` on success,
        ``{"ok": False, "error": "..."}`` on transport/API failure.  Errors are
        deliberately not swallowed — callers must see *why* a send failed
        (timeout, 403 chat.denied, …) or the agent cannot tell a broken
        transport from a broken message and retries forever.
        """
        body = {"text": text}
        if extra:
            body.update(extra)
        logger.debug(
            f"[send_message_to_chat] chat_id={chat_id} text={_brief(text, 120)!r} "
            f"extra={_brief(_redact(extra))} body={_brief(_redact(body))}"
        )
        logger.trace(f"[send_message_to_chat] full body={_redact(body)}")
        result = await self._request(
            "POST",
            "/messages",
            query={"chat_id": chat_id},
            body=body,
        )
        logger.debug(f"[send_message_to_chat] result={_brief(result)}")
        return result

    async def send_message_to_user(self, user_id: int, text: str, extra: Optional[Dict] = None) -> Dict:
        body = {"text": text}
        if extra:
            body.update(extra)
        result = await self._request(
            "POST",
            "/messages",
            query={"user_id": user_id},
            body=body,
        )
        return result

    async def send_comment_to_post(
        self,
        post_id: str | int,
        text: str,
        extra: Optional[Dict] = None,
        disable_link_preview: bool = False,
    ) -> Dict:
        """POST /messages/{post_id}/comments — комментарий к посту канала.

        ``post_id`` — это ``mid`` поста, а не комментария (в апдейте он лежит
        в ``message.recipient.post_id``).  Комментарии не поддерживают
        вложения, поэтому любые ``attachments`` из ``extra`` отбрасываются:
        иначе MAX отклонит весь запрос, и ответ не дойдёт вообще.
        """
        body: Dict[str, Any] = {"text": text}
        if extra:
            body.update(
                {key: value for key, value in extra.items() if key != "attachments"}
            )
        query: Dict[str, Any] = {}
        if disable_link_preview:
            query["disable_link_preview"] = "true"
        logger.debug(
            f"[send_comment_to_post] post_id={post_id} text={_brief(text, 120)!r} "
            f"body={_brief(_redact(body))}"
        )
        logger.trace(f"[send_comment_to_post] full body={_redact(body)}")
        result = await self._request(
            "POST",
            f"/messages/{post_id}/comments",
            query=query or None,
            body=body,
        )
        logger.debug(f"[send_comment_to_post] result={_brief(result)}")
        return result


    async def get_messages(
        self,
        chat_id: int,
        message_ids: Optional[List[str]] = None,
        from_time: Optional[int] = None,
        to_time: Optional[int] = None,
        count: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get messages from a chat."""
        query: Dict[str, Any] = {"chat_id": chat_id, "count": count}
        if message_ids:
            query["message_ids"] = ",".join(message_ids)
        if from_time:
            query["from"] = from_time
        if to_time:
            query["to"] = to_time
        result = await self._request("GET", "/messages", query=query)
        return result.get("messages", [])

    async def get_message(self, message_id: str) -> Optional[Dict[str, Any]]:
        """Get a single message (or channel post) by ID.

        ``GET /messages/{messageId}`` returns the ``Message`` object directly;
        some wrappers return ``{"message": ...}``. Accept both, and return
        ``None`` on API/transport failure.
        """
        result = await self._request("GET", f"/messages/{message_id}")
        if not isinstance(result, dict) or result.get("ok") is False:
            return None
        message = result.get("message")
        if isinstance(message, dict):
            return message
        return result or None

    async def get_comments(
        self,
        post_id: str,
        count: int = 50,
        comment_ids: Optional[List[str]] = None,
        before: Optional[str] = None,
        after: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Get top-level comments under a channel post."""
        count = min(max(int(count), 1), 100)
        query: Dict[str, Any] = {"count": count}
        if comment_ids:
            query["comment_ids"] = ",".join(comment_ids)
        if before:
            query["before"] = before
        if after:
            query["after"] = after
        result = await self._request(
            "GET",
            f"/messages/{post_id}/comments",
            query=query,
        )
        if not isinstance(result, dict) or result.get("ok") is False:
            return []
        messages = result.get("messages")
        return messages if isinstance(messages, list) else []

    async def edit_message(
        self,
        message_id: str,
        text: Optional[str] = None,
        attachments: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Edit a message."""
        body: Dict[str, Any] = {}
        if text is not None:
            body["text"] = text
        if attachments is not None:
            body["attachments"] = attachments
        result = await self._request(
            "PUT",
            "/messages",
            query={"message_id": message_id},
            body=body,
        )
        return result

    async def delete_message(self, message_id: str) -> Dict[str, Any]:
        """Delete a message."""
        return await self._request(
            "DELETE",
            "/messages",
            query={"message_id": message_id},
        )

    async def answer_on_callback(
        self,
        callback_id: str,
        message: Optional[Dict[str, Any]] = None,
        notification: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Answer a callback."""
        body: Dict[str, Any] = {}
        if message is not None:
            body["message"] = message
        if notification is not None:
            body["notification"] = notification
        return await self._request(
            "POST",
            "/answers",
            query={"callback_id": callback_id},
            body=body,
        )

    # ---------- Subscription API ----------
    async def get_subscriptions(self) -> Dict[str, Any]:
        """Get all subscriptions."""
        return await self._request("GET", "/subscriptions")

    async def create_subscription(
        self,
        url: str,
        update_types: Optional[List[str]] = None,
        secret: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a webhook subscription."""
        body: Dict[str, Any] = {"url": url}
        if update_types:
            body["update_types"] = update_types
        if secret:
            body["secret"] = secret
        return await self._request("POST", "/subscriptions", body=body)

    async def delete_subscription(self, url: str) -> Dict[str, Any]:
        """Delete a webhook subscription."""
        return await self._request("DELETE", "/subscriptions", query={"url": url})

    # ---------- Upload API ----------
    async def upload_file(self, file_path: str, file_type: str = "file") -> Dict:
        path = Path(file_path).resolve()
        if not path.exists():
            return {"ok": False, "error": f"File not found: {file_path}"}

        file_bytes = await asyncio.to_thread(path.read_bytes)
        file_name = path.name
        content_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"

        client = await self._get_client()
        last_error: Optional[Exception] = None

        # A failed CDN upload can be transient; request a fresh upload URL and
        # retry once.  Each /uploads URL is single-use.
        for attempt in range(2):
            try:
                response = await client.post(
                    "/uploads",
                    params={"type": file_type},
                    timeout=20.0,
                )
                response.raise_for_status()
                upload_info = response.json()
            except Exception as e:
                logger.error(f"getUploadUrl error: {e}")
                return {"ok": False, "error": f"getUploadUrl failed: {e}"}

            upload_url = upload_info.get("url")
            if not upload_url:
                return {"ok": False, "error": "No upload URL in response"}

            token = upload_info.get("token")

            # The CDN URL is occasionally not ready immediately after
            # /uploads.  A short delay avoids intermittent upload failures.
            await asyncio.sleep(1)

            try:
                async with httpx.AsyncClient(
                    verify=True,
                    timeout=30.0,
                    follow_redirects=True,
                ) as upload_client:
                    upload_resp = await upload_client.post(
                        upload_url,
                        files={
                            "data": (
                                file_name,
                                file_bytes,
                                content_type,
                            )
                        },
                    )

                if upload_resp.status_code >= 400:
                    body = upload_resp.text[:500]
                    logger.error(
                        f"CDN upload HTTP {upload_resp.status_code}: {body}"
                    )
                    upload_resp.raise_for_status()

                cdn_body = upload_resp.text.strip()

                # Try to get token from CDN response body (some upload types
                # return it only after the binary upload).
                cdn_token = None
                if cdn_body:
                    try:
                        cdn_data = json.loads(cdn_body)
                        cdn_token = cdn_data.get("token")
                    except (json.JSONDecodeError, TypeError):
                        pass  # XML/plain response, ignore

                return {
                    "ok": True,
                    "result": {
                        "token": token or cdn_token,
                        "file_name": file_name,
                        "file_size": len(file_bytes),
                    },
                }
            except Exception as e:
                last_error = e
                logger.error(
                    f"CDN upload attempt {attempt + 1} failed: "
                    f"{type(e).__name__}: {str(e)[:300]}"
                )
                if attempt == 0:
                    await asyncio.sleep(1)
                    continue

        return {"ok": False, "error": f"CDN upload failed: {last_error}"}


# ---------- MAX Bot Class (matching TelegramBot interface) ----------
class MAXBot:
    """
    Async MAX bot with long polling and separate reasoning chat.
    Matches the interface of TelegramBot for easy migration.
    """

    def __init__(
        self,
        token: Optional[str] = None,
        reasoning_chat_id: Optional[int] = None,
    ):
        self._token = token or os.environ.get("MAX_BOT_TOKEN", "")
        self._reasoning_chat_id = reasoning_chat_id or int(
            os.environ.get("MAX_REASONING_CHAT_ID")
            or os.environ.get("REASONING_CHAT_ID", "0")
            or "0"
        )
        self._api = MAXBotApi(self._token)
        self._marker: Optional[int] = None
        self._running: bool = False
        self._message_queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        self._bot_info: Optional[Dict[str, Any]] = None

        if not self._token:
            logger.warning("MAX_BOT_TOKEN not set!")

    async def _api_call(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generic API call (for compatibility with TelegramBot pattern)."""
        # Map Telegram-like methods to MAX API
        if method == "sendMessage":
            chat_id = params.get("chat_id")
            text = params.get("text", "")
            if chat_id:
                result = await self._api.send_message_to_chat(chat_id, text)
                message = sent_message(result)
                if message:
                    return {"ok": True, "result": message}
                return {"ok": False, "error": delivery_error(result)}
            return {"ok": False, "error": "chat_id required"}

        if method == "getUpdates":
            # For long polling, we use a different approach
            return await self._poll_updates()

        return {"ok": False, "error": f"Method {method} not implemented"}

    async def send_message(self, chat_id: int, text: str) -> Optional[Dict[str, Any]]:
        """Send a message to a chat with Markdown formatting."""
        if not text:
            return None
        # Truncate if too long (MAX limit: 4000)
        if len(text) > 4000:
            text = text[:4000] + "\n\n... (truncated)"
        # Отправляем без экранирования, с явным format=markdown
        result = await self._api.send_message_to_chat(
            chat_id,
            text,
            {"format": "markdown"},
        )
        message = sent_message(result)
        if not message and not delivery_error(result, ""):
            # API answered but returned no message — retry without markdown once.
            result = await self._api.send_message_to_chat(chat_id, text)
            message = sent_message(result)
        if message:
            return {"ok": True, "result": message}
        return {"ok": False, "error": delivery_error(result)}

    async def send_reasoning(self, text: str) -> None:
        """Send reasoning thought to the dedicated reasoning chat."""
        if not self._reasoning_chat_id or not text:
            return
        await self.send_message(self._reasoning_chat_id, f"🧠 *Reasoning:*\n{text[:3800]}")

    async def send_comment(self, post_id: str | int, text: str) -> Optional[Dict[str, Any]]:
        """Ответить комментарием под постом канала.

        Используется вместо ``send_message``, когда входящий апдейт пришёл из
        комментариев канала: ``POST /messages`` создал бы новый пост в канале,
        а не ответ в обсуждении.

        Комментарии не несут вложений и имеют тот же лимит в 4000 символов,
        что и сообщения.
        """
        if not text or not post_id:
            return None
        if len(text) > 4000:
            text = text[:4000] + "\n\n... (truncated)"
        result = await self._api.send_comment_to_post(
            post_id,
            text,
            {"format": "markdown"},
        )
        message = sent_message(result)
        if not message and not delivery_error(result, ""):
            # API ответил без message — повторяем без markdown один раз.
            result = await self._api.send_comment_to_post(post_id, text)
            message = sent_message(result)
        if message:
            return {"ok": True, "result": message}
        return {"ok": False, "error": delivery_error(result)}

    async def send_reply(self, chat_id: int, text: str) -> None:
        """Reply to a user in their chat."""
        await self.send_message(chat_id, text)

    # ---------- File transfer methods ----------
    async def send_document(self, chat_id: int, file_path: str, caption: Optional[str] = None) -> Dict[str, Any]:
        path = Path(file_path).resolve()
        if not path.exists():
            return {"ok": False, "error": f"File not found: {file_path}"}
        if not path.is_file():
            return {"ok": False, "error": f"Not a regular file: {file_path}"}

        # Upload file first
        upload_result = await self._api.upload_file(str(path), "file")
        logger.debug(
            f"[send_document] upload_result={_brief(_redact(upload_result))}"
        )
        if not upload_result.get("ok"):
            return {"ok": False, "error": upload_result.get("error", "Upload failed")}

        token = upload_result.get("result", {}).get("token")
        logger.debug(f"[send_document] token={_mask_secret(token)}")
        if not token:
            return {"ok": False, "error": "No token from upload"}

        # Wait for MAX to process the uploaded file on CDN
        await asyncio.sleep(2)

        attachment = FileAttachment(token)
        extra = {"attachments": [attachment.to_dict()]}
        text_param = caption or "document"
        if caption:
            extra["text"] = caption

        logger.debug(
            f"[send_document] chat_id={chat_id} caption={_brief(caption, 80)!r} "
            f"text_param={_brief(text_param, 80)!r} extra={_brief(extra)}"
        )
        result = await self._api.send_message_to_chat(chat_id, text_param, extra)
        logger.debug(f"[send_document] send_message_to_chat result={_brief(result)}")
        message = sent_message(result)
        if message:
            return {"ok": True, "result": message}
        return {"ok": False, "error": delivery_error(result)}


    async def send_voice(self, chat_id: int, voice_path: str, caption: Optional[str] = None,
                         duration: Optional[int] = None) -> Dict[str, Any]:

        path = Path(voice_path).resolve()
        if not path.exists():
            return {"ok": False, "error": f"File not found: {voice_path}"}
        if not path.is_file():
            return {"ok": False, "error": f"Not a regular file: {voice_path}"}

        # Upload audio
        upload_result = await self._api.upload_file(str(path), "audio")
        logger.debug(
            f"[send_voice] upload_result={_brief(_redact(upload_result))}"
        )
        if not upload_result.get("ok"):
            return {"ok": False, "error": upload_result.get("error", "Upload failed")}

        token = upload_result.get("result", {}).get("token")
        logger.debug(f"[send_voice] token={_mask_secret(token)}")
        if not token:
            return {"ok": False, "error": "No token from upload"}

        attachment = AudioAttachment(token)
        extra = {"attachments": [attachment.to_dict()]}
        if caption:
            extra["text"] = caption
        if duration:
            extra["duration"] = duration

        # Wait for MAX to process the uploaded file on CDN
        await asyncio.sleep(2)

        text_param = caption or "voice"
        logger.debug(
            f"[send_voice] chat_id={chat_id} caption={_brief(caption, 80)!r} "
            f"text_param={_brief(text_param, 80)!r} extra={_brief(extra)}"
        )
        result = await self._api.send_message_to_chat(chat_id, text_param, extra)
        logger.debug(f"[send_voice] send_message_to_chat result={_brief(result)}")
        message = sent_message(result)
        if message:
            return {"ok": True, "result": message}
        return {"ok": False, "error": delivery_error(result)}


    async def download_file(
        self,
        file_token: str,
        destination: str,
        url: Optional[str] = None,
        max_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Download a file from MAX using its token or a CDN URL.

        Args:
            file_token: The file token from a message attachment (used as fallback).
            destination: Absolute path or directory to save the file.
            url: Optional CDN URL (e.g., from attachment payload). If provided,
                 download directly without API authentication.
            max_bytes: Optional maximum accepted file size. Oversized files are
                 rejected before anything is written to disk.

        Returns:
            dict with ok, path, file_size, file_name.
        """
        if url:
            # Direct CDN download – no auth needed.  Stream so an oversized
            # file is rejected before it is fully buffered.
            content = b""
            content_type = ""
            content_disposition = ""
            try:
                async with httpx.AsyncClient(verify=True, timeout=70.0) as client:
                    async with client.stream(
                        "GET", url, follow_redirects=True
                    ) as response:
                        response.raise_for_status()
                        content_type = response.headers.get("content-type", "")
                        content_disposition = response.headers.get(
                            "content-disposition", ""
                        )
                        length = response.headers.get("content-length", "")
                        if (
                            max_bytes
                            and length.isdigit()
                            and int(length) > max_bytes
                        ):
                            return {
                                "ok": False,
                                "error": (
                                    f"file too large: {length} bytes "
                                    f"(limit {max_bytes})"
                                ),
                                "too_large": True,
                            }
                        chunks: list[bytes] = []
                        total = 0
                        async for chunk in response.aiter_bytes():
                            total += len(chunk)
                            if max_bytes and total > max_bytes:
                                return {
                                    "ok": False,
                                    "error": (
                                        "file too large: more than "
                                        f"{max_bytes} bytes"
                                    ),
                                    "too_large": True,
                                }
                            chunks.append(chunk)
                        content = b"".join(chunks)
            except Exception as e:
                logger.error(f"CDN download error: {e}")
                return {"ok": False, "error": f"CDN download failed: {e}"}

            dest = Path(destination).resolve()
            if dest.is_dir():
                # Try to get filename from Content-Disposition header
                if content_disposition and "filename=" in content_disposition:
                    match = re.search(
                        r'filename["\s]*=[\s]*"?([^"]+)"?',
                        content_disposition,
                    )
                    if match:
                        filename = urllib.parse.unquote(match.group(1))
                    else:
                        filename = _safe_filename_from_token(
                            file_token, content_type
                        )
                else:
                    filename = _safe_filename_from_token(
                        file_token, content_type
                    )
                dest = dest / filename

            dest.parent.mkdir(parents=True, exist_ok=True)

            # Write content to disk
            try:
                await asyncio.to_thread(dest.write_bytes, content)
            except Exception as e:
                return {"ok": False, "error": f"File write error: {e}"}

            return {
                "ok": True,
                "path": str(dest),
                "file_size": len(content),
                "file_name": dest.name,
            }

        # Fallback to API-based download (legacy)
        logger.warning("No `url` provided for download_file – using API-based download (may fail)")
        client = await self._api._get_client()
        try:
            response = await client.get(f"/files/{file_token}", follow_redirects=True)
            response.raise_for_status()
            if max_bytes and len(response.content) > max_bytes:
                return {
                    "ok": False,
                    "error": (
                        f"file too large: {len(response.content)} bytes "
                        f"(limit {max_bytes})"
                    ),
                    "too_large": True,
                }

            dest = Path(destination).resolve()
            if dest.is_dir():
                content_disposition = response.headers.get("content-disposition")
                if content_disposition and "filename=" in content_disposition:
                    match = re.search(r'filename["\s]*=[\s]*"?([^"]+)"?', content_disposition)
                    if match:
                        filename = urllib.parse.unquote(match.group(1))
                    else:
                        content_type = response.headers.get("content-type", "")
                        filename = _safe_filename_from_token(file_token, content_type)
                else:
                    content_type = response.headers.get("content-type", "")
                    filename = _safe_filename_from_token(file_token, content_type)
                dest = dest / filename

            dest.parent.mkdir(parents=True, exist_ok=True)

            await asyncio.to_thread(dest.write_bytes, response.content)

            return {
                "ok": True,
                "path": str(dest),
                "file_size": len(response.content),
                "file_name": dest.name,
            }
        except Exception as e:
            logger.error(f"Download error: {e}")
            return {"ok": False, "error": str(e)}


    async def _poll_updates(self, types: str | None = None) -> Dict[str, Any]:
        """Fetch new updates via long polling."""
        # MAX long polling uses a marker-based approach.
        params: Dict[str, Any] = {"timeout": LONG_POLL_TIMEOUT, "limit": 100}
        if self._marker is not None:
            params["marker"] = self._marker
        if types:
            params["types"] = types

        # We need to use raw API for polling
        client = await self._api._get_client()
        try:
            response = await client.get(
                "/updates",
                params=params,
                timeout=LONG_POLL_TIMEOUT + 10,
            )
            response.raise_for_status()
            data = response.json()
            # The API returns {"updates": [...], "marker": N} (no "ok" field).
            if "updates" in data:
                self._marker = data.get("marker")
                return {"ok": True, "result": data.get("updates", [])}
            if data.get("ok"):
                self._marker = data.get("marker")
                return {"ok": True, "result": data.get("updates", [])}
            return {"ok": False, "error": data.get("error") or data.get("message") or "Unknown error"}
        except httpx.TimeoutException:
            # Timeout is normal when no updates arrive
            return {"ok": True, "result": []}
        except Exception as e:
            logger.error(f"Polling error: {e}")
            return {"ok": False, "error": str(e)}

    def stop(self) -> None:
        self._running = False

    def get_queued_messages(self) -> List[Dict[str, Any]]:
        """Drain and return messages accumulated in the local queue."""
        messages: List[Dict[str, Any]] = []
        while True:
            try:
                messages.append(self._message_queue.get_nowait())
            except asyncio.QueueEmpty:
                return messages

    async def get_message(self, message_id: str) -> Optional[Dict[str, Any]]:
        """Get a single message/post by its mid."""
        return await self._api.get_message(message_id)

    async def get_comments(
        self,
        post_id: str,
        count: int = 50,
    ) -> List[Dict[str, Any]]:
        """Get top-level comments under a channel post."""
        return await self._api.get_comments(post_id, count=count)

    async def close(self):
        """Close the API client."""
        await self._api.close()


# ---------- Convenience exports ----------
__all__ = [
    # Main class
    "MAXBot",
    "MAXBotApi",
    "Context",
    # Attachments
    "Attachment",
    "MediaAttachment",
    "ImageAttachment",
    "VideoAttachment",
    "AudioAttachment",
    "FileAttachment",
    "StickerAttachment",
    "LocationAttachment",
    "ShareAttachment",
    "inline_keyboard",
    # Buttons
    "callback_button",
    "link_button",
    "request_contact_button",
    "request_geo_location_button",
    "chat_button",
    # Markdown
    "_escape_markdown",
]
