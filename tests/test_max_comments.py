"""Тесты ответов в комментариях канала MAX.

Комментарий приходит как ``comment_created`` с ``recipient.post_id``. Ответ
обязан уйти в ``POST /messages/{post_id}/comments``; ``POST /messages`` создал
бы новый пост в канале. Тесты не ходят в сеть и не пишут в data/.
Запуск: .venv/bin/python -m unittest tests.test_max_comments -v
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.max_bot import MAXBot, MAXBotApi, sent_message
from server import config
from server.queue import Request
from server.routing import MaxReply
from server.sources import max as max_source


class _QueueSpy:
    """Подмена ``runtime.queue.put``: копит запросы, воркер не запускает."""

    def __init__(self) -> None:
        self.requests: list[Request] = []

    async def put(self, request: Request) -> None:
        self.requests.append(request)


def _comment_update(
    chat_id: str,
    post_id: str,
    text: str,
    comment_mid: str,
    user_id: str = "42",
) -> dict[str, Any]:
    return {
        "update_type": "comment_created",
        "message": {
            "body": {"mid": comment_mid, "text": text},
            "recipient": {
                "chat_id": chat_id,
                "chat_type": "channel",
                "post_id": post_id,
            },
            "sender": {"user_id": user_id, "name": "Читатель"},
        },
    }


class _FakeBot:
    """Бот, который запоминает, куда ушёл ответ."""

    def __init__(self) -> None:
        self.comments: list[tuple[str, str]] = []
        self.messages: list[tuple[int, str]] = []

    async def send_comment(self, post_id, text):
        self.comments.append((str(post_id), text))
        return {"ok": True, "result": {"body": {"mid": "comment-out"}}}

    async def send_message(self, chat_id, text):
        self.messages.append((chat_id, text))
        return {"ok": True, "result": {"body": {"mid": "message-out"}}}


class _PostBot:
    """Бот, отдающий пост для [Post under discussion]."""

    def __init__(self, message: dict[str, Any] | None) -> None:
        self.message = message
        self.calls: list[str] = []

    async def get_message(self, message_id):
        self.calls.append(str(message_id))
        return self.message


_POST_MESSAGE = {
    "body": {
        "mid": "mid.post-1",
        "text": "Текст поста под комментарием",
        "attachments": [
            {
                "type": "image",
                "payload": {
                    "url": "https://cdn.example/post.jpg",
                    "filename": "post.jpg",
                    "size": 1234,
                },
            }
        ],
    },
    "sender": {"name": "Канал"},
    "timestamp": 1790000000000,
}


class MaxCommentRoutingTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._spy = _QueueSpy()
        self._patchers = [
            mock.patch.object(
                max_source.runtime.queue, "put", new=self._spy.put
            ),
            mock.patch.object(config, "MAX_DEFER_SECONDS", 600.0),
            mock.patch.object(config, "MAX_BATCH_MESSAGES", 10),
            mock.patch.object(config, "MAX_BATCH_CHARS", 4000),
        ]
        for patcher in self._patchers:
            patcher.start()
        max_source._reset_state()

    async def asyncTearDown(self) -> None:
        for task in list(max_source._background):
            task.cancel()
        await asyncio.sleep(0)
        max_source._reset_state()
        for patcher in reversed(self._patchers):
            patcher.stop()

    async def test_extract_reads_post_id_from_comment(self) -> None:
        data = max_source._extract(
            _comment_update("chan-1", "mid.post-1", "привет", "mid.c-1")
        )
        self.assertEqual(data["chat_id"], "chan-1")
        self.assertEqual(data["post_id"], "mid.post-1")
        self.assertEqual(data["chat_type"], "channel")
        self.assertEqual(data["message_id"], "mid.c-1")

    async def test_post_under_discussion_is_injected_once(self) -> None:
        chat, post = "chan-1", "mid.post-1"
        key = max_source._thread_key(chat, post)
        bot = _PostBot(_POST_MESSAGE)

        with mock.patch.object(
            max_source.runtime, "bot", bot, create=True
        ):
            await max_source._process_update(
                _comment_update(chat, post, "первый", "mid.c-1")
            )
            first = await max_source._flush_batch(key)
            self.assertIsNotNone(first)
            self.assertIn("[Post under discussion", first.text)
            self.assertIn("Текст поста под комментарием", first.text)
            self.assertIn("url=https://cdn.example/post.jpg", first.text)
            max_source._finish_batch(key)

            await max_source._process_update(
                _comment_update(chat, post, "второй", "mid.c-2")
            )
            second = await max_source._flush_batch(key)

        self.assertIsNotNone(second)
        self.assertIn("второй", second.text)
        self.assertNotIn("[Post under discussion", second.text)
        self.assertEqual(bot.calls, [post])

    async def test_new_post_is_enriched_again(self) -> None:
        chat = "chan-1"
        bot = _PostBot(_POST_MESSAGE)
        first_post, second_post = "mid.post-1", "mid.post-2"

        with mock.patch.object(
            max_source.runtime, "bot", bot, create=True
        ):
            await max_source._process_update(
                _comment_update(chat, first_post, "раз", "mid.c-1")
            )
            first = await max_source._flush_batch(
                max_source._thread_key(chat, first_post)
            )
            max_source._finish_batch(max_source._thread_key(chat, first_post))

            await max_source._process_update(
                _comment_update(chat, second_post, "два", "mid.c-2")
            )
            second = await max_source._flush_batch(
                max_source._thread_key(chat, second_post)
            )

        self.assertIn("[Post under discussion", first.text)
        self.assertIn("[Post under discussion", second.text)
        self.assertEqual(bot.calls, [first_post, second_post])

    async def test_unavailable_post_does_not_block_comment(self) -> None:
        chat, post = "chan-1", "mid.post-1"
        bot = _PostBot(None)

        with mock.patch.object(
            max_source.runtime, "bot", bot, create=True
        ):
            await max_source._process_update(
                _comment_update(chat, post, "вопрос", "mid.c-1")
            )
            request = await max_source._flush_batch(
                max_source._thread_key(chat, post)
            )

        self.assertIsNotNone(request)
        self.assertIn("вопрос", request.text)
        self.assertNotIn("[Post under discussion", request.text)
        self.assertEqual(bot.calls, [post])

    async def test_comment_reply_goes_to_comments_endpoint(self) -> None:
        chat, post = "chan-1", "mid.post-1"
        await max_source._process_update(
            _comment_update(chat, post, "вопрос", "mid.c-1")
        )

        key = max_source._thread_key(chat, post)
        request = await max_source._flush_batch(key)
        self.assertIsNotNone(request)
        self.assertEqual(request.chat_id, chat)
        self.assertIn(f"post_id={post}", request.text)
        self.assertIn("channel_comment=true", request.text)
        self.assertIn("вопрос", request.text)

        bot = _FakeBot()
        request.reply._inner.bot = bot
        await request.reply.send_text("ответ")

        self.assertEqual(bot.comments, [(post, "ответ")])
        self.assertEqual(bot.messages, [], "в канал не должен уйти новый пост")

    async def test_two_posts_are_not_batched_together(self) -> None:
        chat = "chan-1"
        await max_source._process_update(
            _comment_update(chat, "mid.post-1", "под первым", "mid.c-1")
        )
        await max_source._process_update(
            _comment_update(chat, "mid.post-2", "под вторым", "mid.c-2")
        )

        self.assertEqual(len(self._spy.requests), 0)
        first = await max_source._flush_batch(
            max_source._thread_key(chat, "mid.post-1")
        )
        second = await max_source._flush_batch(
            max_source._thread_key(chat, "mid.post-2")
        )

        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertIn("под первым", first.text)
        self.assertNotIn("под вторым", first.text)
        self.assertIn("под вторым", second.text)
        self.assertNotIn("под первым", second.text)
        self.assertEqual(first.reply._inner.post_id, "mid.post-1")
        self.assertEqual(second.reply._inner.post_id, "mid.post-2")

    async def test_comments_on_same_post_stay_one_batch(self) -> None:
        chat, post = "chan-1", "mid.post-1"
        await max_source._process_update(
            _comment_update(chat, post, "раз", "mid.c-1")
        )
        await max_source._process_update(
            _comment_update(chat, post, "два", "mid.c-2")
        )

        key = max_source._thread_key(chat, post)
        self.assertEqual(len(max_source._batches[key].messages), 2)
        request = await max_source._flush_batch(key)
        self.assertIsNotNone(request)
        self.assertIn("раз", request.text)
        self.assertIn("два", request.text)


class MaxReplyTest(unittest.IsolatedAsyncioTestCase):
    async def test_plain_reply_still_uses_send_message(self) -> None:
        bot = _FakeBot()
        await MaxReply(bot, "123").send_text("привет")
        self.assertEqual(bot.messages, [(123, "привет")])
        self.assertEqual(bot.comments, [])

    async def test_reply_with_post_id_uses_comment(self) -> None:
        bot = _FakeBot()
        await MaxReply(bot, "123", post_id="mid.post").send_text("привет")
        self.assertEqual(bot.comments, [("mid.post", "привет")])
        self.assertEqual(bot.messages, [])


class MaxCommentToolTest(unittest.IsolatedAsyncioTestCase):
    class _Api:
        def __init__(self) -> None:
            self.comments: list[tuple] = []
            self.messages: list[tuple] = []

        async def send_comment_to_post(self, post_id, text, extra=None):
            self.comments.append((str(post_id), text, extra))
            return {"message": {"body": {"mid": "comment-out"}}}

        async def send_message_to_chat(self, chat_id, text, extra=None):
            self.messages.append((chat_id, text, extra))
            return {"message": {"body": {"mid": "message-out"}}}

    class _Bot:
        def __init__(self) -> None:
            self._api = MaxCommentToolTest._Api()

    def setUp(self) -> None:
        from builtin_tools import max_tools

        self._max_tools = max_tools
        self._bot = self._Bot()

    async def _call(self, ctx, tool, **kwargs):
        from server.context import current_request

        token = current_request.set(ctx)
        try:
            with mock.patch.object(
                self._max_tools,
                "_get_bot_from_registry",
                return_value=self._bot,
            ):
                return await tool(**kwargs)
        finally:
            current_request.reset(token)

    async def test_tool_is_registered(self) -> None:
        names = {item[0] for item in self._max_tools.TOOL_DEFINITIONS}
        self.assertIn("max_send_comment_reply", names)

    async def test_send_comment_tool_posts_to_comments(self) -> None:
        from server.context import RequestContext

        ctx = RequestContext(
            request_id="r1",
            source="max",
            chat_id="chan-1",
            post_id="mid.post-1",
        )
        result = await self._call(
            ctx,
            self._max_tools.max_send_comment_reply,
            post_id="mid.post-1",
            text="ответ",
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["delivered_as"], "comment")
        self.assertEqual(
            self._bot._api.comments,
            [("mid.post-1", "ответ", {"format": "markdown"})],
        )
        self.assertEqual(self._bot._api.messages, [])
        self.assertIn("chan-1", ctx.sent_chats)

    async def test_send_comment_tool_defaults_to_current_post(self) -> None:
        from server.context import RequestContext

        ctx = RequestContext(
            request_id="r1b",
            source="max",
            chat_id="chan-1",
            post_id="mid.post-1",
        )
        result = await self._call(
            ctx,
            self._max_tools.max_send_comment_reply,
            text="ответ",
        )

        self.assertTrue(result["ok"])
        self.assertEqual(
            self._bot._api.comments,
            [("mid.post-1", "ответ", {"format": "markdown"})],
        )
        self.assertIn("chan-1", ctx.sent_chats)

    async def test_comment_under_other_post_is_rejected(self) -> None:
        from server.context import RequestContext

        ctx = RequestContext(
            request_id="r2",
            source="max",
            chat_id="chan-1",
            post_id="mid.post-1",
        )
        result = await self._call(
            ctx,
            self._max_tools.max_send_comment_reply,
            post_id="mid.post-2",
            text="ответ",
        )

        self.assertFalse(result["ok"])
        self.assertIn("does not match", result["error"])
        self.assertEqual(self._bot._api.comments, [])
        self.assertEqual(ctx.sent_chats, set())

    async def test_send_comment_tool_requires_post_outside_comment_turn(
        self,
    ) -> None:
        from server.context import RequestContext

        ctx = RequestContext(request_id="r2b", source="max", chat_id="123")
        result = await self._call(
            ctx,
            self._max_tools.max_send_comment_reply,
            text="ответ",
        )

        self.assertFalse(result["ok"])
        self.assertIn("post_id is required", result["error"])
        self.assertEqual(self._bot._api.comments, [])

    async def test_max_send_message_redirects_into_current_comment_thread(
        self,
    ) -> None:
        from server.context import RequestContext

        ctx = RequestContext(
            request_id="r3",
            source="max",
            chat_id="chan-1",
            post_id="mid.post-1",
        )
        result = await self._call(
            ctx,
            self._max_tools.max_send_message,
            chat_id="chan-1",
            text="ответ",
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["delivered_as"], "comment")
        self.assertEqual(
            self._bot._api.comments,
            [("mid.post-1", "ответ", {"format": "markdown"})],
        )
        self.assertEqual(self._bot._api.messages, [])

    async def test_max_send_message_in_plain_chat_still_posts(self) -> None:
        from server.context import RequestContext

        ctx = RequestContext(request_id="r4", source="max", chat_id="123")
        result = await self._call(
            ctx,
            self._max_tools.max_send_message,
            chat_id="123",
            text="привет",
        )

        self.assertTrue(result["ok"])
        self.assertEqual(self._bot._api.comments, [])
        self.assertEqual(self._bot._api.messages, [(123, "привет", {"format": "markdown"})])

    async def test_max_mark_replied_suppresses_final_comment(self) -> None:
        from server.context import RequestContext, current_request

        ctx = RequestContext(
            request_id="r5",
            source="max",
            chat_id="chan-1",
            post_id="mid.post-1",
        )
        result = await self._call(ctx, self._max_tools.max_mark_replied)

        self.assertTrue(result["ok"])
        self.assertEqual(ctx.sent_chats, {"chan-1"})

        bot = _FakeBot()
        token = current_request.set(ctx)
        try:
            await MaxReply(bot, "chan-1", post_id="mid.post-1").send_text(
                "отчёт"
            )
        finally:
            current_request.reset(token)
        self.assertEqual(bot.comments, [], "финальный комментарий подавлен")

    async def test_max_mark_replied_normalises_post_id_to_channel(self) -> None:
        from server.context import RequestContext

        ctx = RequestContext(
            request_id="r6",
            source="max",
            chat_id="chan-1",
            post_id="mid.post-1",
        )
        result = await self._call(
            ctx,
            self._max_tools.max_mark_replied,
            chat_id="mid.post-1",
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["result"]["chat_id"], "chan-1")
        self.assertEqual(ctx.sent_chats, {"chan-1"})

    async def test_max_mark_replied_without_context_reports_error(self) -> None:
        result = await self._max_tools.max_mark_replied()
        self.assertFalse(result["ok"])
        self.assertIn("chat_id is required", result["error"])


class MaxReadToolsTest(unittest.IsolatedAsyncioTestCase):
    class _Api:
        def __init__(self) -> None:
            self.message_list = [
                {
                    "body": {"mid": "mid.m1", "text": "старое сообщение"},
                    "sender": {"name": "Автор"},
                    "timestamp": 1790000000000,
                }
            ]

        async def get_messages(self, chat_id, count=10):
            return self.message_list

    class _Bot:
        def __init__(self) -> None:
            self._api = MaxReadToolsTest._Api()
            self.message = {
                "body": {
                    "mid": "mid.post-1",
                    "text": "П" * 300,
                    "attachments": [
                        {
                            "type": "image",
                            "payload": {
                                "url": "https://cdn.example/post.jpg",
                                "token": "token-1",
                                "filename": "post.jpg",
                            },
                        }
                    ],
                },
                "sender": {"name": "Канал"},
                "timestamp": 1790000000000,
            }
            self.comment_list = [
                {
                    "body": {"mid": "mid.c1", "text": "первый комментарий"},
                    "sender": {"name": "Читатель"},
                    "timestamp": 1790000060000,
                }
            ]

        async def get_message(self, message_id):
            return self.message

        async def get_comments(self, post_id, count=50):
            return self.comment_list

    def setUp(self) -> None:
        from builtin_tools import max_tools

        self._max_tools = max_tools
        self._bot = self._Bot()

    async def _call(self, tool, **kwargs):
        with mock.patch.object(
            self._max_tools,
            "_get_bot_from_registry",
            return_value=self._bot,
        ):
            return await tool(**kwargs)

    async def test_get_post_exposes_mid_and_attachment(self) -> None:
        result = await self._call(
            self._max_tools.max_get_post, post_id="mid.post-1"
        )

        self.assertTrue(result["ok"])
        self.assertIn("mid=mid.post-1", result["text"])
        self.assertIn("П" * 300, result["text"], "текст поста не обрезается")
        self.assertIn("url=https://cdn.example/post.jpg", result["text"])
        self.assertIn("token=token-1", result["text"])
        self.assertEqual(result["post_id"], "mid.post-1")

    async def test_get_comments_exposes_comment_mids(self) -> None:
        result = await self._call(
            self._max_tools.max_get_comments, post_id="mid.post-1"
        )

        self.assertTrue(result["ok"])
        self.assertIn("mid=mid.c1", result["text"])
        self.assertIn("Читатель", result["text"])
        self.assertIn("первый комментарий", result["text"])
        self.assertRegex(result["text"], r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]")

    async def test_get_messages_exposes_mid_and_datetime(self) -> None:
        result = await self._call(
            self._max_tools.max_get_messages, chat_id="123", count=5
        )

        self.assertTrue(result["ok"])
        self.assertIn("mid=mid.m1", result["text"])
        self.assertIn("Автор", result["text"])
        self.assertRegex(result["text"], r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]")


class CommentApiTest(unittest.IsolatedAsyncioTestCase):
    async def test_send_comment_to_post_drops_attachments(self) -> None:
        api = MAXBotApi("dummy-token")
        captured: dict[str, Any] = {}

        async def fake_request(method, path, query=None, body=None):
            captured.update(method=method, path=path, query=query, body=body)
            return {"message": {"body": {"mid": "comment-out"}}}

        with mock.patch.object(api, "_request", fake_request):
            result = await api.send_comment_to_post(
                "mid.post-1",
                "ответ",
                {
                    "format": "markdown",
                    "attachments": [{"type": "file", "payload": {"token": "x"}}],
                },
            )

        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["path"], "/messages/mid.post-1/comments")
        self.assertEqual(
            captured["body"], {"text": "ответ", "format": "markdown"}
        )
        self.assertEqual(sent_message(result), {"body": {"mid": "comment-out"}})

    async def test_bot_send_comment_truncates_and_returns_ok(self) -> None:
        bot = MAXBot(token="dummy-token")
        api = mock.Mock()
        api.send_comment_to_post = mock.AsyncMock(
            return_value={"message": {"body": {"mid": "comment-out"}}}
        )
        bot._api = api

        result = await bot.send_comment("mid.post-1", "я" * 5000)

        self.assertTrue(result["ok"])
        _post_id, sent_text, extra = api.send_comment_to_post.call_args.args
        self.assertLessEqual(len(sent_text), 4000 + len("\n\n... (truncated)"))
        self.assertEqual(extra, {"format": "markdown"})

    async def test_get_message_accepts_raw_and_wrapped(self) -> None:
        api = MAXBotApi("dummy-token")
        raw = {"body": {"mid": "mid.1"}, "timestamp": 1}

        async def raw_request(method, path, query=None, body=None):
            self.assertEqual(path, "/messages/mid.1")
            return raw

        with mock.patch.object(api, "_request", raw_request):
            self.assertEqual(await api.get_message("mid.1"), raw)

        async def wrapped_request(method, path, query=None, body=None):
            return {"message": raw}

        with mock.patch.object(api, "_request", wrapped_request):
            self.assertEqual(await api.get_message("mid.1"), raw)

        async def failed_request(method, path, query=None, body=None):
            return {"ok": False, "error": "not found"}

        with mock.patch.object(api, "_request", failed_request):
            self.assertIsNone(await api.get_message("mid.1"))

    async def test_get_comments_endpoint_and_query(self) -> None:
        api = MAXBotApi("dummy-token")
        captured: dict[str, Any] = {}

        async def fake_request(method, path, query=None, body=None):
            captured.update(method=method, path=path, query=query, body=body)
            return {"messages": [{"body": {"mid": "mid.c1"}}]}

        with mock.patch.object(api, "_request", fake_request):
            comments = await api.get_comments("mid.post-1", count=500)

        self.assertEqual(captured["method"], "GET")
        self.assertEqual(captured["path"], "/messages/mid.post-1/comments")
        self.assertEqual(captured["query"], {"count": 100})
        self.assertEqual(comments, [{"body": {"mid": "mid.c1"}}])


if __name__ == "__main__":
    unittest.main()
