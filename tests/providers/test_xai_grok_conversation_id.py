"""xAI routes prompt-cache hits by ``x-grok-conv-id`` (#6965).

Every request of one chat must send the same conversation id; only the
request id changes per request.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest

from nanobot.providers.base import ProviderCallContext
from nanobot.providers.xai_grok_provider import XAIGrokProvider, _XAIHTTPError


def _patch_transport(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str]]:
    sent: list[dict[str, str]] = []

    def fake_token(**_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            access="token", refresh="refresh", expires=int(time.time() * 1000) + 3_600_000,
            account_id="account",
        )

    async def fake_request(_url: str, headers: dict[str, str], _body: Any, **_kwargs: Any):
        sent.append(dict(headers))
        return "ok", [], "stop", {}, None

    async def no_backend_search(_self: XAIGrokProvider, _model: str) -> bool:
        return False

    monkeypatch.setattr("nanobot.providers.xai_grok_provider.get_xai_oauth_token", fake_token)
    monkeypatch.setattr("nanobot.providers.xai_grok_provider._request_xai", fake_request)
    monkeypatch.setattr(XAIGrokProvider, "_supports_backend_search", no_backend_search)
    return sent


def _messages() -> list[dict[str, Any]]:
    return [{"role": "user", "content": "hello"}]


async def test_same_session_reuses_conversation_id(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _patch_transport(monkeypatch)
    provider = XAIGrokProvider()
    chat_a = ProviderCallContext(session_id="cli:chat-a")
    chat_b = ProviderCallContext(session_id="cli:chat-b")

    await provider.chat_with_context(provider_context=chat_a, messages=_messages())
    await provider.chat_stream_with_context(provider_context=chat_a, messages=_messages())
    await provider.chat_with_context(provider_context=chat_b, messages=_messages())
    # A new provider instance (e.g. after a restart) keeps the same id for the chat.
    await XAIGrokProvider().chat_with_context(provider_context=chat_a, messages=_messages())

    conv_ids = [h["x-grok-conv-id"] for h in sent]
    assert conv_ids[0] == conv_ids[1] == conv_ids[3]
    assert conv_ids[2] != conv_ids[0]
    assert all(h["x-grok-session-id"] == h["x-grok-conv-id"] for h in sent)
    # The raw session id is not sent.
    assert all("chat-a" not in value for h in sent for value in h.values())
    # Request ids stay unique per request.
    assert len({h["x-grok-req-id"] for h in sent}) == len(sent)


async def test_calls_without_session_share_one_id_per_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _patch_transport(monkeypatch)
    provider = XAIGrokProvider()

    await provider.chat(_messages())
    await provider.chat(_messages())
    await XAIGrokProvider().chat(_messages())

    assert sent[0]["x-grok-conv-id"] == sent[1]["x-grok-conv-id"]
    assert sent[2]["x-grok-conv-id"] != sent[0]["x-grok-conv-id"]


async def test_auth_refresh_retry_keeps_conversation_id(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _patch_transport(monkeypatch)

    async def unauthorized_once(_url: str, headers: dict[str, str], _body: Any, **_kwargs: Any):
        sent.append(dict(headers))
        if len(sent) == 1:
            raise _XAIHTTPError("unauthorized", status_code=401, should_retry=False)
        return "ok", [], "stop", {}, None

    monkeypatch.setattr("nanobot.providers.xai_grok_provider._request_xai", unauthorized_once)
    response = await XAIGrokProvider().chat_with_context(
        provider_context=ProviderCallContext(session_id="cli:chat-a"), messages=_messages(),
    )

    assert response.content == "ok"
    assert len(sent) == 2
    assert sent[0]["x-grok-conv-id"] == sent[1]["x-grok-conv-id"]
    assert sent[0]["x-grok-req-id"] != sent[1]["x-grok-req-id"]
