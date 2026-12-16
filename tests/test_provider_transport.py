"""Exercise the real chat SDK with an in-process HTTP transport."""

import json
import runpy

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

import agent
import db
import main


@pytest.fixture
def provider_client(monkeypatch, tmp_db):
    sdk_client = openai.AsyncOpenAI
    entries = []

    def install(handler, *, primary_only=False):
        def with_mock_transport(**kwargs):
            transport = httpx.MockTransport(handler)
            return sdk_client(http_client=httpx.AsyncClient(transport=transport), **kwargs)

        providers = [
            {"name": "gemini-gemma4-26b", "model": "test", "api_key": "test", "base_url": "https://primary.test/v1"},
            {"name": "groq", "model": "test", "api_key": "test", "base_url": "https://fallback.test/v1"},
        ]
        if primary_only:
            providers.pop()
        # Use the production client construction without reloading the running agent module.
        with monkeypatch.context() as setup:
            setup.setattr(agent.config, "PROVIDERS", providers)
            setup.setattr(openai, "AsyncOpenAI", with_mock_transport)
            entries.extend(runpy.run_path(agent.__file__)["_clients"])
        monkeypatch.setattr(agent, "_clients", entries)

    monkeypatch.setattr(agent, "_provider_cooldowns", {})
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "responsive")
    monkeypatch.setattr(agent.config, "PROVIDER_RATE_LIMIT_COOLDOWN_S", 60)
    monkeypatch.setattr(agent.config, "PROVIDER_STREAM_INTERRUPT_COOLDOWN_S", 10)
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setattr(agent.config, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setattr(main, "_cache", {})
    monkeypatch.setattr(main, "_active_stream_turns", {})
    with TestClient(main.app) as client:
        yield client, install
        for entry in entries:
            client.portal.call(entry["client"].close)


@pytest.fixture
def recorded_backoffs(monkeypatch):
    delays = []

    async def record_backoff(delay):
        delays.append(delay)

    monkeypatch.setattr(agent.asyncio, "sleep", record_backoff)
    return delays


def _sse_chunk(text):
    payload = {
        "id": "test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


def _answer(stream=True):
    if stream:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_chunk("Fallback answer.") + b"data: [DONE]\n\n",
        )
    return httpx.Response(200, json={
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Fallback answer."}, "finish_reason": "stop"}],
    })


def _stream_turn(client, session_id):
    response = client.post("/chat/stream", json={"message": "hello", "session_id": session_id})
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_rate_limit_falls_through_without_sdk_retry(provider_client):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            return httpx.Response(429, headers={"Retry-After": "0.001"}, json={"error": {"message": "quota"}})
        return _answer()

    install(handler)
    events = _stream_turn(client, "quota")
    assert requests == ["primary.test", "fallback.test"]
    assert [e["text"] for e in events if e["type"] == "text_chunk"] == ["Fallback answer."]
    assert events[-1]["type"] == "done"
    assert events[-1]["provider"] == "groq"

    requests.clear()
    assert _stream_turn(client, "quota")[-1]["provider"] == "groq"
    assert requests == ["fallback.test"]


@pytest.mark.parametrize("stream", [False, True])
def test_chat_retries_transient_failures_before_fallback(provider_client, recorded_backoffs, stream):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            if len(requests) == 2:
                raise httpx.ConnectError("connection failed", request=request)
            return httpx.Response(503, headers={"Retry-After": "0.001"}, json={"error": {"message": "unavailable"}})
        return _answer(stream)

    install(handler)
    if stream:
        result = _stream_turn(client, "transient")[-1]
        assert result["type"] == "done"
    else:
        response = client.post("/chat", json={"message": "hello", "session_id": "transient"})
        assert response.status_code == 200
        result = response.json()

    assert requests == ["primary.test", "primary.test", "primary.test", "fallback.test"]
    assert recorded_backoffs == [1, 2]
    assert result["provider"] == "groq"


@pytest.mark.parametrize("stream", [False, True])
def test_chat_request_timeout_falls_through_and_cools_down(provider_client, recorded_backoffs, stream):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            raise httpx.ReadTimeout("response headers went idle", request=request)
        return _answer(stream)

    def turn():
        if stream:
            result = _stream_turn(client, "request-timeout")[-1]
            assert result["type"] == "done"
        else:
            response = client.post("/chat", json={"message": "hello", "session_id": "request-timeout"})
            assert response.status_code == 200
            result = response.json()
        assert result["provider"] == "groq"

    install(handler)
    turn()
    assert requests == ["primary.test", "fallback.test"]
    assert recorded_backoffs == []

    requests.clear()
    turn()
    assert requests == ["fallback.test"]


@pytest.mark.parametrize(
    ("partial", "primary_only", "cooldown"),
    [("", False, 10), ("", False, 0), ("Partial answer.", False, 10), ("", True, 10)],
    ids=["before-output", "no-cooldown", "partial", "single-provider"],
)
def test_stream_idle_timeout_recovers_or_preserves_partial(
    provider_client, monkeypatch, partial, primary_only, cooldown
):
    client, install = provider_client
    requests = []
    read_timeouts = []
    closed = []
    monkeypatch.setattr(agent.config, "PROVIDER_IDLE_READ_TIMEOUT_S", 7.5, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_STREAM_INTERRUPT_COOLDOWN_S", cooldown)

    class IdleStream(httpx.AsyncByteStream):
        def __init__(self, request):
            self.request = request

        async def __aiter__(self):
            if partial:
                yield _sse_chunk(partial)
            # MockTransport supplies the read exception after the SDK accepts the headers.
            raise httpx.ReadTimeout("", request=self.request)

        async def aclose(self):
            closed.append(True)

    def handler(request):
        requests.append(request.url.host)
        read_timeouts.append(request.extensions["timeout"]["read"])
        if request.url.host == "primary.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=IdleStream(request))
        return _answer()

    install(handler, primary_only=primary_only)
    events = _stream_turn(client, "idle")
    text = [e["text"] for e in events if e["type"] == "text_chunk"]
    if partial or primary_only:
        assert requests == ["primary.test"]
        assert text == ([partial] if partial else [])
        assert events[-1]["type"] == "error"
        assert "timed out" in events[-1]["detail"]
        saved = db.get_history("idle")[-1]["content"]
        assert saved == "\n\n".join([*text, f"**Error:** {events[-1]['detail']}"])
    else:
        assert requests == ["primary.test", "fallback.test"]
        assert any(e.get("stage") == "fallback" for e in events)
        assert text == ["Fallback answer."]
        assert events[-1]["type"] == "done"
        assert events[-1]["provider"] == "groq"

    assert read_timeouts == [7.5] * len(requests)
    assert closed == [True]
