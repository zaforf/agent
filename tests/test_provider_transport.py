"""Exercise the real chat SDK with an in-process HTTP transport."""

import json
import runpy
import time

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

    def install(handler, *, primary_only=False, include_cerebras=False):
        def with_mock_transport(**kwargs):
            transport = httpx.MockTransport(handler)
            return sdk_client(http_client=httpx.AsyncClient(transport=transport), **kwargs)

        providers = [
            {"name": "gemini-gemma4-26b", "model": "test", "api_key": "test", "base_url": "https://primary.test/v1"},
            {"name": "groq", "model": "test", "api_key": "test", "base_url": "https://fallback.test/v1"},
        ]
        if primary_only:
            providers.pop()
        if include_cerebras:
            providers.append({
                "name": "cerebras", "model": "test", "api_key": "test",
                "base_url": "https://cerebras.test/v1",
            })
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


def _sse_chunk(text, *, tool_calls=None):
    delta = {"content": text} if tool_calls is None else {"tool_calls": tool_calls}
    payload = {
        "id": "test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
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


def _exhaustion_detail(client, stream, session_id):
    if stream:
        event = _stream_turn(client, session_id)[-1]
        assert event["type"] == "error"
        return event["detail"]
    response = client.post("/chat", json={"message": "hello", "session_id": session_id})
    assert response.status_code == 500
    return response.json()["detail"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("size_status", [413, 429])
def test_provider_exhaustion_reports_each_cause(provider_client, monkeypatch, caplog, stream, size_status):
    client, install = provider_client
    requests = []
    diagnostics = {
        "primary.test": (
            429,
            "Rate limit reached for gemma-4-26b-a4b-it in org_26b_secret on tokens per minute. "
            "Limit 8000, Used 3463, Requested 5677.",
        ),
        "fallback.test": (size_status, "org_groq_secret prompt too large for openai/gpt-oss-120b"),
        "cerebras.test": (402, "org_cerebras_secret billing failed for gpt-oss-120b"),
    }
    tool_calls = [{
        "index": 0, "id": "lookup-1", "type": "function",
        "function": {"name": "web_search", "arguments": '{"query":"UT Austin"}'},
    }]
    tool_queries = []
    tool_result = "UT Austin admissions\nhttps://admissions.utexas.edu/"

    def search(query):
        tool_queries.append(query)
        return tool_result

    def handler(request):
        requests.append(request.url.host)
        if stream and len(requests) == 1:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_chunk(None, tool_calls=tool_calls) + b"data: [DONE]\n\n",
            )
        status, diagnostic = diagnostics[request.url.host]
        return httpx.Response(status, json={"error": {"message": diagnostic}})

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, include_cerebras=True)
    detail = _exhaustion_detail(client, stream, "mixed-exhaustion")
    expected = ["primary.test"] * (2 if stream else 1)
    expected += ["fallback.test"] * (2 if size_status == 413 else 1) + ["cerebras.test"]
    assert requests == expected
    assert "Gemma 26B reached a chat quota or rate limit" in detail
    assert "Groq rejected the request as too large" in detail
    assert "Cerebras reported a billing issue" in detail
    assert "Shorten the request." in detail and "Wait for the quota to reset and try again." in detail
    assert "Check provider billing." not in detail
    assert "org_" not in detail and "gpt-oss" not in detail and "gemma-4-" not in detail
    assert all(diagnostic in caplog.text for _, diagnostic in diagnostics.values())
    if stream:
        assert tool_queries == ["UT Austin"]
        history = db.get_history("mixed-exhaustion")
        assert [message["role"] for message in history] == ["user", "assistant", "tool", "assistant"]
        assert history[1]["tool_calls"][0]["id"] == history[2]["tool_call_id"] == "lookup-1"
        assert history[2]["content"] == tool_result
        assert history[-1]["content"] == f"**Error:** {detail}"
        assert tool_result not in detail


@pytest.mark.parametrize("stream", [False, True])
def test_provider_exhaustion_all_cooldown(provider_client, stream):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        return _answer(stream)

    install(handler)
    agent._provider_cooldowns.update(dict.fromkeys(("gemini-gemma4-26b", "groq"), time.monotonic() + 60))
    detail = _exhaustion_detail(client, stream, "all-cooldown")
    assert requests == []
    assert "All chat providers are in cooldown" in detail
    assert "No chat request was sent" in detail
    assert "try again" in detail


@pytest.mark.parametrize("stream", [False, True])
def test_no_provider_configured_explains_key_setup(provider_client, monkeypatch, stream):
    client, _ = provider_client
    monkeypatch.setattr(agent, "_clients", [])
    detail = _exhaustion_detail(client, stream, "no-providers")
    assert detail == (
        "No providers configured. Set a chat provider API key in the server configuration and restart the server."
    )


@pytest.mark.parametrize("stream", [False, True])
def test_provider_exhaustion_timeout_and_unavailable(provider_client, caplog, stream):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            raise httpx.ReadTimeout("private upstream timeout detail", request=request)
        return httpx.Response(403, json={"error": {"message": "private account detail"}})

    install(handler, include_cerebras=True)
    agent._provider_cooldowns["cerebras"] = time.monotonic() + 60
    detail = _exhaustion_detail(client, stream, "timeout-exhaustion")
    assert requests == ["primary.test", "fallback.test"]
    assert "Gemma 26B timed out" in detail
    assert "Groq is unavailable or access was denied" in detail
    assert "Cerebras was skipped during cooldown" in detail
    assert "try again" in detail and "check" in detail.lower()
    assert "private" not in detail
    assert "private upstream timeout detail" in caplog.text
    assert "private account detail" in caplog.text


def test_stream_exhaustion_keeps_causes_across_pre_output_fallback(provider_client, caplog):
    client, install = provider_client
    requests = []

    class IdleStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b""
            raise httpx.ReadTimeout("private stream detail")

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            return httpx.Response(429, json={"error": {"message": "quota"}})
        if request.url.host == "fallback.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=IdleStream())
        return httpx.Response(402, json={"error": {"message": "billing"}})

    install(handler, include_cerebras=True)
    detail = _exhaustion_detail(client, True, "interrupted-exhaustion")
    assert requests == ["primary.test", "fallback.test", "cerebras.test"]
    assert "Gemma 26B reached a chat quota or rate limit" in detail
    assert "Groq timed out" in detail
    assert "Cerebras reported a billing issue" in detail
    assert "was skipped" not in detail and "private stream detail" not in detail
    assert "private stream detail" in caplog.text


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
