"""FastAPI endpoint tests with mocked agent so no LLM calls fire.

Exercise:
- /health
- /sessions + /sessions/{id}/history + DELETE /sessions/{id}
- /chat (non-streaming): persists turn_messages + updates cache
- /chat/stream (SSE): emits events + persists on done
- The in-memory _cache short-circuits repeat DB reads
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from openai import BadRequestError

import main
import db
import agent


@pytest.fixture
def client(tmp_db, monkeypatch):
    # Isolate the per-process cache between tests
    monkeypatch.setattr(main, "_cache", {})
    with TestClient(main.app) as c:
        yield c


# ── Health & basic endpoints ──────────────────────────────────────────────────

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "providers" in body
    assert "web_search_configured" in body


def test_chat_page_does_not_render_provider_badges(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "via ${" not in page.text


def test_token_count_does_not_put_key_in_request_url_or_logs(client, monkeypatch, caplog):
    import httpx

    def handle(request):
        assert request.headers.get("x-goog-api-key") == "fixture-count-key"
        assert "fixture-count-key" not in str(request.url)
        return httpx.Response(503, text="upstream echoed fixture-count-key")

    async_client = httpx.AsyncClient
    monkeypatch.setattr(main.config, "GEMINI_API_KEY", "fixture-count-key")
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: async_client(transport=httpx.MockTransport(handle), **kw))

    response = client.get("/tokens/no-history")
    assert response.status_code == 200
    assert response.json() == {"tokens": len(agent._build_system_prompt()) // 4}
    assert "503" in caplog.text
    assert "fixture-count-key" not in caplog.text


def test_sessions_empty(client):
    r = client.get("/sessions")
    assert r.status_code == 200
    assert r.json() == {"sessions": []}


def test_history_empty_for_unknown_session(client):
    r = client.get("/sessions/unknown-id/history")
    assert r.status_code == 200
    assert r.json() == {"messages": [], "active": False}


def test_memory_sidebar_lists_saved_items_and_changes_pin(client, monkeypatch):
    memory_id = "3975e606-a414-4bc9-82bd-cf8598059dbc"
    saved = {"id": memory_id, "memory": "I prefer to start proofs with a small example."}
    changed = []

    def set_pin(requested_id, pinned):
        changed.append((requested_id, pinned))
        saved["metadata"] = {"category": "preference", "ambient_pinned": pinned}

    monkeypatch.setattr(main, "list_saved_memories", lambda: [saved], raising=False)
    monkeypatch.setattr(main, "set_memory_pinned", set_pin, raising=False)

    for pinned in (True, False):
        response = client.patch(f"/memories/{memory_id}", json={"pinned": pinned})
        assert response.status_code == 200
        assert response.json() == {"pinned": pinned}
        listed = client.get("/memories")
        assert listed.status_code == 200
        assert listed.json() == {"memories": [saved]}
    assert changed == [(memory_id, True), (memory_id, False)]


def test_memory_pin_requires_a_boolean(client, monkeypatch):
    changed = []
    monkeypatch.setattr(main, "set_memory_pinned", lambda *args: changed.append(args), raising=False)

    response = client.patch("/memories/123", json={"pinned": "true"})

    assert response.status_code == 422
    assert not changed


@pytest.mark.parametrize(("error", "status"), [
    ("MemoryNotFound", 404), ("MemoryPinLimit", 409), ("ValueError", 422), ("MemoryStoreUnavailable", 503),
])
def test_memory_pin_failure_is_actionable(client, monkeypatch, error, status):
    error_type = ValueError if error == "ValueError" else getattr(main, error)

    def fail(*_):
        raise error_type("fixture detail")

    monkeypatch.setattr(main, "set_memory_pinned", fail)
    response = client.patch("/memories/123", json={"pinned": True})

    assert response.status_code == status
    assert "detail" in response.json()
    if status == 503:
        assert "fixture detail" not in response.text


# ── /chat (non-streaming) ────────────────────────────────────────────────────

def test_chat_persists_turn_messages(client, monkeypatch):
    async def fake_run(user_message, history, **kwargs):
        turn = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": "from-fake"},
        ]
        return "from-fake", "fake-provider", turn, []

    monkeypatch.setattr(agent, "run", fake_run)

    r = client.post("/chat", json={"message": "hi", "session_id": "s1"})
    assert r.status_code == 200
    body = r.json()
    assert body["response"] == "from-fake"
    assert body["provider"] == "fake-provider"

    # Persisted in DB
    hist = db.get_history("s1")
    assert [m["role"] for m in hist] == ["user", "assistant"]
    assert hist[1]["content"] == "from-fake"

    # And visible on display endpoint
    r2 = client.get("/sessions/s1/history")
    msgs = r2.json()["messages"]
    assert msgs[0]["role"] == "user"
    assert msgs[1]["content"] == "from-fake"


def test_chat_uses_cache_on_second_request(client, monkeypatch):
    """Second request for the same session should not re-read the DB."""
    async def fake_run(user_message, history, **kwargs):
        return "ok", "p", [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": "ok"},
        ], []
    monkeypatch.setattr(agent, "run", fake_run)

    reads = []
    orig = db.get_history
    def _spy(sid):
        reads.append(sid)
        return orig(sid)
    monkeypatch.setattr(db, "get_history", _spy)

    client.post("/chat", json={"message": "one", "session_id": "c1"})
    client.post("/chat", json={"message": "two", "session_id": "c1"})

    assert reads == ["c1"], f"DB should be read exactly once per session, got {reads}"


def test_chat_non_blocking_summary_patches_db_row(tmp_db, monkeypatch):
    """DESIGN §6.5 end-to-end: when agent.run returns pending summary tasks,
    main.py must (a) return the response to the user immediately with raw
    content stored, (b) drain the pending tasks in the background, (c)
    overwrite the stored turn with the summary once the tasks finish.

    Calls `main.chat()` directly instead of going through TestClient so the
    whole scenario shares one event loop — pending tasks, Events, and the
    background finalizer all need to be on the same loop.
    """
    import asyncio

    import main as main_module

    async def _scenario():
        # Isolate per-test state in the shared main module.
        monkeypatch.setattr(main_module, "_cache", {})
        monkeypatch.setattr(main_module, "_background_tasks", set())

        release = asyncio.Event()

        async def _delayed_summary():
            await release.wait()
            return "[history summary of big_tool]\nDELAYED_SUMMARY"

        async def fake_run(user_message, history, **kwargs):
            tool_msg = {
                "role": "tool",
                "name": "big_tool",
                "tool_call_id": "tc_1",
                "content": "X" * 9000,
            }
            turn = [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": None,
                 "tool_calls": [{"id": "tc_1", "type": "function",
                                 "function": {"name": "big_tool", "arguments": "{}"}}]},
                tool_msg,
                {"role": "assistant", "content": "done"},
            ]
            pending = [(tool_msg, asyncio.create_task(_delayed_summary()))]
            return "done", "fake", turn, pending

        monkeypatch.setattr(agent, "run", fake_run)

        # 1. Handler returns immediately — summary still in flight.
        req = main_module.ChatRequest(message="hi", session_id="bg1")
        resp = await main_module.chat(req)
        assert resp.response == "done"
        assert any(
            "_finalize_summaries" in str(t.get_coro()) for t in main_module._background_tasks
        ), "finalizer task should be registered and still running"

        # 2. DB row holds the raw content at this point.
        hist_before = db.get_history("bg1")
        tool_row_before = [m for m in hist_before if m["role"] == "tool"][0]
        assert tool_row_before["content"] == "X" * 9000, (
            "DB should initially hold raw content — summary is still pending"
        )

        # 3. Release the summary and wait for the finalizer to fire.
        release.set()
        for _ in range(100):
            await asyncio.sleep(0)
            if not main_module._background_tasks:
                break
        else:
            raise AssertionError("background finalizer never completed")

        # 4. DB row was patched.
        hist_after = db.get_history("bg1")
        tool_row_after = [m for m in hist_after if m["role"] == "tool"][0]
        assert "DELAYED_SUMMARY" in tool_row_after["content"], (
            f"DB row was not updated with the summary: "
            f"{tool_row_after['content'][:100]!r}"
        )

    asyncio.run(_scenario())




def test_chat_nuke_resets_history_to_assistant_summary(client, monkeypatch):
    # Seed prior history so we can verify full reset.
    db.append_turn("n1", "old-user", [
        {"role": "user", "content": "old-user"},
        {"role": "assistant", "content": "old-answer"},
    ])

    async def fake_run(user_message, history, **kwargs):
        return "summary kept", "fake-provider", [
            {"role": "assistant", "content": "summary kept", "_nuke": True},
        ], []

    monkeypatch.setattr(agent, "run", fake_run)

    r = client.post("/chat", json={"message": "please nuke", "session_id": "n1"})
    assert r.status_code == 200
    expected = "Chat reset via nuke. Summary:\nsummary kept"
    assert r.json()["response"] == expected

    hist = db.get_history("n1")
    assert hist == [{"role": "assistant", "content": expected}]

    shown = client.get("/sessions/n1/history").json()["messages"]
    assert shown == [{"role": "assistant", "content": expected}]

def test_chat_propagates_agent_error(client, monkeypatch):
    async def boom(*a, **kw):
        raise RuntimeError("provider exhausted")
    monkeypatch.setattr(agent, "run", boom)

    r = client.post("/chat", json={"message": "x", "session_id": "err1"})
    assert r.status_code == 500
    assert "provider exhausted" in r.json()["detail"]


# ── /chat/stream (SSE) ───────────────────────────────────────────────────────

def test_chat_stream_events_and_persist(client, monkeypatch):
    async def fake_stream(user_message, history, **kwargs):
        yield {"type": "text_chunk", "text": "hel"}
        yield {"type": "text_chunk", "text": "lo"}
        yield {"type": "done", "provider": "fake",
               "turn_messages": [
                   {"role": "user", "content": user_message},
                   {"role": "assistant", "content": "hello"},
               ]}

    monkeypatch.setattr(agent, "run_stream", fake_stream)

    with client.stream("POST", "/chat/stream",
                       json={"message": "go", "session_id": "s-stream"}) as r:
        assert r.status_code == 200
        lines = [ln for ln in r.iter_lines() if ln.startswith("data: ")]

    events = [json.loads(ln[6:]) for ln in lines]
    types = [e["type"] for e in events]
    assert types == ["status", "text_chunk", "text_chunk", "done"]
    assert "".join(e["text"] for e in events if e["type"] == "text_chunk") == "hello"

    # Persisted
    hist = db.get_history("s-stream")
    assert [m["role"] for m in hist] == ["user", "assistant"]
    assert hist[1]["content"] == "hello"


@pytest.fixture
def blocked_stream(tmp_db, monkeypatch):
    monkeypatch.setattr(main, "_cache", {})
    monkeypatch.setattr(main, "_active_stream_turns", {})
    finish = asyncio.Event()
    calls = []

    async def fake_stream(user_message, history, **kwargs):
        calls.append(user_message)
        yield {"type": "text_chunk", "text": "prefix"}
        await finish.wait()
        yield {"type": "text_chunk", "text": " suffix"}
        yield {"type": "done", "turn_messages": [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": "prefix suffix"},
        ]}

    monkeypatch.setattr(agent, "run_stream", fake_stream)
    return finish, calls


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"], ids=["chat", "stream"])
def test_chat_passes_stronger_only_for_selected_turn(client, monkeypatch, path):
    calls = []

    async def fake_run(user_message, history, **kwargs):
        calls.append((list(history), kwargs))
        return "ok", "fake", [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": "ok"},
        ], []

    async def fake_stream(user_message, history, **kwargs):
        _, provider, turn, _ = await fake_run(user_message, history, **kwargs)
        yield {"type": "done", "provider": provider, "turn_messages": turn}

    monkeypatch.setattr(agent, "run", fake_run)
    monkeypatch.setattr(agent, "run_stream", fake_stream)

    session_id = "stronger-once"
    for payload in (
        {"message": "first", "stronger": True},
        {"message": "second", "stronger": False},
        {"message": "third"},
    ):
        response = client.post(path, json={"session_id": session_id, **payload})
        assert response.status_code == 200
        assert '"fake"' in response.text

    assert calls[0][1].get("stronger") is True
    assert all("stronger" not in kwargs for _, kwargs in calls[1:])
    history = db.get_history(session_id)
    assert history == [
        {"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "second"}, {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "third"}, {"role": "assistant", "content": "ok"},
    ]
    assert [prior for prior, _ in calls] == [[], history[:2], history[:4]]


@pytest.mark.parametrize("arguments", [None, []], ids=["null", "array"])
def test_chat_recovers_from_non_object_remember_arguments(client, monkeypatch, providers, arguments):
    from tests.conftest import make_response

    remember = AsyncMock(side_effect=AssertionError("Malformed call should not reach the memory store"))
    monkeypatch.setattr(agent, "_prefetch_memories", AsyncMock(return_value=[]))
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "remember", remember)
    provider = providers([[
        make_response(tool_calls=[{"id": "bad-remember", "name": "remember", "args": arguments}]),
        make_response("I can explain the next step."),
    ]])

    response = client.post("/chat", json={"session_id": "invalid-remember", "message": "Explain the next step."})

    assert response.status_code == 200, response.text
    assert response.json()["response"] == "I can explain the next step."
    result = provider.calls[1]["messages"][-1]
    assert result == {
        "role": "tool", "name": "remember", "tool_call_id": "bad-remember",
        "content": "Error in remember: tool arguments must be a JSON object.",
    }
    remember.assert_not_called()


def test_review_latest_answer_appends_turn_with_original_context(client, monkeypatch):
    session_id = "review-latest"
    history_path = f"/sessions/{session_id}/history"
    earlier = [
        {"role": "user", "content": "Where is campus support?"},
        {"role": "assistant", "content": "Check the support directory."},
    ]
    earlier_id = db.append_turn(session_id, earlier[0]["content"], earlier)
    lookup = {
        "id": "search-1", "type": "function",
        "function": {"name": "web_search", "arguments": '{"query":"Canvas support"}'},
    }
    trace = [
        {"role": "assistant", "content": None, "tool_calls": [lookup]},
        {"role": "tool", "name": "web_search", "tool_call_id": lookup["id"], "content": "Saved directory entry."},
    ]
    answer = "The campus directory lists Canvas support."
    reviewed_answer = "The directory entry supports the original answer."
    review_label = "Recheck with stronger model"
    calls = []

    async def fake_stream(user_content, history, **kwargs):
        calls.append((list(history), kwargs))
        reviewing = kwargs.get("review_answer") is True
        text = reviewed_answer if reviewing else answer
        yield {"type": "text_chunk", "text": text}
        yield {"type": "done", "provider": "fake", "turn_messages": [
            {"role": "user", "content": user_content},
            *([] if reviewing else trace),
            {"role": "assistant", "content": text},
        ]}

    monkeypatch.setattr(agent, "run_stream", fake_stream)
    message = "Verify where I can get Canvas support."
    ordinary = client.post("/chat/stream", json={
        "session_id": session_id, "message": message,
        "attachments": [{"type": "text", "filename": "course.txt", "content": "Example University"}],
    })
    assert ordinary.status_code == 200, ordinary.text
    first_events = [json.loads(line[6:]) for line in ordinary.text.splitlines() if line.startswith("data: ")]
    assert first_events[-1]["type"] == "done"
    assert first_events[-1]["turn_messages"][-1]["content"] == answer
    saved = client.get(history_path).json()
    turn_id = saved["reviewable_turn_id"]
    assert first_events[-1]["reviewable_turn_id"] == turn_id
    original = db.get_history(session_id)
    assert original[:2] == earlier
    assert original[2]["content"] == [
        {"type": "text", "text": "[File: course.txt]\nExample University"},
        {"type": "text", "text": message},
    ]
    assert original[3:-1] == trace
    assert original[-1]["content"] == answer

    route = "/chat/stream/review"
    request = {"session_id": session_id, "turn_id": turn_id}
    assert client.post(route, json={**request, "turn_id": earlier_id}).status_code == 409
    review = client.post(route, json=request)
    assert review.status_code == 200, review.text
    events = [json.loads(line[6:]) for line in review.text.splitlines() if line.startswith("data: ")]
    assert [event["type"] for event in events] == ["status", "text_chunk", "done"]
    assert events[-1]["provider"] == "fake"
    assert "reviewable_turn_id" not in events[-1]
    assert [(row["role"], row["content"]) for row in events[-1]["turn_messages"]] == [
        ("user", review_label), ("assistant", reviewed_answer),
    ]
    assert calls == [
        (earlier, {"session_id": session_id}),
        (original, {"session_id": session_id, "stronger": True, "from_saved_tools": True, "review_answer": True}),
    ]
    assert db.get_turn_count(session_id) == 3
    assert db.get_history(session_id)[:len(original)] == original
    updated = client.get(history_path).json()
    assert "reviewable_turn_id" not in updated
    assert updated["messages"][:-2] == saved["messages"]
    assert updated["messages"][-2:] == [
        {"role": "user", "content": review_label}, {"role": "assistant", "content": reviewed_answer},
    ]
    assert client.post(route, json=request).status_code == 409


def test_review_uses_stronger_route_and_keeps_evidence_on_compact_retry(client, monkeypatch, providers):
    from tests.conftest import text_chunk

    session_id = "review-compact"
    earlier = [
        {"role": "user", "content": "An earlier question"},
        {"role": "assistant", "content": "An earlier answer"},
    ]
    db.append_turn(session_id, earlier[0]["content"], earlier)
    original = [
        {"role": "user", "content": "Check the official retry rule."},
        {"role": "assistant", "tool_calls": [{
            "id": "fetch-1", "type": "function",
            "function": {"name": "fetch_url", "arguments": '{"url":"https://example.test/policy"}'},
        }]},
        {"role": "tool", "name": "fetch_url", "tool_call_id": "fetch-1", "content": "Wait at least seven seconds."},
        {"role": "assistant", "content": "Wait two seconds."},
    ]
    turn_id = db.append_turn(session_id, original[0]["content"], original)
    too_large = BadRequestError(
        "context length exceeded",
        response=httpx.Response(400, request=httpx.Request("POST", "https://provider.example/")),
        body={},
    )
    ordinary, stronger = providers([[], [
        too_large, [text_chunk("Wait at least seven seconds. Source: https://example.test/policy")],
    ]], names=["gemini-gemma4-26b", "gemini-gemma4-31b"])
    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", "gemini-gemma4-31b")
    monkeypatch.setattr(agent, "_prefetch_memories", AsyncMock(side_effect=AssertionError("Unexpected recall")))
    monkeypatch.setattr(agent, "_run_tool_async", AsyncMock(side_effect=AssertionError("Unexpected tool")))

    review = client.post("/chat/stream/review", json={"session_id": session_id, "turn_id": turn_id})

    events = [json.loads(line[6:]) for line in review.text.splitlines() if line.startswith("data: ")]
    assert review.status_code == 200
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == "gemini-gemma4-31b"
    assert not ordinary.calls
    full, compact = stronger.calls
    assert full["tools"] is compact["tools"] is None
    assert full["messages"][1:] == earlier + original + [{"role": "user", "content": "Recheck with stronger model"}]
    assert compact["messages"][1:] == full["messages"][3:]
    assert "Recheck the previous assistant answer" in compact["messages"][0]["content"]
    assert db.get_history(session_id)[:len(earlier + original)] == earlier + original


@pytest.mark.parametrize(("user_message", "footer"), [
    pytest.param("Question", {"content": "Partial answer\n\n**Stopped by user.**"}, id="stopped"),
    pytest.param("Question", {"content": "**Error:** Quota exhausted.", "_failed": True}, id="failed"),
    pytest.param(None, {"content": "Chat reset via nuke. Summary:\nEarlier context."}, id="nuke"),
    pytest.param("Finish from saved tool results", {"content": "Recovered answer."}, id="recovery-action"),
])
def test_review_rejects_latest_ineligible_turn(client, monkeypatch, user_message, footer):
    session_id = "review-ineligible"
    earlier_id = db.append_turn(session_id, "Earlier question", [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer."},
    ])
    original = [{"role": "user", "content": user_message}] if user_message is not None else []
    original.append({"role": "assistant", **footer})
    turn_id = db.append_turn(session_id, user_message or footer["content"], original)

    def unexpected_stream(*args, **kwargs):
        raise AssertionError("An ineligible turn must not reach the agent.")

    monkeypatch.setattr(agent, "run_stream", unexpected_stream)
    history_path = f"/sessions/{session_id}/history"
    saved = client.get(history_path).json()
    assert "reviewable_turn_id" not in saved
    for rejected_id in (turn_id, earlier_id):
        response = client.post("/chat/stream/review", json={"session_id": session_id, "turn_id": rejected_id})
        assert response.status_code == 409, response.text
    assert client.get(history_path).json() == saved
    assert db.get_turn_count(session_id) == 2


@pytest.mark.parametrize("outcome", ["error", "cancelled"])
def test_unsuccessful_review_keeps_original_answer_reviewable(tmp_db, monkeypatch, outcome):
    session_id = "review-unsuccessful"
    original = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Original answer."},
    ]
    turn_id = db.append_turn(session_id, "Question", original)
    history_path = f"/sessions/{session_id}/history"
    request = {"session_id": session_id, "turn_id": turn_id}
    route = "/chat/stream/review"
    reviewing = asyncio.Event()

    async def fake_stream(user_message, history, **kwargs):
        yield {"type": "text_chunk", "text": "Partial review"}
        if outcome == "error":
            yield {"type": "error", "detail": "Quota exhausted."}
        else:
            reviewing.set()
            await asyncio.Future()

    monkeypatch.setattr(agent, "run_stream", fake_stream)
    monkeypatch.setattr(main, "_active_stream_turns", {})
    monkeypatch.setattr(main, "_cache", {})

    async def scenario():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
            before = (await api.get(history_path)).json()
            assert before["reviewable_turn_id"] == turn_id
            task = asyncio.create_task(api.post(route, json=request))
            if outcome == "cancelled":
                await reviewing.wait()
                busy = (await api.get(history_path)).json()
                assert busy["active"] is True
                assert "reviewable_turn_id" not in busy
                assert (await api.post(route, json=request)).status_code == 409
                stop = await api.post("/chat/stream/cancel", json={"session_id": session_id})
                assert stop.json() == {"cancelled": True}
            response = await task
            assert response.status_code == 200, response.text
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            assert [event["type"] for event in events] == ["status", "text_chunk", outcome]
            assert not events[-1].get("retained")
            assert (await api.get(history_path)).json() == before
            assert db.get_history(session_id) == original
            assert db.get_turn_count(session_id) == 1

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


def test_recover_saved_tool_work_without_executing_tools(client, monkeypatch, providers):
    from tests.conftest import text_chunk, tool_chunk

    queries = []
    evidence = "Canvas support: https://support.example.edu/"

    def search(query):
        queries.append(query)
        return evidence

    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    recovered = text_chunk(f"Use {evidence.split()[-1]}")
    too_large = BadRequestError(
        "context length exceeded",
        response=httpx.Response(400, request=httpx.Request("POST", "https://provider.example/")),
        body={},
    )
    provider = providers([[
        [tool_chunk(0, "search-1", "web_search", '{"query":"Canvas"}')],
        RuntimeError("quota interrupted the answer"),
        too_large,
        [recovered],
    ]])
    session_id = "recover-tools"
    previous_turn = [
        {"role": "user", "content": "An earlier request"},
        {"role": "assistant", "content": "An earlier answer"},
    ]
    db.append_turn(session_id, "An earlier request", previous_turn)
    history_path = f"/sessions/{session_id}/history"
    user_message = "Find my Canvas support options"
    failed = client.post("/chat/stream", json={
        "session_id": session_id,
        "message": user_message,
        "attachments": [{"type": "text", "filename": "course.txt", "content": "Example University"}],
    })
    assert '"type": "error"' in failed.text
    saved = client.get(history_path).json()
    failed_id = saved["recoverable_turn_id"]
    assert isinstance(failed_id, int)
    assert saved["messages"][-1]["steps"][-1]["result"] == evidence

    history_at_done = []
    publish = main._WebStreamEvents.publish

    def record_history_on_done(events, event):
        if event["type"] == "done":
            history_at_done.append(db.get_history(session_id))
        publish(events, event)

    monkeypatch.setattr(main._WebStreamEvents, "publish", record_history_on_done)
    req = {"session_id": session_id, "failed_turn_id": failed_id}
    response = client.post("/chat/stream/recover", json=req)
    assert response.status_code == 200
    assert '"type": "done"' in response.text
    assert client.post("/chat/stream/recover", json=req).status_code == 409
    assert queries == ["Canvas"]
    assert len(provider.calls) == 4
    assert any(m.get("content") == "An earlier request" for m in provider.calls[-2]["messages"])
    completion = provider.calls[-1]
    assert completion["tools"] is None and "parallel_tool_calls" not in completion
    assert any(m.get("content") == [
        {"type": "text", "text": "[File: course.txt]\nExample University"},
        {"type": "text", "text": user_message},
    ] for m in completion["messages"])
    assert any(m.get("role") == "tool" and m["content"] == evidence for m in completion["messages"])
    assert all(m.get("content") != "An earlier request" for m in completion["messages"])
    assert "Finish the previous user request" in completion["messages"][0]["content"]
    assert all("quota interrupted the answer" not in str(m.get("content")) for m in completion["messages"])
    updated = client.get(history_path).json()
    assert "recoverable_turn_id" not in updated
    assert updated["messages"][:-2] == saved["messages"]
    assert updated["messages"][-1]["content"] == f"Use {evidence.split()[-1]}"
    assert history_at_done == [db.get_history(session_id)]


def test_unsuccessful_recovery_keeps_original_evidence_recoverable(client, monkeypatch, providers):
    from tests.conftest import tool_chunk

    calls = []
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", lambda query: calls.append(query) or "Evidence")
    providers([[
        [tool_chunk(0, "call-1", "web_search", '{"query":"Canvas"}')],
        RuntimeError("initial quota"),
        [tool_chunk(0, "unexpected", "web_search", '{"query":"duplicate"}')],
    ]])
    history_path = "/sessions/recover-still-limited/history"
    client.post("/chat/stream", json={"session_id": "recover-still-limited", "message": "find it"})
    original = client.get(history_path).json()
    response = client.post("/chat/stream/recover", json={
        "session_id": "recover-still-limited",
        "failed_turn_id": original["recoverable_turn_id"],
    })
    assert '"type": "error"' in response.text
    assert calls == ["Canvas"]
    assert client.get(history_path).json() == original


@pytest.fixture
def failed_recovery_turn(tmp_db):
    session_id = "recover-saved"
    trace = [
        {"role": "user", "content": "find it"},
        {"role": "assistant", "tool_calls": [{
            "id": "search", "type": "function",
            "function": {"name": "web_search", "arguments": '{"query":"Canvas"}'},
        }]},
        {"role": "tool", "tool_call_id": "search", "content": "Saved evidence"},
        {"role": "assistant", "content": "**Error:** initial quota", "_failed": True},
    ]
    failed_turn_id = db.append_turn(session_id, "find it", trace)
    return main.RecoverChatRequest(session_id=session_id, failed_turn_id=failed_turn_id), trace


@pytest.mark.parametrize("metadata", [
    {}, {"_stronger": False}, {"_stronger": 1}, {"_stronger": "true"}, {"_stronger": True},
], ids=["old-row", "false", "integer", "string", "true"])
def test_recovery_inherits_only_literal_true_from_failure_footer(
    client, monkeypatch, failed_recovery_turn, metadata,
):
    request, trace = failed_recovery_turn
    trace[-1].update(metadata)
    assert db.update_turn_messages(request.failed_turn_id, trace)
    calls = []

    async def fake_stream(user_message, history, *, session_id, **kwargs):
        calls.append((history, kwargs))
        yield {"type": "done", "provider": "fake", "turn_messages": [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": "Recovered reply"},
        ]}

    monkeypatch.setattr(agent, "run_stream", fake_stream)
    response = client.post("/chat/stream/recover", json=request.model_dump())

    assert response.status_code == 200
    assert '"type": "done"' in response.text
    assert "_stronger" not in response.text
    expected_options = {"from_saved_tools": True}
    if metadata.get("_stronger") is True:
        expected_options["stronger"] = True
    assert calls == [(trace[:-1], expected_options)]
    assert db.get_history(request.session_id)[:len(trace)] == trace


@pytest.mark.parametrize("write_failure", ["exception", "not_updated"])
def test_recovery_write_failure_releases_reservation_and_allows_retry(
    client, monkeypatch, failed_recovery_turn, write_failure,
):
    request, trace = failed_recovery_turn
    session_id = request.session_id
    history_path = f"/sessions/{session_id}/history"
    original = client.get(history_path).json()

    async def fake_stream(user_message, history, **kwargs):
        yield {"type": "text_chunk", "text": "Recovered reply"}
        yield {"type": "done", "provider": "fake", "turn_messages": [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": "Recovered reply"},
        ]}

    def fail_update(row_id, messages):
        if write_failure == "exception":
            raise sqlite3.OperationalError("write failed")
        return False

    monkeypatch.setattr(agent, "run_stream", fake_stream)
    with monkeypatch.context() as patch:
        patch.setattr(db, "update_turn_messages", fail_update)
        response = client.post("/chat/stream/recover", json=request.model_dump())

    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert [event["type"] for event in events] == ["status", "text_chunk", "error"]
    assert "save the recovered reply" in events[-1]["detail"]
    assert db.get_history(session_id) == trace
    assert client.get(history_path).json() == original
    assert original["recoverable_turn_id"] == request.failed_turn_id

    retry = client.post("/chat/stream/recover", json=request.model_dump())
    assert retry.status_code == 200
    assert '"type": "done"' in retry.text
    assert db.get_turn_count(session_id) == 2
    assert db.get_history(session_id)[-1]["content"] == "Recovered reply"
    assert "recoverable_turn_id" not in client.get(history_path).json()


def test_recovery_excludes_concurrent_turns_and_releases_reservation_on_stop(
    blocked_stream, failed_recovery_turn,
):
    request, trace = failed_recovery_turn
    session_id, failed_turn_id = request.session_id, request.failed_turn_id

    async def scenario():
        stream = (await main.recover_chat_stream(request)).body_iterator
        await anext(stream)  # status
        await anext(stream)  # first text
        assert "recoverable_turn_id" not in main.session_history(session_id)
        with pytest.raises(HTTPException) as duplicate:
            await main.recover_chat_stream(request)
        assert duplicate.value.status_code == 409
        with pytest.raises(HTTPException) as new_turn:
            await main.chat_stream(main.ChatRequest(session_id=session_id, message="another question"))
        assert new_turn.value.status_code == 409

        assert await main.chat_stream_cancel(main.StreamCancelRequest(session_id=session_id)) == {"cancelled": True}
        assert [json.loads(frame[6:])["type"] async for frame in stream] == ["cancelled"]
        assert main.session_history(session_id)["recoverable_turn_id"] == failed_turn_id
        assert db.get_history(session_id) == trace

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


def test_recovery_can_be_cancelled_after_model_done_before_persistence(monkeypatch, failed_recovery_turn):
    monkeypatch.setattr(main, "_active_stream_turns", {})
    request, trace = failed_recovery_turn
    closing = asyncio.Event()

    async def fake_stream(user_message, history, **kwargs):
        yield {"type": "done", "provider": "fake", "turn_messages": [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": "Recovered reply"},
        ]}
        closing.set()
        await asyncio.Future()  # Simulate an awaited provider-stream close.

    monkeypatch.setattr(agent, "run_stream", fake_stream)

    async def scenario():
        stream = (await main.recover_chat_stream(request)).body_iterator
        await closing.wait()
        assert await main.chat_stream_cancel(main.StreamCancelRequest(session_id=request.session_id)) == {
            "cancelled": True,
        }
        assert [json.loads(frame[6:])["type"] async for frame in stream] == ["status", "cancelled"]
        assert main.session_history(request.session_id)["recoverable_turn_id"] == request.failed_turn_id
        assert db.get_history(request.session_id) == trace

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


@pytest.mark.parametrize("stronger", [False, True], ids=["default", "stronger"])
def test_chat_stream_replays_matching_requests_and_rejects_conflicts(blocked_stream, stronger):
    finish, calls = blocked_stream

    async def scenario():
        attachment = main.Attachment(type="image", filename="graph.png", content="data:image/png;base64,AAAA")
        req = main.ChatRequest(message="go", session_id="reconnect", attachments=[attachment], stronger=stronger)
        first = (await main.chat_stream(req)).body_iterator
        prefix = [await anext(first), await anext(first)]

        second = (await main.chat_stream(req.model_copy(deep=True))).body_iterator
        assert prefix == [await anext(second), await anext(second)]
        assert json.loads(prefix[1][6:]) == {"type": "text_chunk", "text": "prefix"}

        for update in (
            {"message": "different"},
            {"attachments": [attachment.model_copy(update={"content": "data:image/png;base64,BBBB"})]},
            {"attachments": [attachment.model_copy(update={"filename": "renamed.png"})]},
            {"stronger": not stronger},
        ):
            with pytest.raises(HTTPException) as exc:
                await main.chat_stream(req.model_copy(update=update))
            assert exc.value.status_code == 409
            assert "already running" in exc.value.detail and "retry" in exc.value.detail.lower()

        async def drain(iterator):
            return [frame async for frame in iterator]

        readers = asyncio.gather(drain(first), drain(second))
        await asyncio.sleep(0)  # Both iterators wait at the end of the available prefix.
        finish.set()
        first_tail, second_tail = await readers
        assert first_tail == second_tail
        assert [json.loads(frame[6:])["type"] for frame in first_tail] == ["text_chunk", "done"]
        assert len(calls) == db.get_turn_count(req.session_id) == 1
        history = db.get_history(req.session_id)
        assert history[0]["_display_files"] == [{"type": "image", "filename": "graph.png"}]
        assert history[1]["content"] == "prefix suffix"

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


def test_chat_stream_disables_proxy_buffering(client, monkeypatch):
    async def fake_stream(user_message, history, **kwargs):
        yield {"type": "done", "provider": "fake", "turn_messages": []}

    monkeypatch.setattr(agent, "run_stream", fake_stream)

    with client.stream(
        "POST", "/chat/stream", json={"message": "go", "session_id": "s-headers"}
    ) as response:
        assert response.headers["cache-control"] == "no-cache, no-transform"
        assert response.headers["x-accel-buffering"] == "no"


def test_latency_endpoint_returns_bounded_samples(client):
    r = client.get("/latency?limit=2")
    assert r.status_code == 200
    assert isinstance(r.json()["samples"], list)


def test_latency_distinguishes_hidden_activity_from_first_visible_text(client, monkeypatch):
    async def stream(user_message, history, **kwargs):
        yield {"type": "status", "stage": "waiting", "elapsed_ms": 0}
        yield {"type": "status", "stage": "reasoning", "elapsed_ms": 0}
        await asyncio.sleep(0.01)
        yield {"type": "text_chunk", "text": "Visible."}
        yield {"type": "done", "provider": "fake", "turn_messages": [
            {"role": "user", "content": user_message}, {"role": "assistant", "content": "Visible."},
        ]}

    monkeypatch.setattr(agent, "run_stream", stream)
    response = client.post("/chat/stream", json={"message": "go", "session_id": "timing-native-reasoning"})
    assert response.status_code == 200
    sample = client.get("/latency?limit=1").json()["samples"][0]
    assert sample["session_id"] == "timing-native-reasoning"
    assert sample["first_event_ms"] <= sample["first_provider_event_ms"] < sample["first_visible_ms"]


def test_chat_stream_handles_error_event(client, monkeypatch):
    async def fake_stream(user_message, history, **kwargs):
        yield {"type": "text_chunk", "text": "partial"}
        raise RuntimeError("boom midway")

    monkeypatch.setattr(agent, "run_stream", fake_stream)

    with client.stream("POST", "/chat/stream",
                       json={"message": "x", "session_id": "err-stream"}) as r:
        data = b"".join(r.iter_bytes()).decode()

    assert "boom midway" in data
    hist = db.get_history("err-stream")
    assert [m["role"] for m in hist] == ["user", "assistant"]
    assert hist[0]["content"] == "x"
    assert "partial" in (hist[1].get("content") or "")
    assert "boom midway" in (hist[1].get("content") or "")


def test_chat_stream_persists_on_agent_error_yield(client, monkeypatch):
    async def fake_stream(user_message, history, **kwargs):
        yield {"type": "text_chunk", "text": "hi"}
        yield {"type": "error", "detail": "max tool iterations"}

    monkeypatch.setattr(agent, "run_stream", fake_stream)

    with client.stream(
        "POST",
        "/chat/stream",
        json={"message": "ask", "session_id": "err-yield"},
    ) as r:
        assert r.status_code == 200
        body = b"".join(r.iter_bytes()).decode()

    assert '"type": "error"' in body
    hist = db.get_history("err-yield")
    assert len(hist) == 2
    assert hist[1]["content"].startswith("hi")
    assert "max tool iterations" in hist[1]["content"]


def test_chat_stream_cancel_endpoint_cancels_active_stream(client, monkeypatch):
    started = threading.Event()

    async def fake_stream(user_message, history, **kwargs):
        yield {"type": "text_chunk", "text": "partial"}
        started.set()
        while True:
            await asyncio.sleep(1)

    monkeypatch.setattr(agent, "run_stream", fake_stream)

    stream_data = {}

    def _consume_stream():
        with client.stream(
            "POST",
            "/chat/stream",
            json={"message": "x", "session_id": "cancel-sess"},
        ) as r:
            stream_data["status"] = r.status_code
            stream_data["body"] = b"".join(r.iter_bytes()).decode()

    t = threading.Thread(target=_consume_stream, daemon=True)
    t.start()

    assert started.wait(timeout=2), "stream never started"
    rc = client.post("/chat/stream/cancel", json={"session_id": "cancel-sess"})
    assert rc.status_code == 200
    assert rc.json() == {"cancelled": True}

    t.join(timeout=5)
    assert not t.is_alive(), "stream thread should finish after cancellation"
    assert stream_data.get("status") == 200
    events = [
        json.loads(line[6:])
        for line in stream_data["body"].splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1] == {"type": "cancelled", "retained": True}
    assert db.get_history("cancel-sess") == [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "partial\n\n**Stopped by user.**"},
    ]
    assert db.get_recoverable_turn_id("cancel-sess") is None


def test_chat_stream_cancel_before_producer_starts(tmp_db, monkeypatch):
    monkeypatch.setattr(main, "_cache", {})
    monkeypatch.setattr(main, "_active_stream_turns", {})

    async def scenario():
        req = main.ChatRequest(session_id="cancel-early", message="x")
        response = await main.chat_stream(req)
        task = main._active_stream_turns[req.session_id].task
        # Neither endpoint suspends, so cancellation lands before the task runs.
        cancel = main.StreamCancelRequest(session_id=req.session_id)
        assert await main.chat_stream_cancel(cancel) == {"cancelled": True}
        assert await main.chat_stream_cancel(cancel) == {"cancelled": True}
        assert task.cancelling() == 1
        assert [json.loads(frame[6:])["type"] async for frame in response.body_iterator] == [
            "status", "cancelled",
        ]
        assert req.session_id not in main._active_stream_turns
        assert db.get_history(req.session_id) == []

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


@pytest.mark.parametrize("stronger", [False, True], ids=["default", "stronger"])
def test_chat_stream_error_uses_turn_messages_when_sent(client, monkeypatch, stronger):
    """Error payload may include full turn (e.g. tool_calls + tool + error footer)."""
    tc = {
        "id": "tc_0",
        "type": "function",
        "function": {"name": "workspace_read", "arguments": "{}"},
    }
    tm = [
        {"role": "user", "content": "ask"},
        {"role": "assistant", "content": None, "tool_calls": [tc]},
        {
            "role": "tool",
            "name": "workspace_read",
            "tool_call_id": "tc_0",
            "content": "file contents",
        },
        {"role": "assistant", "content": "**Error:** injected"},
    ]

    async def fake_stream(user_message, history, **kwargs):
        assert user_message == "ask"
        yield {"type": "error", "detail": "injected", "turn_messages": tm}

    monkeypatch.setattr(agent, "run_stream", fake_stream)

    with client.stream(
        "POST",
        "/chat/stream",
        json={"message": "ask", "session_id": "err-tm", "stronger": stronger},
    ) as r:
        assert r.status_code == 200
        body = b"".join(r.iter_bytes()).decode()
    assert "turn_messages" not in body
    hist = db.get_history("err-tm")
    assert [m.get("role") for m in hist] == ["user", "assistant", "tool", "assistant"]
    assert hist[2]["name"] == "workspace_read"
    assert hist[2]["content"] == "file contents"
    assert hist[-1] == {
        "role": "assistant", "content": "**Error:** injected", "_failed": True,
        **({"_stronger": True} if stronger else {}),
    }
    display = client.get("/sessions/err-tm/history")
    assert display.json()["recoverable_turn_id"] is not None
    assert "_stronger" not in display.text
    r = client.post("/chat/stream/cancel", json={"session_id": "nope"})
    assert r.status_code == 200
    assert r.json() == {"cancelled": False}


def test_chat_stream_cancel_event_does_not_persist_history(client, monkeypatch):
    """If run_stream emits a cancelled event itself, no turn should persist."""
    async def fake_stream(user_message, history, **kwargs):
        yield {"type": "text_chunk", "text": "partial"}
        yield {"type": "cancelled"}

    monkeypatch.setattr(agent, "run_stream", fake_stream)

    with client.stream(
        "POST",
        "/chat/stream",
        json={"message": "x", "session_id": "cancel-no-persist"},
    ) as r:
        assert r.status_code == 200
        body = b"".join(r.iter_bytes()).decode()

    assert '"type": "cancelled"' in body
    # No history should be persisted on cancel
    assert db.get_history("cancel-no-persist") == []


def test_stream_turn_background_persists_without_sse_consumer(blocked_stream):
    """Server-owned producer persists turn even without an active SSE consumer."""
    finish, _ = blocked_stream

    async def scenario():
        req = main.ChatRequest(session_id="dc1", message="persist me")
        first = (await main.chat_stream(req)).body_iterator
        await anext(first)  # status
        await anext(first)  # prefix
        replay = (await main.chat_stream(req)).body_iterator
        producer = main._active_stream_turns["dc1"].task
        blocked_reader = asyncio.create_task(anext(first, None))
        await asyncio.sleep(0)
        blocked_reader.cancel()
        assert await blocked_reader is None
        assert not producer.done()

        finish.set()
        await producer
        assert "dc1" not in main._active_stream_turns
        assert main.session_history("dc1")["active"] is False
        assert [json.loads(frame[6:])["type"] async for frame in replay] == [
            "status", "text_chunk", "text_chunk", "done",
        ]

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))

    hist = db.get_history("dc1")
    assert [m["role"] for m in hist] == ["user", "assistant"]
    assert hist[-1]["content"] == "prefix suffix"


# ── DELETE /sessions/{id} ────────────────────────────────────────────────────

def test_delete_session_clears_cache_and_db(client, monkeypatch):
    async def fake_run(msg, h, **kwargs):
        return "ok", "p", [
            {"role": "user", "content": msg},
            {"role": "assistant", "content": "ok"},
        ], []
    monkeypatch.setattr(agent, "run", fake_run)

    client.post("/chat", json={"message": "x", "session_id": "dl"})
    assert db.get_history("dl")
    assert "dl" in main._cache

    r = client.delete("/sessions/dl")
    assert r.status_code == 200
    assert "dl" not in main._cache
    assert db.get_history("dl") == []
