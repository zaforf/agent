"""Tests for ambient memory prefetch and its turn context."""
from __future__ import annotations

import asyncio
import json
import threading

import httpx
import pytest

import agent
import db
import main
from tests.conftest import make_response, text_chunk, tool_chunk
from tools import memory_pins


@pytest.fixture(autouse=True)
def enable_prefetch_for_tests(monkeypatch):
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", True)
    monkeypatch.setattr(agent.config, "DEBUG_LOGGING", False)


# ── _memories_user_block ──────────────────────────────────────────────────────

def test_memories_block_format():
    block = agent._memories_user_block(["Zafir prefers concise answers", "Uses LaTeX for math"])
    assert block == {
        "role": "user",
        "content": "[Memory: prefetched context]\n- Zafir prefers concise answers\n- Uses LaTeX for math",
    }


def test_memories_block_single():
    block = agent._memories_user_block(["one fact"])
    assert "one fact" in block["content"]


# ── _prefetch_memories ────────────────────────────────────────────────────────

def test_prefetch_returns_filtered_results(monkeypatch):
    """Only memories above the threshold are returned."""
    def fake_recall_prefetch(query, *, top_k, threshold):
        # Simulate threshold filtering already done inside recall_prefetch
        return ["high-score memory"]

    monkeypatch.setattr("tools.memory.recall_prefetch", fake_recall_prefetch)
    results = asyncio.run(agent._prefetch_memories("what is 2+2", []))
    assert results == ["high-score memory"]


def test_prefetch_skips_an_empty_query(monkeypatch):
    calls = []
    monkeypatch.setattr("tools.memory.recall_prefetch", lambda *args, **kwargs: calls.append("semantic") or [])
    monkeypatch.setattr(memory_pins, "load_pinned_memories", lambda: calls.append("pins") or [])

    assert asyncio.run(agent._prefetch_memories("  \n", [])) == []
    assert calls == []


def test_prefetch_silent_on_exception(monkeypatch):
    """A failing memory store must not raise — returns empty list."""
    def boom(query, *, top_k, threshold):
        raise ConnectionError("qdrant down")

    monkeypatch.setattr("tools.memory.recall_prefetch", boom)
    results = asyncio.run(agent._prefetch_memories("anything", []))
    assert results == []


def test_prefetch_empty_when_no_memories(monkeypatch):
    monkeypatch.setattr("tools.memory.recall_prefetch", lambda *a, **kw: [])
    results = asyncio.run(agent._prefetch_memories("anything", []))
    assert results == []


def test_prefetch_disabled_skips_memory_store(monkeypatch):
    calls = []
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setattr(
        "tools.memory.recall_prefetch",
        lambda *args, **kwargs: calls.append("semantic") or [],
    )
    monkeypatch.setattr(memory_pins, "load_pinned_memories", lambda: calls.append("pins") or [])
    assert asyncio.run(agent._prefetch_memories("anything", [])) == []
    assert calls == []


_RECALLED_FACT = "Use the campus accessibility directory."


@pytest.fixture
def recall_queries(monkeypatch):
    queries = []
    monkeypatch.setattr(
        "tools.memory.recall_prefetch",
        lambda query, **kwargs: queries.append(query) or [_RECALLED_FACT],
    )
    return queries


@pytest.fixture(params=[False, True], ids=["chat", "stream"])
def run_turn(request, providers):
    streaming = request.param

    async def run(user_content, history, *, tool_name=None):
        reply = "Here is what I found."
        script = [[text_chunk(reply)]] if streaming else [make_response(reply)]
        if tool_name:
            tool_reply = (
                [tool_chunk(0, "lookup", tool_name, "{}")] if streaming
                else make_response(tool_calls=[{"id": "lookup", "name": tool_name}])
            )
            script.insert(0, tool_reply)
        provider = providers([script])
        if streaming:
            events = [event async for event in agent.run_stream(user_content, history)]
            assert events[-1]["type"] == "done"
            turn = events[-1]["turn_messages"]
        else:
            _, _, turn, _ = await agent.run(user_content, history)
        assert turn[-1] == {"role": "assistant", "content": reply}
        return turn, provider.calls

    return run


@pytest.mark.parametrize("prior_typed_text", [True, False], ids=["prior-typed-text", "prior-file-only"])
def test_followup_prefetch_grounds_query_in_nearest_turn(
    monkeypatch, run_turn, recall_queries, prior_typed_text,
):
    request = "right, but find the exact person and why"
    opening = "Who oversees accessibility for lecture recordings?"
    ending = "I'm asking about North Campus."
    reply = "I can look that up."
    file_text = "Archived inventory ledger."
    previous_user = [{"type": "text", "text": f"[File: inventory.txt]\n{file_text}"}]
    if prior_typed_text:
        previous_user.append({"type": "text", "text": f"{opening} " + "Background. " * 60 + ending})
    history = [
        {"role": "user", "content": "Where can I get a parking permit?"},
        {"role": "assistant", "content": "Try the garage office."},
        {"role": "user", "content": previous_user},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "prior-lookup", "type": "function",
            "function": {"name": "lookup_directory", "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": "prior-lookup", "content": "Unverified vendor directory."},
        {"role": "assistant", "content": reply},
    ]
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "lookup_directory", lambda: "Directory entry found.")
    turn, calls = asyncio.run(run_turn(request, history, tool_name="lookup_directory"))
    user = {"role": "user", "content": request}
    assert len(calls) == 2
    assert calls[0]["messages"][-2:] == [agent._memories_user_block([_RECALLED_FACT]), user]
    assert [message["role"] for message in turn] == ["user", "assistant", "tool", "assistant"]
    assert turn[0] == user
    assert all(_RECALLED_FACT not in (message.get("content") or "") for message in turn)

    (query,) = recall_queries
    assert query.startswith(request)
    assert query.endswith(reply)
    user_snippet = query[len(request):-len(reply)].strip()
    if prior_typed_text:
        assert user_snippet.startswith(opening)
        assert user_snippet.endswith(ending)
        assert len(user_snippet) <= 400
    else:
        assert not user_snippet
    for unrelated in ("parking permit", "garage office", "vendor directory", file_text):
        assert unrelated not in query


@pytest.mark.parametrize(
    "length,previous_reply",
    [(400, ""), (401, ""), (2_401, "I can check. " * 30)],
    ids=["short-boundary", "above-boundary", "long-current"],
)
def test_prefetch_limits_current_text_and_previous_user_context(
    run_turn, recall_queries, length, previous_reply,
):
    head = "Review the proposal."
    tail = "Focus on the final paragraph."
    request = head + "x" * (length - len(head) - len(tail)) + tail
    previous_user = "Who runs the campus archive?"
    older_reply = "I can ask the librarian."
    history = [
        {"role": "user", "content": "What are the library hours?"},
        {"role": "assistant", "content": older_reply},
        {"role": "user", "content": previous_user},
        {"role": "assistant", "content": previous_reply},
    ]
    _, calls = asyncio.run(run_turn(request, history))

    assert calls[0]["messages"][-1]["content"] == request
    (query,) = recall_queries
    assert older_reply not in query
    if previous_reply:
        query, prefix, rest = query.partition("I can check.")
        assert prefix
        assert len((prefix + rest).strip()) <= 200
        query = query.rstrip()
    if length == 400:
        assert query.startswith(request)
        assert query[len(request):].strip() == previous_user
    elif length == 401:
        assert query == request
    else:
        assert len(query) <= 2_000
        assert query.startswith(request[:400])
        assert query.endswith(tail)
        assert previous_user not in query


@pytest.mark.parametrize("has_typed_text", [True, False], ids=["typed-text", "file-only"])
def test_attachment_prefetch_uses_typed_text_or_bounded_file_text(
    run_turn, recall_queries, has_typed_text,
):
    opening = "Inventory ledger."
    ending = "Final entry: microscopes."
    attachment = f"[File: ledger.txt]\n{opening} " + "Unrelated inventory data. " * 300 + ending
    typed_text = "What do you remember about my preferred proof style?"
    user_content = [{"type": "text", "text": attachment}]
    if has_typed_text:
        user_content.append({"type": "text", "text": typed_text})
    expected_content = [part.copy() for part in user_content]
    _, calls = asyncio.run(run_turn(user_content, []))

    assert calls[0]["messages"][-1] == {"role": "user", "content": expected_content}
    (query,) = recall_queries
    if has_typed_text:
        assert query == typed_text
    else:
        assert len(query) <= 2_000
        assert opening in query
        assert query.endswith(ending)


def test_followup_prefetch_uses_the_existing_deadline(monkeypatch, run_turn):
    release = threading.Event()
    queries = []

    def blocked_recall(query, **kwargs):
        queries.append(query)
        release.wait(timeout=2)
        return ["Late memory."]

    monkeypatch.setattr("tools.memory.recall_prefetch", blocked_recall)
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_TIMEOUT_S", 0.05)
    request = "And who is responsible?"
    history = [
        {"role": "user", "content": "Who runs the campus archive?"},
        {"role": "assistant", "content": "I can look that up."},
    ]

    async def probe():
        try:
            return await asyncio.wait_for(run_turn(request, history), timeout=1)
        finally:
            release.set()

    turn, calls = asyncio.run(probe())

    assert len(queries) == 1
    assert calls[0]["messages"][1:] == [*history, turn[0]]
    assert [message["role"] for message in turn] == ["user", "assistant"]
    assert turn[0]["content"] == request


@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
def test_turn_prefetch_reads_fresh_pins_and_keeps_context_ephemeral(
    monkeypatch, providers, streaming,
):
    university = "I study at the University of Texas at Austin."
    pins = [university, "I use Linux.", "I prefer plain text.", "I commute by bike."]
    replaced_pin = "I study at Texas State University."
    examples = "Start with a concrete example."
    case_variant = examples.lower()
    semantic_calls = []

    def semantic(query, *, top_k, threshold):
        semantic_calls.append((query, top_k, threshold))
        return [pins[1], examples, case_variant, "Past the semantic limit."]

    snapshots = iter([pins, [replaced_pin, *pins[1:]]])
    monkeypatch.setattr(memory_pins, "load_pinned_memories", lambda: next(snapshots))
    monkeypatch.setattr("tools.memory.recall_prefetch", semantic)
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_TOP_K", 3)
    script = [[text_chunk("Contact campus support.")], [text_chunk("Here is a small example.")]]
    if not streaming:
        script = [make_response("Contact campus support."), make_response("Here is a small example.")]
    provider = providers([script])

    async def run_turns():
        history = []
        for request, reply, expected in (
            ("Who handles Canvas at my university?", "Contact campus support.", [*pins, examples, case_variant]),
            ("How should I start this proof?", "Here is a small example.", [replaced_pin, *pins[1:], examples, case_variant]),
        ):
            if streaming:
                events = [event async for event in agent.run_stream(request, history)]
                assert [event for event in events if event["type"] == "memory_prefetch"] == [
                    {"type": "memory_prefetch", "count": len(expected), "memories": expected},
                ]
                assert events[-1]["type"] == "done"
                turn = events[-1]["turn_messages"]
            else:
                _, _, turn, _ = await agent.run(request, history)

            user = {"role": "user", "content": request}
            assert provider.calls[-1]["messages"][1:] == [
                *history, agent._memories_user_block(expected), user,
            ]
            assert turn == [user, {"role": "assistant", "content": reply}]
            history.extend(turn)

    asyncio.run(run_turns())
    assert semantic_calls == [
        ("Who handles Canvas at my university?", 3, agent.config.MEMORY_PREFETCH_THRESHOLD),
        (
            "How should I start this proof?\nWho handles Canvas at my university?\nContact campus support.",
            3,
            agent.config.MEMORY_PREFETCH_THRESHOLD,
        ),
    ]


async def _post_chat_turn(session_id, message, *, streaming=False):
    path = "/chat/stream" if streaming else "/chat"
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(path, json={"session_id": session_id, "message": message})


@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
def test_chat_skips_known_and_repeated_memory_writes(monkeypatch, providers, tmp_db, streaming):
    known = "I prefer concise explanations for probability."
    new_note = "I can use counts to update probabilities after a positive test."
    changed = "I prefer detailed explanations for probability."
    different_case = {"content": known.lower(), "category": "preference"}
    different_spacing = {
        "content": known.replace("concise explanations", "concise  explanations"),
        "category": "preference",
    }
    new_args = {"content": new_note, "category": "fact"}
    changed_args = {"content": changed, "category": "preference"}
    calls = [
        ("known", {"content": f"  {known}\n", "category": "preference"}),
        ("new", new_args),
        ("repeat", new_args),
        ("changed", changed_args),
        ("different-case", different_case),
        ("different-spacing", different_spacing),
    ]
    answer = "I saved the new learning note and your updated preference."
    writes = []

    def remember(content, category):
        writes.append({"content": content, "category": category})
        return f"Stored: {content}"

    monkeypatch.setattr("tools.memory.recall_prefetch", lambda *args, **kwargs: [known])
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "remember", remember)
    batches = (calls[:2], calls[2:])
    if streaming:
        script = [
            [tool_chunk(i, call_id, "remember", json.dumps(args)) for i, (call_id, args) in enumerate(batch)]
            for batch in batches
        ] + [[text_chunk(answer)]]
    else:
        script = [
            make_response(tool_calls=[{"id": call_id, "name": "remember", "args": args} for call_id, args in batch])
            for batch in batches
        ] + [make_response(answer)]
    provider = providers([script])
    session_id = f"memory-writes-{streaming}"
    message = "Save my new learning note and update my preference for probability explanations."

    response = asyncio.run(_post_chat_turn(session_id, message, streaming=streaming))
    assert response.status_code == 200, response.text
    if streaming:
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert events[-1]["type"] == "done", events[-1]
        assert "".join(event["text"] for event in events if event["type"] == "text_chunk") == answer
    else:
        assert response.json()["response"] == answer
    duplicate_ids = {"known", "repeat"}
    expected_writes = [args for call_id, args in calls if call_id not in duplicate_ids]
    assert writes == expected_writes

    trace = db.get_history(session_id)[1:-1]
    assert provider.calls[-1]["messages"][-len(trace):] == trace
    tool_calls = [call for row in trace for call in row.get("tool_calls", [])]
    assert [
        (call["id"], call["function"]["name"], json.loads(call["function"]["arguments"])) for call in tool_calls
    ] == [(call_id, "remember", args) for call_id, args in calls]
    tool_results = [row for row in trace if row["role"] == "tool"]
    assert [row["tool_call_id"] for row in tool_results] == [call_id for call_id, _ in calls]
    for (call_id, args), row in zip(calls, tool_results, strict=True):
        if call_id in duplicate_ids:
            assert "already saved" in row["content"].lower()
        else:
            assert row["content"] == f"Stored: {args['content']}"

    if streaming:
        assert [(event["tool_call_id"], event["args"]) for event in events if event["type"] == "tool_call"] == calls
        assert [(event["tool_call_id"], event["result"]) for event in events if event["type"] == "tool_result"] == [
            (row["tool_call_id"], row["content"]) for row in tool_results
        ]


@pytest.mark.parametrize("prior", ["delete", "failed-write", "unconfirmed-write"])
def test_chat_allows_remember_after_delete_or_unconfirmed_write(monkeypatch, providers, tmp_db, prior):
    known = "I prefer examples with counts."
    args = {"content": known, "category": "preference"}
    saved = f"Stored: {known}"
    writes = []

    def remember(content, category):
        writes.append({"content": content, "category": category})
        if len(writes) == 1:
            if prior == "failed-write":
                raise RuntimeError("Memory store unavailable.")
            if prior == "unconfirmed-write":
                return "Memory write could not be confirmed."
        return f"Stored: {content}"

    if prior == "delete":
        first_call = {"id": "first", "name": "delete_memory", "args": {"memory_id": "old-record"}}
        first_result = "Deleted memory old-record"
        monkeypatch.setitem(agent.TOOL_FUNCTIONS, "delete_memory", lambda memory_id: f"Deleted memory {memory_id}")
    else:
        first_call = {"id": "first", "name": "remember", "args": args}
        first_result = (
            "Error in remember: Memory store unavailable." if prior == "failed-write"
            else "Memory write could not be confirmed."
        )
    monkeypatch.setattr("tools.memory.recall_prefetch", lambda *a, **kw: [known] if prior == "delete" else [])
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "remember", remember)
    provider = providers([[
        make_response(tool_calls=[first_call]),
        make_response(tool_calls=[{"id": "save", "name": "remember", "args": args}]),
        make_response("Saved your preference."),
    ]])

    response = asyncio.run(_post_chat_turn(f"memory-after-{prior}", "Save my preference for examples."))

    assert response.status_code == 200, response.text
    assert response.json()["response"] == "Saved your preference."
    assert writes == ([args] if prior == "delete" else [args, args])
    assert [
        (row["tool_call_id"], row["content"])
        for row in provider.calls[-1]["messages"] if row["role"] == "tool"
    ] == [("first", first_result), ("save", saved)]


def test_memory_reads_overlap(monkeypatch):
    barrier = threading.Barrier(2, timeout=0.5)

    def read(result):
        barrier.wait()
        return [result]

    monkeypatch.setattr(memory_pins, "load_pinned_memories", lambda: read("pin"))
    monkeypatch.setattr("tools.memory.recall_prefetch", lambda *args, **kwargs: read("semantic"))
    assert asyncio.run(agent._prefetch_memories("anything", [])) == ["pin", "semantic"]


@pytest.mark.parametrize("failing_read", ["pin", "semantic"])
@pytest.mark.parametrize("failure", ["deadline", "error"])
def test_prefetch_keeps_the_other_read(monkeypatch, caplog, failing_read, failure):
    release = threading.Event()

    def read(name):
        if name == failing_read:
            if failure == "error":
                raise ConnectionError("memory read failed")
            release.wait(timeout=1)
            return ["late result"]
        return [name]

    monkeypatch.setattr(memory_pins, "load_pinned_memories", lambda: read("pin"))
    monkeypatch.setattr("tools.memory.recall_prefetch", lambda *args, **kwargs: read("semantic"))
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_TIMEOUT_S", 0.3 if failing_read == "pin" else 0.05)
    monkeypatch.setattr(agent, "_PIN_PREFETCH_TIMEOUT_S", 0.05)

    async def probe():
        try:
            return await asyncio.wait_for(agent._prefetch_memories("anything", []), timeout=0.2)
        finally:
            release.set()

    assert asyncio.run(probe()) == (["semantic"] if failing_read == "pin" else ["pin"])
    if failure == "error":
        assert "ConnectionError" in caplog.text
        assert "memory read failed" not in caplog.text


def test_prefetch_pin_budget_is_capped_by_the_overall_deadline(monkeypatch):
    release = threading.Event()

    def slow_pins():
        release.wait(timeout=1)
        return ["late pin"]

    monkeypatch.setattr(memory_pins, "load_pinned_memories", slow_pins)
    monkeypatch.setattr("tools.memory.recall_prefetch", lambda *args, **kwargs: ["semantic"])
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_TIMEOUT_S", 0.05)
    monkeypatch.setattr(agent, "_PIN_PREFETCH_TIMEOUT_S", 0.5)

    async def probe():
        try:
            return await asyncio.wait_for(agent._prefetch_memories("anything", []), timeout=0.3)
        finally:
            release.set()

    assert asyncio.run(probe()) == ["semantic"]


def test_prefetch_cancellation_cancels_both_awaits(monkeypatch):
    async def probe():
        both_started = asyncio.Event()
        active = set()

        async def block_instead_of_starting_worker(read):
            active.add(read)
            if len(active) == 2:
                both_started.set()
            try:
                await asyncio.Future()
            finally:
                active.remove(read)

        monkeypatch.setattr(agent.asyncio, "to_thread", block_instead_of_starting_worker)
        monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_TIMEOUT_S", 2)
        monkeypatch.setattr(agent, "_PIN_PREFETCH_TIMEOUT_S", 2)
        prefetch = asyncio.create_task(agent._prefetch_memories("anything", []))
        try:
            await asyncio.wait_for(both_started.wait(), timeout=1)
        finally:
            prefetch.cancel()
            with pytest.raises(asyncio.CancelledError):
                await prefetch
        assert not active

    asyncio.run(probe())


def test_saved_tool_stream_skips_both_memory_reads(monkeypatch, providers):
    reads = []
    monkeypatch.setattr(memory_pins, "load_pinned_memories", lambda: reads.append("pins") or ["pin"])
    monkeypatch.setattr("tools.memory.recall_prefetch", lambda *args, **kwargs: reads.append("semantic") or [])
    provider = providers([[[text_chunk("Recovered answer.")]]])

    async def stream():
        return [event async for event in agent.run_stream("Use saved evidence", [], from_saved_tools=True)]

    events = asyncio.run(stream())
    assert events[-1]["type"] == "done"
    assert not any(event["type"].startswith("memory_prefetch") for event in events)
    assert provider.calls[0]["messages"][1:] == [{"role": "user", "content": "Use saved evidence"}]
    assert reads == []
