"""Tests for ambient memory prefetch and its turn context."""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

import agent
from tests.conftest import make_response, text_chunk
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


def test_prefetch_enriches_query_with_last_assistant_turn(monkeypatch):
    """Query sent to recall_prefetch includes the last assistant message snippet."""
    captured = {}

    def fake_recall_prefetch(query, *, top_k, threshold):
        captured["query"] = query
        return []

    monkeypatch.setattr("tools.memory.recall_prefetch", fake_recall_prefetch)
    history = [
        {"role": "user", "content": "what is LaTeX?"},
        {"role": "assistant", "content": "LaTeX is a typesetting system for math."},
    ]
    asyncio.run(agent._prefetch_memories("help with homework", history))
    assert "help with homework" in captured["query"]
    assert "LaTeX" in captured["query"]  # cross-domain bridge from last assistant turn


def test_prefetch_skips_assistant_snippet_when_no_history(monkeypatch):
    captured = {}

    def fake_recall_prefetch(query, *, top_k, threshold):
        captured["query"] = query
        return []

    monkeypatch.setattr("tools.memory.recall_prefetch", fake_recall_prefetch)
    asyncio.run(agent._prefetch_memories("hello world", []))
    assert captured["query"].strip() == "hello world"


def test_prefetch_bounds_an_attachment_sized_query_and_keeps_the_question(monkeypatch):
    captured = []
    monkeypatch.setattr(
        "tools.memory.recall_prefetch",
        lambda query, **kwargs: captured.append(query) or ["A relevant fact"],
    )
    user_text = "[File: notes.txt]\n" + "irrelevant attachment content " * 20_000
    user_text += "\nWhat do you remember about my preferred proof style?"
    history = [{"role": "assistant", "content": "We were discussing induction."}]

    result = asyncio.run(agent._prefetch_memories(user_text, history))

    assert result == ["A relevant fact"]
    assert len(captured[0].splitlines()[-1]) <= 200
    assert len(captured[0]) <= 2_201
    assert "What do you remember about my preferred proof style?" in captured[0]
    assert "We were discussing induction." in captured[0]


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


def test_prefetch_timeout_does_not_block_turn(monkeypatch):
    def slow_recall(*args, **kwargs):
        time.sleep(0.2)
        return ["late memory"]

    monkeypatch.setattr("tools.memory.recall_prefetch", slow_recall)
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_TIMEOUT_S", 0.01)
    async def probe():
        started = time.perf_counter()
        result = await agent._prefetch_memories("anything", [])
        return result, time.perf_counter() - started

    results, elapsed = asyncio.run(probe())
    assert results == []
    assert elapsed < 0.1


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
        ("How should I start this proof?\nContact campus support.", 3, agent.config.MEMORY_PREFETCH_THRESHOLD),
    ]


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
