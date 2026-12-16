"""Unit tests for ambient memory prefetch (_prefetch_memories, _memories_system_block)."""
from __future__ import annotations

import asyncio
import time
import pytest

import agent


@pytest.fixture(autouse=True)
def enable_prefetch_for_tests(monkeypatch):
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", True)


# ── _memories_system_block ────────────────────────────────────────────────────

def test_memories_block_format():
    block = agent._memories_user_block(["Zafir prefers concise answers", "Uses LaTeX for math"])
    assert block["role"] == "user"
    assert "Zafir prefers concise answers" in block["content"]
    assert "Uses LaTeX for math" in block["content"]
    assert "recall" in block["content"].lower()
    assert "remember" in block["content"].lower()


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
    monkeypatch.setattr("tools.memory.recall_prefetch", lambda *args, **kwargs: calls.append(args) or [])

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
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setattr(
        "tools.memory.recall_prefetch",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not call memory")),
    )
    assert asyncio.run(agent._prefetch_memories("anything", [])) == []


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
