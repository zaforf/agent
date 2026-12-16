"""Parallel read-only tool batches (agent._run_tool_specs_to_results)."""

from __future__ import annotations

import asyncio
import time
from contextlib import aclosing

import pytest

import agent
import config
from tests.conftest import make_response, text_chunk, tool_chunk


def test_tool_batch_parallel_eligible_requires_two_safe_tools():
    assert agent._tool_batch_parallel_eligible(["recall", "list_memories"]) is True
    assert agent._tool_batch_parallel_eligible(["recall"]) is False
    assert agent._tool_batch_parallel_eligible(["recall", "workspace_search_replace"]) is False


def test_fake_provider_records_parallel_tool_calls_flag(monkeypatch, tmp_system_prompt, providers):
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", True)
    comp = providers([[make_response("x")]])
    asyncio.run(agent.run("hi", []))
    assert comp.calls[0].get("parallel_tool_calls") is True


def test_parallel_disabled_skips_parallel_tool_calls_kwarg(monkeypatch, tmp_system_prompt, providers):
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", False)
    comp = providers([[make_response("x")]])
    asyncio.run(agent.run("hi", []))
    assert "parallel_tool_calls" not in comp.calls[0]


@pytest.mark.parametrize(
    "names,expect_parallel",
    [
        (["recall", "list_memories"], True),
        (["recall", "remember"], False),
        (["workspace_read", "workspace_read"], True),
    ],
)
def test_run_tool_specs_respects_parallel_gate(monkeypatch, names, expect_parallel):
    """When eligible, two slow tools overlap; when not, they run one after the other."""

    state = {"active": 0, "max_active": 0}

    async def slow_run(name, args):
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        await asyncio.sleep(0.08)
        state["active"] -= 1
        return f"ok-{name}"

    monkeypatch.setattr(agent, "_run_tool_async", slow_run)
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", True)

    specs = [("id-a", names[0], {}), ("id-b", names[1], {})]
    t0 = time.perf_counter()
    rows = asyncio.run(agent._run_tool_specs_to_results(specs))
    elapsed = time.perf_counter() - t0

    assert len(rows) == 2
    if expect_parallel:
        assert state["max_active"] == 2, "tools should overlap when parallel-safe"
        assert elapsed < 0.14, f"parallel wall-clock too high: {elapsed:.3f}s"
    else:
        assert state["max_active"] == 1
        assert elapsed >= 0.12, f"sequential wall-clock too low: {elapsed:.3f}s"


def test_duplicate_web_reads_share_one_parallel_request_and_keep_order(monkeypatch):
    calls = []

    async def read(name, args):
        calls.append((name, args))
        await asyncio.sleep(0)
        return f"source page {args['offset']}"

    monkeypatch.setattr(agent, "_run_tool_async", read)
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", True)
    a = {"url": "https://example.test/guide", "offset": 0}
    b = {"url": a["url"], "offset": 8_000}
    duplicate = {"offset": 0, "url": a["url"]}
    specs = [("initial", "fetch_url", a), ("next", "fetch_url", b), ("again", "fetch_url", duplicate)]

    rows = asyncio.run(agent._run_tool_specs_to_results(specs))

    assert calls == [("fetch_url", a), ("fetch_url", b)]
    assert rows == [
        ("initial", "fetch_url", a, "source page 0"),
        ("next", "fetch_url", b, "source page 8000"),
        ("again", "fetch_url", duplicate, "source page 0"),
    ]


@pytest.mark.parametrize(("tool", "args", "failure"), [
    ("web_search", {"query": "campus"}, "Error: web_search HTTP 429"),
    ("web_search", {"query": "campus"}, "No results for 'campus'."),
    ("fetch_url", {"url": "https://example.test", "offset": 8_000}, ""),
    ("fetch_url", {"url": "https://example.test"}, "(no readable content)"),
    (
        "fetch_url",
        {"url": "https://example.test", "prompt": "campus hours"},
        "[fetch_url note: Structured page summarization was unavailable. Source excerpts follow.]",
    ),
])
def test_failed_web_read_can_retry_on_a_later_step(monkeypatch, tool, args, failure):
    responses = iter([failure, "verified source"])

    async def read(name, args):
        return next(responses)

    monkeypatch.setattr(agent, "_run_tool_async", read)

    async def run():
        reads = {}
        for call_id, expected in [("first", failure), ("retry", "verified source"), ("repeat", "verified source")]:
            spec = (call_id, tool, args)
            rows = await agent._run_tool_specs_to_results([spec], web_reads=reads)
            assert rows == [(*spec, expected)]

    asyncio.run(run())


def test_write_between_same_web_reads_refreshes_the_result(monkeypatch):
    state = "old content"

    async def execute(name, args):
        nonlocal state
        if name == "shell_exec":
            state = "new content"
            return "updated"
        return state

    monkeypatch.setattr(agent, "_run_tool_async", execute)
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", True)
    args = {"url": "https://example.test/guide"}
    specs = [
        ("read", "fetch_url", args),
        ("write", "shell_exec", {"command": "update-guide"}),
        ("reread", "fetch_url", args),
    ]

    rows = asyncio.run(agent._run_tool_specs_to_results(specs))

    assert rows == [
        (*specs[0], "old content"),
        (*specs[1], "updated"),
        (*specs[2], "new content"),
    ]


def test_cancelling_parallel_web_reads_cancels_work_without_caching(monkeypatch):
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", True)
    specs = [
        ("first", "web_search", {"query": "campus"}),
        ("duplicate", "web_search", {"query": "campus"}),
        ("distinct", "web_search", {"query": "dorms"}),
    ]

    async def run():
        started = []
        cancelled = []
        both_reads_started = asyncio.Event()

        async def read(name, args):
            query = args["query"]
            started.append(query)
            if query == "dorms":
                both_reads_started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.append(query)

        monkeypatch.setattr(agent, "_run_tool_async", read)
        reads = {}
        batch = asyncio.create_task(agent._run_tool_specs_to_results(specs, web_reads=reads))
        try:
            await asyncio.wait_for(both_reads_started.wait(), timeout=1)
        finally:
            batch.cancel()
            with pytest.raises(asyncio.CancelledError):
                await batch
        assert not reads
        assert sorted(started) == ["campus", "dorms"]
        assert sorted(cancelled) == sorted(started)

    asyncio.run(run())


async def _collect_stream(user_msg, history=None):
    events = []
    async for ev in agent.run_stream(user_msg, history or []):
        events.append(ev)
    return events


@pytest.mark.parametrize("stop", [False, True], ids=["finish", "stop-after-fast-result"])
def test_streaming_publishes_parallel_results_in_completion_order(
    monkeypatch, tmp_system_prompt, providers, stop,
):
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", True)
    monkeypatch.setattr(config, "MEMORY_PREFETCH_ENABLED", False)
    batch = [
        tool_chunk(0, "slow", "workspace_read", '{"path":"DESIGN.md"}'),
        tool_chunk(1, "fast", "workspace_grep", '{"path":"DESIGN.md","pattern":"parallel"}'),
    ]
    comp = providers([[batch, [text_chunk("done")]]])

    async def run():
        slow_started = asyncio.Event()
        release_slow = asyncio.Event()
        slow_cancelled = asyncio.Event()

        async def execute(name, args):
            if name == "workspace_read":
                slow_started.set()
                try:
                    await release_slow.wait()
                except asyncio.CancelledError:
                    slow_cancelled.set()
                    raise
                return "slow output"
            assert name == "workspace_grep"
            await slow_started.wait()
            return "fast output"

        monkeypatch.setattr(agent, "_run_tool_async", execute)
        calls, results = [], []
        done = None

        async def consume():
            nonlocal done
            async with aclosing(agent.run_stream("inspect the design", [])) as stream, asyncio.timeout(2):
                async for event in stream:
                    if event["type"] == "tool_call":
                        calls.append(event)
                    elif event["type"] == "tool_result":
                        results.append(event)
                        if len(results) == 1:
                            assert event["name"] == "workspace_grep"
                            assert len(comp.calls) == 1
                            if stop:
                                # Cancel the producer as it waits for the next event.
                                asyncio.get_running_loop().call_soon(producer.cancel)
                            else:
                                release_slow.set()
                    elif event["type"] == "done":
                        done = event
                    elif event["type"] == "error":
                        pytest.fail(event["detail"])

        producer = asyncio.create_task(consume())
        try:
            if stop:
                with pytest.raises(asyncio.CancelledError):
                    await producer
            else:
                await producer
        except TimeoutError:
            if not results:
                pytest.fail(
                    "run_stream did not publish the fast result while the slow read was gated",
                    pytrace=False,
                )
            raise

        assert [(event["tool_call_id"], event["name"]) for event in calls] == [
            ("slow", "workspace_read"),
            ("fast", "workspace_grep"),
        ]
        published = [(event["tool_call_id"], event["name"], event["result"]) for event in results]
        if stop:
            assert published == [("fast", "workspace_grep", "fast output")]
            assert slow_cancelled.is_set()
            assert len(comp.calls) == 1
            assert done is None
            return

        assert published == [
            ("fast", "workspace_grep", "fast output"),
            ("slow", "workspace_read", "slow output"),
        ]

        assert done is not None
        assert len(comp.calls) == 2
        for messages in (comp.calls[1]["messages"], done["turn_messages"]):
            assert [
                (m["tool_call_id"], m["name"], m["content"])
                for m in messages if m["role"] == "tool"
            ] == [
                ("slow", "workspace_read", "slow output"),
                ("fast", "workspace_grep", "fast output"),
            ]

    asyncio.run(run())


def test_streaming_publishes_serial_result_while_second_tool_is_pending(
    monkeypatch, tmp_system_prompt, providers,
):
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", True)
    monkeypatch.setattr(config, "MEMORY_PREFETCH_ENABLED", False)
    batch = [
        tool_chunk(0, "read", "workspace_read", '{"path":"DESIGN.md"}'),
        tool_chunk(1, "write", "remember", '{"content":"test note"}'),
    ]
    providers([[batch, [text_chunk("done")]]])

    async def run():
        release_read = asyncio.Event()
        release_write = asyncio.Event()
        read_finished = False

        async def execute(name, args):
            nonlocal read_finished
            if name == "workspace_read":
                # Give any concurrently dispatched write a chance to start.
                asyncio.get_running_loop().call_soon(release_read.set)
                await release_read.wait()
                read_finished = True
                return "read output"
            assert name == "remember"
            assert read_finished, "The write started before the read finished"
            await release_write.wait()
            return "write output"

        monkeypatch.setattr(agent, "_run_tool_async", execute)
        results = []
        try:
            async with aclosing(agent.run_stream("read and remember", [])) as stream, asyncio.timeout(2):
                async for event in stream:
                    if event["type"] == "error":
                        pytest.fail(event["detail"])
                    if event["type"] == "tool_result":
                        results.append(event)
                        if len(results) == 1:
                            assert event["name"] == "workspace_read"
                            release_write.set()
        except TimeoutError:
            if not results:
                pytest.fail(
                    "run_stream did not publish the read result while the write was gated",
                    pytrace=False,
                )
            raise

        assert [(event["tool_call_id"], event["name"], event["result"]) for event in results] == [
            ("read", "workspace_read", "read output"),
            ("write", "remember", "write output"),
        ]

    asyncio.run(run())


def test_streaming_emits_two_tool_pairs(monkeypatch, tmp_system_prompt, providers):
    """Two read-only tools in one stream batch produce call/result pairs."""
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", True)

    async def echo(name, args):
        return f"result-{name}"

    monkeypatch.setattr(agent, "_run_tool_async", echo)

    iter1 = [
        tool_chunk(0, "tc_a", "recall", '{"query":"x"}'),
        tool_chunk(1, "tc_b", "list_memories", "{}"),
    ]
    iter2 = [text_chunk("done")]
    providers([[iter1, iter2]])

    events = asyncio.run(_collect_stream("go"))
    types = [e["type"] for e in events]
    assert types.count("tool_call") == 2
    assert types.count("tool_result") == 2
    done = events[-1]
    tool_msgs = [m for m in done["turn_messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 2
    assert tool_msgs[0]["tool_call_id"] == "tc_a"
    assert tool_msgs[1]["tool_call_id"] == "tc_b"


def test_streaming_same_index_parallel_tools_split(monkeypatch, tmp_system_prompt, providers):
    """Gemini-style: every delta uses index=0 but names are distinct tools."""
    monkeypatch.setattr(config, "AGENT_PARALLEL_TOOL_CALLS", True)

    async def echo(name, args):
        return f"ok-{name}"

    monkeypatch.setattr(agent, "_run_tool_async", echo)

    iter1 = [
        tool_chunk(0, "", "workspace_read", '{"path":"DESIGN.md"}'),
        tool_chunk(0, "", "workspace_grep", '{"path":".","pattern":"def"}'),
        tool_chunk(0, "", "recall", '{"query":"prefs"}'),
    ]
    iter2 = [text_chunk("done")]
    providers([[iter1, iter2]])

    events = asyncio.run(_collect_stream("go"))
    calls = [e for e in events if e["type"] == "tool_call"]
    assert len(calls) == 3
    assert {c["name"] for c in calls} == {"workspace_read", "workspace_grep", "recall"}
    done = events[-1]
    tool_msgs = [m for m in done["turn_messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 3
