"""Agentic-loop invariants — the core design contract.

These tests mock the provider chain and tool execution so the whole agent loop
can be exercised in <100ms each, with no network. They cover:

- Tool-call results flow back into the next LLM call (DESIGN §4.1)
- The summarization-timing invariant (DESIGN §4.1, §6.5)
- Repair call when the model's visible response is empty (DESIGN §4.3)
- Multi-iteration tool loops
- MAX_TOOL_ITERATIONS termination
- Provider-chain fallback on retryable errors (DESIGN §3)
- Streaming: tool-call events + text_chunk + done event ordering
- Streaming repair triggers correctly when the model returns only thinking
  tokens (pinned by test_streaming_repair_triggers_on_thinking_only)
"""
from __future__ import annotations

import asyncio
from contextlib import suppress

import pytest

import agent
from tests.conftest import finish_chunk, make_response, text_chunk, tool_chunk


# ── Helpers ──────────────────────────────────────────────────────────────────

async def _noop_sleep(_):
    """Drop-in for asyncio.sleep to kill backoff time in tests."""
    return None


def _install_fake_tool(monkeypatch, name, impl):
    """Register a fake callable as a tool — overrides the real registry."""
    monkeypatch.setattr(agent, "TOOL_FUNCTIONS", {name: impl})


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("continuation_fails", [False, True])
def test_model_that_started_tool_work_gets_first_chance_to_finish(
    monkeypatch, tmp_system_prompt, providers, streaming, continuation_fails,
):
    tool_runs = []
    _install_fake_tool(monkeypatch, "fake_tool", lambda: tool_runs.append("ran") or "tool evidence")
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)

    def answer(text):
        return [text_chunk(text)] if streaming else make_response(content=text)

    tool_reply = (
        [tool_chunk(0, "lookup", "fake_tool", "{}")] if streaming
        else make_response(tool_calls=[{"id": "lookup", "name": "fake_tool"}])
    )
    continuation = RuntimeError("tool model became unavailable") if continuation_fails else answer("Answer from tool evidence")
    primary_script = [RuntimeError("first step failed")]
    if continuation_fails:
        primary_script.append(answer("Answer from tool evidence"))
    primary_script.append(answer("Answer to the next turn"))
    primary, fallback = providers([
        primary_script,
        [tool_reply, continuation],
    ])

    async def turns():
        if streaming:
            async def finish(question):
                events = [event async for event in agent.run_stream(question, [])]
                return events[-1]["turn_messages"][-1]["content"]

            return await finish("Find it"), await finish("New request")
        first, _, _, _ = await agent.run("Find it", [])
        second, _, _, _ = await agent.run("New request", [])
        return first, second

    assert asyncio.run(turns()) == ("Answer from tool evidence", "Answer to the next turn")
    assert tool_runs == ["ran"]
    assert len(primary.calls) == (3 if continuation_fails else 2)
    assert primary.calls[-1]["messages"][-1]["content"] == "New request"
    assert fallback.calls[-1]["messages"][-1]["content"] == "tool evidence"


@pytest.mark.parametrize("streaming", [False, True])
def test_gemini_replays_its_thought_signature_only_to_its_own_endpoint(
    monkeypatch, tmp_system_prompt, providers, streaming,
):
    from openai.types.chat import ChatCompletion, ChatCompletionChunk

    signature = {"google": {"thought_signature": "fixture-signature"}}
    tool_call = {
        "id": "signed", "type": "function", "function": {"name": "fake_tool", "arguments": "{}"},
        "extra_content": signature,
    }
    if streaming:
        tool_reply = [ChatCompletionChunk.model_validate({
            "id": "test", "object": "chat.completion.chunk", "created": 0, "model": "fixture",
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                         "delta": {"tool_calls": [{"index": 0, **tool_call}]}}],
        })]
        final = [text_chunk("answer")]
    else:
        tool_reply = ChatCompletion.model_validate({
            "id": "test", "object": "chat.completion", "created": 0, "model": "fixture",
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                         "message": {"role": "assistant", "tool_calls": [tool_call]}}],
        })
        final = make_response(content="answer")

    _install_fake_tool(monkeypatch, "fake_tool", lambda: "saved reply")
    source = "gemini-gemma4-26b"
    gemini, other = providers([[tool_reply, RuntimeError("provider failed")], [final]], names=[source, "groq"])
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setitem(agent._clients[0], "model", "gemini-4-hydrogen")

    async def run_turn():
        if streaming:
            events = [event async for event in agent.run_stream("find it", [])]
            return events[-1]["turn_messages"]
        _, _, turn, _ = await agent.run("find it", [])
        return turn

    turn = asyncio.run(run_turn())
    assert turn[-1]["content"] == "answer"
    assert gemini.calls[-1]["messages"][-2]["tool_calls"][0]["extra_content"] == signature
    assert "extra_content" not in other.calls[-1]["messages"][-2]["tool_calls"][0]
    assert other.calls[-1]["messages"][-1]["content"] == "saved reply"
    assert "extra_content" not in turn[1]["tool_calls"][0]


# ── 1. Tool results flow back into next LLM call ─────────────────────────────

def test_tool_results_flow_back_into_next_llm_call(monkeypatch, tmp_system_prompt, providers):
    """Iteration 2's message list must contain the exact tool result from iter 1."""
    _install_fake_tool(monkeypatch, "fake_tool", lambda: "TOOL_RESULT_SENTINEL")
    script = [
        make_response(content="", tool_calls=[{"id": "tc_1", "name": "fake_tool"}]),
        make_response(content="final answer"),
    ]
    p = providers([script])

    response, provider, turn, _ = asyncio.run(agent.run("do it", []))

    assert response == "final answer"
    assert provider == "fake-0"
    # Two provider calls — one per iteration
    assert len(p.calls) == 2
    # Iteration 2's messages must include the tool result
    call2_msgs = p.calls[1]["messages"]
    tool_msgs = [m for m in call2_msgs if m.get("role") == "tool"]
    assert tool_msgs, f"no tool message in call 2: {call2_msgs}"
    assert tool_msgs[0]["content"] == "TOOL_RESULT_SENTINEL"
    # tool_call_id must match the id the model emitted
    assert tool_msgs[0]["tool_call_id"] == "tc_1"


def test_turn_messages_contain_full_tool_trace(monkeypatch, tmp_system_prompt, providers):
    """turn_messages must record user → assistant(tool_calls) → tool → assistant."""
    _install_fake_tool(monkeypatch, "fake_tool", lambda: "result X")
    providers([[
        make_response(content="", tool_calls=[{"id": "tc_1", "name": "fake_tool"}]),
        make_response(content="done"),
    ]])

    _, _, turn, _ = asyncio.run(agent.run("go", []))
    roles = [m["role"] for m in turn]
    assert roles == ["user", "assistant", "tool", "assistant"], roles
    assert turn[1].get("tool_calls"), "intermediate assistant must carry tool_calls"
    assert turn[2]["name"] == "fake_tool"
    assert turn[2]["content"] == "result X"
    assert turn[3]["content"] == "done"


# ── 2. Summarization-timing invariant (DESIGN §4.1) ──────────────────────────

def test_summarization_runs_after_llm_sees_raw_output(monkeypatch, tmp_system_prompt, providers):
    """The CRITICAL invariant from DESIGN §4.1:
    - The model responding to a tool call must see the FULL tool output.
    - Summarization replaces content at turn end (and in later replay), not
      before the next in-turn LLM call.
    """
    raw = "X" * (agent._HISTORY_SUMMARIZE_THRESHOLD + 500)
    _install_fake_tool(monkeypatch, "big_tool", lambda: raw)

    async def _fake_summary(name, args, user_message, content):
        return "<SUMMARY>"
    monkeypatch.setattr(agent, "_summarize_for_history", _fake_summary)

    p = providers([[
        make_response(content="", tool_calls=[{"id": "tc_1", "name": "big_tool"}]),
        make_response(content="final"),
    ]])

    _, _, turn, _ = asyncio.run(agent.run("go", []))

    # At the time of the SECOND LLM call, the tool message must still carry
    # the raw output — the model responding to big_tool needs full data.
    call2_msgs = p.calls[1]["messages"]
    tool_msg_at_call2 = [m for m in call2_msgs if m.get("role") == "tool"][0]
    assert tool_msg_at_call2["content"] == raw, (
        "model responding to the tool must see RAW output, not the summary"
    )

    # After run() returns, turn_messages reflects post-turn-end resolve —
    # the tool message has been replaced with the summary for storage / replay.
    tool_msg_final = [m for m in turn if m.get("role") == "tool"][0]
    assert tool_msg_final["content"] == "<SUMMARY>"


def test_multi_iteration_tools_prior_results_stay_raw_until_turn_end(
    monkeypatch, tmp_system_prompt, providers
):
    """DESIGN §4.1: With tool A then tool B in one user turn, the LLM call that
    runs after B is appended must still see A's full raw output. Summarization
    must not swap A to a history summary mid-turn — only after the final
    no-tools reply (so the model can chain reasoning on all raw tool data).
    """
    raw_a = "A" * (agent._HISTORY_SUMMARIZE_THRESHOLD + 500)

    def _tool_a():
        return raw_a

    monkeypatch.setattr(
        agent,
        "TOOL_FUNCTIONS",
        {"tool_a": _tool_a, "tool_b": lambda: "B_RESULT"},
    )

    async def _instant_hist(name, args, user_message, content):
        """Avoid thread timing — turn-end apply must see task.done() after sleep(0)."""
        return (
            f"[history summary of {name}]\n"
            "This tool response was summarized for context efficiency. Takeaways:\n"
            "COMPACT_A"
        )

    monkeypatch.setattr(agent, "_summarize_for_history", _instant_hist)

    p = providers([[
        make_response(content="", tool_calls=[{"id": "t1", "name": "tool_a"}]),
        make_response(content="", tool_calls=[{"id": "t2", "name": "tool_b"}]),
        make_response(content="done"),
    ]])

    _, _, turn, _ = asyncio.run(agent.run("chain", []))

    assert len(p.calls) == 3
    call3_msgs = p.calls[2]["messages"]
    tool_msgs = [m for m in call3_msgs if m.get("role") == "tool"]
    assert len(tool_msgs) == 2, tool_msgs
    assert tool_msgs[0]["content"] == raw_a, (
        "call after tool_b must still see full tool_a — not summarized mid-turn"
    )
    assert tool_msgs[1]["content"] == "B_RESULT"

    tool_a_row = [m for m in turn if m.get("role") == "tool" and m.get("name") == "tool_a"][0]
    assert tool_a_row["content"].startswith("[history summary of tool_a]")
    assert "COMPACT_A" in tool_a_row["content"]


def test_raw_tool_content_preserved_even_when_summary_wins_race(
    monkeypatch, tmp_system_prompt, providers
):
    """§4.1 ordering guard: `_apply_finished_summaries` MUST run after
    `_call`, never before. That ordering is the only thing preventing the
    summary from overwriting `msg_dict["content"]` before the request
    carrying the raw content is sent to the API.

    Once the request is out, the summarizer finishing is harmless — the
    server already read the message list. So the test specifically probes
    the pre-send window: force the summary to be `done()` the moment iter
    2's LLM call opens, then check the live tool message still holds raw
    content. If a future refactor moves `_apply_finished_summaries` ahead
    of `_call`, or makes the summary task mutate the dict directly, this
    test fails before anyone ships the regression.
    """
    raw = "X" * (agent._HISTORY_SUMMARIZE_THRESHOLD + 500)
    _install_fake_tool(monkeypatch, "big_tool", lambda: raw)

    summary_done = asyncio.Event()

    async def _fast_summary(name, args, user_message, content):
        summary_done.set()
        return "<SUMMARY>"
    monkeypatch.setattr(agent, "_summarize_for_history", _fast_summary)

    p = providers([[
        make_response(content="", tool_calls=[{"id": "tc_1", "name": "big_tool"}]),
        make_response(content="final"),
    ]])

    # Wrap p.create so iter 2 blocks until the summary task is done.
    # The summary genuinely wins the race — task.done() is True before the
    # LLM call returns — yet the invariant must hold.
    orig_create = p.create
    captured_during_call: list[str] = []

    async def racing_create(**kwargs):
        call_idx = len(p.calls)  # 0 before iter-1's record, 1 before iter-2's
        if call_idx == 1:
            await summary_done.wait()
            # Summary task is done; check live state (not the snapshot copy)
            # of the tool message the LLM is about to reason about.
            tool_msg = [m for m in kwargs["messages"] if m.get("role") == "tool"][0]
            captured_during_call.append(tool_msg["content"])
        return await orig_create(**kwargs)

    monkeypatch.setattr(p, "create", racing_create)

    _, _, turn, _ = asyncio.run(agent.run("go", []))

    # The summary finished before iter 2's LLM call returned (we waited on it).
    assert summary_done.is_set()
    # Yet at the moment the LLM was about to respond, the live tool message
    # still held raw content — not the already-computed summary.
    assert captured_during_call == [raw], (
        f"§4.1 invariant violated: summary mutated the tool message before "
        f"the LLM responded to it. content[:60]="
        f"{(captured_during_call or ['<none>'])[0][:60]!r}"
    )
    # Sanity: the _FakeCompletions snapshot (shallow-copied at call entry)
    # agrees — the model's request carried raw content.
    call2_tool = [m for m in p.calls[1]["messages"] if m.get("role") == "tool"][0]
    assert call2_tool["content"] == raw

    # Post-turn: once the LLM has responded, the stored form carries the
    # summary so subsequent turns don't re-send the raw blob.
    tool_msg_final = [m for m in turn if m.get("role") == "tool"][0]
    assert tool_msg_final["content"] == "<SUMMARY>"


def test_history_summarization_is_non_blocking(monkeypatch, tmp_system_prompt, providers):
    """DESIGN §6.5 non-blocking guarantee: a slow summary MUST NOT stall a
    turn. The user gets their response immediately; the unfinished summary
    task is handed back in the `pending_summaries` return value for the
    caller to drain in the background.
    """
    raw = "X" * (agent._HISTORY_SUMMARIZE_THRESHOLD + 500)
    _install_fake_tool(monkeypatch, "big_tool", lambda: raw)

    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_summary(name, args, user_message, content):
        started.set()
        await release.wait()         # blocks until the test explicitly releases
        return f"[history summary of {name}]\nDELAYED_SUMMARY"

    monkeypatch.setattr(agent, "_summarize_for_history", _slow_summary)

    providers([[
        make_response(content="", tool_calls=[{"id": "t", "name": "big_tool"}]),
        make_response(content="done"),
    ]])

    async def _scenario():
        # run() must return BEFORE the summary task completes.
        response, _, turn, pending = await agent.run("go", [])
        assert response == "done"
        assert started.is_set(), "summary task was never scheduled"
        assert len(pending) == 1, f"expected 1 pending summary, got {pending}"
        msg_dict, task = pending[0]
        assert not task.done(), "summary task blocked the turn return"

        # Raw content is still stored pre-finalization.
        tool_msg = [m for m in turn if m.get("role") == "tool"][0]
        assert tool_msg is msg_dict, "pending entry must reference the stored tool message"
        assert tool_msg["content"] == raw, (
            "turn returned with raw content — expected; summary fires in background"
        )

        # Release the summary, drain it, apply (mirrors what main.py does).
        release.set()
        summary = await task
        msg_dict["content"] = summary

        # In-memory patch is visible through the same reference.
        assert tool_msg["content"].startswith("[history summary of big_tool]")
        assert "DELAYED_SUMMARY" in tool_msg["content"]

    asyncio.run(_scenario())


def test_short_tool_output_is_not_summarized(monkeypatch, tmp_system_prompt, providers):
    """Tool outputs below the threshold bypass summarization entirely."""
    _install_fake_tool(monkeypatch, "small_tool", lambda: "short result")

    async def _should_not_run(*a, **kw):
        raise AssertionError("summarizer must not be called for short output")
    monkeypatch.setattr(agent, "_summarize_for_history", _should_not_run)

    providers([[
        make_response(content="", tool_calls=[{"id": "t", "name": "small_tool"}]),
        make_response(content="ok"),
    ]])
    _, _, turn, _ = asyncio.run(agent.run("go", []))
    tool_msg = [m for m in turn if m.get("role") == "tool"][0]
    assert tool_msg["content"] == "short result"


# ── 3. Repair call on empty visible ──────────────────────────────────────────

def test_repair_call_on_empty_visible(monkeypatch, tmp_system_prompt, providers):
    """When model output is only thinking-tags, a non-tool repair call fires."""
    p = providers([[
        make_response(content="<thought>scratch</thought>"),  # visible == ""
        make_response(content="the real answer"),             # repair response
    ]])

    response, _, _, _ = asyncio.run(agent.run("go", []))
    assert response == "the real answer"

    # Second call must have been made with tools disabled (that's the repair
    # contract — DESIGN §4.3).
    assert p.calls[1]["tools"] is None, (
        "repair call must disable tools to prevent recursion"
    )
    # And the repair prompt must have been appended as a user message
    last_user = [m for m in p.calls[1]["messages"] if m["role"] == "user"][-1]
    assert last_user["content"] == agent._REPAIR_USER


def test_repair_does_not_fallback_to_raw_thinking_text(monkeypatch, tmp_system_prompt, providers):
    """If repair output still has only malformed thought text, return placeholder."""
    providers([[
        make_response(content="<thought>scratch</thought>"),
        make_response(content="<thought"),
    ]])
    response, _, _, _ = asyncio.run(agent.run("go", []))
    assert response == "(No visible response from the model.)"


def test_repair_not_triggered_when_visible_text_present(monkeypatch, tmp_system_prompt, providers):
    p = providers([[make_response(content="<thought>scratch</thought>hi there")]])
    response, _, _, _ = asyncio.run(agent.run("go", []))
    assert response == "hi there"
    assert len(p.calls) == 1, "no repair should fire when visible text is present"


def test_non_streaming_thinking_content_stripped_from_turn_messages(
    monkeypatch, tmp_system_prompt, providers
):
    """DESIGN §6.3: the final assistant entry in turn_messages must hold only
    visible text — thinking blocks must be stripped before persistence.
    """
    providers([[make_response(content="<thinking>secret</thinking>hello")]])
    _, _, turn, _ = asyncio.run(agent.run("go", []))

    final_assistant = [m for m in turn if m["role"] == "assistant"][-1]
    assert final_assistant["content"] == "hello", (
        f"turn_messages stored raw thinking content: {final_assistant['content']!r}"
    )
    assert "<thinking>" not in (final_assistant["content"] or ""), (
        "thinking tags must be stripped from stored assistant content (§6.3)"
    )


# ── 4. Multi-iteration tool loop ─────────────────────────────────────────────

def test_multi_iteration_tool_loop(monkeypatch, tmp_system_prompt, providers):
    """Two tool calls across three iterations, final answer propagates."""
    calls_seen = []

    def _tool():
        calls_seen.append(None)
        return f"result {len(calls_seen)}"

    _install_fake_tool(monkeypatch, "t", _tool)
    providers([[
        make_response(content="", tool_calls=[{"id": "a", "name": "t"}]),
        make_response(content="", tool_calls=[{"id": "b", "name": "t"}]),
        make_response(content="done"),
    ]])

    response, _, turn, _ = asyncio.run(agent.run("go", []))
    assert response == "done"
    assert len(calls_seen) == 2
    tool_msgs = [m for m in turn if m.get("role") == "tool"]
    assert [m["content"] for m in tool_msgs] == ["result 1", "result 2"]


# ── 5. Max-iterations termination ────────────────────────────────────────────

def test_max_tool_iterations_terminates(monkeypatch, tmp_system_prompt, providers):
    """A runaway tool-calling model must not hang the loop indefinitely."""
    _install_fake_tool(monkeypatch, "t", lambda: "x")

    # Build a script that always returns a tool call — exceeds MAX_TOOL_ITERATIONS
    script = [
        make_response(content="", tool_calls=[{"id": f"tc_{i}", "name": "t"}])
        for i in range(agent.MAX_TOOL_ITERATIONS + 2)
    ]
    providers([script])

    response, _, _, _ = asyncio.run(agent.run("go", []))
    assert "max tool iterations" in response.lower()


# ── 6. Provider fallback ─────────────────────────────────────────────────────

def test_provider_fallback_on_retryable_error(monkeypatch, tmp_system_prompt, providers):
    """A connection error advances immediately to the next provider."""
    from openai import APIConnectionError
    import httpx

    err = APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))

    providers([
        [err],
        [make_response("ok from B")],
    ], names=["a", "b"])

    response, provider, _, _ = asyncio.run(agent.run("hi", []))
    assert provider == "b"
    assert "ok from B" in response


def test_provider_fallback_skips_rate_limited_provider(monkeypatch, tmp_system_prompt, providers):
    """A quota/rate-limit response advances immediately to the next provider."""
    from openai import RateLimitError
    import httpx

    err = RateLimitError(
        message="quota exceeded",
        response=httpx.Response(429, request=httpx.Request("POST", "https://example.invalid")),
        body={"error": {"message": "quota exceeded"}},
    )
    comps = providers([[err], [make_response("fast fallback")]], names=["a", "b"])

    response, provider, _, _ = asyncio.run(agent.run("hi", []))
    assert provider == "b"
    assert response == "fast fallback"
    assert len(comps[0].calls) == 1


def test_provider_cooldown_skips_known_unavailable_provider(monkeypatch, tmp_system_prompt, providers):
    """A later turn does not re-request a provider still in cooldown."""
    import time

    comps = providers([[make_response("should not run")], [make_response("ready")]], names=["a", "b"])
    agent._provider_cooldowns["a"] = time.monotonic() + 60

    response, provider, _, _ = asyncio.run(agent.run("hi", []))
    assert provider == "b"
    assert response == "ready"
    assert comps[0].calls == []


def test_input_too_large_retries_provider_with_active_turn_context(
    monkeypatch, tmp_system_prompt, providers
):
    """A context rejection gets one quality-preserving compact retry."""
    from openai import APIError
    import httpx

    err = APIError(
        "request too large for tokens per minute",
        request=httpx.Request("POST", "https://example.invalid"),
        body=None,
    )
    monkeypatch.setattr(err, "status_code", 413, raising=False)
    comp = providers([[err, make_response("compacted answer")]], names=["limited"])

    response, provider, _, _ = asyncio.run(
        agent.run(
            "current question",
            [
                {"role": "user", "content": "old question"},
                {"role": "assistant", "content": "old answer"},
            ],
        )
    )
    assert response == "compacted answer"
    assert provider == "limited"
    assert len(comp.calls) == 2
    compacted_messages = comp.calls[1]["messages"]
    assert compacted_messages[0]["role"] == "system"
    assert "old question" not in str(compacted_messages)
    assert compacted_messages[-1]["content"] == "current question"


def test_stream_interrupt_before_output_falls_back(monkeypatch, tmp_system_prompt):
    """A pre-visible stream disconnect skips the provider and retries once."""
    from openai import APIConnectionError
    import httpx

    error = APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))

    class _BrokenStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise error

    class _Completions:
        def __init__(self, streams):
            self.streams = list(streams)
            self.calls = 0

        async def create(self, **kwargs):
            self.calls += 1
            stream = self.streams.pop(0)
            if isinstance(stream, list):
                async def _gen():
                    for item in stream:
                        yield item
                return _gen()
            return stream

    broken = _Completions([_BrokenStream()])
    good = _Completions([[text_chunk("fallback answer")]])
    monkeypatch.setattr(
        agent,
        "_clients",
        [
            {"name": "a", "model": "a", "client": type("C", (), {"chat": type("H", (), {"completions": broken})()})()},
            {"name": "b", "model": "b", "client": type("C", (), {"chat": type("H", (), {"completions": good})()})()},
        ],
    )
    monkeypatch.setattr(agent, "_provider_cooldowns", {})

    async def collect():
        return [event async for event in agent.run_stream("hi", [])]

    events = asyncio.run(collect())
    assert {event.get("stage") for event in events if event["type"] == "status"} >= {"fallback"}
    assert any(event.get("text") == "fallback answer" for event in events)
    assert events[-1]["type"] == "done"
    assert broken.calls == 1
    assert good.calls == 1


@pytest.mark.parametrize("close_reason", ["eof", "reasoning-disconnect"])
def test_stream_without_answer_resumes_tool_results(monkeypatch, tmp_system_prompt, providers, close_reason):
    from types import SimpleNamespace

    import httpx

    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    searched = []

    def lookup(query):
        searched.append(query)
        return "source passage with the answer"

    async def continue_primary(**kwargs):
        if kwargs["messages"][-1]["role"] != "tool":
            async def tool_stream():
                yield tool_chunk(0, "lookup-1", "web_search", '{"query":"source"}')
                yield finish_chunk()
            return tool_stream()

        async def interrupted_stream():
            protocol_frame = text_chunk(None)
            if close_reason == "reasoning-disconnect":
                protocol_frame.choices[0].delta.reasoning_content = "Considering the source."
            yield protocol_frame
            if close_reason == "reasoning-disconnect":
                raise httpx.ReadError("stream stopped before the answer")

        return interrupted_stream()

    primary, fallback = providers([[], [[text_chunk("verified answer")]]], names=["primary", "fallback"])
    monkeypatch.setattr(primary, "create", continue_primary)
    _install_fake_tool(monkeypatch, "web_search", lookup)

    events = asyncio.run(_collect_stream("look it up"))

    assert searched == ["source"]
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == "fallback"
    assert fallback.calls[0]["messages"][-1]["content"] == "source passage with the answer"


def test_all_providers_exhausted_raises_cleanly(monkeypatch, tmp_system_prompt, providers):
    """When every provider in the chain fails retryably, run() surfaces a
    RuntimeError. main.py converts this to HTTP 500 for the client.
    """
    monkeypatch.setattr(agent.asyncio, "sleep", _noop_sleep)
    from openai import APIConnectionError
    import httpx

    err = APIConnectionError(request=httpx.Request("POST", "https://x"))
    providers([[err, err, err], [err, err, err], [err, err, err]],
              names=["a", "b", "c"])

    with pytest.raises(RuntimeError, match="providers exhausted"):
        asyncio.run(agent.run("hi", []))


def test_tool_exception_returned_as_error_string(monkeypatch, tmp_system_prompt, providers):
    """A tool that raises must not crash the loop — the error becomes the tool
    message content so the model can react or report it. §5 contract.
    """
    def _explode(**kwargs):
        raise ValueError("database offline")
    _install_fake_tool(monkeypatch, "flaky", _explode)

    p = providers([[
        make_response(content="", tool_calls=[{"id": "t", "name": "flaky"}]),
        make_response(content="tool broke, reporting back"),
    ]])

    response, _, turn, _ = asyncio.run(agent.run("go", []))
    assert response == "tool broke, reporting back"

    # Iteration 2 must have seen the error string in the tool message
    call2_msgs = p.calls[1]["messages"]
    tool_msg = [m for m in call2_msgs if m.get("role") == "tool"][0]
    assert "Error in flaky" in tool_msg["content"]
    assert "database offline" in tool_msg["content"]


def test_unknown_tool_name_returns_error_string(monkeypatch, tmp_system_prompt, providers):
    """Model hallucinating a nonexistent tool name is a recoverable event."""
    monkeypatch.setattr(agent, "TOOL_FUNCTIONS", {})  # no tools registered

    providers([[
        make_response(content="", tool_calls=[{"id": "t", "name": "made_up_tool"}]),
        make_response(content="done"),
    ]])

    response, _, turn, _ = asyncio.run(agent.run("go", []))
    assert response == "done"
    tool_msg = [m for m in turn if m.get("role") == "tool"][0]
    assert "Unknown tool" in tool_msg["content"]
    assert "made_up_tool" in tool_msg["content"]


def test_api_error_skips_provider_immediately(monkeypatch, tmp_system_prompt, providers):
    """A non-retryable APIError should skip to the next provider without retrying."""
    monkeypatch.setattr(agent.asyncio, "sleep", _noop_sleep)
    from openai import APIError
    import httpx

    err = APIError("boom", request=httpx.Request("POST", "https://x"), body=None)

    comp_a, comp_b = providers([
        [err],                            # one APIError is enough to skip
        [make_response("ok from B")],
    ], names=["a", "b"])

    _, provider, _, _ = asyncio.run(agent.run("hi", []))
    assert provider == "b"
    # Provider A should have been called exactly once (no retries on APIError)
    assert len(comp_a.calls) == 1, f"expected 1 call on A, got {len(comp_a.calls)}"


# ── 7. Streaming ─────────────────────────────────────────────────────────────

async def _collect_stream(user_msg, history=None):
    events = []
    async for ev in agent.run_stream(user_msg, history or []):
        events.append(ev)
    return events


def _native_reasoning_chunk(field, text):
    chunk = text_chunk(None)
    setattr(chunk.choices[0].delta, field, text)
    return chunk


@pytest.mark.parametrize("has_fallback", [False, True], ids=["exhausted", "remaining-fallback"])
def test_startup_hedge_times_out_hidden_primary_after_backup_fails(
    monkeypatch, tmp_system_prompt, providers, has_fallback,
):
    from unittest.mock import AsyncMock, Mock

    import httpx

    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "responsive")
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 2)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 4)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_VISIBLE_TIMEOUT_S", 5, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_STRONGER_FIRST_VISIBLE_TIMEOUT_S", 0, raising=False)

    names = ["gemini-gemma4-26b", "groq"]
    scripts = [[], []]
    if has_fallback:
        names.append("cerebras")
        scripts.append([[text_chunk("Remaining fallback answer.")]])
    primary, backup, *remaining = providers(scripts, names=names)
    dispatch = Mock(side_effect=AssertionError("unexpected tool dispatch"))
    monkeypatch.setattr(agent, "_iter_tool_results", dispatch)
    hidden = "Private reasoning from stalled primary."
    primary_requests = []

    class TrackedStream:
        def __init__(self, body):
            self.body = body
            self.closed = False

        def __aiter__(self):
            return self.body

        async def close(self):
            await self.body.aclose()
            self.closed = True

    async def collect():
        now = 0.0
        backup_failed = asyncio.Event()

        async def primary_body():
            nonlocal now
            now = 1.0
            yield _native_reasoning_chunk("reasoning_content", hidden)
            now = 2.0
            await asyncio.Future()

        async def backup_body():
            yield tool_chunk(0, "metadata-only", "", "")
            backup_failed.set()
            raise httpx.RemoteProtocolError("backup disconnected")

        primary_stream = TrackedStream(primary_body())
        backup_stream = TrackedStream(backup_body())

        async def open_primary(**kwargs):
            primary_requests.append(kwargs["messages"].copy())
            return primary_stream

        monkeypatch.setattr(primary, "create", AsyncMock(side_effect=open_primary))
        monkeypatch.setattr(backup, "create", AsyncMock(return_value=backup_stream))

        async def run_until(predicate, failure):
            # All reads are simulated. Give ready callbacks a bounded number of turns.
            for _ in range(100):
                if predicate():
                    return
                await asyncio.sleep(0)
            pytest.fail(failure)

        with monkeypatch.context() as clock:
            clock.setattr(asyncio.get_running_loop(), "time", lambda: now)
            turn = asyncio.create_task(_collect_stream("hi"))
            try:
                await run_until(backup_failed.is_set, "The hedge backup did not fail as scripted.")
                # The limit is 5 seconds after reasoning at t=1, so t=5.5 is still eligible.
                now = 5.5
                for _ in range(20):
                    await asyncio.sleep(0)
                assert not turn.done()
                assert not primary_stream.closed

                now = 6.5
                await run_until(turn.done, "Primary stayed blocked after its first-visible deadline.")
                events = turn.result()
            finally:
                if not turn.done():
                    turn.cancel()
                    with suppress(asyncio.CancelledError):
                        await turn

        primary.create.assert_awaited_once()
        backup.create.assert_awaited_once()
        assert primary_stream.closed
        assert backup_stream.closed
        return events

    events = asyncio.run(collect())
    dispatch.assert_not_called()
    assert hidden not in repr(events)
    assert not any(event["type"] in {"tool_call", "tool_result"} for event in events)
    text = [event["text"] for event in events if event["type"] == "text_chunk"]
    if has_fallback:
        assert events[-1]["type"] == "done"
        assert events[-1]["provider"] == "cerebras"
        assert text == ["Remaining fallback answer."]
        (call,) = remaining[0].calls
        assert call["messages"] == primary_requests[0]
    else:
        assert events[-1]["type"] == "error"
        assert "Gemma 26B timed out" in events[-1]["detail"]
        assert "Groq lost its connection" in events[-1]["detail"]
        assert text == []


def test_streaming_emits_text_chunks_and_done(monkeypatch, tmp_system_prompt, providers):
    providers([[[text_chunk("hello "), text_chunk("world")]]])
    events = asyncio.run(_collect_stream("hi"))
    types = [e["type"] for e in events]
    assert types[-1] == "done"
    text = "".join(e["text"] for e in events if e["type"] == "text_chunk")
    assert text == "hello world"


def test_streaming_reports_provider_wait(monkeypatch, tmp_system_prompt, providers):
    providers([[]])

    async def delayed_open(entry, _kwargs):
        await asyncio.sleep(0.02)

        async def stream():
            yield text_chunk("ready")

        return agent._ProviderStream(stream(), entry["name"], None)

    monkeypatch.setattr(agent, "_open_provider_stream", delayed_open)
    monkeypatch.setattr(agent.config, "PROVIDER_WAIT_STATUS_INTERVAL_S", 0.005, raising=False)

    events = asyncio.run(_collect_stream("hi"))
    waiting = [e for e in events if e.get("type") == "status" and e.get("stage") == "waiting"]
    assert waiting
    assert waiting[0]["elapsed_ms"] >= 0
    assert events[-1]["type"] == "done"


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_streaming_native_reasoning_progress_repeats_until_visible_answer(
    monkeypatch, tmp_system_prompt, providers, field,
):
    interval = 0.01
    monkeypatch.setattr(agent.config, "PROVIDER_WAIT_STATUS_INTERVAL_S", interval)
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    provider = providers([[]])

    async def collect():
        release_answer = asyncio.Event()

        async def stream():
            yield _native_reasoning_chunk(field, "private reasoning before answer")
            # Release on observed progress, with a deadline so missing updates fail below.
            with suppress(TimeoutError):
                await asyncio.wait_for(release_answer.wait(), timeout=1)
            yield text_chunk("Visible ")
            yield _native_reasoning_chunk(field, "private reasoning after answer starts")
            # Keep the stream open across several update intervals after visible text.
            await asyncio.sleep(5 * interval)
            yield text_chunk("answer.")

        async def create(**kwargs):
            return stream()

        monkeypatch.setattr(provider, "create", create)
        events = []
        pulse_times = []
        async for event in agent.run_stream("hi", []):
            events.append(event)
            if event["type"] == "status" and event.get("stage") == "reasoning":
                pulse_times.append(asyncio.get_running_loop().time())
                if len(pulse_times) == 3:
                    release_answer.set()
        return events, pulse_times

    events, pulse_times = asyncio.run(collect())
    visible = [i for i, event in enumerate(events) if event["type"] == "text_chunk"]
    reasoning = [
        i for i, event in enumerate(events)
        if event["type"] == "status" and event.get("stage") == "reasoning"
    ]
    assert "".join(events[i]["text"] for i in visible) == "Visible answer."
    assert events[-1]["type"] == "done"
    assert "private reasoning" not in repr(events)
    assert len(reasoning) >= 3, events
    assert reasoning[-1] < visible[0], events
    assert pulse_times[2] - pulse_times[0] >= interval
    for i in reasoning:
        if "elapsed_ms" in events[i]:
            elapsed_ms = events[i]["elapsed_ms"]
            assert type(elapsed_ms) is int and elapsed_ms >= 0


def test_streaming_native_reasoning_read_timeout_still_falls_back(
    monkeypatch, tmp_system_prompt, providers,
):
    import httpx

    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0)
    primary, fallback = providers(
        [[], [[text_chunk("Fallback answer.")]]], names=["primary", "fallback"],
    )
    hidden = "private reasoning from timed-out provider"

    async def interrupted_stream():
        yield _native_reasoning_chunk("reasoning_content", hidden)
        raise httpx.ReadTimeout("response body went idle before visible output")

    async def create(**kwargs):
        return interrupted_stream()

    monkeypatch.setattr(primary, "create", create)
    events = asyncio.run(_collect_stream("hi"))

    assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Fallback answer."]
    assert events[-1]["type"] == "done"
    assert events[-1]["provider"] == "fallback"
    assert len(fallback.calls) == 1
    assert hidden not in repr(fallback.calls[0]["messages"])
    assert hidden not in repr(events)
    fallback_index = next(
        i for i, event in enumerate(events)
        if event["type"] == "status" and event.get("stage") == "fallback"
    )
    visible_index = next(i for i, event in enumerate(events) if event["type"] == "text_chunk")
    assert fallback_index < visible_index
    assert any(
        event["type"] == "status" and event.get("stage") == "reasoning"
        for event in events[:fallback_index]
    ), events


def test_streaming_strips_thinking_tags_from_visible_text(monkeypatch, tmp_system_prompt, providers):
    chunks = [text_chunk("<thought>scratch</thought>"), text_chunk("visible")]
    providers([[chunks]])
    events = asyncio.run(_collect_stream("hi"))
    text = "".join(e["text"] for e in events if e["type"] == "text_chunk")
    assert "scratch" not in text
    assert text.endswith("visible"), text


def test_streaming_tool_call_event_fires_and_result_feeds_next_iter(
    monkeypatch, tmp_system_prompt, providers
):
    """Streaming: tool_call + tool_result events appear and result flows into
    iteration 2's messages."""
    _install_fake_tool(monkeypatch, "fake_tool", lambda: "STREAMED_RESULT")

    iter1 = [tool_chunk(index=0, id="tc_1", name="fake_tool", arguments="{}")]
    iter2 = [text_chunk("after tool")]

    p = providers([[iter1, iter2]])

    events = asyncio.run(_collect_stream("go"))
    types = [e["type"] for e in events]
    assert "tool_call" in types
    assert "tool_result" in types
    # Iteration 2's messages should include the tool result
    call2_msgs = p.calls[1]["messages"]
    tool_msgs = [m for m in call2_msgs if m.get("role") == "tool"]
    assert tool_msgs[0]["content"] == "STREAMED_RESULT"

    # done event ends the stream
    assert types[-1] == "done"
    done = events[-1]
    roles = [m["role"] for m in done["turn_messages"]]
    assert roles == ["user", "assistant", "tool", "assistant"]


# ── 8. Repair path (DESIGN §4.3) ────────────────────────────────────────────

def test_non_streaming_repair_scaffold_not_in_turn_messages(
    monkeypatch, tmp_system_prompt, providers
):
    """Non-streaming repair must mirror streaming: scaffold stays out of history."""
    providers([[
        make_response("<thinking>hidden</thinking>"),
        make_response("real answer"),
    ]])

    final, _, turn, _ = asyncio.run(agent.run("go", []))

    assert final == "real answer"
    user_contents = [m.get("content", "") for m in turn if m["role"] == "user"]
    assert agent._REPAIR_USER not in user_contents, (
        f"repair scaffold leaked into history: {turn}"
    )
    assistants = [m for m in turn if m["role"] == "assistant"]
    assert len(assistants) == 1, f"expected one assistant message, got {assistants}"
    assert (assistants[0].get("content") or "").strip() == "real answer"


def test_streaming_repair_triggers_on_thinking_only(monkeypatch, tmp_system_prompt, providers):
    """A stream consisting entirely of <thinking>...</thinking> produces zero
    visible content. The repair pass must fire, its output replaces the
    empty-visible assistant, and the scaffold (`_REPAIR_USER` user message +
    the empty-visible assistant placeholder) must NOT land in history.
    """
    iter1 = [text_chunk("<thinking>hidden</thinking>")]
    providers([[
        iter1,
        make_response("real answer"),     # repair call (non-streaming)
    ]])
    events = asyncio.run(_collect_stream("go"))
    done = next(e for e in events if e["type"] == "done")

    # (a) final assistant carries the repaired visible answer.
    final_assistant = [m for m in done["turn_messages"] if m["role"] == "assistant"][-1]
    assert (final_assistant.get("content") or "").strip() == "real answer", (
        f"final assistant is not the repaired text: {final_assistant}"
    )

    # (b) the repair scaffold must not land in history.
    user_contents = [m.get("content", "") for m in done["turn_messages"] if m["role"] == "user"]
    assert agent._REPAIR_USER not in user_contents, (
        f"repair scaffold leaked into history: {done['turn_messages']}"
    )
    # And: no assistant message with empty/thinking-only content should remain.
    assistants = [m for m in done["turn_messages"] if m["role"] == "assistant"]
    assert len(assistants) == 1, (
        f"expected exactly one assistant in turn_messages, got {len(assistants)}: "
        f"{assistants}"
    )



def test_streaming_tool_call_name_not_duplicated_across_chunks(
    monkeypatch, tmp_system_prompt, providers
):
    """Gemini/OpenAI stream deltas may repeat the same function name across chunks.
    We should not concatenate duplicates into names like web_searchweb_search.
    """
    _install_fake_tool(monkeypatch, "web_search", lambda query=None, max_results=5: "ok")

    iter1 = [
        tool_chunk(index=0, id="tc_1", name="web_search", arguments=""),
        tool_chunk(index=0, id="tc_1", name="web_search", arguments='{"query":"x"}'),
    ]
    iter2 = [text_chunk("done")]

    p = providers([[iter1, iter2]])

    events = asyncio.run(_collect_stream("go"))
    assert events[-1]["type"] == "done"

    # Second provider call receives the tool message from round 1.
    call2_msgs = p.calls[1]["messages"]
    tool_msgs = [m for m in call2_msgs if m.get("role") == "tool"]
    assert tool_msgs, f"expected tool message in 2nd call, got {call2_msgs}"
    assert tool_msgs[0]["name"] == "web_search"
    assert "Unknown tool" not in tool_msgs[0]["content"]


def test_streaming_thinking_done_event_emitted_on_block_close(monkeypatch, tmp_system_prompt, providers):
    """Closing an inline block clears its count and reports finishing during the gap."""
    monkeypatch.setattr(agent.config, "PROVIDER_WAIT_STATUS_INTERVAL_S", 0.01)
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    provider = providers([[]])

    async def collect():
        release_answer = asyncio.Event()

        async def stream():
            yield text_chunk("<thinking>some thought")
            yield text_chunk("</thinking>")
            with suppress(TimeoutError):
                await asyncio.wait_for(release_answer.wait(), timeout=1)
            yield text_chunk("visible answer")

        async def create(**kwargs):
            return stream()

        monkeypatch.setattr(provider, "create", create)
        events = []
        answering_updates = 0
        async for event in agent.run_stream("hi", []):
            events.append(event)
            if event["type"] == "status" and event.get("stage") == "answering":
                answering_updates += 1
                if answering_updates == 2:
                    release_answer.set()
        return events

    events = asyncio.run(collect())
    types = [event["type"] for event in events]
    assert types.index("thinking_done") < types.index("text_chunk"), events
    assert "".join(event["text"] for event in events if event["type"] == "text_chunk") == "visible answer"
    assert "some thought" not in repr(events)
    assert sum(
        event["type"] == "status" and event.get("stage") == "answering"
        for event in events[types.index("thinking_done") + 1:types.index("text_chunk")]
    ) >= 2, events


def test_streaming_thinking_done_not_emitted_without_thinking_block(monkeypatch, tmp_system_prompt, providers):
    """thinking_done must NOT fire on a plain-text response — no false positives."""
    providers([[[text_chunk("plain answer")]]])
    events = asyncio.run(_collect_stream("hi"))
    types = [e["type"] for e in events]
    assert "thinking_done" not in types, f"spurious thinking_done: {types}"


def test_streaming_tool_call_arguments_accumulate_across_chunks(
    monkeypatch, tmp_system_prompt, providers
):
    """Arguments may stream in fragments; they must be concatenated in order.

    Regression: a prior suffix-only dedup path accidentally dropped argument
    fragments, producing `{}` and triggering extra malformed tool rounds.
    """
    seen_args = {}

    def _fake_web_search(**kwargs):
        seen_args.update(kwargs)
        return "ok"

    _install_fake_tool(monkeypatch, "web_search", _fake_web_search)

    iter1 = [
        tool_chunk(index=0, id="tc_1", name="web_search", arguments='{"query":"'),
        tool_chunk(index=0, id="tc_1", name="web_search", arguments='x","max_results":3}'),
    ]
    iter2 = [text_chunk("done")]

    providers([[iter1, iter2]])
    events = asyncio.run(_collect_stream("go"))
    assert events[-1]["type"] == "done"
    assert seen_args == {"query": "x", "max_results": 3}
