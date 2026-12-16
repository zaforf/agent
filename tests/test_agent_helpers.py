"""Fast unit tests for agent.py module-level helpers."""
from __future__ import annotations

import asyncio
import types
from pathlib import Path

import pytest

import agent
import summarizer
from tests.conftest import make_response


# ── _visible_after_think ─────────────────────────────────────────────────────

@pytest.mark.parametrize("tag", ["thought", "think", "thinking", "redacted_reasoning", "redacted_thinking"])
def test_visible_after_think_strips_each_variant(tag):
    s = f"<{tag}>scratch</{tag}>\nHello"
    assert agent._visible_after_think(s) == "Hello"


def test_visible_after_think_strips_multiple_blocks():
    s = "<thought>a</thought>x<thinking>b</thinking>y"
    assert agent._visible_after_think(s) == "xy"


def test_visible_after_think_empty_when_only_block():
    assert agent._visible_after_think("<thought>only</thought>") == ""


def test_visible_after_think_noop_on_plain_text():
    assert agent._visible_after_think("Hi there.") == "Hi there."


def test_visible_after_think_handles_none():
    assert agent._visible_after_think(None) == ""


def test_visible_after_think_strips_unclosed_opening_tag_tail():
    # Malformed generation can end with an unclosed opening reasoning tag.
    assert agent._visible_after_think("ok <thought") == "ok"


# Note: unclosed `<thought>` blocks are intentionally NOT pinned here. An
# unclosed tag is a model malfunction; the repair pass in the agent loop
# (see `test_repair_call_on_empty_visible`) is the actual recovery mechanism,
# so we don't make guarantees about what `_visible_after_think` returns in
# that case.


# ── _sanitize_history / _sanitize_message ────────────────────────────────────

def test_sanitize_drops_unknown_role():
    out = agent._sanitize_history([{"role": "function", "content": "x"}])
    assert out == []


def test_sanitize_keeps_tool_calls_shape():
    h = [{
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "a", "type": "function",
             "function": {"name": "recall", "arguments": "{}"}},
        ],
    }]
    out = agent._sanitize_history(h)
    assert out[0]["tool_calls"][0]["id"] == "a"
    assert out[0]["tool_calls"][0]["function"]["name"] == "recall"
    assert out[0]["tool_calls"][0]["function"]["arguments"] == "{}"
    # null content is preserved via absence (content key is conditionally set)
    assert "content" not in out[0] or out[0].get("content") is None


def test_sanitize_preserves_tool_message_name_and_id():
    h = [{"role": "tool", "name": "recall", "tool_call_id": "tc_1", "content": "res"}]
    out = agent._sanitize_history(h)
    assert out == [{"role": "tool", "name": "recall",
                    "tool_call_id": "tc_1", "content": "res"}]


def test_sanitize_tolerates_malformed_tool_call_entries():
    h = [{"role": "assistant", "tool_calls": ["nope", None, {"id": "x"}]}]
    out = agent._sanitize_history(h)
    tcs = out[0]["tool_calls"]
    # Only the dict-shaped entry should survive (gets filled with defaults)
    assert tcs == [{"id": "x", "type": "function",
                    "function": {"name": "", "arguments": ""}}]


# ── _extract_calls ───────────────────────────────────────────────────────────

def _msg_with_tc(name, args_json):
    fn = types.SimpleNamespace(name=name, arguments=args_json)
    tc = types.SimpleNamespace(function=fn, id="tc_1", type="function")
    return types.SimpleNamespace(tool_calls=[tc], content="")


def test_extract_calls_parses_valid_json():
    msg = _msg_with_tc("recall", '{"query": "zafir"}')
    assert agent._extract_calls(msg) == [{"name": "recall", "args": {"query": "zafir"}}]


def test_extract_calls_tolerates_bad_json():
    msg = _msg_with_tc("recall", "not json")
    assert agent._extract_calls(msg) == [{"name": "recall", "args": {}}]


def test_extract_calls_empty_when_no_tool_calls():
    msg = types.SimpleNamespace(content="hi", tool_calls=None)
    assert agent._extract_calls(msg) == []


# ── _build_system_prompt ─────────────────────────────────────────────────────

def test_build_system_prompt_includes_seeded_prompt_and_tool_guidance(tmp_system_prompt):
    prompt = agent._build_system_prompt()
    assert "Test system prompt" in prompt
    assert "workspace_search_replace" in prompt
    assert "Do not repeat identical failing calls" in prompt


def test_repo_system_prompt_covers_math_and_tool_discipline():
    """Shipped system prompt covers math delimiters and tool payload discipline."""
    root = Path(__file__).resolve().parent.parent
    text = (root / "data" / "system_prompt.md").read_text()
    assert "Never use `$` or `$$` for math" in text
    assert "\\(...\\)" in text
    assert "\\[...\\]" in text
    assert "Ask one focused clarifying question" in text
    assert "Do not interrogate the user before routine work" in text


def test_build_system_prompt_telegram_channel_adds_plain_text_rules(tmp_system_prompt):
    prompt = agent._build_system_prompt(output_channel="telegram")
    assert "Test system prompt" in prompt
    assert "Output (Telegram)" in prompt
    assert "no Markdown emphasis" in prompt
    assert "no double-asterisk bold" in prompt


def test_build_system_prompt_forbids_xml_tool_format(tmp_system_prompt):
    prompt = agent._build_system_prompt()
    # The generated tool docs section tells the model to use native tool_calls
    # only (not XML / fenced code).
    assert "tool_calls" in prompt


def test_compact_messages_keeps_memory_and_active_turn():
    messages = [
        {"role": "system", "content": "full system"},
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "[Memory — these may help]\n- prefers depth"},
        {"role": "user", "content": "new question"},
        {"role": "assistant", "content": "tool call"},
        {"role": "tool", "content": "tool result"},
    ]
    compacted = agent._compact_messages(messages)
    assert compacted[0]["role"] == "system"
    assert "old answer" not in str(compacted)
    assert "prefers depth" in str(compacted)
    assert compacted[-1]["content"] == "tool result"


@pytest.mark.parametrize("output_channel", ["default", "telegram"])
def test_repair_call_context_retry_keeps_original_request_and_evidence(providers, output_channel):
    import httpx
    from openai import APIStatusError

    error = APIStatusError(
        "context length exceeded",
        response=httpx.Response(413, request=httpx.Request("POST", "https://example.invalid")),
        body=None,
    )
    response = make_response("Repaired answer")
    provider = providers([[error, response]])
    active_turn = [
        agent._memories_user_block(["Prefers metric units"]),
        {"role": "user", "content": [
            {"type": "text", "text": "Compare the attached image with the catalog entry."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "lookup", "type": "function",
             "function": {"name": "fetch_url", "arguments": "{}"}},
        ]},
        {"role": "tool", "name": "fetch_url", "tool_call_id": "lookup",
         "content": "Raw catalog evidence\n" * 500},
        {"role": "assistant", "content": "<thinking>Compare dimensions.</thinking>"},
        {"role": "user", "content": agent._REPAIR_USER},
    ]
    messages = [
        {"role": "system", "content": agent._build_system_prompt(output_channel=output_channel)},
        {"role": "user", "content": "Old question"},
        {"role": "assistant", "content": "Old answer"},
        *active_turn,
    ]

    assert asyncio.run(agent._call(messages, use_tools=False)) == (response, provider.name)

    assert len(provider.calls) == 2
    retry = provider.calls[1]
    assert retry["tools"] is None
    assert retry["messages"][0]["role"] == "system"
    assert ("## Output (Telegram)" in retry["messages"][0]["content"]) == (output_channel == "telegram")
    assert retry["messages"][1:] == active_turn


def test_request_profile_is_conservative(monkeypatch):
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "quality")
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_ROUTING_ENABLED", True)
    assert agent._request_profile([{"role": "user", "content": "Teach me why this works"}]) == "deep"
    assert agent._request_profile([{"role": "user", "content": "Find where retries are implemented"}]) == "fast"
    assert agent._request_profile([{"role": "user", "content": "Help me with this"}]) == "default"


def test_fast_profile_prioritizes_fast_providers(monkeypatch):
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "quality")
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_ROUTING_ENABLED", True)
    entries = [
        {"name": "gemini-gemma4-31b"},
        {"name": "gemini-gemma4-26b"},
        {"name": "cerebras"},
        {"name": "groq"},
    ]
    monkeypatch.setattr(agent, "_clients", entries)
    profile, ordered = agent._ordered_clients([{"role": "user", "content": "current weather"}])
    assert profile == "fast"
    assert [entry["name"] for entry in ordered] == [
        "groq", "gemini-gemma4-26b", "cerebras", "gemini-gemma4-31b"
    ]


def test_responsive_mode_uses_fixed_26b_first_order(monkeypatch):
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "responsive")
    entries = [
        {"name": "gemini-gemma4-31b"},
        {"name": "gemini-gemma4-26b"},
        {"name": "cerebras"},
        {"name": "groq"},
    ]
    monkeypatch.setattr(agent, "_clients", entries)

    profile, ordered = agent._ordered_clients(
        [{"role": "user", "content": "Please prove this carefully."}]
    )

    assert profile == "responsive"
    assert [entry["name"] for entry in ordered] == [
        "gemini-gemma4-26b", "groq", "gemini-gemma4-31b", "cerebras"
    ]


@pytest.mark.parametrize("mode", ["responsive", "quality"])
def test_opt_in_gemini_model_starts_the_turn_with_existing_fallbacks(monkeypatch, mode):
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", mode)
    monkeypatch.setattr(agent, "_clients", [
        {"name": "gemini-gemma4-31b"},
        {"name": "gemini-gemma4-26b"},
        {"name": "cerebras"},
        {"name": "groq"},
        {"name": "gemini-chat", "model": "gemini-4-hydrogen"},
    ])

    _, ordered = agent._ordered_clients([{"role": "user", "content": "Find the current docs"}])
    names = [entry["name"] for entry in ordered]
    assert names[0] == "gemini-chat"
    assert set(names[1:]) == {"gemini-gemma4-31b", "gemini-gemma4-26b", "cerebras", "groq"}


@pytest.mark.parametrize(
    "mode, message, expected_profile, expected_fallbacks",
    [
        (
            "responsive", "Teach me why this works", "responsive",
            ["gemini-gemma4-26b", "groq", "gemini-chat-fallback", "gemini-gemma4-31b", "cerebras"],
        ),
        (
            "quality", "current weather", "fast",
            ["groq", "gemini-chat-fallback", "gemini-gemma4-26b", "cerebras", "gemini-gemma4-31b"],
        ),
        (
            "quality", "Teach me why this works", "deep",
            ["gemini-gemma4-31b", "gemini-gemma4-26b", "cerebras", "groq", "gemini-chat-fallback"],
        ),
    ],
    ids=["responsive", "quality-fast", "quality-conservative"],
)
def test_configured_gemini_chat_fallback_order(monkeypatch, mode, message, expected_profile, expected_fallbacks):
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", mode)
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_ROUTING_ENABLED", True)
    monkeypatch.setattr(agent, "_clients", [
        {"name": "gemini-chat"},
        {"name": "gemini-gemma4-31b"},
        {"name": "gemini-gemma4-26b"},
        {"name": "cerebras"},
        {"name": "groq"},
        {"name": "gemini-chat-fallback"},
    ])

    profile, ordered = agent._ordered_clients([{"role": "user", "content": message}])

    assert profile == expected_profile
    assert [entry["name"] for entry in ordered] == ["gemini-chat", *expected_fallbacks]


def test_memory_tool_timeout_returns_model_visible_error(monkeypatch):
    import time

    def slow_recall(**kwargs):
        time.sleep(0.1)
        return "late result"

    monkeypatch.setattr(agent.config, "MEMORY_TOOL_TIMEOUT_S", 0.01)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "recall", slow_recall)
    result = asyncio.run(agent._run_tool_async("recall", {"query": "x"}))
    assert "timed out" in result


# ── _summarize_for_history fall-throughs (DESIGN §6.5) ───────────────────────

def _patch_summarize_gemma(monkeypatch, response_or_exc):
    """Replace agent.summarize_gemma (the Gemma 26B summarizer) with a stub.

    _summarize_for_history calls this via asyncio.to_thread — the stub is sync
    by design, matching the real signature.
    """
    def _fake(system_instruction, user_prompt, max_output_tokens=8192):
        if isinstance(response_or_exc, Exception):
            raise response_or_exc
        return response_or_exc
    monkeypatch.setattr(agent, "summarize_gemma", _fake)


def test_summarize_for_history_returns_labelled_summary_on_success(monkeypatch):
    raw = "Z" * (agent._HISTORY_SUMMARIZE_THRESHOLD * 2)
    _patch_summarize_gemma(monkeypatch, "compact summary")

    result = asyncio.run(
        agent._summarize_for_history("recall", {}, "user msg", raw)
    )
    assert result.startswith("[history summary of recall]")
    assert "Takeaways:" in result
    assert "compact summary" in result
    assert len(result) < len(raw)


def test_summarize_for_history_truncates_when_llm_raises(monkeypatch):
    """If the Gemma 26B summarizer fails, fall back to truncating raw to
    _HISTORY_SUMMARIZE_THRESHOLD chars (DESIGN §6.5).
    """
    raw = "X" * (agent._HISTORY_SUMMARIZE_THRESHOLD * 2)
    _patch_summarize_gemma(monkeypatch, RuntimeError("summarizer unavailable"))

    result = asyncio.run(
        agent._summarize_for_history("recall", {}, "user msg", raw)
    )
    assert result == raw[: agent._HISTORY_SUMMARIZE_THRESHOLD]
    assert len(result) == agent._HISTORY_SUMMARIZE_THRESHOLD


def test_summarize_for_history_truncates_when_summary_is_empty(monkeypatch):
    """A summarizer reply that is entirely thinking-tags has zero visible
    content after stripping — treat as failure, fall back to truncation.
    """
    raw = "Y" * (agent._HISTORY_SUMMARIZE_THRESHOLD * 2)
    _patch_summarize_gemma(monkeypatch, "<thought>only thinking, no answer</thought>")

    result = asyncio.run(
        agent._summarize_for_history("recall", {}, "user msg", raw)
    )
    assert result == raw[: agent._HISTORY_SUMMARIZE_THRESHOLD]


def test_summarize_for_history_preserves_fetch_url_pagination_note(monkeypatch):
    """fetch_url's pagination footer must survive summarization — the agent
    needs `offset=…` to know the next page exists.
    """
    raw = (
        "long body " * 2000
        + "\n\n[… 5,000 more chars — call fetch_url with offset=8000 to continue]"
    )
    _patch_summarize_gemma(monkeypatch, "page 1 summary")

    result = asyncio.run(
        agent._summarize_for_history("fetch_url", {"url": "x"}, "user", raw)
    )
    assert "page 1 summary" in result
    assert "offset=8000" in result, f"pagination note dropped: {result!r}"


def test_history_summary_failure_preserves_fetch_url_pagination_note(monkeypatch):
    note = "[… 5,000 more chars — call fetch_url with offset=8000 to continue]"
    raw = "body " * 2_000 + "\n\n" + note
    _patch_summarize_gemma(monkeypatch, RuntimeError("summarizer unavailable"))

    result = asyncio.run(agent._summarize_for_history("fetch_url", {"evidence": True}, "find it", raw))

    assert result.endswith("\n\n" + note)
    assert len(result) <= agent._HISTORY_SUMMARIZE_THRESHOLD


def test_summarize_for_history_does_not_add_pagination_to_other_tools(monkeypatch):
    """Pagination preservation is fetch_url-specific — the gate is the tool
    name, not the regex (other tools may legitimately mention offset numbers).
    """
    raw = "x" * 100 + "[… more — call fetch_url with offset=8000 to continue]"
    _patch_summarize_gemma(monkeypatch, "other tool summary")

    result = asyncio.run(
        agent._summarize_for_history("recall", {}, "user", raw)
    )
    assert "offset=8000" not in result


def test_summarize_for_history_uses_gemma_26b(monkeypatch):
    """§11.4 resolution: history summaries go through the dedicated 26B
    summarizer, NOT the primary provider chain. Assert summarize_gemma gets
    called and that _call is never touched.
    """
    raw = "W" * (agent._HISTORY_SUMMARIZE_THRESHOLD + 100)
    captured: dict = {}

    def _fake_gemma(system_instruction, user_prompt, max_output_tokens=8192):
        captured["system"] = system_instruction
        captured["user"] = user_prompt
        return "compact summary"
    monkeypatch.setattr(agent, "summarize_gemma", _fake_gemma)

    async def _boom(*args, **kwargs):
        raise AssertionError("_call must not be used by the history summarizer")
    monkeypatch.setattr(agent, "_call", _boom)

    result = asyncio.run(
        agent._summarize_for_history("recall", {"q": "x"}, "user msg", raw)
    )
    assert "compact summary" in result
    assert "Takeaways:" in result
    # Verify the prompt carried the structured tool metadata
    assert "Tool: recall" in captured["user"]
    assert "User request: user msg" in captured["user"]
    assert "TOOL OUTPUT:" in captured["user"]


# ── GEMINI_API_KEY_FREE_RESOLVED (summarizer HTTP only) ──────────────────────


class _FakeSummarizerHttpResponse:
    """Stand-in for httpx.Response from Gemini generateContent."""

    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": "x"}]}}]}


class _FakeHttpxClient:
    """Capture the URL and authentication placement without sending a request."""

    def __init__(self, captured: dict):
        self._captured = captured

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def post(self, url, params=None, json=None, headers=None):
        self._captured.update(url=url, params=params, headers=headers)
        return _FakeSummarizerHttpResponse()


def test_summarize_gemma_uses_gemini_api_key_free_resolved(monkeypatch):
    captured = {}
    monkeypatch.setattr(summarizer, "GEMINI_API_KEY_FREE_RESOLVED", "kfree")

    import httpx

    monkeypatch.setattr(httpx, "Client", lambda *a, **k: _FakeHttpxClient(captured))
    assert summarizer.summarize_gemma("s", "u") == "x"
    assert captured["headers"] == {"x-goog-api-key": "kfree"}
    assert captured["params"] is None
    assert "kfree" not in captured["url"]
