"""Offline timing tests for the manual provider eval runner."""

import asyncio
from types import SimpleNamespace

import pytest

from evals import run
from tests.conftest import text_chunk, tool_chunk


@pytest.fixture
def run_case(monkeypatch):
    provider = {
        "api_key": "fake-key",
        "base_url": "https://provider.invalid",
        "name": "fake-provider",
        "model": "fake-model",
    }
    case = {
        "id": "test-case",
        "category": "timing",
        "prompt": "Explain this.",
        "rubric": "Report visible timing.",
    }

    monkeypatch.setattr(run.agent, "_build_system_prompt", lambda: "Test system prompt")

    def evaluate(chunks):
        elapsed_ms = 0

        async def stream():
            nonlocal elapsed_ms
            for chunk in chunks:
                elapsed_ms += 10
                yield chunk
            elapsed_ms += 10

        async def create(**kwargs):
            return stream()

        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=create),
        ))
        monkeypatch.setattr(run, "AsyncOpenAI", lambda **kwargs: client)
        monkeypatch.setattr(run, "time", SimpleNamespace(perf_counter=lambda: elapsed_ms / 1000))
        return asyncio.run(run._run_case(provider, case))

    return evaluate


def test_first_visible_waits_for_answer_after_split_thought(run_case):
    result = run_case([
        SimpleNamespace(choices=[]),
        text_chunk("<thi"),
        text_chunk("nking>private"),
        text_chunk("</think"),
        text_chunk("ing>"),
        text_chunk("Use `<think>` literally."),
        text_chunk(" It is a tag."),
    ])

    assert result["error"] is None
    assert result["ttft_ms"] == 10.0
    assert result["total_ms"] == 80.0
    assert result["text"] == "<thinking>private</thinking>Use `<think>` literally. It is a tag."
    assert result["first_visible_ms"] == 60.0


@pytest.mark.parametrize("raw_text", ["<think>private</think>", "<thought>private", "<thi"])
def test_no_visible_timing_for_hidden_or_partial_tags(run_case, raw_text):
    result = run_case([text_chunk(raw_text)])

    assert result["error"] is None
    assert result["ttft_ms"] == 10.0
    assert result["text"] == raw_text
    assert result["first_visible_ms"] is None


def test_tool_stream_keeps_raw_fragments_without_visible_timing(run_case):
    mixed = tool_chunk(0, "call_1", "web_search", '{"query":')
    mixed.choices[0].delta.content = "Draft"
    result = run_case([
        mixed,
        tool_chunk(0, None, None, '"example"}'),
        text_chunk(" after the tool call."),
    ])

    assert result["error"] is None
    assert result["ttft_ms"] == 10.0
    assert result["text"] == "Draft after the tool call."
    assert result["tool_calls"] == [
        {"index": 0, "id": "call_1", "name": "web_search", "arguments": '{"query":'},
        {"index": 0, "id": None, "name": None, "arguments": '"example"}'},
    ]
    assert result["first_visible_ms"] is None
