"""Keep the stock provider instructions and tool schemas within budget."""

import asyncio
import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent
from tests.conftest import text_chunk, tool_chunk


@pytest.fixture
def stock_system_prompt(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(agent.config, "SYSTEM_PROMPT_PATH", root / "data" / "system_prompt.md")
    # Wednesday is the longest weekday name used in the generated date line.
    fixed_date = SimpleNamespace(today=lambda: date(2026, 12, 16))
    monkeypatch.setattr(agent, "datetime", SimpleNamespace(date=fixed_date, datetime=datetime))
    return agent._build_system_prompt()


def test_stock_provider_payload_budget(stock_system_prompt):
    prompt_bytes = len(stock_system_prompt.encode("utf-8"))
    schemas = json.dumps(agent.TOOL_SCHEMAS, ensure_ascii=False, separators=(",", ":"))
    schema_bytes = len(schemas.encode("utf-8"))
    total_bytes = prompt_bytes + schema_bytes

    assert total_bytes <= 17_000, (
        f"Stock provider instructions and schemas total {total_bytes:,} UTF-8 bytes "
        f"({prompt_bytes:,} prompt + {schema_bytes:,} schemas), budget 17,000"
    )


def test_stock_stream_preserves_tool_payload_and_follow_up(
    monkeypatch, providers, stock_system_prompt
):
    web_result = "https://docs.example/retries\nRetry after 2 seconds."
    recall_result = "Start with a timeline in milliseconds.\nThen give a short explanation."
    turns = [
        (
            "Find the official retry rule for the example API.",
            "web_search",
            "example API official retry rule",
            web_result,
            "The API asks clients to wait 2 seconds between attempts.",
        ),
        (
            "Teach me that retry rule using my usual example format.",
            "recall",
            "tutoring example format",
            recall_result,
            "At 0 ms the attempt fails. At 2,000 ms the client tries again.",
        ),
    ]
    monkeypatch.setattr(agent.config, "DEBUG_LOGGING", False)
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setattr(agent, "TOOL_FUNCTIONS", {
        "web_search": lambda query: web_result,
        "recall": lambda query: recall_result,
    })
    script = []
    for _, name, query, _, answer in turns:
        script.extend([
            [tool_chunk(0, f"call_{name}", name, json.dumps({"query": query}))],
            [text_chunk(answer)],
        ])
    provider = providers([script])

    async def run_turns():
        history = []
        expected = [{"role": "system", "content": stock_system_prompt}]
        for question, name, query, raw_result, answer in turns:
            start = len(provider.calls)
            events = [event async for event in agent.run_stream(question, history)]
            assert events[-1]["type"] == "done", events
            history.extend(events[-1]["turn_messages"])

            first_call, after_tool = provider.calls[start:]
            expected.append({"role": "user", "content": question})
            assert first_call["messages"] == expected

            tool_call_id = f"call_{name}"
            assistant = {"role": "assistant", "tool_calls": [{
                "id": tool_call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps({"query": query})},
            }]}
            result = {
                "role": "tool", "name": name, "tool_call_id": tool_call_id, "content": raw_result,
            }
            assert after_tool["messages"] == [*expected, {**assistant, "content": None}, result]
            expected.extend([assistant, result, {"role": "assistant", "content": answer}])
            assert first_call["tools"] == after_tool["tools"] == agent.TOOL_SCHEMAS

    asyncio.run(run_turns())
