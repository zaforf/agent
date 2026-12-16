"""Exercise the Codex eval completions adapter against an in-memory App Server."""

import asyncio
import json
from collections import deque

from openai.types.chat import ChatCompletionChunk

from evals.codex import CodexCompletions
from evals.repair import TOOL_NAMES, schemas_for_repair
from tools import TOOL_SCHEMAS


MODEL = "gpt-5.4"
TOOL_CALL_ID = "call_larkspur_search"
RPC_REQUEST_ID = 47
TOOL_ARGS = {"query": "Larkspur retry policy"}
MESSAGES = [
    {"role": "system", "content": "Use the supplied fixture evidence.\nCite the source."},
    {"role": "user", "content": "What service are we looking at?"},
    {"role": "assistant", "content": "The Larkspur API."},
    {"role": "user", "content": "Find its retry policy."},
]


class _FakeRpc:
    def __init__(self):
        self.thread_id = "thread-1"
        self.turn_id = "turn-1"
        self.calls = []
        self.events = deque([{
            "id": RPC_REQUEST_ID,
            "method": "item/tool/call",
            "params": {
                "threadId": self.thread_id,
                "turnId": self.turn_id,
                "callId": TOOL_CALL_ID,
                "namespace": None,
                "tool": "web_search",
                "arguments": TOOL_ARGS,
            },
        }])

    async def request(self, method, params):
        self.calls.append((method, params))
        return {
            "thread/start": {"thread": {"id": self.thread_id}},
            "mcpServerStatus/list": {"data": []},
            "thread/inject_items": {},
            "turn/start": {"turn": {"id": self.turn_id, "status": "inProgress", "items": []}},
            "turn/interrupt": {},
            "thread/unsubscribe": {"status": "unsubscribed"},
        }[method]

    async def reply(self, request_id, result):
        self.calls.append(("reply", (request_id, result)))

    async def next_event(self):
        assert self.events, "The adapter read beyond the scripted App Server events"
        event = self.events.popleft()
        self.calls.append((event["method"], event["params"]))
        return event

    def queue_completion(self, status, items=()):
        self.events.append({
            "method": "turn/completed",
            "params": {
                "threadId": self.thread_id,
                "turn": {"id": self.turn_id, "status": status, "items": list(items)},
            },
        })

    def queue_answer(self, *parts):
        ids = {"threadId": self.thread_id, "turnId": self.turn_id}
        commentary = {"type": "agentMessage", "id": "commentary", "text": "Working.", "phase": "commentary"}
        item = {"type": "agentMessage", "id": "answer", "text": "", "phase": "final_answer"}
        self.events.extend([
            {"method": "item/started", "params": {**ids, "item": commentary}},
            {"method": "item/agentMessage/delta", "params": {**ids, "itemId": "commentary", "delta": "Working."}},
            {"method": "item/completed", "params": {**ids, "item": commentary}},
            {"method": "item/started", "params": {**ids, "item": item}},
        ])
        for part in parts:
            self.events.append({
                "method": "item/agentMessage/delta",
                "params": {**ids, "itemId": "answer", "delta": part},
            })
        item = {**item, "text": "".join(parts)}
        self.events.append({"method": "item/completed", "params": {**ids, "item": item}})
        self.queue_completion("completed", [item])


async def _choices(completions, messages):
    stream = await completions.create(model=MODEL, messages=messages, tools=TOOL_SCHEMAS, stream=True)
    chunks = [chunk async for chunk in stream]
    assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
    return [choice for chunk in chunks for choice in chunk.choices]


def _assert_finished(choices, reason):
    assert choices
    assert choices[-1].finish_reason == reason
    assert all(choice.finish_reason is None for choice in choices[:-1])


def test_codex_registers_the_same_repair_tools_as_hosted_providers(tmp_path):
    async def exercise():
        rpc = _FakeRpc()
        rpc.events[0]["params"].update(tool="workspace_read", arguments={"path": "handler.py"})
        adapter = CodexCompletions(rpc, cwd=tmp_path, fixture_names=TOOL_NAMES)
        schemas = schemas_for_repair(TOOL_SCHEMAS)
        stream = await adapter.create(model=MODEL, messages=MESSAGES, tools=schemas, stream=True)
        chunks = [chunk async for chunk in stream]
        return rpc.calls[0][1]["dynamicTools"], chunks

    registered, [chunk] = asyncio.run(exercise())
    assert {tool["name"] for tool in registered} == TOOL_NAMES
    [shell] = [tool for tool in registered if tool["name"] == "shell_exec"]
    assert shell["inputSchema"]["additionalProperties"] is False
    assert chunk.choices[0].delta.tool_calls[0].function.name == "workspace_read"


def test_codex_stream_suspends_for_tool_result_then_finishes_same_turn(tmp_path):
    async def exercise():
        rpc = _FakeRpc()
        adapter = CodexCompletions(rpc, cwd=str(tmp_path), effort="low")
        first = await _choices(adapter, MESSAGES)

        assert [method for method, _ in rpc.calls] == [
            "thread/start", "mcpServerStatus/list", "thread/inject_items", "turn/start", "item/tool/call",
        ]
        thread, mcp, history, turn, _ = [params for _, params in rpc.calls]
        assert thread["ephemeral"] is True
        assert thread["cwd"] == str(tmp_path)
        assert thread["baseInstructions"] == MESSAGES[0]["content"]
        assert mcp == {"threadId": rpc.thread_id}
        fixture_names = {"web_search", "fetch_url", "recall", "workspace_read"}
        expected_tools = {
            fn["name"]: {
                "type": "function", "name": fn["name"],
                "description": fn["description"], "inputSchema": fn["parameters"],
            }
            for schema in TOOL_SCHEMAS
            if (fn := schema["function"])["name"] in fixture_names
        }
        tools = thread["dynamicTools"]
        assert len(tools) == len(fixture_names)
        assert {tool["name"]: tool for tool in tools} == expected_tools

        assert history["threadId"] == turn["threadId"] == rpc.thread_id
        assert [
            (item["type"], item["role"], item["content"]) for item in history["items"]
        ] == [
            ("message", "user", [{"type": "input_text", "text": MESSAGES[1]["content"]}]),
            ("message", "assistant", [{"type": "output_text", "text": MESSAGES[2]["content"]}]),
        ]
        assert [(part["type"], part["text"]) for part in turn["input"]] == [
            ("text", MESSAGES[-1]["content"]),
        ]
        assert (turn.get("model") or thread.get("model")) == MODEL
        assert turn["effort"] == "low"

        _assert_finished(first, "tool_calls")
        [call] = [call for choice in first for call in (choice.delta.tool_calls or [])]
        assert (call.index, call.id, call.type) == (0, TOOL_CALL_ID, "function")
        assert call.function.name == "web_search"
        assert json.loads(call.function.arguments) == TOOL_ARGS

        tool_text = "  Official retry policy\n\nWait ≥ 7 seconds.  \n"
        resume_messages = [
            *MESSAGES,
            {
                "role": "assistant",
                "tool_calls": [{"id": call.id, "type": call.type, "function": call.function.model_dump()}],
            },
            {"role": "tool", "name": "web_search", "tool_call_id": call.id, "content": tool_text},
        ]
        answer = ("  Wait at least", " 7 seconds.\n\n", "Then retry.  \n")
        rpc.queue_answer(*answer)
        resume_at = len(rpc.calls)
        final = await _choices(adapter, resume_messages)

        assert rpc.calls[resume_at] == ("reply", (RPC_REQUEST_ID, {
            "success": True,
            "contentItems": [{"type": "inputText", "text": tool_text}],
        }))
        assert [choice.delta.content for choice in final[:-1]] == list(answer)
        _assert_finished(final, "stop")
        assert not any(choice.delta.tool_calls for choice in final)

    asyncio.run(exercise())


def test_codex_reset_interrupts_suspended_turn_before_next_create(tmp_path):
    async def exercise():
        rpc = _FakeRpc()
        adapter = CodexCompletions(rpc, cwd=str(tmp_path))
        _assert_finished(await _choices(adapter, MESSAGES), "tool_calls")

        rpc.queue_completion("interrupted")
        await adapter.reset()
        assert ("turn/interrupt", {"threadId": "thread-1", "turnId": "turn-1"}) in rpc.calls

        rpc.thread_id, rpc.turn_id = "thread-2", "turn-2"
        rpc.queue_answer("The next turn completed.")
        next_turn_at = len(rpc.calls)
        choices = await _choices(adapter, [MESSAGES[0], {"role": "user", "content": "New question."}])
        assert rpc.calls[next_turn_at][0] == "thread/start"
        assert not any(method == "reply" for method, _ in rpc.calls[next_turn_at:])
        assert "".join(choice.delta.content or "" for choice in choices) == "The next turn completed."
        _assert_finished(choices, "stop")

    asyncio.run(exercise())
