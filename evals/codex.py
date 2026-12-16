"""Codex App Server transport for synthetic complete-turn evaluations."""

import asyncio
import json
import os
import sys
from collections import deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from openai.types.chat import ChatCompletionChunk


PROVIDER = "codex-app-server"
DEFAULT_MODEL = "gpt-6.1-sol"
FIXTURE_NAMES = frozenset({"web_search", "fetch_url", "recall", "workspace_read"})


class CodexEvalError(RuntimeError):
    """The runtime did not finish the requested fixture step."""


class _Rpc:
    def __init__(self, process):
        self.process = process
        self.events = deque()
        self.request_id = 0
        self.disabled_mcp = {}

    async def send(self, payload):
        self.process.stdin.write(json.dumps(payload).encode() + b"\n")
        await self.process.stdin.drain()

    async def read(self):
        line = await self.process.stdout.readline()
        if not line:
            raise CodexEvalError("The Codex process closed its output.")
        return json.loads(line)

    async def request(self, method, params):
        self.request_id += 1
        await self.send({"method": method, "id": self.request_id, "params": params})
        while True:
            payload = await self.read()
            if "method" in payload:
                self.events.append(payload)
            elif payload.get("id") == self.request_id:
                if "error" in payload:
                    raise CodexEvalError(f"Codex rejected {method}.")
                return payload["result"]

    async def next_event(self):
        return self.events.popleft() if self.events else await self.read()

    async def reply(self, request_id, result):
        await self.send({"id": request_id, "result": result})


@asynccontextmanager
async def open_rpc(cwd):
    base = Path(cwd).resolve()
    workspace = base / "workspace"
    workspace.mkdir()
    auth_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").resolve()
    isolated_home = base / "codex-home"
    isolated_home.mkdir(mode=0o700)
    if sys.platform != "darwin":
        raise CodexEvalError("This evaluator uses macOS to isolate the existing local Codex sign-in.")
    auth_file = auth_home / "auth.json"
    if not auth_file.is_file():
        raise CodexEvalError("Sign in to the local Codex CLI using file-based ChatGPT authentication.")
    auth_link = isolated_home / "auth.json"
    auth_link.symlink_to(auth_file)
    # Reuse sign-in through Codex while its process cannot rewrite the source credentials.
    profile = (
        "(version 1)(allow default)"
        f"(deny file-write* (subpath {json.dumps(str(auth_file.resolve().parent))})"
        f" (literal {json.dumps(str(auth_link))}))"
    )
    env = {name: os.environ[name] for name in ("PATH", "HOME", "USER", "LANG", "LC_ALL") if name in os.environ}
    env.update({"CODEX_HOME": str(isolated_home), "TMPDIR": str(base), "RUST_LOG": "off"})
    process = await asyncio.create_subprocess_exec(
        "/usr/bin/sandbox-exec", "-p", profile, "codex", "app-server", "--listen", "stdio://",
        "-c", 'forced_login_method="chatgpt"', "-c", 'model_provider="openai"',
        "-c", 'cli_auth_credentials_store="file"', "-c", "project_doc_max_bytes=0",
        "-c", 'web_search="disabled"', "-c", "mcp_servers={}",
        "--disable", "apps", "--disable", "shell_tool", "--disable", "unified_exec",
        "--disable", "hooks", "--disable", "image_generation",
        "--disable", "view_image", "--disable", "multi_agent_v2", "--disable", "computer_use",
        "--disable", "plugins", "--disable", "memories", "--disable", "goals", "--disable", "code_mode",
        cwd=workspace, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, limit=8 * 1024 * 1024,
    )
    rpc = _Rpc(process)
    try:
        async with asyncio.timeout(8):
            await rpc.request("initialize", {
                "clientInfo": {"name": "agent_turn_eval", "version": "0.1.0"},
                "capabilities": {"experimentalApi": True},
            })
            await rpc.send({"method": "initialized"})
            effective = await rpc.request("config/read", {"includeLayers": False})
            # Built-in integrations may be registered separately from user config.
            builtin = {"cua_repl", "codex_app"}
            configured = effective["config"].get("mcp_servers") or {}
            rpc.disabled_mcp = {
                **{name: {"enabled": False} for name in configured},
                **{name: {"command": "/usr/bin/false", "enabled": False} for name in builtin - configured.keys()},
            }
        yield rpc, workspace
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.communicate(), 2)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.communicate()


def _history_items(messages):
    items = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            items.append({
                "type": "function_call_output", "call_id": message["tool_call_id"],
                "output": message["content"],
            })
            continue
        if text := message.get("content"):
            content_type = "output_text" if role == "assistant" else "input_text"
            items.append({
                "type": "message", "role": role,
                "content": [{"type": content_type, "text": text}],
            })
        for call in message.get("tool_calls", []):
            items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
    return items


def _chunk(model, *, content=None, tool_calls=None, finish_reason=None):
    return ChatCompletionChunk.model_validate({
        "id": "codex-evaluation", "created": 0, "model": model,
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0, "finish_reason": finish_reason,
            "delta": {"content": content, "tool_calls": tool_calls},
        }],
    })


class CodexCompletions:
    """Bridge one eval turn at a time into the agent's native completions loop."""

    def __init__(self, rpc, cwd, effort="low", *, fixture_names=FIXTURE_NAMES):
        self.rpc = rpc
        self.cwd = str(cwd)
        self.effort = effort
        self.fixture_names = fixture_names
        self.thread_id = None
        self.turn_id = None
        self.pending_tool = None
        self.streamed_text = {}

    async def reset(self):
        try:
            if self.thread_id and self.turn_id:
                async with asyncio.timeout(2):
                    await self.rpc.request("turn/interrupt", {
                        "threadId": self.thread_id, "turnId": self.turn_id,
                    })
            if self.thread_id:
                async with asyncio.timeout(2):
                    await self.rpc.request("thread/unsubscribe", {"threadId": self.thread_id})
        finally:
            self.thread_id = self.turn_id = self.pending_tool = None
            self.streamed_text.clear()

    async def _start(self, model, messages, tools):
        registered = [
            {
                "type": "function", "name": fn["name"], "description": fn["description"],
                "inputSchema": fn["parameters"],
            }
            for schema in tools if (fn := schema["function"])["name"] in self.fixture_names
        ]
        self.tool_names = {tool["name"] for tool in registered}
        started = await self.rpc.request("thread/start", {
            "model": model, "modelProvider": "openai", "allowProviderModelFallback": False, "cwd": self.cwd,
            "ephemeral": True, "environments": [], "approvalPolicy": "never",
            "sandbox": "read-only", "baseInstructions": messages[0]["content"],
            "developerInstructions": "Use only the supplied fixture tools and conversation. Answer the user's task directly.",
            "dynamicTools": registered,
            "config": {"mcp_servers": getattr(self.rpc, "disabled_mcp", {}), "web_search": "disabled"},
        })
        self.thread_id = started["thread"]["id"]
        if started.get("instructionSources") or started["thread"].get("environments"):
            raise CodexEvalError("Codex loaded settings outside the fixture environment.")
        inventory = await self.rpc.request("mcpServerStatus/list", {"threadId": self.thread_id})
        if inventory.get("nextCursor") or any(
            server.get("tools") or server.get("resources") or server.get("resourceTemplates")
            for server in inventory["data"]
        ):
            raise CodexEvalError("Codex has integrations outside the fixture set.")
        if items := _history_items(messages[1:-1]):
            await self.rpc.request("thread/inject_items", {"threadId": self.thread_id, "items": items})
        turn = await self.rpc.request("turn/start", {
            "threadId": self.thread_id, "model": model, "effort": self.effort,
            "input": [{"type": "text", "text": messages[-1]["content"], "text_elements": []}],
            "environments": [],
            "sandboxPolicy": {"type": "readOnly", "networkAccess": False},
        })
        self.turn_id = turn["turn"]["id"]

    async def create(self, *, model, messages, tools=(), stream=False, **kwargs):
        if not stream:
            raise CodexEvalError("The Codex fixture transport requires streaming.")
        if self.pending_tool:
            request_id, call_id = self.pending_tool
            output = messages[-1]
            if output.get("role") != "tool" or output.get("tool_call_id") != call_id:
                raise CodexEvalError("Agent tool result does not match the Codex request.")
            await self.rpc.reply(request_id, {
                "success": True,
                "contentItems": [{"type": "inputText", "text": output["content"]}],
            })
            self.pending_tool = None
        elif self.thread_id is None:
            await self._start(model, messages, tools)
        else:
            raise CodexEvalError("A Codex evaluation turn is already open.")
        return self._chunks(model)

    async def _chunks(self, model):
        while True:
            event = await self.rpc.next_event()
            method, params = event.get("method"), event.get("params", {})
            if "id" in event and method and method != "item/tool/call":
                raise CodexEvalError("Codex requested an interaction outside the fixtures.")
            if params.get("threadId") != self.thread_id:
                continue
            if method == "item/tool/call":
                name, arguments = params["tool"], params["arguments"]
                if (
                    params.get("turnId") != self.turn_id or params.get("namespace") is not None
                    or name not in self.tool_names or not isinstance(arguments, dict)
                ):
                    raise CodexEvalError("Codex requested a tool outside the fixtures.")
                call_id = params["callId"]
                self.pending_tool = event["id"], call_id
                yield _chunk(model, tool_calls=[{
                    "index": 0, "id": call_id, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }], finish_reason="tool_calls")
                return
            if method in ("item/started", "item/completed"):
                item = params["item"]
                kind = item["type"]
                if kind in {
                    "commandExecution", "fileChange", "mcpToolCall", "webSearch", "imageGeneration",
                    "collabAgentToolCall", "subAgentActivity", "imageView",
                }:
                    raise CodexEvalError("Codex used a tool outside the fixtures.")
                if kind == "agentMessage":
                    item_id, phase = item["id"], item.get("phase")
                    if method == "item/started" and phase in ("final_answer", "partial_answer"):
                        self.streamed_text[item_id] = []
                    if method == "item/completed" and phase != "commentary":
                        streamed = "".join(self.streamed_text.pop(item_id, []))
                        text = item["text"]
                        if not text.startswith(streamed):
                            raise CodexEvalError("Codex final text disagreed with its streamed answer.")
                        if tail := text[len(streamed):]:
                            yield _chunk(model, content=tail)
            elif method == "item/agentMessage/delta" and params["itemId"] in self.streamed_text:
                delta = params["delta"]
                self.streamed_text[params["itemId"]].append(delta)
                yield _chunk(model, content=delta)
            elif method == "turn/completed":
                turn = params["turn"]
                if turn["id"] != self.turn_id:
                    continue
                self.turn_id = None
                if turn["status"] != "completed":
                    raise CodexEvalError("Codex did not complete the evaluation turn.")
                yield _chunk(model, finish_reason="stop")
                return
