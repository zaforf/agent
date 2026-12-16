"""Translate between the agent's chat messages and OpenAI's Responses API."""

import json
from collections.abc import AsyncIterator

import httpx
from openai.types.chat import ChatCompletion, ChatCompletionChunk


PROVIDER = "openai-stronger"
FILTER_ERROR = "The model stopped because of its content filter."


def _input_items(messages, replay):
    for message in messages:
        if items := replay.get(id(message)):
            yield from items
            continue
        role = message["role"]
        if role == "tool":
            yield {
                "type": "function_call_output",
                "call_id": message["tool_call_id"], "output": message.get("content") or "",
            }
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = [
                {"type": "input_text", "text": part["text"]} if part["type"] == "text"
                else {"type": "input_image", "image_url": part["image_url"]["url"],
                      "detail": part["image_url"].get("detail", "auto")}
                for part in content
            ]
        if content or not message.get("tool_calls"):
            yield {"role": "developer" if role == "system" else role, "content": content or ""}
        for call in message.get("tool_calls", ()):
            yield {"type": "function_call", "call_id": call["id"], **call["function"]}


def _report(response):
    calls, text = [], []
    for item in response.output:
        if item.type == "function_call":
            calls.append({
                "id": item.call_id, "type": "function",
                "function": {"name": item.name, "arguments": item.arguments},
            })
        elif item.type == "message" and getattr(item, "phase", None) != "commentary":
            text.extend(
                part.text if part.type == "output_text" else part.refusal
                for part in item.content if part.type in ("output_text", "refusal")
            )
    return calls, "".join(text)


def _reason(response):
    if response.status == "completed":
        return None
    if response.status == "incomplete":
        detail = getattr(response.incomplete_details, "reason", None)
        if detail == "max_output_tokens":
            return "length"
        if detail == "content_filter":
            raise RuntimeError(FILTER_ERROR)
    raise httpx.RemoteProtocolError("OpenAI did not complete the model response.")


def _replay_items(response):
    return [
        item.to_dict() for item in response.output
        if item.type != "reasoning" or item.encrypted_content
    ]


def _validate_calls(calls):
    ids = set()
    for call in calls:
        try:
            args = json.loads(call["function"]["arguments"])
        except (ValueError, TypeError) as exc:
            raise httpx.RemoteProtocolError("OpenAI returned incomplete tool arguments.") from exc
        call_id = call["id"]
        if not isinstance(args, dict) or not call_id or call_id in ids or not call["function"]["name"]:
            raise httpx.RemoteProtocolError("OpenAI returned an invalid tool batch.")
        ids.add(call_id)


def _usage(response):
    if response.usage is None:
        return None
    return {
        "prompt_tokens": response.usage.input_tokens,
        "completion_tokens": response.usage.output_tokens,
        "total_tokens": response.usage.total_tokens,
    }


def _chunk(response, *, finish=None, **delta):
    return ChatCompletionChunk.model_validate({
        "id": response.id, "created": int(response.created_at), "model": response.model,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        "usage": _usage(response) if finish else None,
    })


class ResponsesStream:
    def __init__(self, stream):
        self.stream = stream

    async def close(self):
        close = getattr(self.stream, "aclose", None) or self.stream.close
        await close()

    async def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        response = None
        commentary = set()
        sent = []
        async for event in self.stream:
            kind = event.type
            if kind == "response.created":
                response = event.response
            elif kind == "response.output_item.added" and response is not None:
                if event.item.type in ("reasoning", "function_call"):
                    # Count model progress without exposing reasoning or dispatching a partial tool.
                    yield _chunk(response, reasoning="started")
                elif event.item.type == "message" and getattr(event.item, "phase", None) == "commentary":
                    commentary.add(event.item.id)
            elif kind in ("response.output_text.delta", "response.refusal.delta") and response is not None:
                if event.item_id not in commentary:
                    sent.append(event.delta)
                    yield _chunk(response, content=event.delta)
            elif kind in ("response.completed", "response.incomplete", "response.failed"):
                response = event.response
                finish = _reason(response)
                calls, answer = _report(response)
                prefix = "".join(sent)
                if not answer.startswith(prefix):
                    raise httpx.RemoteProtocolError("OpenAI final text disagreed with streamed text.")
                if calls and finish is None:
                    _validate_calls(calls)
                if tail := answer[len(prefix):]:
                    yield _chunk(response, content=tail)
                if calls and finish is None:
                    yield _chunk(
                        response, finish="tool_calls", responses_output=_replay_items(response),
                        tool_calls=[{"index": index, **call} for index, call in enumerate(calls)],
                    )
                else:
                    yield _chunk(response, finish=finish or "stop")
                return
            elif kind == "error":
                raise httpx.RemoteProtocolError("OpenAI reported a streaming error.")
        raise httpx.RemoteProtocolError("OpenAI closed the stream before completion.")


async def create(client, *, model, messages, effort, stream=False, max_tokens=8192,
                 tools=None, tool_choice=None, parallel_tool_calls=False, replay=None):
    request = {
        "model": model, "input": list(_input_items(messages, replay or {})), "store": False,
        "reasoning": {"effort": effort}, "include": ["reasoning.encrypted_content"],
        "max_output_tokens": max_tokens, "stream": stream,
    }
    if tools:
        request.update({
            "tools": [{"type": "function", "strict": False, **schema["function"]} for schema in tools],
            "tool_choice": tool_choice or "auto", "parallel_tool_calls": parallel_tool_calls,
        })
    response = await client.responses.create(**request)
    if stream:
        return ResponsesStream(response)
    finish = _reason(response)
    calls, text = _report(response)
    message = {"role": "assistant", "content": text}
    if calls and finish is None:
        _validate_calls(calls)
        message.update(tool_calls=calls, responses_output=_replay_items(response))
    return ChatCompletion.model_validate({
        "id": response.id, "created": int(response.created_at),
        "model": response.model, "object": "chat.completion", "usage": _usage(response),
        "choices": [{
            "index": 0, "message": message,
            "finish_reason": finish or ("tool_calls" if calls else "stop"),
        }],
    })
