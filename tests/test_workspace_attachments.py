"""Workspace attachments through the ordinary chat and streaming routes."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import agent
import config
import db
import main
from tools import shell


FILENAME = "src/handler.py"
MESSAGE = "What does this handler return?\nExplain the return value."
SESSION_ID = "workspace-attachment"


def _payload(*filenames):
    return {
        "session_id": SESSION_ID,
        "message": MESSAGE,
        "attachments": [
            {"type": "workspace", "filename": filename, "content": ""}
            for filename in filenames
        ],
    }


def _file_part(filename, text):
    return {"type": "text", "text": f"[File: {filename}]\n{text}"}


@pytest.fixture
def workspace(tmp_path, tmp_db, monkeypatch):
    root = tmp_path.resolve() / "workspace"
    (root / "src").mkdir(parents=True)
    (root / "scratch" / "src").mkdir(parents=True)
    monkeypatch.setattr(shell, "WORKSPACE", root)
    monkeypatch.setattr(shell, "_shell_cwd", root / "scratch")
    monkeypatch.setattr(main, "_cache", {})
    monkeypatch.setattr(main, "_active_stream_turns", {})
    monkeypatch.setattr(main, "_spawn_title_update", lambda *_: None)
    return root


@pytest.fixture
def client(workspace, monkeypatch):
    monkeypatch.setattr(config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    with TestClient(main.app) as client:
        yield client


@pytest.fixture(params=["/chat", "/chat/stream"], ids=["chat", "stream"])
def chat_path(request):
    return request.param


@pytest.fixture
def inference_calls(monkeypatch):
    calls = []

    async def run(user_content, history, **kwargs):
        calls.append((user_content, list(history)))
        turn = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": "Understood."},
        ]
        return "Understood.", "fake", turn, []

    async def run_stream(user_content, history, **kwargs):
        _, provider, turn, _ = await run(user_content, history, **kwargs)
        yield {"type": "done", "provider": provider, "turn_messages": turn}

    monkeypatch.setattr(agent, "run", run)
    monkeypatch.setattr(agent, "run_stream", run_stream)
    return calls


def test_workspace_attachment_uses_workspace_root_and_persists_snapshot(
    client, chat_path, workspace, inference_calls,
):
    source = workspace / FILENAME
    text = "def handler():\n    return 'café'\n"
    source.write_text(text, encoding="utf-8")
    (workspace / "scratch" / FILENAME).write_text("wrong handler", encoding="utf-8")

    with (
        patch.object(os, "scandir", wraps=os.scandir) as scandir,
        patch.object(os, "listdir", wraps=os.listdir) as listdir,
    ):
        response = client.post(chat_path, json=_payload(FILENAME))

    assert response.status_code == 200, response.text
    for call in scandir.call_args_list + listdir.call_args_list:
        directory = call.args[0] if call.args else call.kwargs.get("path", ".")
        if isinstance(directory, (str, os.PathLike)):
            assert not Path(directory).resolve().is_relative_to(workspace), call

    expected = [_file_part(FILENAME, text), {"type": "text", "text": MESSAGE}]
    assert inference_calls == [(expected, [])]

    source.unlink()
    saved = db.get_history(SESSION_ID)
    assert saved[0]["content"] == expected
    shown = client.get(f"/sessions/{SESSION_ID}/history").json()["messages"]
    assert shown[0] == {
        "role": "user",
        "content": MESSAGE,
        "attachments": [{"type": "workspace", "filename": FILENAME}],
    }

    main._cache.clear()
    response = client.post(chat_path, json={**_payload(), "message": "And why?"})
    assert response.status_code == 200, response.text
    assert inference_calls[1] == ("And why?", saved)


@pytest.mark.parametrize(
    "filename",
    [
        pytest.param("handler.py", id="missing-at-exact-path"),
        pytest.param("src", id="directory"),
        pytest.param("src/binary.txt", id="invalid-utf8"),
        pytest.param("src/pipe.txt", id="named-pipe"),
        pytest.param("../outside.txt", id="parent-escape"),
        pytest.param("link.txt", id="symlink-escape"),
    ],
)
def test_invalid_workspace_attachment_returns_422_before_inference(
    client, chat_path, workspace, inference_calls, filename,
):
    (workspace / FILENAME).write_text("valid UTF-8", encoding="utf-8")
    (workspace / "src/binary.txt").write_bytes(b"valid prefix\xff")
    os.mkfifo(workspace / "src/pipe.txt")
    outside = workspace.parent / "outside.txt"
    outside.write_text("outside the workspace", encoding="utf-8")
    (workspace / "link.txt").symlink_to(outside)

    response = client.post(chat_path, json=_payload(FILENAME, filename))

    assert response.status_code == 422, response.text
    assert inference_calls == []
    assert db.get_turn_count(SESSION_ID) == 0


def test_workspace_attachment_limits_count_utf8_bytes(
    client, chat_path, workspace, inference_calls,
):
    limit = 64 * 1024
    text = "é" * (limit // 2)
    first, second, extra, oversized = "first.txt", "second.txt", "extra.txt", "oversized.txt"
    for filename, body in (
        (first, text), (second, text), (extra, "x"), (oversized, text + "x"),
    ):
        (workspace / filename).write_text(body, encoding="utf-8")

    for filenames in ((oversized,), (first, second, extra)):
        response = client.post(chat_path, json=_payload(*filenames))
        assert response.status_code == 422, (filenames, response.text[:500])
        assert inference_calls == []
        assert db.get_turn_count(SESSION_ID) == 0

    response = client.post(chat_path, json=_payload(first, second))
    assert response.status_code == 200, response.text
    assert inference_calls == [([
        _file_part(first, text),
        _file_part(second, text),
        {"type": "text", "text": MESSAGE},
    ], [])]


def test_stream_reattach_replays_the_original_workspace_snapshot(workspace, monkeypatch):
    source = workspace / FILENAME
    original = "original handler body"
    source.write_text(original, encoding="utf-8")
    other_filename = "src/other.py"
    (workspace / other_filename).write_text(original, encoding="utf-8")
    calls = []

    async def scenario():
        finish = asyncio.Event()

        async def run_stream(user_content, history, **kwargs):
            calls.append(user_content)
            yield {"type": "text_chunk", "text": "prefix"}
            await finish.wait()
            yield {"type": "done", "provider": "fake", "turn_messages": [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": "prefix"},
            ]}

        monkeypatch.setattr(agent, "run_stream", run_stream)
        payload = _payload(FILENAME)
        first = (await main.chat_stream(main.ChatRequest.model_validate(payload))).body_iterator
        prefix = [await anext(first), await anext(first)]
        assert json.loads(prefix[1][6:]) == {"type": "text_chunk", "text": "prefix"}

        source.write_text("replacement handler body", encoding="utf-8")
        replay = (await main.chat_stream(main.ChatRequest.model_validate(payload))).body_iterator
        assert [await anext(replay), await anext(replay)] == prefix

        changed = main.ChatRequest.model_validate(_payload(other_filename))
        with pytest.raises(HTTPException) as conflict:
            await main.chat_stream(changed)
        assert conflict.value.status_code == 409

        finish.set()
        tail = [frame async for frame in first]
        assert [frame async for frame in replay] == tail
        [done] = [json.loads(frame[6:]) for frame in tail]
        assert done["type"] == "done"
        expected = [_file_part(FILENAME, original), {"type": "text", "text": MESSAGE}]
        assert calls == [expected]
        assert done["turn_messages"][0]["content"] == expected
        assert db.get_history(SESSION_ID)[0]["content"] == expected
        assert db.get_turn_count(SESSION_ID) == 1

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))
