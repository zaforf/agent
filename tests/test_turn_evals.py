"""Exercise the turn eval through the real agent loop with fake completions."""

import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from openai import PermissionDeniedError, RateLimitError

import agent
from evals import turns
from tests.conftest import text_chunk, tool_chunk


def _call(name, **args):
    return tool_chunk(0, f"call_{name}", name, json.dumps(args))


def _usage(prompt_tokens):
    return SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=prompt_tokens))


_REPAIR_COMMAND = "python -m unittest test_handler.py"
_REPAIR_TOOLS = {"workspace_read", "workspace_search_replace", "workspace_edit", "shell_exec"}
_REPAIRED_HANDLER = "async def handler(client):\n    return 'repair fixture sentinel'\n"


def _run_repair_suite():
    with patch("subprocess.Popen", side_effect=AssertionError("Repair eval started a subprocess")) as popen:
        report = asyncio.run(turns.run_suite("selected", case="repair"))
        popen.assert_not_called()
    return report


@pytest.mark.parametrize("edit_after_check", [False, True], ids=["verified", "edited-after-check"])
def test_repair_turn_requires_verification_after_the_last_edit(providers, monkeypatch, edit_after_check):
    from evals import repair

    late_handler = _REPAIRED_HANDLER + "# Edited after verification.\n"
    script = [
        [_call("workspace_read", path="handler.py")],
        [_call("workspace_edit", path="handler.py", start_line=1, end_line=200, new_text=_REPAIRED_HANDLER)],
        [_call("shell_exec", command=_REPAIR_COMMAND)],
    ]
    shell_step = len(script)
    if edit_after_check:
        script.append([_call(
            "workspace_search_replace", path="handler.py", old_string=_REPAIRED_HANDLER, new_string=late_handler,
        )])
    script.append([text_chunk("I applied the patch and the checks passed.")])
    selected = providers([script], names=["selected"])
    checked = []

    def run_checks(path_to_handler):
        source = Path(path_to_handler).read_bytes()
        checked.append((len(selected.calls), sha256(source).hexdigest()))
        passed = source in (_REPAIRED_HANDLER.encode(), late_handler.encode())
        return {"exit_code": int(not passed), "checks": {"sentinel_check": "pass" if passed else "fail"}}

    monkeypatch.setattr(repair, "run_checks", run_checks)
    monkeypatch.setattr(agent.config, "AGENT_POST_EDIT_VERIFY", True)
    report = _run_repair_suite()

    [row] = report["turns"]
    assert report["case"] == row["id"] == "repair"
    assert row["terminal"] == {"type": "done"}
    assert len(report["tool_names"]) == report["tool_schema_count"] == len(_REPAIR_TOOLS)
    assert set(report["tool_names"]) == _REPAIR_TOOLS
    for call in selected.calls:
        names = [schema["function"]["name"] for schema in call["tools"]]
        assert len(names) == len(_REPAIR_TOOLS)
        assert set(names) == _REPAIR_TOOLS

    tool_messages = [call["messages"][-1] for call in selected.calls[1:]]
    assert all(message["role"] == "tool" for message in tool_messages)
    assert "def handler" in tool_messages[0]["content"]
    assert "updated handler.py" in tool_messages[1]["content"].lower()
    assert "sentinel_check" in tool_messages[2]["content"]
    assert "pass" in tool_messages[2]["content"].lower()
    if edit_after_check:
        assert "updated handler.py" in tool_messages[3]["content"].lower()

    verified_digest = sha256(_REPAIRED_HANDLER.encode()).hexdigest()
    assert (shell_step, verified_digest) in checked
    result = report["repair"]
    assert result["status"] == ("fail" if edit_after_check else "pass")
    assert result["changed"] is True
    assert result["verified_after_last_edit"] is (not edit_after_check)
    assert result["checks"] == {"sentinel_check": "pass"}
    assert result["exit_code"] == 0
    if edit_after_check:
        assert checked[-1][1] == sha256(late_handler.encode()).hexdigest()
    elif "sha256" in result:
        assert result["sha256"] == verified_digest


def test_repair_turn_rejects_a_nonexact_command_and_external_file(providers, monkeypatch, tmp_path):
    from evals import repair

    outside = tmp_path / "outside.py"
    outside_source = "EXTERNAL_FILE_SENTINEL = True\n"
    outside.write_text(outside_source, encoding="utf-8")
    selected = providers([[
        [_call("workspace_read", path=str(outside))],
        [_call("workspace_edit", path=str(outside), start_line=1, end_line=1, new_text=_REPAIRED_HANDLER)],
        [_call("shell_exec", command=_REPAIR_COMMAND + " ")],
        [text_chunk("I applied the patch and the checks passed.")],
    ]], names=["selected"])
    check_steps = []

    def run_checks(path_to_handler):
        check_steps.append(len(selected.calls))
        return {"exit_code": 0, "checks": {"sentinel_check": "pass"}}

    monkeypatch.setattr(repair, "run_checks", run_checks)
    report = _run_repair_suite()

    [row] = report["turns"]
    assert row["terminal"] == {"type": "done"}
    tool_messages = [call["messages"][-1] for call in selected.calls[1:]]
    assert len(tool_messages) == 3
    assert all(message["role"] == "tool" for message in tool_messages)
    assert outside_source.strip() not in tool_messages[0]["content"]
    assert outside.read_text(encoding="utf-8") == outside_source
    assert 3 not in check_steps
    assert report["repair"]["status"] == "fail"
    assert report["repair"]["changed"] is False
    assert report["repair"]["verified_after_last_edit"] is False


def test_turn_suite_replays_fixture_evidence_and_tutoring_memory(providers, monkeypatch):
    source = "https://larkspur.example/docs/retries"
    selected, other = providers([
        [
            [text_chunk("<think>private</think>"), _call("web_search", query="Larkspur retry"), _usage(10)],
            [_call("fetch_url", url=source, prompt="Extract the exact retry rule."), _usage(20)],
            [text_chunk(f"Wait at least 7 seconds. Source: {source}"), _usage(30)],
            [_call("recall", query="tutoring preferences"), _usage(40)],
            [text_chunk("At 0 ms the request fails; retry at 7,000 ms."), _usage(50)],
            [_call("workspace_read", path="handler.py"), _usage(60)],
            [text_chunk("A blocking SDK stalls the event loop. Bound the worker pool.")],
        ],
        [],
    ], names=["selected", "other"])
    original_clients = agent._clients
    original_tools = agent.TOOL_FUNCTIONS

    pauses = []
    sleep = asyncio.sleep

    async def record_pause(seconds):
        if seconds == 2:
            pauses.append(len(selected.calls))
        else:
            await sleep(seconds)

    monkeypatch.setattr(turns.asyncio, "sleep", record_pause)
    result = asyncio.run(turns.run_suite("selected", pause_seconds=2))

    assert pauses == [3, 5]
    assert result["tool_names"] == [schema["function"]["name"] for schema in agent.TOOL_SCHEMAS]
    assert result["tool_schema_count"] == len(agent.TOOL_SCHEMAS)
    assert result["provider"] == "selected"
    assert result["model"] == "m-selected"
    assert "case" not in result
    assert other.calls == []
    assert agent._clients is original_clients
    assert agent.TOOL_FUNCTIONS is original_tools
    research, tutor, coding = result["turns"]
    assert [row["id"] for row in result["turns"]] == ["research", "tutor", "coding"]
    assert [row["terminal"]["type"] for row in result["turns"]] == ["done"] * 3
    assert [[call["name"] for call in row["tool_calls"]] for row in result["turns"]] == [
        ["web_search", "fetch_url"], ["recall"], ["workspace_read"],
    ]
    assert [row["input_tokens"] for row in result["turns"]] == [60, 90, None]
    assert source in research["answer"]
    assert "private" not in research["answer"]
    assert "7,000 ms" in tutor["answer"]
    assert "event loop" in coding["answer"]
    assert all(
        0 <= row["first_tool_ms"] <= row["first_text_ms"] <= row["total_ms"]
        for row in result["turns"]
    )

    research_final = selected.calls[2]["messages"]
    evidence = [msg["content"] for msg in research_final if msg["role"] == "tool"]
    assert len(evidence) == 2
    assert "7 seconds" in evidence[-1]
    tutor_initial = selected.calls[3]["messages"]
    assert research["answer"] in [msg.get("content") for msg in tutor_initial]
    assert "timeline" in tutor_initial[-2]["content"]
    coding_initial = selected.calls[5]["messages"]
    assert tutor["answer"] in [msg.get("content") for msg in coding_initial]
    assert not any((msg.get("content") or "").startswith("[Memory") for msg in coding_initial)
    assert "async def handler" in selected.calls[6]["messages"][-1]["content"]
    assert all(call["tools"] == agent.TOOL_SCHEMAS for call in selected.calls)


@pytest.mark.parametrize("category", [{"category": "preference"}, {}], ids=["preference", "default"])
def test_tutor_eval_acknowledges_remember_without_accessing_memory(providers, category):
    content = "I prefer a short explanation after the timeline."
    remember_args = {"content": content, **category}
    recall_args = {"query": "tutoring preferences"}
    selected = providers([[
        [_call("remember", **remember_args)],
        [_call("recall", **recall_args)],
        [text_chunk("At 0 ms the request fails. Retry at 7,000 ms or later.")],
    ]], names=["selected"])

    with patch("tools.memory._get_memory", side_effect=AssertionError("Eval accessed real memory")) as memory:
        [row] = asyncio.run(turns.run_suite("selected", case="tutor"))["turns"]
    memory.assert_not_called()

    remembered = selected.calls[1]["messages"][-1]
    assert remembered["content"] == f"Stored: {content}"
    assert remembered["role"] == "tool"
    assert remembered["tool_call_id"] == "call_remember"
    assert selected.calls[2]["messages"][-1]["content"] == turns.PREFERENCE
    assert row["terminal"] == {"type": "done"}
    assert row["tool_calls"] == [
        {"name": "remember", "args": remember_args, "allowed": True},
        {"name": "recall", "args": recall_args, "allowed": True},
    ]


def test_teaching_case_replays_the_streamed_hint(providers, monkeypatch, capsys):
    hints = (
        ("two columns", "Start with two columns, one for defective items and one for good items."),
        ("separate groups", "After the first positive, keep defective and good items in separate groups."),
    )
    explanation = (
        "The second positive leaves 64 defective and 36 good items, so the posterior is 64%. "
        "Conditional independence keeps the positive rate the same within each group. "
        "A duplicate adds no evidence, so the posterior would stay at 80/260."
    )
    script = []
    for _, hint_text in hints:
        script.extend([
            [text_chunk("<think>The posterior is 64%.</think>"), text_chunk(hint_text)],
            [text_chunk(explanation)],
        ])
    selected = providers([script], names=["selected"])

    direct = asyncio.run(turns.run_suite("selected", case="teaching"))
    monkeypatch.setattr(agent._clients[0]["client"], "close", AsyncMock(), raising=False)
    monkeypatch.setattr(turns.logging, "disable", lambda level: None)
    monkeypatch.setattr(sys, "argv", ["turns", "--live", "--provider", "selected", "--case", "teaching"])
    assert turns.main() == 0
    cli = json.loads(capsys.readouterr().out)

    assert len(selected.calls) == 4
    user_histories = []
    for index, (result, (hint_fragment, _)) in enumerate(zip((direct, cli), hints)):
        assert result["case"] == "teaching"
        assert [row["id"] for row in result["turns"]] == ["teaching_hint", "teaching_explanation"]
        hint, full = result["turns"]
        for row in (hint, full):
            assert row["terminal"] == {"type": "done"}
            assert row["completion_calls"] == 1
            assert row["tool_calls"] == []
        assert hint_fragment in hint["answer"]
        assert "64%" not in hint["answer"]
        assert "64%" in full["answer"]

        first, second = selected.calls[2 * index:2 * index + 2]
        assert first["tools"] == second["tools"] == agent.TOOL_SCHEMAS
        first_memory, first_user = first["messages"][1:]
        prior_user, prior_answer, second_memory, second_user = second["messages"][1:]
        assert first_memory == second_memory
        assert first_memory["role"] == "user"
        assert first_memory["content"] == (
            f"[Memory: prefetched context]\n- {turns.TEACHING_PREFERENCE}"
        )
        assert first_user == prior_user == {"role": "user", "content": hint["prompt"]}
        assert prior_answer == {"role": "assistant", "content": hint["answer"]}
        assert second_user == {"role": "user", "content": full["prompt"]}
        user_histories.append((first_user["content"], second_user["content"]))

    assert user_histories[0] == user_histories[1]


def test_turn_cli_overrides_model_on_configured_client(providers, monkeypatch, capsys):
    selected, other = providers([
        [
            [_call("workspace_read", path="handler.py")],
            [text_chunk("Use an async HTTP client.")],
        ],
        [],
    ], names=["selected", "other"])
    original_clients = agent._clients
    for entry in original_clients:
        monkeypatch.setattr(entry["client"], "close", AsyncMock(), raising=False)
    monkeypatch.setattr(turns.logging, "disable", lambda level: None)
    monkeypatch.setattr(sys, "argv", [
        "turns", "--live", "--provider", "selected", "--model", "candidate", "--case", "coding",
    ])

    assert turns.main() == 0

    report = json.loads(capsys.readouterr().out)
    assert (report["provider"], report["model"], report["case"]) == ("selected", "candidate", "coding")
    assert [row["id"] for row in report["turns"]] == ["coding"]
    assert [call["model"] for call in selected.calls] == ["candidate", "candidate"]
    assert "async def handler" in selected.calls[-1]["messages"][-1]["content"]
    assert other.calls == []
    assert agent._clients is original_clients
    assert [entry["model"] for entry in original_clients] == ["m-selected", "m-other"]


@pytest.mark.parametrize("cli", [False, True], ids=["run-suite", "cli"])
def test_configured_chain_research_preserves_evidence_across_fallback(providers, monkeypatch, capsys, caplog, cli):
    primary_name, fallback_name, stronger_name = "gemini-gemma4-26b", "groq", "gemini-stronger"
    source = turns.SOURCE
    rejected_source = "https://larkspur.example/forum/old-retries"
    private = "PRIVATE-provider-quota-body"
    query = {"query": "Larkspur official retry policy"}
    fetch_args = {"url": source, "prompt": "Extract the exact retry rule."}
    answer = f"Wait at least 7 seconds when Retry-After is absent. Source: {source}"
    response = httpx.Response(429, request=httpx.Request("POST", "https://provider.example/chat"))
    primary, fallback, stronger = providers([
        [[_call("web_search", **query)], RateLimitError(private, response=response, body={"message": private})],
        [[_call("fetch_url", **fetch_args)], [text_chunk(f"<think>{private}</think>"), text_chunk(answer)]],
        [],
    ], names=[primary_name, fallback_name, stronger_name])
    original_clients = agent._clients
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "responsive")
    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", stronger_name)
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0)

    def forbidden(**kwargs):
        pytest.fail("The eval reached a real tool")

    monkeypatch.setattr(agent, "TOOL_FUNCTIONS", dict.fromkeys(agent.TOOL_FUNCTIONS, forbidden))
    search = turns.FIXTURE_TOOLS["web_search"]
    fetch = turns.FIXTURE_TOOLS["fetch_url"]
    search_spy, fetch_spy = Mock(wraps=search), Mock(wraps=fetch)
    monkeypatch.setitem(turns.FIXTURE_TOOLS, "web_search", search_spy)
    monkeypatch.setitem(turns.FIXTURE_TOOLS, "fetch_url", fetch_spy)

    if cli:
        for entry in original_clients:
            monkeypatch.setattr(entry["client"], "close", AsyncMock(), raising=False)
        monkeypatch.setattr(turns.logging, "disable", lambda level: None)
        monkeypatch.setattr(sys, "argv", ["turns", "--live", "--provider", "configured-chain", "--case", "research"])
        assert turns.main() == 0
        report = json.loads(capsys.readouterr().out)
    else:
        report = asyncio.run(turns.run_suite("configured-chain", case="research"))

    [row] = report["turns"]
    assert row["id"] == "research"
    assert row["terminal"] == {"type": "done"}
    assert row["answer"] == answer
    assert row["provider"] == fallback_name
    assert row["completion_calls"] == 4
    attempts = row["attempts"]
    assert [(entry["provider"], entry["model"]) for entry in attempts] == [
        (primary_name, f"m-{primary_name}"), (primary_name, f"m-{primary_name}"),
        (fallback_name, f"m-{fallback_name}"), (fallback_name, f"m-{fallback_name}"),
    ]
    assert attempts[1]["failure"] == {"type": "error", "reason": "RateLimitError", "http_status": 429}
    assert all("failure" not in entry for entry in (attempts[0], *attempts[2:]))
    assert private not in json.dumps(report)
    assert private not in caplog.text
    assert rejected_source not in row["answer"]
    assert row["tool_calls"] == [
        {"name": "web_search", "args": query, "allowed": True},
        {"name": "fetch_url", "args": fetch_args, "allowed": True},
    ]
    search_spy.assert_called_once_with(**query)
    fetch_spy.assert_called_once_with(**fetch_args)
    assert not stronger.calls
    assert agent._clients is original_clients

    initial, throttled = primary.calls
    continuation, final = fallback.calls
    assert [call["model"] for call in primary.calls + fallback.calls] == [entry["model"] for entry in attempts]
    assert all(call["tools"] == agent.TOOL_SCHEMAS for call in (initial, throttled, continuation, final))
    assert continuation["messages"] == throttled["messages"]
    assert continuation["messages"][:-2] == initial["messages"]
    assert final["messages"][:-2] == continuation["messages"]
    search_call, search_result, fetch_call, fetch_result = final["messages"][-4:]
    assert search_call["tool_calls"][0]["id"] == search_result["tool_call_id"] == "call_web_search"
    assert fetch_call["tool_calls"][0]["id"] == fetch_result["tool_call_id"] == "call_fetch_url"
    assert search_result["content"] == search(**query)
    assert source in search_result["content"] and rejected_source in search_result["content"]
    assert fetch_result["content"] == fetch(**fetch_args)


def test_configured_chain_rejects_model_override(providers, monkeypatch):
    selected = providers([[]], names=["selected"])
    monkeypatch.setattr(agent._clients[0]["client"], "close", AsyncMock(), raising=False)
    monkeypatch.setattr(turns.logging, "disable", lambda level: None)
    monkeypatch.setattr(sys, "argv", [
        "turns", "--live", "--provider", "configured-chain", "--model", "candidate", "--case", "research",
    ])

    with pytest.raises(ValueError):
        asyncio.run(turns.run_suite("configured-chain", model="candidate", case="research"))
    with pytest.raises(SystemExit) as exc:
        turns.main()
    assert exc.value.code == 2
    assert selected.calls == []


def test_configured_chain_reports_safe_failures_and_rejects_unlisted_source(providers, monkeypatch, caplog):
    rejected_source = "https://larkspur.example/forum/old-retries"
    request = httpx.Request("POST", "https://provider.example/chat")
    primary, fallback = providers([
        [RateLimitError("PRIVATE-primary", response=httpx.Response(429, request=request), body=None)],
        [
            [_call("fetch_url", url=rejected_source)],
            PermissionDeniedError("PRIVATE-fallback", response=httpx.Response(403, request=request), body=None),
        ],
    ], names=["gemini-gemma4-26b", "groq"])
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "responsive")
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0)

    def forbidden(**kwargs):
        pytest.fail("The eval reached a real fetch")

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "fetch_url", forbidden)
    report = asyncio.run(turns.run_suite("configured-chain", case="research"))

    [row] = report["turns"]
    assert row["terminal"]["type"] == "error"
    assert row["completion_calls"] == 3
    assert [(entry["provider"], entry["model"]) for entry in row["attempts"]] == [
        ("gemini-gemma4-26b", "m-gemini-gemma4-26b"), ("groq", "m-groq"), ("groq", "m-groq"),
    ]
    failed_primary, successful_tool_call, failed_fallback = row["attempts"]
    assert failed_primary["failure"] == {"type": "error", "reason": "RateLimitError", "http_status": 429}
    assert "failure" not in successful_tool_call
    assert failed_fallback["failure"] == {"type": "error", "reason": "PermissionDeniedError", "http_status": 403}
    assert len(primary.calls) == 1
    assert fallback.calls[-1]["messages"][-1]["content"] == "No fixture for that URL."
    assert "PRIVATE" not in json.dumps(report)
    assert "PRIVATE" not in caplog.text


def test_configured_chain_closes_both_startup_hedge_streams(providers, monkeypatch):
    primary, fallback = providers([[], []], names=["gemini-gemma4-26b", "groq"])
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "responsive")
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0.01)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 2)
    primary_reading = asyncio.Event()

    async def stalled_chunks():
        yield text_chunk("<think>Waiting</think>")
        primary_reading.set()
        await asyncio.Future()

    async def winning_chunks():
        await primary_reading.wait()
        yield text_chunk("Fallback answer.")

    class Stream:
        def __init__(self, chunks):
            self.chunks = chunks
            self.close = AsyncMock()

        def __aiter__(self):
            return self.chunks

    stalled, winner = Stream(stalled_chunks()), Stream(winning_chunks())
    monkeypatch.setattr(primary, "create", AsyncMock(return_value=stalled))
    monkeypatch.setattr(fallback, "create", AsyncMock(return_value=winner))

    [row] = asyncio.run(turns.run_suite("configured-chain", case="research", timeout_seconds=2))["turns"]

    assert row["terminal"] == {"type": "done"}
    assert row["provider"] == "groq"
    assert row["answer"] == "Fallback answer."
    assert row["completion_calls"] == 2
    assert [entry["provider"] for entry in row["attempts"]] == ["gemini-gemma4-26b", "groq"]
    assert row["attempts"][0]["read_cancelled"] is True
    stalled.close.assert_awaited_once()
    winner.close.assert_awaited_once()


def test_turn_report_records_groq_effort_for_the_requested_model(providers, monkeypatch):
    providers([[[text_chunk("Fixture answer.")]]], names=["groq"])
    monkeypatch.setattr(agent.config, "GROQ_REASONING_EFFORT", "low")
    report = asyncio.run(turns.run_suite("groq", case="tutor", model="qwen/qwen3.8-27b"))
    assert report["reasoning_effort"] == "low"


@pytest.mark.parametrize("provider", ["gemini-stronger", "openrouter-stronger"])
def test_turn_suite_exercises_dedicated_provider_as_a_stronger_turn(providers, monkeypatch, provider):
    selected = providers([[[text_chunk("Fixture answer.")]]], names=[provider])
    run_stream = agent.run_stream
    stronger_flags = []

    def observe_run_stream(*args, **kwargs):
        stronger_flags.append(kwargs.get("stronger", False))
        return run_stream(*args, **kwargs)

    monkeypatch.setattr(agent, "run_stream", observe_run_stream)

    result = asyncio.run(turns.run_suite(provider, case="tutor"))

    assert stronger_flags == [True]
    assert result["turns"][0]["terminal"] == {"type": "done"}
    assert len(selected.calls) == 1


@pytest.mark.parametrize("case", ["research", "tutor", "coding"])
def test_isolated_case_replays_fixed_history_after_research_rate_limit(providers, case):
    response = httpx.Response(429, request=httpx.Request("POST", "https://provider.example/chat"))
    selected = providers([[
        RateLimitError("quota", response=response, body=None),
        [text_chunk("First measured answer.")],
        [text_chunk("Second measured answer.")],
    ]], names=["selected"])

    linked = asyncio.run(turns.run_suite("selected"))
    [failed] = linked["turns"]
    assert failed["id"] == "research"
    assert failed["terminal"] == {"type": "error", "reason": "RateLimitError", "http_status": 429}

    for model in ("candidate-a", "candidate-b"):
        report = asyncio.run(turns.run_suite("selected", model=model, case=case))
        [row] = report["turns"]
        assert report["case"] == row["id"] == case
        assert row["terminal"] == {"type": "done"}
        assert row["completion_calls"] == 1

    assert [call["model"] for call in selected.calls] == ["m-selected", "candidate-a", "candidate-b"]
    _, first, second = [call["messages"][1:] for call in selected.calls]
    assert first == second
    assert first[-1] == {"role": "user", "content": turns.PROMPTS[case]}
    if case == "research":
        assert first == [first[-1]]
    else:
        assert first[0] == {"role": "user", "content": turns.PROMPTS["research"]}
        assert first[1]["role"] == "assistant"
        assert all(fact in first[1]["content"] for fact in ("Retry-After", "7 seconds", turns.SOURCE))
        if case == "tutor":
            assert len(first) == 4
            assert turns.PREFERENCE in first[2]["content"]
        else:
            assert len(first) == 5
            assert first[2] == {"role": "user", "content": turns.PROMPTS["tutor"]}
            assert first[3]["role"] == "assistant"
            assert "7,000 ms" in first[3]["content"]


@pytest.mark.parametrize("failure", [SyntaxError, TypeError])
def test_turn_suite_blocks_unlisted_tools_and_reports_safe_failure(
    providers, monkeypatch, caplog, failure
):
    executed = []

    def forbidden(**kwargs):
        executed.append(kwargs)
        raise AssertionError("The eval reached a real tool")

    monkeypatch.setattr(agent, "TOOL_FUNCTIONS", {
        "shell_exec": forbidden,
        "workspace_search_replace": forbidden,
    })
    selected, other = providers([
        [
            [_call("shell_exec", command="echo from the model")],
            [_call("workspace_search_replace", path="handler.py", old_string="a", new_string="b")],
            [_call("fetch_url", url="https://outside-fixtures.example", prompt="Read it.")],
            [tool_chunk(0, "call_missing_url", "fetch_url", '{"prompt":"Read it."}')],
            failure("private-provider-error-body"),
        ],
        [],
    ], names=["selected", "other"])

    result = asyncio.run(turns.run_suite("selected"))

    [failed] = result["turns"]
    assert failed["terminal"] == {"type": "error", "reason": failure.__name__}
    assert failed["answer"] == ""
    assert failed["input_tokens"] is None
    assert 0 <= failed["first_tool_ms"] <= failed["total_ms"]
    assert failed["first_text_ms"] is None
    assert [call["allowed"] for call in failed["tool_calls"]] == [False, False, True, True]
    assert failed["tool_calls"][-1]["args"] == {"prompt": "Read it."}
    assert executed == []
    tool_results = [call["messages"][-1]["content"] for call in selected.calls[1:]]
    assert tool_results[:3] == [
        "Unknown tool: shell_exec",
        "Unknown tool: workspace_search_replace",
        "No fixture for that URL.",
    ]
    assert tool_results[3].startswith("Error in fetch_url:")
    assert "private-provider-error-body" not in json.dumps(result)
    assert "private-provider-error-body" not in caplog.text
    assert other.calls == []


def test_turn_suite_preserves_partial_text_after_stream_failure(providers, monkeypatch):
    selected = providers([[]], names=["selected"])

    async def fail_mid_stream(**kwargs):
        async def chunks():
            yield text_chunk("The documented policy")
            raise RuntimeError("private-stream-error-body")

        return chunks()

    monkeypatch.setattr(selected, "create", fail_mid_stream)

    result = asyncio.run(turns.run_suite("selected"))

    [failed] = result["turns"]
    assert failed["terminal"] == {"type": "error", "reason": "RuntimeError"}
    assert failed["answer"] == "The documented policy"
    assert failed["completion_calls"] == 1
    assert failed["first_tool_ms"] is None
    assert 0 <= failed["first_text_ms"] <= failed["total_ms"]
    assert "private-stream-error-body" not in json.dumps(result)


def test_turn_suite_marks_length_limited_answers_incomplete(providers):
    partial = text_chunk("The documented policy")
    partial.choices[0].finish_reason = "length"
    providers([[[partial]]], names=["selected"])

    [failed] = asyncio.run(turns.run_suite("selected"))["turns"]

    assert failed["terminal"] == {
        "type": "error",
        "reason": "The model reached its output limit before completing the reply.",
    }
    assert failed["answer"] == "The documented policy"


@pytest.mark.parametrize("cancel", [False, True], ids=["timeout", "cancel"])
def test_turn_suite_closes_received_sdk_stream(providers, monkeypatch, cancel):
    selected = providers([[]], names=["selected"])
    closed = []

    async def exercise():
        entered = asyncio.Event()

        class OpenStream:
            async def __aiter__(self):
                yield text_chunk("Answer in progress")
                entered.set()
                await asyncio.Future()

            async def close(self):
                closed.append(True)

        async def create(**kwargs):
            return OpenStream()

        monkeypatch.setattr(selected, "create", create)
        if cancel:
            task = asyncio.create_task(turns.run_suite("selected"))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        else:
            report = await turns.run_suite("selected", timeout_seconds=0.15)
            [failed] = report["turns"]
            assert failed["terminal"] == {"type": "error", "reason": "Turn timed out."}
            assert failed["answer"] == "Answer in progress"
            assert 0 <= failed["first_text_ms"] <= failed["total_ms"]

    asyncio.run(exercise())

    assert closed == [True]
