"""Exercise the real chat SDK with an in-process HTTP transport."""

import asyncio
import json
import runpy
import time
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

import agent
import db
import main


_CLOUDFLARE_ENV = {
    "CLOUDFLARE_ACCOUNT_ID": "test-account",
    "CLOUDFLARE_API_TOKEN": "test-cloudflare-token",
}
_CLOUDFLARE_DEFAULT_MODEL = "@cf/openai/gpt-oss-120b"
_GEMINI_STRONGER_MODEL = "gemini-test-stronger"
_OPENAI_STRONGER_ENV = {"OPENAI_API_KEY": "test-openai", "OPENAI_STRONGER_MODEL": "test-astra"}
_OPENAI_BASE_URL = "https://api.openai.com/v1"
_OPENROUTER_MODEL = "z-ai/glm-5.3:free"
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_OPENROUTER_STRONGER_ENV = {"OPENROUTER_API_KEY": "test-openrouter", "OPENROUTER_STRONGER_MODEL": _OPENROUTER_MODEL}
_LOCAL_MODEL = "test-local-model"
_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
_LOCAL_ENV = {"AGENT_LOCAL_MODEL": _LOCAL_MODEL, "AGENT_LOCAL_BASE_URL": _LOCAL_BASE_URL}
_GROQ_QWEN_MODEL = "qwen/qwen3.8-27b"
_GROQ_PRIMARY_MODEL = "openai/gpt-oss-120b"
_GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"


@pytest.fixture
def load_provider_config(monkeypatch):
    def load(**overrides):
        env = {
            "GEMINI_API_KEY": "test-gemini",
            "GEMINI_API_KEY_FREE": "test-summarizer",
            "GEMINI_CHAT_MODEL": None,
            "GEMINI_CHAT_FALLBACK_MODEL": None,
            "GEMINI_STRONGER_MODEL": None,
            "GEMINI_STRONGER_API_KEY": None,
            "OPENAI_API_KEY": None,
            "OPENAI_STRONGER_MODEL": None,
            "OPENROUTER_API_KEY": None,
            "OPENROUTER_STRONGER_MODEL": None,
            "OPENROUTER_STRONGER_EFFORT": None,
            "OPENROUTER_STRONGER_UPSTREAM": None,
            "AGENT_STRONGER_PROVIDER": None,
            "AGENT_STRONGER_FALLBACK_PROVIDER": None,
            "GROQ_API_KEY": "test-groq",
            "GROQ_MODEL": "test-groq-model",
            "GROQ_FALLBACK_MODEL": None,
            "GROQ_REASONING_EFFORT": None,
            "CEREBRAS_API_KEY": "test-cerebras",
            "CLOUDFLARE_ACCOUNT_ID": None,
            "CLOUDFLARE_API_TOKEN": None,
            "CLOUDFLARE_MODEL": None,
            "KILO_FREE_MODEL": None,
            "AGENT_LOCAL_MODEL": None,
            "AGENT_LOCAL_BASE_URL": None,
            "AGENT_LOCAL_API_KEY": None,
        }
        with monkeypatch.context() as setup:
            setup.setattr("dotenv.load_dotenv", lambda: None)
            for name, value in (env | overrides).items():
                if value is None:
                    setup.delenv(name, raising=False)
                else:
                    setup.setenv(name, value)
            return runpy.run_path(agent.config.__file__)

    return load


@pytest.fixture
def load_configured_providers(load_provider_config):
    def load(**overrides):
        return load_provider_config(**overrides)["PROVIDERS"]

    return load


@pytest.mark.parametrize("value, expected", [(None, 10), ("0", 0)], ids=["default", "disabled"])
def test_config_provider_overload_defer(load_provider_config, value, expected):
    assert load_provider_config(PROVIDER_OVERLOAD_DEFER_S=value)["PROVIDER_OVERLOAD_DEFER_S"] == expected


def test_config_loads_groq_fallback_with_shared_key_and_endpoint(load_configured_providers):
    baseline = load_configured_providers(GROQ_MODEL=_GROQ_PRIMARY_MODEL)
    providers = load_configured_providers(
        GROQ_MODEL=_GROQ_PRIMARY_MODEL, GROQ_FALLBACK_MODEL=_GROQ_FALLBACK_MODEL,
    )

    assert [entry for entry in providers if entry["name"] != "groq-fallback"] == baseline
    primary = next(entry for entry in providers if entry["name"] == "groq")
    fallback, = [entry for entry in providers if entry["name"] == "groq-fallback"]
    assert fallback["model"] == _GROQ_FALLBACK_MODEL
    assert fallback["api_key"] == primary["api_key"] == "test-groq"
    assert fallback["base_url"] == primary["base_url"] == "https://api.groq.com/openai/v1"


@pytest.mark.parametrize(
    "fallback_model, api_key",
    [(None, "test-groq"), (_GROQ_PRIMARY_MODEL, "test-groq"), (_GROQ_FALLBACK_MODEL, None)],
    ids=["unset", "duplicate", "no-key"],
)
def test_config_skips_unusable_groq_fallback(load_configured_providers, fallback_model, api_key):
    providers = load_configured_providers(
        GROQ_MODEL=None, GROQ_FALLBACK_MODEL=fallback_model, GROQ_API_KEY=api_key,
    )

    assert [(entry["name"], entry["model"]) for entry in providers if entry["name"].startswith("groq")] == [
        ("groq", _GROQ_PRIMARY_MODEL),
    ]


def test_config_loads_gemini_chat_fallback_with_shared_compat_settings(load_configured_providers):
    providers = load_configured_providers(
        GEMINI_CHAT_MODEL="gemini-test-primary",
        GEMINI_CHAT_FALLBACK_MODEL="  gemini-test-fallback  ",
        GROQ_MODEL="gemini-test-fallback",
        GROQ_API_KEY="test-gemini",
    )

    assert [entry["name"] for entry in providers] == [
        "gemini-chat", "gemini-gemma4-31b", "gemini-gemma4-26b", "cerebras", "groq",
        "gemini-chat-fallback",
    ]
    fallback = providers[-1]
    assert fallback["model"] == "gemini-test-fallback"
    assert fallback["api_key"] == providers[0]["api_key"] == "test-gemini"
    assert fallback["base_url"] == providers[0]["base_url"] == (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"GEMINI_CHAT_FALLBACK_MODEL": ""},
        {"GEMINI_CHAT_FALLBACK_MODEL": "  \t"},
        {"GEMINI_CHAT_FALLBACK_MODEL": "gemini-test-fallback", "GEMINI_API_KEY": None},
        {"GEMINI_CHAT_FALLBACK_MODEL": "gemma-4-26b-a4b-it"},
        {"GEMINI_CHAT_FALLBACK_MODEL": "gemma-4-31b-it"},
        {"GEMINI_CHAT_FALLBACK_MODEL": "gemini-test-primary", "GEMINI_CHAT_MODEL": "gemini-test-primary"},
    ],
    ids=["unset", "empty", "whitespace", "no-chat-key", "duplicate-26b", "duplicate-31b", "duplicate-primary"],
)
def test_config_skips_unconfigured_or_duplicate_gemini_chat_fallback(load_configured_providers, overrides):
    providers = load_configured_providers(**overrides)

    assert "gemini-chat-fallback" not in [entry["name"] for entry in providers]


@pytest.mark.parametrize(
    "overrides, expected_key, expected_provider",
    [
        ({}, "test-gemini", "gemini-stronger"),
        ({"GEMINI_API_KEY": None, "GEMINI_STRONGER_API_KEY": "test-dedicated"}, "test-dedicated", "gemini-stronger"),
        ({"GEMINI_STRONGER_MODEL": " \t", "GEMINI_STRONGER_API_KEY": "test-dedicated"}, None, "gemini-gemma4-31b"),
        ({"GEMINI_API_KEY": None}, None, "gemini-gemma4-31b"),
        ({"AGENT_STRONGER_PROVIDER": "groq"}, "test-gemini", "groq"),
    ],
    ids=["shared-key", "dedicated-key-only", "blank-model", "no-key", "explicit-provider"],
)
def test_config_gemini_stronger_route(load_provider_config, overrides, expected_key, expected_provider):
    settings = load_provider_config(**({"GEMINI_STRONGER_MODEL": _GEMINI_STRONGER_MODEL} | overrides))
    dedicated = [entry for entry in settings["PROVIDERS"] if entry["name"] == "gemini-stronger"]

    assert [(entry["model"], entry["api_key"], entry["base_url"]) for entry in dedicated] == (
        [(_GEMINI_STRONGER_MODEL, expected_key, "https://generativelanguage.googleapis.com/v1beta/openai/")]
        if expected_key else []
    )
    assert settings["AGENT_STRONGER_PROVIDER"] == expected_provider


@pytest.mark.parametrize(
    "overrides, enabled, expected_provider",
    [
        ({}, True, "openai-stronger"),
        ({"GEMINI_STRONGER_MODEL": None}, True, "openai-stronger"),
        ({"OPENAI_API_KEY": None}, False, "gemini-stronger"),
        ({"OPENAI_STRONGER_MODEL": None}, False, "gemini-stronger"),
        ({"OPENAI_STRONGER_MODEL": " \t"}, False, "gemini-stronger"),
        ({"AGENT_STRONGER_PROVIDER": "gemini-stronger"}, True, "gemini-stronger"),
    ],
    ids=["preferred-over-gemini", "openai-only", "no-key", "no-model", "blank-model", "explicit-override"],
)
def test_config_openai_stronger_route(load_provider_config, overrides, enabled, expected_provider):
    env = _OPENAI_STRONGER_ENV | {"GEMINI_STRONGER_MODEL": _GEMINI_STRONGER_MODEL} | overrides
    settings = load_provider_config(**env)
    dedicated = [entry for entry in settings["PROVIDERS"] if entry["name"] == "openai-stronger"]

    assert [(entry["model"], entry["api_key"], entry["base_url"]) for entry in dedicated] == (
        [(env["OPENAI_STRONGER_MODEL"], env["OPENAI_API_KEY"], _OPENAI_BASE_URL)] if enabled else []
    )
    assert settings["AGENT_STRONGER_PROVIDER"] == expected_provider


@pytest.mark.parametrize(
    "overrides, enabled, expected_provider",
    [
        ({}, True, "openrouter-stronger"),
        ({"OPENROUTER_API_KEY": None}, False, "gemini-gemma4-31b"),
        ({"OPENROUTER_STRONGER_MODEL": None}, False, "gemini-gemma4-31b"),
        ({"OPENROUTER_STRONGER_MODEL": " \t"}, False, "gemini-gemma4-31b"),
        ({"GEMINI_STRONGER_MODEL": _GEMINI_STRONGER_MODEL}, True, "gemini-stronger"),
        (_OPENAI_STRONGER_ENV | {"GEMINI_STRONGER_MODEL": _GEMINI_STRONGER_MODEL}, True, "openai-stronger"),
        (_OPENAI_STRONGER_ENV | {"AGENT_STRONGER_PROVIDER": "openrouter-stronger"}, True, "openrouter-stronger"),
    ],
    ids=["enabled", "no-key", "no-model", "blank-model", "gemini-first", "openai-first", "explicit-override"],
)
def test_config_openrouter_stronger_route(load_provider_config, overrides, enabled, expected_provider):
    settings = load_provider_config(**(_OPENROUTER_STRONGER_ENV | overrides))
    dedicated = [entry for entry in settings["PROVIDERS"] if entry["name"] == "openrouter-stronger"]

    assert [(entry["model"], entry["api_key"], entry["base_url"]) for entry in dedicated] == (
        [(_OPENROUTER_MODEL, "test-openrouter", _OPENROUTER_BASE_URL)] if enabled else []
    )
    assert settings["AGENT_STRONGER_PROVIDER"] == expected_provider


@pytest.mark.parametrize(("value", "expected"), [
    pytest.param(None, "", id="unset"),
    pytest.param(" \t", "", id="blank"),
    pytest.param(" openrouter-stronger ", "openrouter-stronger", id="configured"),
])
def test_config_reads_optional_stronger_fallback_provider(load_provider_config, value, expected):
    settings = load_provider_config(AGENT_STRONGER_FALLBACK_PROVIDER=value)
    assert settings["AGENT_STRONGER_FALLBACK_PROVIDER"] == expected


@pytest.mark.parametrize(
    "credentials",
    [{}, {"CLOUDFLARE_ACCOUNT_ID": "test-account"}, {"CLOUDFLARE_API_TOKEN": "test-cloudflare-token"}],
    ids=["unset", "account-only", "token-only"],
)
def test_config_skips_cloudflare_without_both_credentials(load_configured_providers, credentials):
    providers = load_configured_providers(**credentials)

    assert "cloudflare" not in [entry["name"] for entry in providers]


@pytest.mark.parametrize(
    "override, expected_model",
    [(None, _CLOUDFLARE_DEFAULT_MODEL), ("@cf/openai/gpt-oss-20b", "@cf/openai/gpt-oss-20b")],
    ids=["default-model", "model-override"],
)
def test_config_loads_cloudflare_with_both_credentials(load_configured_providers, override, expected_model):
    providers = load_configured_providers(**_CLOUDFLARE_ENV, CLOUDFLARE_MODEL=override)

    assert [(entry["model"], entry["api_key"]) for entry in providers if entry["name"] == "cloudflare"] == [
        (expected_model, "test-cloudflare-token"),
    ]


@pytest.mark.parametrize("model", [None, " \t", "kilo-auto/efficient"], ids=["unset", "blank", "paid"])
def test_config_skips_kilo_without_opt_in_to_a_free_model(load_configured_providers, model):
    providers = load_configured_providers(KILO_FREE_MODEL=model)

    assert "kilo-free" not in [entry["name"] for entry in providers]


@pytest.mark.parametrize(
    "overrides",
    [{}, {"AGENT_LOCAL_MODEL": _LOCAL_MODEL}, {"AGENT_LOCAL_BASE_URL": _LOCAL_BASE_URL}],
    ids=["neither", "model-only", "url-only"],
)
def test_config_skips_local_without_both_model_and_url(load_configured_providers, overrides):
    providers = load_configured_providers(**overrides, AGENT_LOCAL_API_KEY="test-local-key")

    assert "local" not in [entry["name"] for entry in providers]


def test_agent_constructs_configured_sdk_client_with_phase_timeouts(monkeypatch):
    """Exercise startup with the SDK's default HTTP client and a configured key."""
    monkeypatch.setattr(agent.config, "PROVIDERS", [{
        "name": "gemini-gemma4-26b", "model": "test", "api_key": "test",
        "base_url": "https://primary.test/v1",
    }])
    monkeypatch.setattr(agent.config, "PROVIDER_IDLE_READ_TIMEOUT_S", 17.0)
    [entry] = runpy.run_path(agent.__file__)["_clients"]
    client = entry["client"]
    try:
        assert client.timeout.connect == 5.0
        assert client.timeout.read == 17.0
        assert client.timeout.write == client.timeout.pool == 30.0
        assert client.max_retries == 0
    finally:
        asyncio.run(client.close())


@pytest.fixture
def provider_client(monkeypatch, tmp_db):
    sdk_client = openai.AsyncOpenAI
    entries = []

    def install(handler, *, primary_only=False, include_cerebras=False, providers=None):
        def with_mock_transport(**kwargs):
            transport = httpx.MockTransport(handler)
            return sdk_client(http_client=httpx.AsyncClient(transport=transport), **kwargs)

        if providers is None:
            providers = [
                {"name": "gemini-gemma4-26b", "model": "test", "api_key": "test", "base_url": "https://primary.test/v1"},
                {"name": "groq", "model": "test", "api_key": "test", "base_url": "https://fallback.test/v1"},
            ]
            if primary_only:
                providers.pop()
            if include_cerebras:
                providers.append({
                    "name": "cerebras", "model": "test", "api_key": "test",
                    "base_url": "https://cerebras.test/v1",
                })
        # Use the production client construction without reloading the running agent module.
        with monkeypatch.context() as setup:
            setup.setattr(agent.config, "PROVIDERS", providers)
            setup.setattr(openai, "AsyncOpenAI", with_mock_transport)
            entries.extend(runpy.run_path(agent.__file__)["_clients"])
        monkeypatch.setattr(agent, "_clients", entries)

    monkeypatch.setattr(agent, "_provider_cooldowns", {})
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "responsive")
    monkeypatch.setattr(agent.config, "PROVIDER_RATE_LIMIT_COOLDOWN_S", 60)
    monkeypatch.setattr(agent.config, "PROVIDER_STREAM_INTERRUPT_COOLDOWN_S", 10)
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0, raising=False)
    monkeypatch.setattr(agent.config, "MEMORY_PREFETCH_ENABLED", False)
    monkeypatch.setattr(agent.config, "DEBUG_LOGGING", False)
    monkeypatch.setattr(agent.config, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setattr(main, "_cache", {})
    monkeypatch.setattr(main, "_active_stream_turns", {})
    with TestClient(main.app) as client:
        yield client, install
        for entry in entries:
            client.portal.call(entry["client"].close)


@pytest.mark.parametrize("local_env", [{}, _LOCAL_ENV], ids=["without-local", "with-local"])
@pytest.mark.parametrize(
    "mode, message, expected",
    [
        (
            "responsive", "Explain why this works",
            ["gemini-gemma4-26b", "groq", "cloudflare", "gemini-chat-fallback", "gemini-gemma4-31b", "cerebras"],
        ),
        (
            "quality", "Look up the current weather",
            ["groq", "cloudflare", "gemini-chat-fallback", "gemini-gemma4-26b", "cerebras", "gemini-gemma4-31b"],
        ),
        (
            "quality", "Explain why this works",
            ["gemini-gemma4-31b", "gemini-gemma4-26b", "cerebras", "groq", "gemini-chat-fallback", "cloudflare"],
        ),
    ],
    ids=["responsive", "quality-fast", "quality-conservative"],
)
def test_configured_optional_provider_order(
    provider_client, load_configured_providers, monkeypatch, mode, message, expected, local_env
):
    _, install = provider_client
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", mode)
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_ROUTING_ENABLED", True)
    install(
        lambda request: pytest.fail(f"Unexpected request to {request.url}"),
        providers=load_configured_providers(
            **_CLOUDFLARE_ENV, **local_env, GEMINI_CHAT_FALLBACK_MODEL="gemini-test-fallback",
        ),
    )

    _, ordered = agent._ordered_clients([{"role": "user", "content": message}])

    assert [entry["name"] for entry in ordered] == expected + (["local"] if local_env else [])


@pytest.mark.parametrize(
    "mode, stronger, message, primary",
    [
        ("responsive", False, "Look up the current weather", "gemini-gemma4-26b"),
        ("responsive", False, "Explain why this works", "gemini-gemma4-26b"),
        ("responsive", True, "Look up the current weather", "gemini-gemma4-31b"),
        ("quality", False, "Look up the current weather", "groq"),
        ("quality", False, "Explain why this works", "gemini-gemma4-31b"),
    ],
    ids=["responsive-current", "responsive-deep", "stronger", "quality-fast", "quality-conservative"],
)
def test_configured_groq_fallback_follows_primary_groq(
    provider_client, load_configured_providers, monkeypatch, mode, stronger, message, primary,
):
    _, install = provider_client
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", mode)
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_ROUTING_ENABLED", True)
    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", "gemini-gemma4-31b")
    install(
        lambda request: pytest.fail(f"Unexpected request to {request.url}"),
        providers=load_configured_providers(
            **_CLOUDFLARE_ENV, GROQ_MODEL=_GROQ_PRIMARY_MODEL, GROQ_FALLBACK_MODEL=_GROQ_FALLBACK_MODEL,
        ),
    )

    _, ordered = agent._ordered_clients([{"role": "user", "content": message}], stronger=stronger)

    names = [entry["name"] for entry in ordered]
    assert names[0] == primary
    groq_index = names.index("groq")
    assert names[groq_index:groq_index + 2] == ["groq", "groq-fallback"]


def test_groq_fallback_shares_primary_startup_hedge_pool():
    assert agent._HOSTED_PROVIDER_POOLS["groq-fallback"] == agent._HOSTED_PROVIDER_POOLS["groq"]


@pytest.fixture
def recorded_backoffs(monkeypatch):
    delays = []

    async def record_backoff(delay):
        delays.append(delay)

    monkeypatch.setattr(agent.asyncio, "sleep", record_backoff)
    return delays


def _sse_chunk(*, model="test", finish_reason=None, **delta):
    payload = {
        "id": "test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


def _answer(stream=True, *, model="test", stream_finish_reason=None, answer="Fallback answer."):
    if stream:
        output = _sse_chunk(model=model, content=answer)
        if stream_finish_reason is not None:
            output += _sse_chunk(model=model, finish_reason=stream_finish_reason)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=output + b"data: [DONE]\n\n",
        )
    return httpx.Response(200, json={
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
    })


def _stream_turn(client, session_id, **turn):
    response = client.post("/chat/stream", json={"message": "hello", "session_id": session_id, **turn})
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def _length_cutoff_response(stream, **message):
    if stream:
        if "tool_calls" in message:
            message["tool_calls"] = [
                {"index": index, **call} for index, call in enumerate(message["tool_calls"])
            ]
        output = _sse_chunk(**message) if message else b""
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=output + _sse_chunk(finish_reason="length") + b"data: [DONE]\n\n",
        )
    return httpx.Response(200, json={
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", **message},
            "finish_reason": "length",
        }],
    })


def _assert_length_cutoff_detail(detail):
    assert any(reason in detail.lower() for reason in ("output limit", "token limit", "length")), detail


def test_chat_reports_length_cutoff_as_error(provider_client):
    client, install = provider_client
    install(lambda request: _length_cutoff_response(False, content="The answer begins with"), primary_only=True)

    response = client.post("/chat", json={"message": "hello", "session_id": "length-cutoff"})

    assert response.status_code == 500, response.text
    _assert_length_cutoff_detail(response.json()["detail"])


def test_stream_length_cutoff_preserves_partial_and_marks_history_failed(provider_client):
    client, install = provider_client
    partial = "The answer begins with"
    install(lambda request: _length_cutoff_response(True, content=partial), primary_only=True)

    events = _stream_turn(client, "length-cutoff")

    assert "".join(event["text"] for event in events[:-1] if event["type"] == "text_chunk") == partial
    assert events[-1]["type"] == "error", events[-1]
    assert all(event["type"] != "done" for event in events)
    detail = events[-1]["detail"]
    _assert_length_cutoff_detail(detail)

    history = db.get_history("length-cutoff")
    assert any(message["role"] == "assistant" and partial in (message.get("content") or "") for message in history)
    assert history[-1]["role"] == "assistant"
    assert history[-1].get("_failed") is True
    assert detail in history[-1]["content"]


def test_stream_reports_length_cutoff_without_text_or_tool_deltas(provider_client):
    client, install = provider_client
    install(lambda request: _length_cutoff_response(True), primary_only=True)

    events = _stream_turn(client, "length-cutoff-no-deltas")

    assert [event["type"] for event in events if event["type"] != "status"] == ["error"]
    _assert_length_cutoff_detail(events[-1]["detail"])


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_length_cutoff_does_not_dispatch_native_tool(provider_client, monkeypatch, stream):
    client, install = provider_client
    searches = []

    def search(query):
        searches.append(query)
        return "Search result."

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    # Valid arguments make the finish reason the only reason to block dispatch.
    tool_call = {
        "id": "lookup-1", "type": "function",
        "function": {"name": "web_search", "arguments": '{"query":"Austin"}'},
    }
    responses = iter((_length_cutoff_response(stream, tool_calls=[tool_call]), _answer(stream)))
    install(lambda request: next(responses), primary_only=True)

    if stream:
        events = _stream_turn(client, "length-cutoff-tool")
    else:
        response = client.post("/chat", json={"message": "hello", "session_id": "length-cutoff-tool"})

    assert searches == []
    if stream:
        assert events[-1]["type"] == "error", events[-1]
        assert not {"tool_call", "tool_result", "done"}.intersection(event["type"] for event in events)
        detail = events[-1]["detail"]
    else:
        assert response.status_code == 500, response.text
        detail = response.json()["detail"]
    _assert_length_cutoff_detail(detail)


def _exhaustion_detail(client, stream, session_id, **turn):
    if stream:
        event = _stream_turn(client, session_id, **turn)[-1]
        assert event["type"] == "error"
        return event["detail"]
    response = client.post("/chat", json={"message": "hello", "session_id": session_id, **turn})
    assert response.status_code == 500
    return response.json()["detail"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("size_status", [413, 429])
def test_provider_exhaustion_reports_each_cause(provider_client, monkeypatch, caplog, stream, size_status):
    client, install = provider_client
    requests = []
    diagnostics = {
        "primary.test": (
            429,
            "Rate limit reached for gemma-4-26b-a4b-it in org_26b_secret on tokens per minute. "
            "Limit 8000, Used 3463, Requested 5677.",
        ),
        "fallback.test": (size_status, "org_groq_secret prompt too large for openai/gpt-oss-120b"),
        "cerebras.test": (402, "org_cerebras_secret billing failed for gpt-oss-120b"),
    }
    tool_calls = [{
        "index": 0, "id": "lookup-1", "type": "function",
        "function": {"name": "web_search", "arguments": '{"query":"UT Austin"}'},
    }]
    tool_queries = []
    tool_result = "UT Austin admissions\nhttps://admissions.utexas.edu/"

    def search(query):
        tool_queries.append(query)
        return tool_result

    def handler(request):
        requests.append(request.url.host)
        if stream and len(requests) == 1:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=(
                    _sse_chunk(tool_calls=tool_calls)
                    + _sse_chunk(finish_reason="tool_calls")
                    + b"data: [DONE]\n\n"
                ),
            )
        status, diagnostic = diagnostics[request.url.host]
        return httpx.Response(status, json={"error": {"message": diagnostic}})

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, include_cerebras=True)
    detail = _exhaustion_detail(client, stream, "mixed-exhaustion")
    expected = ["primary.test"] * (2 if stream else 1)
    expected += ["fallback.test", "fallback.test", "cerebras.test"]
    assert requests == expected
    assert "gemini-gemma4-26b" in agent._provider_cooldowns
    assert "groq" not in agent._provider_cooldowns
    assert "Gemma 26B reached a chat quota or rate limit" in detail
    assert "Groq rejected the request as too large" in detail
    assert "Cerebras reported a billing issue" in detail
    assert "Shorten the request." in detail and "Wait for the quota to reset and try again." in detail
    assert "Check provider billing." not in detail
    assert "org_" not in detail and "gpt-oss" not in detail and "gemma-4-" not in detail
    assert all(diagnostic in caplog.text for _, diagnostic in diagnostics.values())
    if stream:
        assert tool_queries == ["UT Austin"]
        history = db.get_history("mixed-exhaustion")
        assert [message["role"] for message in history] == ["user", "assistant", "tool", "assistant"]
        assert history[1]["tool_calls"][0]["id"] == history[2]["tool_call_id"] == "lookup-1"
        assert history[2]["content"] == tool_result
        assert history[-1]["content"] == f"**Error:** {detail}"
        assert tool_result not in detail


@pytest.mark.parametrize("stream", [False, True])
def test_provider_exhaustion_all_cooldown(provider_client, stream):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        return _answer(stream)

    install(handler)
    agent._provider_cooldowns.update(dict.fromkeys(("gemini-gemma4-26b", "groq"), time.monotonic() + 60))
    detail = _exhaustion_detail(client, stream, "all-cooldown")
    assert requests == []
    assert "All chat providers are in cooldown" in detail
    assert "No chat request was sent" in detail
    assert "try again" in detail


@pytest.mark.parametrize("stream", [False, True])
def test_no_provider_configured_explains_key_setup(provider_client, monkeypatch, stream):
    client, _ = provider_client
    monkeypatch.setattr(agent, "_clients", [])
    detail = _exhaustion_detail(client, stream, "no-providers")
    assert detail == (
        "No providers configured. Set a chat provider API key in the server configuration and restart the server."
    )


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("ordinary_configured", [True, False], ids=["ordinary-exhausted", "dedicated-only"])
@pytest.mark.parametrize(
    "mode, message",
    [
        ("responsive", "Explain why this works"),
        ("quality", "Look up the current weather"),
        ("quality", "Explain why this works"),
    ],
    ids=["responsive", "quality-fast", "quality-conservative"],
)
def test_gemini_stronger_is_excluded_from_ordinary_routes(
    provider_client, load_configured_providers, monkeypatch, stream, ordinary_configured, mode, message,
):
    client, install = provider_client
    ordinary = load_configured_providers() if ordinary_configured else []
    dedicated = {
        "name": "gemini-stronger", "model": _GEMINI_STRONGER_MODEL,
        "api_key": "test-dedicated", "base_url": agent.config.GEMINI_BASE_URL,
    }
    requests = []

    def handler(request):
        model = json.loads(request.content)["model"]
        requests.append(model)
        return _answer(stream) if model == _GEMINI_STRONGER_MODEL else _quota_error(None)

    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", mode)
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_ROUTING_ENABLED", True)
    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", "gemini-stronger")
    install(handler, providers=[*ordinary, dedicated])

    _exhaustion_detail(client, stream, "ordinary-turn", message=message)
    assert sorted(requests) == sorted(entry["model"] for entry in ordinary)


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("override", [None, "groq"], ids=["ordinary", "stronger-with-override"])
def test_openai_stronger_is_excluded_from_unselected_routes(
    provider_client, load_provider_config, monkeypatch, stream, override,
):
    client, install = provider_client
    settings = load_provider_config(**_OPENAI_STRONGER_ENV, AGENT_STRONGER_PROVIDER=override)
    models = {entry["name"]: entry["model"] for entry in settings["PROVIDERS"]}
    requests = []

    def handler(request):
        requests.append(json.loads(request.content)["model"])
        return _quota_error(None)

    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", settings["AGENT_STRONGER_PROVIDER"])
    install(handler, providers=settings["PROVIDERS"])

    _exhaustion_detail(client, stream, "openai-unselected", stronger=override is not None)
    order = (
        ["gemini-gemma4-26b", "groq", "gemini-gemma4-31b", "cerebras"] if override is None
        else ["groq", "gemini-gemma4-31b", "gemini-gemma4-26b", "cerebras"]
    )
    assert requests == [models[name] for name in order]
    assert "openai-stronger" in models


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("override", ["openrouter-stronger", "groq"], ids=["ordinary", "unselected-stronger"])
def test_openrouter_stronger_is_excluded_from_unselected_routes(
    provider_client, load_configured_providers, monkeypatch, stream, override,
):
    client, install = provider_client
    providers = load_configured_providers()
    providers.append({
        "name": "openrouter-stronger", "model": _OPENROUTER_MODEL,
        "api_key": "test-openrouter", "base_url": _OPENROUTER_BASE_URL,
    })
    requests = []

    def handler(request):
        requests.append(json.loads(request.content)["model"])
        return _quota_error(None)

    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", override)
    install(handler, providers=providers)

    _exhaustion_detail(client, stream, "openrouter-unselected", stronger=override == "groq")

    assert set(requests) == {entry["model"] for entry in providers if entry["name"] != "openrouter-stronger"}


@pytest.mark.parametrize("stream", [False, True])
def test_provider_exhaustion_timeout_and_unavailable(provider_client, caplog, stream):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            raise httpx.ReadTimeout("private upstream timeout detail", request=request)
        return httpx.Response(403, json={"error": {"message": "private account detail"}})

    install(handler, include_cerebras=True)
    agent._provider_cooldowns["cerebras"] = time.monotonic() + 60
    detail = _exhaustion_detail(client, stream, "timeout-exhaustion")
    assert requests == ["primary.test", "fallback.test"]
    assert "Gemma 26B timed out" in detail
    assert "Groq is unavailable or access was denied" in detail
    assert "Cerebras was skipped during cooldown" in detail
    assert "try again" in detail and "check" in detail.lower()
    assert "private" not in detail
    assert "private upstream timeout detail" in caplog.text
    assert "private account detail" in caplog.text


def test_stream_exhaustion_keeps_causes_across_pre_output_fallback(provider_client, caplog):
    client, install = provider_client
    requests = []

    class IdleStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b""
            raise httpx.ReadTimeout("private stream detail")

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            return httpx.Response(429, json={"error": {"message": "quota"}})
        if request.url.host == "fallback.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=IdleStream())
        return httpx.Response(402, json={"error": {"message": "billing"}})

    install(handler, include_cerebras=True)
    detail = _exhaustion_detail(client, True, "interrupted-exhaustion")
    assert requests == ["primary.test", "fallback.test", "cerebras.test"]
    assert "Gemma 26B reached a chat quota or rate limit" in detail
    assert "Groq timed out" in detail
    assert "Cerebras reported a billing issue" in detail
    assert "was skipped" not in detail and "private stream detail" not in detail
    assert "private stream detail" in caplog.text


def test_rate_limit_falls_through_without_sdk_retry(provider_client):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            return _quota_error("60")
        return _answer()

    install(handler)
    events = _stream_turn(client, "quota")
    assert requests == ["primary.test", "fallback.test"]
    assert [e["text"] for e in events if e["type"] == "text_chunk"] == ["Fallback answer."]
    assert events[-1]["type"] == "done"
    assert events[-1]["provider"] == "groq"

    requests.clear()
    assert _stream_turn(client, "quota")[-1]["provider"] == "groq"
    assert requests == ["fallback.test"]


@pytest.fixture
def quota_timeline(monkeypatch):
    timeline = []
    started_at = now = 100.0
    wall_started_at = 1_767_225_600  # 2026-01-01 00:00:00 UTC

    def advance(seconds):
        nonlocal now
        now += seconds

    async def record_sleep(seconds):
        timeline.append(("sleep", seconds))
        advance(seconds)

    def search(query):
        timeline.append(("tool", query))
        return f"Search results for {query}."

    monkeypatch.setattr(agent, "time", SimpleNamespace(
        monotonic=lambda: now,
        time=lambda: wall_started_at + (now - started_at),
    ))
    monkeypatch.setattr(agent.asyncio, "sleep", record_sleep)
    monkeypatch.setattr(agent.config, "PROVIDER_TOOL_RETRY_MAX_WAIT_S", 10, raising=False)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    return timeline, advance


def _lookup(stream, query="Austin"):
    return _tool_call_response(stream, call_id=f"lookup-{query}", name="web_search", arguments={"query": query})


def _native_call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _tool_call_response(
    stream, *, call_id, name, arguments, stream_finish_reason="tool_calls", extra_content=None, reasoning=None,
):
    call = _native_call(call_id, name, arguments)
    if extra_content is not None:
        call["extra_content"] = extra_content
    reasoning_fields = {} if reasoning is None else {"reasoning": reasoning}
    if stream:
        output = _sse_chunk(**reasoning_fields) if reasoning_fields else b""
        output += _sse_chunk(tool_calls=[{"index": 0, **call}])
        if stream_finish_reason is not None:
            output += _sse_chunk(finish_reason=stream_finish_reason)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=output + b"data: [DONE]\n\n",
        )
    return httpx.Response(200, json={
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": None, "tool_calls": [call], **reasoning_fields},
            "finish_reason": "tool_calls",
        }],
    })


def _quota_error(retry_after, message="quota", *, remaining_tokens=None, **error_fields):
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    if remaining_tokens is not None:
        headers["x-ratelimit-remaining-tokens"] = remaining_tokens
    return httpx.Response(429, headers=headers, json={"error": {"message": message, **error_fields}})


def _google_retry_info_error(retry_delay, *, detail_type="RetryInfo"):
    return httpx.Response(429, json=[{"error": {
        "code": 429,
        "status": "RESOURCE_EXHAUSTED",
        "message": "Quota exhausted.",
        "details": [{"@type": f"type.googleapis.com/google.rpc.{detail_type}", "retryDelay": retry_delay}],
    }}])


@pytest.mark.parametrize("tail", ["gated-eof", "read-error", "cooperative-usage"])
def test_stream_dispatches_completed_tool_batch_without_waiting_for_tail(provider_client, monkeypatch, tail):
    client, install = provider_client
    release_tail = asyncio.Event()
    stream_closed = asyncio.Event()
    usage_drained = asyncio.Event()
    cooperative = tail == "cooperative-usage"
    requests = []
    followup_stream_states = []
    tool_queries = []
    args = {"query": "Austin"}
    call = {
        "id": "lookup-Austin", "type": "function",
        "function": {"name": "web_search", "arguments": json.dumps(args)},
    }
    result = "Search results for Austin:\n  Raw evidence π.\nFinal source.\n"
    answer = "Answer from the search results."

    class CompletedToolStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(tool_calls=[{"index": 0, **call}])
            yield _sse_chunk(finish_reason="tool_calls")
            if tail == "read-error":
                raise httpx.ReadError("Connection reset after completed tool batch")
            await release_tail.wait()
            if cooperative:
                usage_chunk = {
                    "id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test",
                    "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                }
                yield f"data: {json.dumps(usage_chunk)}\n\n".encode()
                usage_drained.set()

        async def aclose(self):
            stream_closed.set()

    def search(query):
        tool_queries.append(query)
        if cooperative:
            client.portal.call(release_tail.set)
        return result

    def handler(request):
        requests.append(json.loads(request.content)["messages"])
        if len(requests) == 1:
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=CompletedToolStream(),
            )
        followup_stream_states.append((stream_closed.is_set(), release_tail.is_set(), usage_drained.is_set()))
        return _answer(answer=answer, stream_finish_reason="stop")

    async def scenario():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            turn = asyncio.create_task(api.post(
                "/chat/stream", json={"message": "hello", "session_id": "completed-tool-batch"},
            ))
            try:
                done, _ = await asyncio.wait({turn}, timeout=2)
                assert done, f"Turn stalled after tool_calls with {tail} tail (executed: {tool_queries})."
                response = turn.result()
            finally:
                # On failure, let the baseline's pending body read finish before fixture teardown.
                release_tail.set()
                if not turn.done():
                    await asyncio.wait_for(turn, timeout=2)
        assert response.status_code == 200, response.text
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, primary_only=True)
    events = client.portal.call(scenario)

    assert [event for event in events if event["type"] in {"tool_call", "tool_result"}] == [
        {"type": "tool_call", "tool_call_id": call["id"], "name": "web_search", "args": args},
        {"type": "tool_result", "tool_call_id": call["id"], "name": "web_search", "result": result},
    ], events
    assert tool_queries == ["Austin"]
    (closed, tail_released, usage_consumed), = followup_stream_states
    assert closed
    assert tail_released == cooperative
    assert usage_consumed == cooperative
    initial, followup = requests
    assert followup == initial + [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "name": "web_search", "tool_call_id": call["id"], "content": result},
    ]
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == [answer]
    assert events[-1]["type"] == "done", events[-1]


@pytest.mark.parametrize(
    "finish_reason, arguments, read_error",
    [
        pytest.param(None, '{"path":"second.txt"}', False, id="missing-finish"),
        pytest.param("unknown", '{"path":"second.txt"}', False, id="unknown-finish"),
        pytest.param("tool_calls", '{"path":', False, id="malformed-json"),
        pytest.param("tool_calls", "[]", False, id="non-object-json"),
        pytest.param(None, '{"path":', True, id="mid-batch-read-error"),
    ],
)
def test_hosted_stream_discards_unusable_tool_batch_and_replays_completed_batch(
    provider_client, monkeypatch, finish_reason, arguments, read_error,
):
    client, install = provider_client
    requests = []
    executed = []
    result = "Synthetic memory list."

    def list_memories():
        executed.append("list_memories")
        return result

    def read(**kwargs):
        executed.append(kwargs)
        return "Synthetic file contents."

    def handler(request):
        host = request.url.host
        requests.append((host, json.loads(request.content)["messages"]))
        if host == "cerebras.test":
            return _answer(stream_finish_reason="stop")
        if len(requests) == 1:
            calls = [{
                "index": 0, "id": "completed", "type": "function",
                "function": {"name": "list_memories", "arguments": ""},
            }]
            terminal = "stop"
        elif len(requests) == 2:
            calls = [
                {"index": i, "id": f"discard-{i}", "type": "function",
                 "function": {"name": "workspace_read", "arguments": raw}}
                for i, raw in enumerate(('{"path":"first.txt"}', arguments))
            ]
            terminal = finish_reason
        else:
            return _quota_error(None)
        output = _sse_chunk(tool_calls=calls)
        if len(requests) == 2 and read_error:
            class InterruptedStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield output
                    raise httpx.ReadError("Connection reset during tool batch", request=request)

            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=InterruptedStream(),
            )
        if terminal is not None:
            output += _sse_chunk(finish_reason=terminal)
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=output + b"data: [DONE]\n\n",
        )

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "list_memories", list_memories)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "workspace_read", read)
    install(handler, include_cerebras=True)
    agent._provider_cooldowns["gemini-gemma4-26b"] = agent.time.monotonic() + 60
    session_id = "hosted-unusable-tool-batch"

    events = _stream_turn(client, session_id)

    assert executed == ["list_memories"]
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == "cerebras"
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Fallback answer."]
    assert [event for event in events if event["type"] in {"tool_call", "tool_result"}] == [
        {"type": "tool_call", "tool_call_id": "completed", "name": "list_memories", "args": {}},
        {"type": "tool_result", "tool_call_id": "completed", "name": "list_memories", "result": result},
    ]
    assert [host for host, _ in requests] == ["fallback.test", "fallback.test", "cerebras.test"]
    completed_messages = requests[0][1] + [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "completed", "type": "function", "function": {"name": "list_memories", "arguments": "{}"},
        }]},
        {"role": "tool", "name": "list_memories", "tool_call_id": "completed", "content": result},
    ]
    assert requests[1][1] == requests[2][1] == completed_messages
    assert db.get_history(session_id) == [
        *completed_messages[1:], {"role": "assistant", "content": "Fallback answer."},
    ]


def _assert_compact_retry_keeps_tools(rejected, retry):
    system = retry["messages"][0]
    assert system["role"] == "system"
    assert len(system["content"]) < len(rejected["messages"][0]["content"])
    assert retry == {**rejected, "messages": [system, *rejected["messages"][1:]]}
    assert retry["tools"] and retry["tool_choice"] == "auto"
    assistant, tool = retry["messages"][-2:]
    assert assistant["tool_calls"][0]["id"] == "lookup-Austin"
    assert tool == {
        "role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin",
        "content": "Search results for Austin.",
    }


_GROQ_TPM = "Rate limit reached for model on tokens per minute (TPM): Limit 8000, Used 4383, Requested 5114"
_GROQ_SHORT_TPM = "Rate limit reached on tokens per minute (TPM): Limit 8000, Used 5255, Requested 3130."


def _assert_answer(client, stream, session_id, provider, *, answer="Fallback answer.", **turn):
    if stream:
        events = _stream_turn(client, session_id, **turn)
        assert events[-1]["type"] == "done", events[-1]
        assert events[-1]["provider"] == provider
        assert [e["text"] for e in events if e["type"] == "text_chunk"] == [answer]
    else:
        response = client.post("/chat", json={"message": "hello", "session_id": session_id, **turn})
        assert response.status_code == 200, response.text
        assert response.json()["provider"] == provider
        assert response.json()["response"] == answer


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_groq_qwen_reasoning_survives_retry_and_tool_continuation(
    provider_client, load_configured_providers, quota_timeline, monkeypatch, stream,
):
    client, install = provider_client
    timeline, _ = quota_timeline
    requests = []
    reasoning = "Private fixture reasoning."

    def handler(request):
        assert request.url.host == "api.groq.com"
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        if len(requests) == 2:
            return _tool_call_response(
                stream, call_id="lookup-Austin", name="web_search", arguments={"query": "Austin"},
                stream_finish_reason="tool_calls", reasoning=reasoning,
            )
        return _answer(stream, model=_GROQ_QWEN_MODEL)

    monkeypatch.setattr(agent.config, "GROQ_REASONING_EFFORT", "medium", raising=False)
    providers = load_configured_providers(GROQ_MODEL=_GROQ_QWEN_MODEL)
    install(handler, providers=[entry for entry in providers if entry["name"] == "groq"])

    if stream:
        events = _stream_turn(client, "groq-qwen-tools")
        assert events[-1]["type"] == "done" and events[-1]["provider"] == "groq", events[-1]
        assert any(event["type"] == "status" and event["stage"] == "reasoning" for event in events)
        assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Fallback answer."]
    else:
        _assert_answer(client, stream, "groq-qwen-tools", "groq")

    initial, retry, continuation = requests
    assert timeline == [("sleep", 1), ("tool", "Austin")]
    assert initial == retry
    assert initial["model"] == _GROQ_QWEN_MODEL and initial.get("stream", False) is stream
    assert initial["tools"] and initial["tool_choice"] == "auto"
    assistant, tool = continuation["messages"][-2:]
    assert assistant["role"] == "assistant" and assistant["tool_calls"][0]["id"] == "lookup-Austin"
    assert tool == {
        "role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin",
        "content": "Search results for Austin.",
    }
    assert continuation == {**initial, "messages": [*initial["messages"], assistant, tool]}
    assert initial.get("reasoning_effort") == "medium"
    assert initial.get("reasoning_format") == "parsed"


@pytest.mark.parametrize(
    "model, effort",
    [(_GROQ_QWEN_MODEL, None), (f"{_GROQ_QWEN_MODEL}-preview", "high")],
    ids=["unset-effort", "unsupported-model"],
)
def test_groq_omits_reasoning_fields_without_supported_model_and_effort(
    provider_client, load_provider_config, monkeypatch, model, effort,
):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return _answer(False, model=model)

    settings = load_provider_config(GROQ_MODEL=model, GROQ_REASONING_EFFORT=effort)
    monkeypatch.setattr(agent.config, "GROQ_REASONING_EFFORT", settings["GROQ_REASONING_EFFORT"])
    install(handler, providers=[entry for entry in settings["PROVIDERS"] if entry["name"] == "groq"])

    _assert_answer(client, False, "groq-no-reasoning", "groq")

    body, = requests
    assert body["model"] == model
    assert {"reasoning_effort", "reasoning_format"}.isdisjoint(body)


@pytest.mark.parametrize(
    "model, effort",
    [
        (_GROQ_QWEN_MODEL, "high"),
        ("openai/gpt-oss-120b", "medium"),
        ("openai/gpt-oss-20b", "low"),
        ("meta-models/muse-spark-open", "high"),
    ],
)
def test_groq_stronger_reasoning_does_not_leak_to_gemini_fallback(
    provider_client, load_provider_config, monkeypatch, model, effort,
):
    client, install = provider_client
    requests = []

    def handler(request):
        host = request.url.host
        requests.append((host, json.loads(request.content)))
        if host == "api.groq.com":
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        return _answer(False, model=model)

    settings = load_provider_config(
        GROQ_MODEL=model, GROQ_REASONING_EFFORT=effort, GEMINI_CHAT_MODEL=model,
        AGENT_STRONGER_PROVIDER="groq",
    )
    for name in ("GROQ_REASONING_EFFORT", "AGENT_STRONGER_PROVIDER"):
        monkeypatch.setattr(agent.config, name, settings[name])
    install(handler, providers=[entry for entry in settings["PROVIDERS"] if entry["name"] in {"groq", "gemini-chat"}])

    _assert_answer(client, False, "groq-reasoning-fallback", "gemini-chat", stronger=True)

    (groq_host, groq), (gemini_host, gemini) = requests
    assert (groq_host, gemini_host) == ("api.groq.com", "generativelanguage.googleapis.com")
    assert groq["model"] == gemini["model"] == model
    assert groq["reasoning_effort"] == effort
    if model == _GROQ_QWEN_MODEL:
        assert groq["reasoning_format"] == "parsed"
    else:
        assert "reasoning_format" not in groq
    assert {"reasoning_effort", "reasoning_format"}.isdisjoint(gemini)


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    ("size_status", "size_error"),
    [
        (400, {"message": "Request too large for the model context length."}),
        (413, {"message": "Request too large for the model context length."}),
        (429, {"message": "Request rejected.", "code": "request_too_large"}),
    ],
    ids=["context-400", "context-413", "size-code-429"],
)
@pytest.mark.parametrize("use_fallback", [False, True], ids=["same-provider", "fallback"])
def test_provider_reuses_accepted_compact_context_within_turn(
    provider_client, monkeypatch, stream, size_status, size_error, use_fallback,
):
    client, install = provider_client
    monkeypatch.setattr(agent.config, "PROVIDER_OVERLOAD_DEFER_S", 0, raising=False)
    session_id = "reuse-provider-context-fit"
    prior_history = [
        {"role": "user", "content": "Which campus are we discussing?"},
        {"role": "assistant", "content": "The Austin campus."},
    ]
    db.append_turn(session_id, prior_history[0]["content"], prior_history)
    user_message = {"role": "user", "content": "Find the accessible entrance."}
    next_message = {"role": "user", "content": "When does it close?"}
    memory = "Prefers routes with ramps."
    result = '  Réception: "South entrance"\nRoute: A\\B\n'
    searches = []
    requests = []

    async def prefetch(text, history):
        return [memory] if text == user_message["content"] else []

    def search(query):
        searches.append(query)
        return result

    def handler(request):
        host = request.url.host
        body = json.loads(request.content)
        requests.append((host, body))
        messages = body["messages"]
        if host == "fallback.test" or messages[-1] == next_message:
            return _answer(stream)
        if prior_history[0] in messages:
            return httpx.Response(size_status, json={"error": size_error})
        if messages[-1] == user_message:
            return _lookup(stream)
        if use_fallback:
            return httpx.Response(503, json={"error": {"message": "Temporarily unavailable"}})
        return _answer(stream)

    monkeypatch.setattr(agent, "_prefetch_memories", prefetch)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler)

    _assert_answer(
        client, stream, session_id, "groq" if use_fallback else "gemini-gemma4-26b",
        message=user_message["content"],
    )
    _assert_answer(client, stream, session_id, "gemini-gemma4-26b", message=next_message["content"])

    full, compact, continuation = (body for _, body in requests[:3])
    memory_message = full["messages"][-2]
    assert memory_message["role"] == "user" and memory in memory_message["content"]
    assert full["messages"][1:] == [*prior_history, memory_message, user_message]
    assert compact["messages"][1:] == [memory_message, user_message]
    assert searches == ["Austin"]

    assistant, tool = continuation["messages"][-2:]
    assert assistant["role"] == "assistant" and assistant["tool_calls"] == [{
        "id": "lookup-Austin", "type": "function",
        "function": {"name": "web_search", "arguments": '{"query": "Austin"}'},
    }]
    assert tool == {
        "role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin", "content": result,
    }
    if use_fallback:
        fallback_host, fallback = requests[-2]
        assert fallback_host == "fallback.test"
        assert fallback["messages"] == [*full["messages"], assistant, tool]

    replayed_assistant = assistant if assistant.get("content") is not None else {
        "role": "assistant", "tool_calls": assistant["tool_calls"],
    }
    next_host, next_body = requests[-1]
    assert next_host == "primary.test"
    assert next_body["messages"] == [
        full["messages"][0], *prior_history, user_message, replayed_assistant, tool,
        {"role": "assistant", "content": "Fallback answer."}, next_message,
    ]

    assert continuation["messages"][1:-2] == compact["messages"][1:], (
        "The first post-tool request must reuse the accepted history slice."
    )
    assert continuation == {**compact, "messages": [*compact["messages"], assistant, tool]}
    assert [host for host, _ in requests] == [
        "primary.test", "primary.test", "primary.test",
        *(["fallback.test"] if use_fallback else []), "primary.test",
    ]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("custom_provider", [False, True], ids=["31b", "configured"])
def test_stronger_send_keeps_evidence_through_fallback_and_only_affects_one_turn(
    provider_client, load_configured_providers, monkeypatch, stream, custom_provider
):
    client, install = provider_client
    requests = []
    searches = []
    candidates = load_configured_providers(GEMINI_CHAT_FALLBACK_MODEL="strong-model")
    providers = [entry for entry in candidates if entry["name"].startswith("gemini-")]
    strong = "gemini-chat-fallback" if custom_provider else "gemini-gemma4-31b"
    fallback = "gemini-gemma4-31b" if custom_provider else "gemini-gemma4-26b"
    models = {entry["name"]: entry["model"] for entry in providers}
    result = "The south entrance closes at 8 p.m."

    async def prefetch(text, history):
        return ["Use the south entrance when possible."]

    def search(query):
        searches.append(query)
        return result

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return _tool_call_response(stream, call_id="entrance", name="web_search", arguments={"query": "hours"})
        if len(requests) == 2:
            return _quota_error(None, "Daily quota exceeded")
        return _answer(stream)

    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", strong)
    monkeypatch.setattr(agent, "_prefetch_memories", prefetch)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, providers=providers)
    session_id = "stronger-turn"
    _assert_answer(client, stream, session_id, fallback, stronger=True, message="Find campus hours.")
    _assert_answer(client, stream, session_id, "gemini-gemma4-26b", message="Thanks.")

    assert [request["model"] for request in requests] == [
        models[strong], models[strong], models[fallback], models["gemini-gemma4-26b"],
    ]
    assert searches == ["hours"]
    assert "Use the south entrance when possible." in requests[0]["messages"][-2]["content"]
    assert requests[2]["messages"] == requests[1]["messages"]
    assert requests[2]["messages"][-1] == {
        "role": "tool", "name": "web_search", "tool_call_id": "entrance", "content": result,
    }
    assert db.get_history(session_id)[0] == {"role": "user", "content": "Find campus hours."}


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_configured_stronger_fallback_reuses_completed_tool_exchange(
    provider_client, load_provider_config, monkeypatch, stream,
):
    client, install = provider_client
    fallback = "openrouter-stronger"
    settings = load_provider_config(
        **_OPENAI_STRONGER_ENV, **_OPENROUTER_STRONGER_ENV,
        GEMINI_STRONGER_MODEL=_GEMINI_STRONGER_MODEL, GEMINI_STRONGER_API_KEY="test-dedicated",
        AGENT_STRONGER_PROVIDER="gemini-stronger", AGENT_STRONGER_FALLBACK_PROVIDER=fallback,
    )
    requests = []
    searches = []
    query = "library hours"
    evidence = "The library closes at 8 p.m. Source: https://campus.example/library"
    answer = "The library closes at 8 p.m."

    def search(query):
        searches.append(query)
        return evidence

    def handler(request):
        body = json.loads(request.content)
        requests.append((request, body))
        if body["model"] == _GEMINI_STRONGER_MODEL:
            if len(requests) == 1:
                return _tool_call_response(
                    stream, call_id="library", name="web_search", arguments={"query": query},
                )
            return _quota_error(None)
        return _answer(stream, answer=answer)

    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", settings["AGENT_STRONGER_PROVIDER"])
    monkeypatch.setattr(
        agent.config, "AGENT_STRONGER_FALLBACK_PROVIDER",
        settings.get("AGENT_STRONGER_FALLBACK_PROVIDER", fallback), raising=False,
    )
    monkeypatch.setattr(agent.config, "OPENROUTER_STRONGER_EFFORT", settings["OPENROUTER_STRONGER_EFFORT"])
    monkeypatch.setattr(agent.config, "OPENROUTER_STRONGER_UPSTREAM", settings["OPENROUTER_STRONGER_UPSTREAM"])
    monkeypatch.setattr(agent.config, "AGENT_PARALLEL_TOOL_CALLS", True)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, providers=settings["PROVIDERS"])

    session_id = "configured-stronger-fallback"
    _assert_answer(client, stream, session_id, fallback, answer=answer, stronger=True, message="Find library hours.")
    _assert_answer(client, stream, session_id, "gemini-gemma4-26b", answer=answer, message="Thanks.")

    assert [body["model"] for _, body in requests] == [
        _GEMINI_STRONGER_MODEL, _GEMINI_STRONGER_MODEL, _OPENROUTER_MODEL, "gemma-4-26b-a4b-it",
    ]
    assert searches == [query]
    (_, initial), (_, rejected), (backup_request, backup), _ = requests
    assert str(backup_request.url) == f"{_OPENROUTER_BASE_URL}/chat/completions"
    assert backup_request.headers["Authorization"] == "Bearer test-openrouter"
    assert backup["provider"] == {"zdr": True, "data_collection": "deny", "require_parameters": True}
    assert "parallel_tool_calls" not in backup
    assert rejected["parallel_tool_calls"] is True
    assert backup["tools"] == rejected["tools"] == initial["tools"]
    assert backup["tool_choice"] == rejected["tool_choice"] == "auto"
    assert backup["messages"] == rejected["messages"]
    assert backup["messages"][:-2] == initial["messages"]
    assistant, tool = backup["messages"][-2:]
    assert assistant["tool_calls"] == [_native_call("library", "web_search", {"query": query})]
    assert tool == {"role": "tool", "name": "web_search", "tool_call_id": "library", "content": evidence}


@pytest.mark.parametrize(
    "stream, stream_finish_reason",
    [(False, None), (True, "tool_calls"), (True, "stop")],
    ids=["chat", "stream", "stream-stop"],
)
def test_gemini_stronger_uses_separate_auth_and_replays_its_signature(
    provider_client, load_provider_config, monkeypatch, stream, stream_finish_reason,
):
    client, install = provider_client
    settings = load_provider_config(GEMINI_STRONGER_MODEL=_GEMINI_STRONGER_MODEL, GEMINI_STRONGER_API_KEY="test-dedicated")
    requests = []
    searches = []
    signature = {"google": {"thought_signature": "fixture-signature"}}

    def search(query):
        searches.append(query)
        return "The library closes at 8 p.m."

    def handler(request):
        body = json.loads(request.content)
        requests.append((request.headers["Authorization"], body))
        if body["model"] == _GEMINI_STRONGER_MODEL:
            if body["messages"][-1]["role"] == "user":
                # Gemini's OpenAI-compatible stream can explicitly finish a valid tool batch with stop.
                return _tool_call_response(
                    stream, call_id="signed-lookup", name="web_search", arguments={"query": "library hours"},
                    stream_finish_reason=stream_finish_reason, extra_content=signature,
                )
            return _quota_error(None)
        return _answer(stream)

    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", settings["AGENT_STRONGER_PROVIDER"])
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, providers=settings["PROVIDERS"])
    session_id = "dedicated-stronger-turn"

    _assert_answer(client, stream, session_id, "gemini-gemma4-31b", stronger=True, message="Find library hours.")
    _assert_answer(client, stream, session_id, "gemini-gemma4-26b", message="Thanks.")

    assert [(auth, body["model"]) for auth, body in requests] == [
        ("Bearer test-dedicated", _GEMINI_STRONGER_MODEL),
        ("Bearer test-dedicated", _GEMINI_STRONGER_MODEL),
        ("Bearer test-gemini", "gemma-4-31b-it"),
        ("Bearer test-gemini", "gemma-4-26b-a4b-it"),
    ]
    assert searches == ["library hours"]
    signed_call = requests[1][1]["messages"][-2]["tool_calls"][0]
    assert signed_call["extra_content"] == signature
    fallback_messages = requests[2][1]["messages"]
    assert fallback_messages[-2]["tool_calls"] == [{
        "id": "signed-lookup", "type": "function", "function": signed_call["function"],
    }]
    assert fallback_messages[-1] == requests[1][1]["messages"][-1] == {
        "role": "tool", "name": "web_search", "tool_call_id": "signed-lookup",
        "content": "The library closes at 8 p.m.",
    }
    assert "fixture-signature" not in json.dumps(db.get_history(session_id))


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    "effort, upstream, fall_back, text_only",
    [
        (None, None, False, True),
        ("low", "decart/fp4", True, False),
        ("high", None, False, False),
        ("max", "decart/fp4", False, False),
    ],
    ids=["defaults", "pinned-low-fallback", "unpinned-high", "pinned-max"],
)
def test_openrouter_stronger_replays_reasoning_details_for_tool_continuation(
    provider_client, load_provider_config, monkeypatch, stream, effort, upstream, fall_back, text_only,
):
    client, install = provider_client
    requests = []
    queries = []
    query = "library hours"
    result = "The library closes at 8 p.m."
    raw_reasoning = "private-reasoning-text"
    details = [
        {"type": "reasoning.text", "text": "private-reasoning-detail", "index": 0},
        {"type": "reasoning.encrypted", "data": "private-reasoning-data", "index": 1},
    ]
    call = {
        "id": "library-lookup", "type": "function",
        "function": {"name": "web_search", "arguments": json.dumps({"query": query})},
    }

    def search(query):
        queries.append(query)
        return result

    def handler(request):
        body = json.loads(request.content)
        requests.append((request, body))
        if request.url.host != "openrouter.ai":
            return _answer(stream)
        if len(requests) != 1:
            return _quota_error(None) if fall_back else _answer(stream, model=_OPENROUTER_MODEL)
        if stream:
            first = {"reasoning": raw_reasoning[:8]} if text_only else {"reasoning_details": [details[0]]}
            second = {"reasoning": raw_reasoning[8:]} if text_only else {"reasoning_details": [details[1]]}
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"},
                content=(
                    _sse_chunk(model=_OPENROUTER_MODEL, role="assistant", **first)
                    + _sse_chunk(model=_OPENROUTER_MODEL, tool_calls=[{"index": 0, **call}], **second)
                    + _sse_chunk(model=_OPENROUTER_MODEL, finish_reason="tool_calls")
                    + b"data: [DONE]\n\n"
                ),
            )
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": _OPENROUTER_MODEL,
            "choices": [{
                "index": 0, "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant", "content": None, "tool_calls": [call],
                    "reasoning": raw_reasoning, **({} if text_only else {"reasoning_details": details}),
                },
            }],
        })

    settings = load_provider_config(
        **_OPENROUTER_STRONGER_ENV, OPENROUTER_STRONGER_EFFORT=effort, OPENROUTER_STRONGER_UPSTREAM=upstream,
    )
    for name in ("AGENT_STRONGER_PROVIDER", "OPENROUTER_STRONGER_EFFORT", "OPENROUTER_STRONGER_UPSTREAM"):
        if name in settings:
            monkeypatch.setattr(agent.config, name, settings[name])
    monkeypatch.setattr(agent.config, "AGENT_PARALLEL_TOOL_CALLS", True)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, providers=settings["PROVIDERS"])
    session_id = "openrouter-stronger-tool-turn"
    expected_provider = "gemini-gemma4-31b" if fall_back else "openrouter-stronger"
    if stream:
        events = _stream_turn(client, session_id, stronger=True)
        assert events[-1]["type"] == "done", events[-1]
        assert events[-1]["provider"] == expected_provider
        assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Fallback answer."]
        assert any(event.get("stage") == "reasoning" for event in events)
        public_payload = json.dumps(events)
    else:
        response = client.post("/chat", json={"message": "hello", "session_id": session_id, "stronger": True})
        assert response.status_code == 200, response.text
        assert response.json()["provider"] == expected_provider
        assert response.json()["response"] == "Fallback answer."
        public_payload = response.text

    _assert_answer(client, stream, session_id, "gemini-gemma4-26b", message="Thanks.")
    assert queries == [query]
    assert [request.url.host for request, _ in requests] == [
        "openrouter.ai", "openrouter.ai", *(["generativelanguage.googleapis.com"] if fall_back else []),
        "generativelanguage.googleapis.com",
    ]
    policy = {"zdr": True, "data_collection": "deny", "require_parameters": True}
    if upstream:
        policy.update(only=[upstream], allow_fallbacks=False)
    for request, body in requests[:2]:
        assert request.method == "POST"
        assert str(request.url) == f"{_OPENROUTER_BASE_URL}/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-openrouter"
        assert body["model"] == _OPENROUTER_MODEL
        assert body.get("stream", False) is stream
        assert body["provider"] == policy
        if effort:
            assert body["reasoning"] == {"effort": effort}
        else:
            assert "reasoning" not in body
        assert {"parallel_tool_calls", "reasoning_effort", "reasoning_details"}.isdisjoint(body)
        assert body["tool_choice"] == "auto"
        assert any(tool["function"]["name"] == "web_search" for tool in body["tools"])

    initial, continuation = (body for _, body in requests[:2])
    prior_messages = initial["messages"]
    assert continuation["messages"][:-2] == prior_messages
    assert all("reasoning_details" not in message for message in prior_messages)
    assistant, tool = continuation["messages"][-2:]
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"] == [call]
    if text_only:
        assert assistant["reasoning"] == raw_reasoning
        assert "reasoning_details" not in assistant
    else:
        assert assistant["reasoning_details"] == details
        assert "reasoning" not in assistant
    assert tool == {"role": "tool", "tool_call_id": call["id"], "name": "web_search", "content": result}
    if fall_back:
        assert requests[2][1]["messages"] == [
            *prior_messages, {key: value for key, value in assistant.items() if key != "reasoning_details"}, tool,
        ]
    for request, body in requests[2:]:
        assert request.headers["Authorization"] == "Bearer test-gemini"
        assert body["parallel_tool_calls"] is True
        assert {"provider", "reasoning", "reasoning_effort"}.isdisjoint(body)

    for payload in (public_payload, json.dumps(db.get_history(session_id)),
                    *(json.dumps(body) for _, body in requests[2:])):
        assert "reasoning_details" not in payload
        assert "private-reasoning-" not in payload


def _responses_api_reply(stream, *, response_id, request_body, output,
                         status="completed", incomplete_details=None, end_stream=True):
    response = {
        "id": response_id,
        "object": "response",
        "created_at": 0,
        "status": status,
        "error": None,
        "incomplete_details": incomplete_details,
        "model": request_body["model"],
        "output": output,
        "parallel_tool_calls": request_body.get("parallel_tool_calls", True),
        "tool_choice": "auto",
        "tools": request_body.get("tools", []),
    }
    if not stream:
        return httpx.Response(200, json=response)

    events = [{"type": "response.created", "response": dict(response, status="in_progress", output=[])}]
    if output and output[0]["type"] == "reasoning":
        events.append({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"type": "reasoning", "id": output[0]["id"], "summary": [], "status": "in_progress"},
        })
    # The completed snapshot carries the full tool arguments and final text.
    if end_stream:
        events.append({"type": f"response.{status}", "response": response})
    content = "".join(
        f"event: {event['type']}\ndata: {json.dumps(dict(event, sequence_number=index))}\n\n"
        for index, event in enumerate(events)
    )
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=content)


def _responses_message_text(item):
    content = item["content"]
    return content if isinstance(content, str) else "".join(part["text"] for part in content)


@pytest.mark.parametrize("terminal", ["length", "content-filter", "disconnect"])
def test_openai_stronger_does_not_dispatch_incomplete_tool_batches(
    provider_client, load_provider_config, monkeypatch, terminal,
):
    client, install = provider_client
    settings = load_provider_config(**_OPENAI_STRONGER_ENV)
    searches = []
    requests = []
    call = {
        "type": "function_call", "id": "fc_partial", "call_id": "call_partial",
        "name": "web_search", "arguments": '{"query":"example"}', "status": "incomplete",
    }
    status = "incomplete" if terminal != "disconnect" else "completed"
    reason = "max_output_tokens" if terminal == "length" else "content_filter"

    def handler(request):
        requests.append(request.url.host)
        if request.url.host != "api.openai.com":
            return _answer(True)
        return _responses_api_reply(
            True, response_id="resp_partial", request_body=json.loads(request.content), output=[call],
            status=status, incomplete_details={"reason": reason} if status == "incomplete" else None,
            end_stream=terminal != "disconnect",
        )

    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", settings["AGENT_STRONGER_PROVIDER"])
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", searches.append)
    install(handler, providers=settings["PROVIDERS"])

    if terminal == "disconnect":
        _assert_answer(client, True, "openai-disconnected", "gemini-gemma4-31b", stronger=True)
        assert len(requests) == 2
    else:
        detail = _exhaustion_detail(client, True, "openai-incomplete", stronger=True)
        assert detail == (agent.REPLY_LENGTH_ERROR if terminal == "length" else agent.openai_responses.FILTER_ERROR)
        assert requests == ["api.openai.com"]
    assert searches == []


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("parallel_tools", [False, True], ids=["serial-tools", "parallel-tools"])
def test_openai_stronger_responses_tool_round_trip(
    provider_client, load_provider_config, monkeypatch, tmp_system_prompt, stream, parallel_tools,
):
    client, install = provider_client
    settings = load_provider_config(**_OPENAI_STRONGER_ENV, GEMINI_STRONGER_MODEL=_GEMINI_STRONGER_MODEL)
    requests = []
    searches = []
    message = "Find library hours."
    result = "Main library schedule: open until 8 p.m."
    answer = "The main library closes at 8 p.m."
    arguments = {"query": "library hours"}
    reasoning = {
        "type": "reasoning", "id": "rs_library", "summary": [], "encrypted_content": "fixture-ciphertext",
    }
    tool_call = {
        "type": "function_call", "id": "fc_library", "call_id": "call_library", "status": "completed",
        "name": "web_search", "arguments": json.dumps(arguments),
    }
    final_message = {
        "type": "message", "id": "msg_library", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": answer, "annotations": []}],
    }

    async def prefetch(_, __):
        return ["Prefers short answers about library hours."]

    def search(query):
        searches.append(query)
        return result

    def handler(request):
        body = json.loads(request.content)
        requests.append((request.method, str(request.url), request.headers["Authorization"], body))
        if request.url.host != "api.openai.com":
            return _answer(stream)
        response_id, output = (
            ("resp_tool", [reasoning, tool_call]) if len(requests) == 1 else ("resp_answer", [final_message])
        )
        return _responses_api_reply(stream, response_id=response_id, request_body=body, output=output)

    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", settings["AGENT_STRONGER_PROVIDER"])
    monkeypatch.setattr(agent.config, "AGENT_PARALLEL_TOOL_CALLS", parallel_tools)
    monkeypatch.setattr(agent, "_prefetch_memories", prefetch)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, providers=settings["PROVIDERS"])
    session_id = "openai-stronger-tool-turn"
    db.append_turn(session_id, "Which library?", [
        {"role": "user", "content": "Which library?"},
        {"role": "assistant", "content": "The main library."},
    ])

    _assert_answer(client, stream, session_id, "openai-stronger", answer=answer, stronger=True, message=message,
                   attachments=[{"type": "text", "filename": "note.txt", "content": "Check the main library."}])
    _assert_answer(client, stream, session_id, "gemini-gemma4-26b", message="Thanks.")

    assert [(method, url, auth) for method, url, auth, _ in requests] == [
        ("POST", f"{_OPENAI_BASE_URL}/responses", "Bearer test-openai"),
        ("POST", f"{_OPENAI_BASE_URL}/responses", "Bearer test-openai"),
        ("POST", f"{agent.config.GEMINI_BASE_URL}chat/completions", "Bearer test-gemini"),
    ]
    assert searches == ["library hours"]
    initial, followup, ordinary = [body for _, _, _, body in requests]
    for body in (initial, followup):
        assert body["model"] == _OPENAI_STRONGER_ENV["OPENAI_STRONGER_MODEL"]
        assert body.get("stream", False) is stream
        assert body["store"] is False
        assert body.get("previous_response_id") is None
        assert body["reasoning"]["effort"] == "low"
        assert body["parallel_tool_calls"] is parallel_tools
        assert "reasoning.encrypted_content" in body["include"]
        assert body["tools"] == [
            {"type": schema["type"], **schema["function"], "strict": False}
            for schema in agent.TOOL_SCHEMAS
        ]
    assert "# Test system prompt" in json.dumps([initial.get("instructions"), initial["input"]])
    assert [
        (item["role"], _responses_message_text(item))
        for item in initial["input"] if item.get("role") in {"user", "assistant"}
    ] == [
        ("user", "Which library?"), ("assistant", "The main library."),
        ("user", "[Memory: prefetched context]\n- Prefers short answers about library hours."),
        ("user", "[File: note.txt]\nCheck the main library." + message),
    ]
    assert followup.get("instructions") == initial.get("instructions")
    assert followup["input"][:len(initial["input"])] == initial["input"]
    replayed_reasoning, replayed_call, tool_output = followup["input"][len(initial["input"]):]
    assert {field: replayed_reasoning[field] for field in reasoning} == reasoning
    assert replayed_call["type"] == "function_call"
    assert replayed_call["call_id"] == tool_call["call_id"]
    assert replayed_call["name"] == "web_search"
    assert json.loads(replayed_call["arguments"]) == arguments
    assert tool_output["type"] == "function_call_output"
    assert tool_output["call_id"] == tool_call["call_id"]
    assert tool_output["output"] == result
    assert ordinary["model"] == "gemma-4-26b-a4b-it"
    assert ordinary["messages"][-3] == {"role": "assistant", "content": answer}
    assert ordinary["messages"][-1] == {"role": "user", "content": "Thanks."}
    assert reasoning["encrypted_content"] not in json.dumps(ordinary)
    persisted = json.dumps(db.get_history(session_id))
    assert reasoning["encrypted_content"] not in persisted
    assert "Prefers short answers" not in persisted


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_configured_gemini_chat_fallback_resumes_tool_step_after_429s(
    provider_client, load_configured_providers, monkeypatch, stream
):
    client, install = provider_client
    requests = []
    searches = []
    memory = "Prefers the accessible entrance."
    search_result = '  Réception: "South entrance"\nRoute: A\\B\n'

    async def prefetch(_, __):
        return [memory]

    def search(query):
        searches.append(query)
        return search_result

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        model = body["model"]
        if len(requests) == 1:
            return _lookup(stream)
        if model == "gemma-4-26b-a4b-it":
            return _quota_error("5")
        if model == "test-groq-model":
            return _quota_error("5", _GROQ_TPM)
        return _answer(stream, model=model)

    monkeypatch.setattr(agent, "_prefetch_memories", prefetch)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, providers=load_configured_providers(GEMINI_CHAT_FALLBACK_MODEL="gemini-test-fallback"))

    _assert_answer(client, stream, "gemini-chat-fallback-tool-step", "gemini-chat-fallback")
    assert searches == ["Austin"]
    assert [body["model"] for body in requests] == [
        "gemma-4-26b-a4b-it", "gemma-4-26b-a4b-it", "test-groq-model", "gemini-test-fallback",
    ]

    initial, gemma_continuation, groq_continuation, fallback = requests
    messages = fallback["messages"]
    assert messages == gemma_continuation["messages"] == groq_continuation["messages"]
    assert messages[:-2] == initial["messages"]
    assert fallback["tools"] and fallback["tool_choice"] == "auto"
    memory_message, _, assistant_call, tool_result = messages[-4:]
    assert memory_message["role"] == "user" and memory in memory_message["content"]
    assert assistant_call["role"] == "assistant"
    assert assistant_call["tool_calls"] == [{
        "id": "lookup-Austin",
        "type": "function",
        "function": {"name": "web_search", "arguments": json.dumps({"query": "Austin"})},
    }]
    assert tool_result == {
        "role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin", "content": search_result,
    }


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_configured_groq_fallback_resumes_tool_step_after_model_429(
    provider_client, load_provider_config, quota_timeline, monkeypatch, stream,
):
    client, install = provider_client
    timeline, _ = quota_timeline
    requests = []

    def handler(request):
        assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-groq"
        body = json.loads(request.content)
        model = body["model"]
        requests.append(body)
        timeline.append(("request", model))
        if model == _GROQ_PRIMARY_MODEL:
            if len(requests) == 1:
                return _lookup(stream)
            return _quota_error(
                "2", f"Rate limit reached for model `{model}` on tokens per minute (TPM).",
                code="rate_limit_exceeded",
            )
        assert model == _GROQ_FALLBACK_MODEL
        return _answer(stream, model=model)

    settings = load_provider_config(
        GEMINI_API_KEY=None, CEREBRAS_API_KEY=None, GROQ_MODEL=_GROQ_PRIMARY_MODEL,
        GROQ_FALLBACK_MODEL=_GROQ_FALLBACK_MODEL, GROQ_REASONING_EFFORT="medium",
    )
    monkeypatch.setattr(agent.config, "GROQ_REASONING_EFFORT", settings["GROQ_REASONING_EFFORT"])
    monkeypatch.setattr(main, "_spawn_title_update", lambda *_: None)
    install(handler, providers=settings["PROVIDERS"])

    _assert_answer(client, stream, "groq-fallback-tool-step", "groq-fallback")

    assert timeline == [
        ("request", _GROQ_PRIMARY_MODEL), ("tool", "Austin"),
        ("request", _GROQ_PRIMARY_MODEL), ("request", _GROQ_FALLBACK_MODEL),
    ]
    initial, throttled, fallback = requests
    assert [body.get("reasoning_effort") for body in requests] == ["medium"] * 3
    assert fallback["tools"] == throttled["tools"] == initial["tools"]
    assert fallback["tool_choice"] == "auto"
    messages = fallback["messages"]
    assert messages == throttled["messages"]
    assistant_call, tool_result = messages[-2:]
    assert assistant_call["role"] == "assistant"
    assert assistant_call["tool_calls"] == [_native_call("lookup-Austin", "web_search", {"query": "Austin"})]
    assert tool_result == {
        "role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin",
        "content": "Search results for Austin.",
    }


_WEB_READ_CASES = [
    pytest.param("web_search", {"query": "Austin"}, id="search"),
    pytest.param("fetch_url", {"url": "https://campus.test/entrances", "evidence": True}, id="fetch"),
]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(("tool", "arguments"), _WEB_READ_CASES)
def test_reuses_successful_web_read_after_provider_handoff(
    provider_client, monkeypatch, stream, tool, arguments
):
    client, install = provider_client
    requests = []
    reads = []
    evidence = '  Réception: "South entrance"\nRoute: A\\B\n'
    call_ids = ["primary-read", "fallback-read"]

    def read(**kwargs):
        reads.append(kwargs)
        return evidence

    responses = iter([
        _tool_call_response(stream, call_id=call_ids[0], name=tool, arguments=arguments),
        _quota_error(None, "Daily quota exceeded"),
        _tool_call_response(stream, call_id=call_ids[1], name=tool, arguments=arguments),
        _answer(stream),
    ])

    def handler(request):
        requests.append((request.url.host, json.loads(request.content)["messages"]))
        return next(responses)

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, tool, read)
    install(handler)
    session_id = "repeated-web-read"
    _assert_answer(client, stream, session_id, "groq")

    assert [host for host, _ in requests] == ["primary.test", "primary.test", "fallback.test", "fallback.test"]
    final_trace = requests[-1][1][-4:]
    assert requests[-2][1][-2:] == final_trace[:2]
    history = db.get_history(session_id)
    assert history[-1] == {"role": "assistant", "content": "Fallback answer."}
    for trace in (final_trace, history[1:-1]):
        assert [message["role"] for message in trace] == ["assistant", "tool"] * 2
        assert [message["tool_calls"][0]["id"] for message in trace[::2]] == call_ids
        assert trace[1::2] == [
            {"role": "tool", "name": tool, "tool_call_id": call_id, "content": evidence}
            for call_id in call_ids
        ]
    assert reads == [arguments]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(("tool", "arguments"), _WEB_READ_CASES)
def test_rereads_web_evidence_on_followup(provider_client, monkeypatch, stream, tool, arguments):
    client, install = provider_client
    requests = []
    reads = []
    evidence = ["South entrance closes at 8 p.m.\n", "South entrance closes at 6 p.m.\n"]
    results = iter(evidence)
    call_ids = ["first-read", "followup-read"]

    def read(**kwargs):
        reads.append(kwargs)
        return next(results)

    responses = iter([
        _tool_call_response(stream, call_id=call_ids[0], name=tool, arguments=arguments),
        _answer(stream),
        _tool_call_response(stream, call_id=call_ids[1], name=tool, arguments=arguments),
        _answer(stream),
    ])

    def handler(request):
        requests.append(json.loads(request.content)["messages"])
        return next(responses)

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, tool, read)
    install(handler, primary_only=True)
    session_id = "followup-web-read"
    _assert_answer(client, stream, session_id, "gemini-gemma4-26b")
    assert reads == [arguments]
    _assert_answer(client, stream, session_id, "gemini-gemma4-26b", message="Check the entrance again.")

    assert reads == [arguments, arguments]
    expected = [
        {"role": "tool", "name": tool, "tool_call_id": call_id, "content": result}
        for call_id, result in zip(call_ids, evidence, strict=True)
    ]
    assert [message for message in requests[2] if message["role"] == "tool"] == expected[:1]
    for messages in (requests[3], db.get_history(session_id)):
        assert [message for message in messages if message["role"] == "tool"] == expected


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_configured_cloudflare_continues_tool_turn(
    provider_client, load_configured_providers, quota_timeline, monkeypatch, stream
):
    client, install = provider_client
    timeline, _ = quota_timeline
    requests = []
    cloudflare_requests = []
    memory = "Prefers the accessible entrance."
    source = "https://campus.test/entrances"
    fetch_result = "The south entrance ramp stays open until 8 p.m.\n"
    question = "Which entrance should I use after 6 p.m.?"
    attachment = {"type": "text", "filename": "hours.txt", "content": "Closes at 8 p.m."}

    async def prefetch(_, __):
        return [memory]

    def fetch(url):
        timeline.append(("fetch", url))
        return fetch_result

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        model = body["model"]
        if len(requests) == 1:
            return _lookup(stream)
        if model == _CLOUDFLARE_DEFAULT_MODEL:
            if any(not isinstance(message["content"], str) for message in body["messages"]):
                return httpx.Response(400, json={"error": {"message": "Expected string message content"}})
            cloudflare_requests.append(request)
            if len(cloudflare_requests) == 1:
                return _tool_call_response(stream, call_id="fetch-entrances", name="fetch_url", arguments={"url": source})
            return _answer(stream, model=model)
        if model == "test-groq-model":
            return _quota_error(None, "Daily quota exceeded")
        if model == "test-cerebras-model":
            return httpx.Response(402, json={"error": {"message": "Payment required"}})
        return httpx.Response(503, json={"error": {"message": "Service unavailable"}})

    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "quality")
    monkeypatch.setattr(agent, "_prefetch_memories", prefetch)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "fetch_url", fetch)
    install(handler, providers=load_configured_providers(**_CLOUDFLARE_ENV, CEREBRAS_MODEL="test-cerebras-model"))

    _assert_answer(
        client, stream, "cloudflare-tool-step", "cloudflare", message=question, attachments=[attachment],
    )

    assert timeline == [("tool", "Austin"), ("fetch", source)]
    assert [body["model"] for body in requests] == [
        "gemma-4-31b-it", "gemma-4-31b-it", "gemma-4-26b-a4b-it", "test-cerebras-model", "test-groq-model",
        _CLOUDFLARE_DEFAULT_MODEL, _CLOUDFLARE_DEFAULT_MODEL,
    ]
    for request in cloudflare_requests:
        assert request.method == "POST"
        assert str(request.url) == "https://api.cloudflare.com/client/v4/accounts/test-account/ai/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-cloudflare-token"

    continuation, completion = requests[-2:]
    messages = continuation["messages"]
    original = requests[1]["messages"]
    assert all(body["messages"] == original for body in requests[1:-2])
    assert requests[0]["messages"] == original[:-2]
    assert continuation["tool_choice"] == "auto"
    assert any(tool["function"]["name"] == "fetch_url" for tool in continuation["tools"])
    memory_message, user, search_call, search_result = messages[-4:]
    assert memory_message["role"] == "user" and memory in memory_message["content"]
    assert original[-3] == {"role": "user", "content": [
        {"type": "text", "text": "[File: hours.txt]\nCloses at 8 p.m."},
        {"type": "text", "text": question},
    ]}
    assert user == {"role": "user", "content": f"[File: hours.txt]\nCloses at 8 p.m.\n\n{question}"}
    assert search_call == {**original[-2], "content": ""}
    assert search_call["tool_calls"][0]["id"] == "lookup-Austin"
    assert search_result == {
        "role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin", "content": "Search results for Austin.",
    }
    assert completion["messages"][:-2] == messages
    fetch_call, result = completion["messages"][-2:]
    assert fetch_call["content"] == ""
    assert fetch_call["tool_calls"] == [{
        "id": "fetch-entrances", "type": "function",
        "function": {"name": "fetch_url", "arguments": json.dumps({"url": source})},
    }]
    assert result == {
        "role": "tool", "name": "fetch_url", "tool_call_id": "fetch-entrances", "content": fetch_result,
    }


@pytest.mark.parametrize(
    "stream, api_key",
    [(False, "test-local-key"), (True, None)],
    ids=["chat-with-key", "stream-with-dummy-auth"],
)
def test_configured_local_provider_continues_tool_turn(
    provider_client, load_configured_providers, quota_timeline, monkeypatch, stream, api_key
):
    client, install = provider_client
    timeline, _ = quota_timeline
    requests = []
    local_requests = []
    session_id = "local-tool-fallback"
    memory = "Prefers the accessible entrance."
    question = "Which campus entrance should I use after 6 p.m.?"
    query = "campus entrances"
    source = "https://campus.test/entrances"
    fetch_result = '  South entrance: "Ramp open until 8 p.m."\n'
    history = [
        {"role": "user", "content": "Where is the event?"},
        {"role": "assistant", "content": "At the campus hall."},
    ]
    db.append_turn(session_id, history[0]["content"], history)

    async def prefetch(_, __):
        return [memory]

    def fetch(url):
        timeline.append(("fetch", url))
        return fetch_result

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        model = body["model"]
        if model == "gemma-4-26b-a4b-it":
            return _lookup(stream, query) if len(requests) == 1 else _quota_error("5")
        if model == "test-groq-model":
            return _quota_error("5", _GROQ_TPM)
        if model == "gemma-4-31b-it":
            return httpx.Response(503, json={"error": {"message": "Service unavailable"}})
        if model == "test-cerebras-model":
            return httpx.Response(402, json={"error": {"message": "Payment required"}})
        if model == _LOCAL_MODEL:
            local_requests.append(request)
            if len(local_requests) == 1:
                return _tool_call_response(
                    stream, call_id="fetch-entrances", name="fetch_url", arguments={"url": source},
                    stream_finish_reason="tool_calls",
                )
            return _answer(stream, model=model, stream_finish_reason="stop")
        pytest.fail(f"Unexpected request for model {model}")

    monkeypatch.setattr(agent, "_prefetch_memories", prefetch)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "fetch_url", fetch)
    install(handler, providers=load_configured_providers(
        **_LOCAL_ENV, AGENT_LOCAL_API_KEY=api_key, CEREBRAS_MODEL="test-cerebras-model",
    ))

    _assert_answer(client, stream, session_id, "local", message=question)

    assert timeline == [("tool", query), ("fetch", source)]
    assert [body["model"] for body in requests] == [
        "gemma-4-26b-a4b-it", "gemma-4-26b-a4b-it", "test-groq-model", "gemma-4-31b-it",
        "test-cerebras-model", _LOCAL_MODEL, _LOCAL_MODEL,
    ]
    for request in local_requests:
        assert request.method == "POST"
        assert str(request.url) == f"{_LOCAL_BASE_URL}/chat/completions"
        assert request.headers["Authorization"] == f"Bearer {api_key or 'local'}"

    initial, *failed, continuation, completion = requests
    messages = continuation["messages"]
    assert messages == failed[0]["messages"]
    assert messages[:-2] == initial["messages"]
    assert messages[1:3] == history
    memory_message, user_message, search_call, search_evidence = messages[-4:]
    assert memory_message["role"] == "user" and memory in memory_message["content"]
    assert user_message == {"role": "user", "content": question}
    assert search_call["tool_calls"][0]["id"] == f"lookup-{query}"
    assert search_evidence == {
        "role": "tool", "name": "web_search", "tool_call_id": f"lookup-{query}",
        "content": f"Search results for {query}.",
    }
    assert continuation["tools"] == completion["tools"] == initial["tools"]
    assert continuation["tool_choice"] == completion["tool_choice"] == "auto"
    assert completion["messages"][:-2] == messages
    fetch_call, fetch_evidence = completion["messages"][-2:]
    assert fetch_call["tool_calls"] == [{
        "id": "fetch-entrances",
        "type": "function",
        "function": {"name": "fetch_url", "arguments": json.dumps({"url": source})},
    }]
    assert fetch_evidence == {
        "role": "tool", "name": "fetch_url", "tool_call_id": "fetch-entrances", "content": fetch_result,
    }


@pytest.mark.parametrize(
    "stream, model, kilo_key",
    [
        (False, "nvidia/nemotron-3-ultra-550b-a55b:free", None),
        (True, "kilo-auto/free", "test-kilo-key"),
    ],
    ids=["chat-free-model-without-key", "stream-auto-free-with-key-present"],
)
def test_configured_kilo_free_continues_tool_turn_anonymously(
    provider_client, load_configured_providers, monkeypatch, stream, model, kilo_key
):
    client, install = provider_client
    requests = []
    tool_runs = []
    session_id = "kilo-free-tool-fallback"
    primary_model = "gemma-4-26b-a4b-it"
    question = "Which entrance has an accessible ramp?"
    attachment = {"type": "text", "filename": "hours.txt", "content": "Closes at 8 p.m."}
    memory = "Prefers the accessible entrance."
    query = "campus entrances"
    source = "https://campus.test/entrances"
    search_result = '  Réception: "South entrance"\nRoute: A\\B\n'
    fetch_result = "The south entrance ramp stays open until 8 p.m.\n"

    async def prefetch(_, __):
        return [memory]

    def search(query):
        tool_runs.append(("web_search", query))
        return search_result

    def fetch(url):
        tool_runs.append(("fetch_url", url))
        return fetch_result

    def handler(request):
        body = json.loads(request.content)
        requests.append((request, body))
        requested_model = body["model"]
        if requested_model == primary_model and len(requests) == 1:
            return _tool_call_response(
                stream, call_id="search-entrances", name="web_search", arguments={"query": query},
                stream_finish_reason="tool_calls",
            )
        if requested_model == model and body["messages"][-1].get("tool_call_id") == "search-entrances":
            return _tool_call_response(
                stream, call_id="fetch-entrances", name="fetch_url", arguments={"url": source},
                stream_finish_reason="tool_calls",
            )
        if requested_model in (model, _LOCAL_MODEL):
            return _answer(stream, model=requested_model, stream_finish_reason="stop")
        return httpx.Response(503, json={"error": {"message": "Service unavailable"}})

    if kilo_key is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("KILO_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
        monkeypatch.setenv("KILO_API_KEY", kilo_key)
    monkeypatch.setattr(agent, "_prefetch_memories", prefetch)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "fetch_url", fetch)
    install(handler, providers=load_configured_providers(
        **_CLOUDFLARE_ENV, **_LOCAL_ENV, AGENT_LOCAL_API_KEY="test-local-key",
        CEREBRAS_MODEL="test-cerebras-model", GEMINI_CHAT_FALLBACK_MODEL="gemini-test-fallback",
        KILO_FREE_MODEL=model,
    ))

    _assert_answer(client, stream, session_id, "kilo-free", message=question, attachments=[attachment])

    assert [body["model"] for _, body in requests] == [
        primary_model, primary_model, "test-groq-model", _CLOUDFLARE_DEFAULT_MODEL, "gemini-test-fallback",
        "gemma-4-31b-it", "test-cerebras-model", model, model,
    ]
    assert requests[0][0].headers["Authorization"] == "Bearer test-gemini"
    assert requests[2][0].headers["Authorization"] == "Bearer test-groq"
    assert tool_runs == [("web_search", query), ("fetch_url", source)]
    for request, _ in requests[-2:]:
        assert request.method == "POST"
        assert str(request.url) == "https://ai-gateway.kilo.ai/api/v1/chat/completions"
        assert "Authorization" not in request.headers

    initial = requests[0][1]
    handoff, completion = [body for _, body in requests[-2:]]
    messages = handoff["messages"]
    assert messages == requests[1][1]["messages"]
    assert messages[:-2] == initial["messages"]
    assert memory in messages[-4]["content"]
    assert messages[-3] == {"role": "user", "content": [
        {"type": "text", "text": "[File: hours.txt]\nCloses at 8 p.m."},
        {"type": "text", "text": question},
    ]}
    assert messages[-2]["tool_calls"][0]["id"] == "search-entrances"
    assert messages[-1] == {
        "role": "tool", "name": "web_search", "tool_call_id": "search-entrances", "content": search_result,
    }
    assert completion["messages"][:-2] == messages
    assert completion["messages"][-2]["tool_calls"] == [{
        "id": "fetch-entrances", "type": "function",
        "function": {"name": "fetch_url", "arguments": json.dumps({"url": source})},
    }]
    assert completion["messages"][-1] == {
        "role": "tool", "name": "fetch_url", "tool_call_id": "fetch-entrances", "content": fetch_result,
    }
    assert handoff["tools"] == completion["tools"] == initial["tools"]
    assert handoff["tool_choice"] == completion["tool_choice"] == "auto"
    assert memory not in json.dumps(db.get_history(session_id))

    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", "kilo-free")
    _, stronger_order = agent._ordered_clients([messages[-3]], stronger=True)
    assert stronger_order[0]["name"] == "kilo-free"


_KILO_NEMOTRON_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
_KILO_TOOL_TEXT_DELTAS = (
    "<|op",
    "en|>argument ",
    'key="query" type="string"<|sep|>campus entrances<|close|>argument'
    "<|close|>call<|close|>tools<|close|>message<|sep|>",
)


@pytest.fixture
def kilo_text_transport(provider_client, load_configured_providers, monkeypatch):
    client, install = provider_client

    async def unexpected_tool(name, args):
        pytest.fail(f"Text-only completion dispatched {name}")

    monkeypatch.setattr(agent, "_run_tool_async", unexpected_tool)

    def serve(stream, deltas, *, kilo_model=_KILO_NEMOTRON_MODEL):
        requests = []
        source_model = kilo_model or _LOCAL_MODEL

        def handler(request):
            model = json.loads(request.content)["model"]
            requests.append(model)
            if model != source_model:
                assert model == _LOCAL_MODEL
                return _answer(stream, model=model, stream_finish_reason="stop")
            if not stream:
                return _answer(False, model=model, answer="".join(deltas))
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"".join(_sse_chunk(model=model, content=text) for text in deltas)
                + _sse_chunk(model=model, finish_reason="stop") + b"data: [DONE]\n\n",
            )

        install(handler, providers=load_configured_providers(
            **_LOCAL_ENV, GEMINI_API_KEY=None, GROQ_API_KEY=None, CEREBRAS_API_KEY=None,
            KILO_FREE_MODEL=kilo_model,
        ))
        return client, requests

    return serve


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_kilo_tool_text_before_answer_falls_back(kilo_text_transport, stream):
    client, requests = kilo_text_transport(stream, _KILO_TOOL_TEXT_DELTAS)
    session_id = "kilo-tool-text-fallback"

    if stream:
        events = _stream_turn(client, session_id)
        assert "".join(e["text"] for e in events if e["type"] == "text_chunk") == "Fallback answer."
        assert [e["type"] for e in events if e["type"] not in {"status", "text_chunk"}] == ["done"]
        assert events[-1]["provider"] == "local"
        assert "<|" not in json.dumps(events)
    else:
        _assert_answer(client, False, session_id, "local")

    assert requests == [_KILO_NEMOTRON_MODEL, _LOCAL_MODEL]
    assert db.get_history(session_id) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Fallback answer."},
    ]


@pytest.mark.parametrize(
    "model, deltas",
    [
        pytest.param(_KILO_NEMOTRON_MODEL, _KILO_TOOL_TEXT_DELTAS, id="split-marker"),
        pytest.param("kilo-auto/free", ("".join(_KILO_TOOL_TEXT_DELTAS),), id="auto-same-chunk"),
    ],
)
def test_kilo_stream_tool_text_after_answer_preserves_prefix_and_errors(kilo_text_transport, model, deltas):
    prefix = "The campus has two entrances."
    first, *remaining = deltas
    client, requests = kilo_text_transport(True, (prefix + first, *remaining), kilo_model=model)
    session_id = "kilo-tool-text-partial"

    events = _stream_turn(client, session_id)

    assert "".join(e["text"] for e in events if e["type"] == "text_chunk") == prefix
    assert [e["type"] for e in events if e["type"] not in {"status", "text_chunk"}] == ["error"]
    assert "<|" not in json.dumps(events)
    assert requests == [model]
    history = db.get_history(session_id)
    assert [message["role"] for message in history] == ["user", "assistant"]
    assert history[-1].get("_failed") is True
    assert history[-1]["content"].startswith(prefix)
    assert "<|" not in json.dumps(history)


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    "before, after, kilo",
    [
        (("The literal is `",), "`.", True),
        (("The literal is `", "`"), "``.", True),
        (("Example follows.\n``", "`text\n"), "\n```", True),
        ((), "", False),
    ],
    ids=["inline", "double-inline", "fenced", "other-provider"],
)
def test_tool_text_in_backticks_or_from_another_provider_is_preserved(
    kilo_text_transport, stream, before, after, kilo,
):
    deltas = (*before, *_KILO_TOOL_TEXT_DELTAS, after) if after else _KILO_TOOL_TEXT_DELTAS
    client, requests = kilo_text_transport(stream, deltas, kilo_model=_KILO_NEMOTRON_MODEL if kilo else None)
    session_id = "literal-tool-text"
    answer = "".join(deltas)
    provider = "kilo-free" if kilo else "local"

    if stream:
        events = _stream_turn(client, session_id)
        assert "".join(e["text"] for e in events if e["type"] == "text_chunk") == answer
        assert events[-1]["type"] == "done"
        assert events[-1]["provider"] == provider
    else:
        _assert_answer(client, False, session_id, provider, answer=answer)

    assert requests == [_KILO_NEMOTRON_MODEL if kilo else _LOCAL_MODEL]
    assert db.get_history(session_id)[-1]["content"] == answer


@pytest.mark.parametrize("finish_reason", [None, "stop"], ids=["eof", "stop"])
def test_local_stream_requires_tool_calls_finish_before_dispatch(
    provider_client, load_configured_providers, quota_timeline, finish_reason,
):
    client, install = provider_client
    timeline, _ = quota_timeline
    requests = []
    tool_call = {
        "index": 0, "id": "lookup-1", "type": "function",
        "function": {"name": "web_search", "arguments": '{"query":"Austin"}'},
    }

    def handler(request):
        requests.append(json.loads(request.content)["model"])
        if len(requests) == 1:
            output = _sse_chunk(model=_LOCAL_MODEL, tool_calls=[tool_call])
            if finish_reason is not None:
                output += _sse_chunk(model=_LOCAL_MODEL, finish_reason=finish_reason) + b"data: [DONE]\n\n"
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"},
                content=output,
            )
        return _answer(model=_LOCAL_MODEL, stream_finish_reason="stop")

    install(handler, providers=load_configured_providers(
        **_LOCAL_ENV, GEMINI_API_KEY=None, GROQ_API_KEY=None, CEREBRAS_API_KEY=None,
    ))

    events = _stream_turn(client, "local-tool-eof")

    assert timeline == []
    assert requests == [_LOCAL_MODEL]
    assert events[-1]["type"] == "error", events[-1]
    assert not {"tool_call", "tool_result", "done"}.intersection(event["type"] for event in events)


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    ("retry_after", "code", "before_reset", "after_reset"),
    [
        pytest.param("2", None, None, 3, id="short-header"),
        pytest.param("0", None, None, 0, id="zero-header"),
        pytest.param("90", None, 89, 90, id="long-header"),
        pytest.param("Thu, 01 Jan 2026 00:01:30 GMT", None, 89, 90, id="http-date"),
        pytest.param(None, None, 59, 60, id="missing-header"),
        pytest.param("invalid", None, 59, 60, id="malformed-header"),
        pytest.param("2", "insufficient_quota", 59, 60, id="insufficient-quota"),
    ],
)
def test_groq_quota_cooldown_for_later_turns(
    provider_client, load_configured_providers, quota_timeline, stream,
    retry_after, code, before_reset, after_reset,
):
    client, install = provider_client
    timeline, advance = quota_timeline
    groq = ("request", "api.groq.com")
    local = ("request", "127.0.0.1")

    def handler(request):
        timeline.append(("request", request.url.host))
        if timeline == [groq]:
            return _quota_error(retry_after, code=code)
        return _answer(stream)

    providers = load_configured_providers(**_LOCAL_ENV, GEMINI_API_KEY=None, CEREBRAS_API_KEY=None)
    install(handler, providers=providers)
    _assert_answer(client, stream, "groq-quota-initial", "local")
    assert timeline == [groq, local]

    expected = [groq, local]
    if before_reset is not None:
        advance(before_reset)
        _assert_answer(client, stream, "groq-quota-before-reset", "local")
        expected.append(local)

    advance(after_reset - (before_reset or 0))
    _assert_answer(client, stream, "groq-quota-after-reset", "groq")
    assert timeline == [*expected, groq]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_initial_quota_step_does_not_retry_after_header_expires(provider_client, quota_timeline, stream):
    client, install = provider_client
    timeline, advance = quota_timeline
    primary = ("request", "primary.test")
    fallback = ("request", "fallback.test")

    def handler(request):
        timeline.append(("request", request.url.host))
        if timeline == [primary]:
            return _quota_error("2")
        if timeline == [primary, fallback]:
            advance(3)
            return httpx.Response(403, json={"error": {"message": "denied"}})
        return _answer(stream)

    install(handler)
    detail = _exhaustion_detail(client, stream, "initial-quota-header-expired")
    assert "Gemma 26B reached a chat quota or rate limit" in detail
    assert timeline == [primary, fallback]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    ("after_tools", "retry_after"),
    [
        pytest.param(False, "2", id="initial-step"),
        pytest.param(False, None, id="missing-header"),
        pytest.param(True, "2", id="after-tools"),
    ],
)
def test_quota_preserves_later_concurrent_cooldown(
    provider_client, quota_timeline, stream, after_tools, retry_after,
):
    client, install = provider_client
    timeline, _ = quota_timeline
    primary = ("request", "primary.test")
    expected = [primary, ("tool", "Austin"), primary] if after_tools else [primary]
    later_reset = agent.time.monotonic() + 90

    def handler(request):
        timeline.append(("request", request.url.host))
        if after_tools and timeline == [primary]:
            return _lookup(stream)
        if timeline == expected:
            # A different turn set this deadline while the quota-limited request was in flight.
            agent._provider_cooldowns["gemini-gemma4-26b"] = later_reset
            return _quota_error(retry_after)
        return _answer(stream)

    install(handler, primary_only=True)
    _exhaustion_detail(client, stream, "quota-concurrent-cooldown")
    assert timeline == expected
    assert agent._provider_cooldowns["gemini-gemma4-26b"] == later_reset


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("retry_after", ["0", "10"], ids=["already-due", "remaining-delay"])
def test_short_quota_recovers_same_model_step(provider_client, quota_timeline, stream, retry_after):
    client, install = provider_client
    timeline, advance = quota_timeline
    request_bodies = []
    db.append_turn("quota-resume", "earlier question", [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
    ])

    def handler(request):
        host = request.url.host
        timeline.append(("request", host))
        request_bodies.append(json.loads(request.content))
        if len(request_bodies) == 1:
            return _lookup(stream)
        if host == "primary.test":
            return httpx.Response(403, json={"error": {"message": "denied"}})
        if host == "cerebras.test":
            advance(3)
            return httpx.Response(402, json={"error": {"message": "billing"}})
        if len(request_bodies) == 3:
            return _quota_error(retry_after)
        return _answer(stream)

    install(handler, include_cerebras=True)
    _assert_answer(client, stream, "quota-resume", "groq")
    expected = [
        ("request", "primary.test"), ("tool", "Austin"),
        ("request", "primary.test"), ("request", "fallback.test"), ("request", "cerebras.test"),
    ]
    if retry_after == "10":
        expected.append(("sleep", 7))
    elif ("sleep", 0) in timeline:
        expected.append(("sleep", 0))
    assert timeline == [*expected, ("request", "fallback.test")]

    rate_limited, resumed = request_bodies[2], request_bodies[-1]
    assert resumed == rate_limited
    messages = resumed["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "tool"]
    assert [m["content"] for m in messages[1:4]] == ["earlier question", "earlier answer", "hello"]
    assert messages[-2]["tool_calls"][0]["id"] == messages[-1]["tool_call_id"] == "lookup-Austin"
    assert messages[-1]["content"] == "Search results for Austin."


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_gemini_retry_info_retries_completed_tool_step(
    provider_client, load_configured_providers, quota_timeline, stream,
):
    client, install = provider_client
    timeline, advance = quota_timeline
    gemini = ("request", "generativelanguage.googleapis.com")
    groq = ("request", "api.groq.com")
    requests = []

    def handler(request):
        timeline.append(("request", request.url.host))
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return _lookup(stream)
        if request.url.host == groq[1]:
            advance(1)
            return httpx.Response(403, json={"error": {"message": "Denied."}})
        if len(requests) == 2:
            return _google_retry_info_error("2.25s")
        return _answer(stream)

    install(handler, providers=[
        entry for entry in load_configured_providers() if entry["name"] in {"gemini-gemma4-26b", "groq"}
    ])
    _assert_answer(client, stream, "gemini-retry-info", "gemini-gemma4-26b")
    assert timeline == [gemini, ("tool", "Austin"), gemini, groq, ("sleep", 1.25), gemini]

    initial, rejected, _, retry = requests
    assert retry == rejected
    assert retry["tools"] == initial["tools"] and retry["tool_choice"] == "auto"
    assert retry["messages"][:-2] == initial["messages"]
    assistant, result = retry["messages"][-2:]
    assert assistant["tool_calls"] == [_native_call("lookup-Austin", "web_search", {"query": "Austin"})]
    assert result == {
        "role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin",
        "content": "Search results for Austin.",
    }


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(("route", "delay", "detail_type", "cooldown"), [
    pytest.param("gemini-gemma4-26b", "58860s", "RetryInfo", 58_860, id="long-delay"),
    pytest.param("gemini-gemma4-26b", "2.25ms", "RetryInfo", 60, id="malformed-duration"),
    pytest.param("gemini-gemma4-26b", "2.25s", "QuotaFailure", 60, id="unrelated-detail"),
    pytest.param("groq", "2.25s", "RetryInfo", 60, id="other-provider"),
])
def test_google_retry_info_only_sets_an_applicable_route_cooldown(
    provider_client, load_configured_providers, quota_timeline, stream, route, delay, detail_type, cooldown,
):
    client, install = provider_client
    timeline, advance = quota_timeline
    entry = next(entry for entry in load_configured_providers() if entry["name"] == route)
    attempt = ("request", httpx.URL(entry["base_url"]).host)
    expected = [attempt, ("tool", "Austin"), attempt]

    def handler(request):
        timeline.append(("request", request.url.host))
        if timeline == [attempt]:
            return _lookup(stream)
        if timeline == expected:
            return _google_retry_info_error(delay, detail_type=detail_type)
        return _answer(stream)

    install(handler, providers=[entry])
    _exhaustion_detail(client, stream, "retry-info-after-tool")
    assert timeline == expected

    advance(cooldown - 1)
    _exhaustion_detail(client, stream, "retry-info-before-reset")
    assert timeline == expected

    advance(1)
    _assert_answer(client, stream, "retry-info-after-reset", route)
    assert timeline == [*expected, attempt]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_short_quota_recovery_remembers_compact_context(provider_client, quota_timeline, stream):
    client, install = provider_client
    timeline, _ = quota_timeline
    request_bodies = []
    session_id = "quota-resume-compact"
    prior_history = [
        {"role": "user", "content": "Which campuses are we comparing?"},
        {"role": "assistant", "content": "Austin and Dallas."},
    ]
    user_message = {"role": "user", "content": "Find the accessible entrance at each campus."}
    db.append_turn(session_id, prior_history[0]["content"], prior_history)

    def handler(request):
        timeline.append(("request", request.url.host))
        request_bodies.append(json.loads(request.content))
        if len(request_bodies) == 1:
            return _lookup(stream)
        if len(request_bodies) == 2:
            return _quota_error(None, "Request rejected.", code="request_too_large")
        if len(request_bodies) == 3:
            return _quota_error("2")
        if len(request_bodies) == 4:
            return _lookup(stream, "Dallas")
        return _answer(stream)

    install(handler, primary_only=True)
    _assert_answer(client, stream, session_id, "gemini-gemma4-26b", message=user_message["content"])

    primary_request = ("request", "primary.test")
    assert timeline == [
        primary_request, ("tool", "Austin"), primary_request, primary_request,
        ("sleep", 2), primary_request, ("tool", "Dallas"), primary_request,
    ]
    initial, oversized, rate_limited, recovered, continuation = request_bodies
    assert initial["messages"][1:] == [*prior_history, user_message]
    austin_call, austin_result, dallas_call, dallas_result = continuation["messages"][-4:]
    for query, call, result in [
        ("Austin", austin_call, austin_result), ("Dallas", dallas_call, dallas_result),
    ]:
        assert call["role"] == "assistant" and call["tool_calls"][0]["id"] == f"lookup-{query}"
        assert result == {
            "role": "tool", "name": "web_search", "tool_call_id": f"lookup-{query}",
            "content": f"Search results for {query}.",
        }
    assert oversized == {**initial, "messages": [*initial["messages"], austin_call, austin_result]}
    assert rate_limited["messages"][1:] == [user_message, austin_call, austin_result]
    assert recovered == rate_limited
    assert continuation == {**recovered, "messages": [*recovered["messages"], dallas_call, dallas_result]}


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_short_quota_prefers_immediate_fallback(provider_client, quota_timeline, stream):
    client, install = provider_client
    timeline, _ = quota_timeline

    def handler(request):
        host = request.url.host
        timeline.append(("request", host))
        if len(timeline) == 1:
            return _lookup(stream)
        if host == "primary.test":
            return _quota_error("5")
        return _answer(stream)

    install(handler)
    _assert_answer(client, stream, "quota-fallback", "groq")
    assert timeline == [
        ("request", "primary.test"), ("tool", "Austin"),
        ("request", "primary.test"), ("request", "fallback.test"),
    ]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    ("current_tool", "retry_after", "message"),
    [(False, "2", "quota"), (True, "11", "quota"), (True, None, "quota"), (True, "2", "prompt too large")],
    ids=["first-model-call", "long-retry-after", "missing-retry-after", "size-limit"],
)
def test_short_quota_skips_ineligible_retry(
    provider_client, quota_timeline, stream, current_tool, retry_after, message
):
    client, install = provider_client
    timeline, _ = quota_timeline
    rejected_requests = []
    if not current_tool:
        db.append_turn("quota-ineligible", "earlier question", [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "old-lookup", "type": "function",
                "function": {"name": "web_search", "arguments": '{"query":"earlier"}'},
            }]},
            {"role": "tool", "tool_call_id": "old-lookup", "content": "earlier result"},
            {"role": "assistant", "content": "earlier answer"},
        ])

    def handler(request):
        timeline.append(("request", request.url.host))
        if current_tool and len(timeline) == 1:
            return _lookup(stream)
        rejected_requests.append(json.loads(request.content))
        return _quota_error(retry_after, message)

    install(handler, primary_only=True)
    detail = _exhaustion_detail(client, stream, "quota-ineligible")
    size_rejection = message == "prompt too large"
    assert ("too large" if size_rejection else "quota or rate limit") in detail
    expected = [("request", "primary.test"), ("tool", "Austin")] if current_tool else []
    assert timeline == expected + [("request", "primary.test")] * (2 if size_rejection else 1)
    if size_rejection:
        _assert_compact_retry_keeps_tools(*rejected_requests)
        assert "gemini-gemma4-26b" not in agent._provider_cooldowns


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("retry_succeeds", [False, True], ids=["failed-retry", "later-tool-step"])
def test_short_quota_retries_only_once_per_turn(provider_client, quota_timeline, stream, retry_succeeds):
    client, install = provider_client
    timeline, advance = quota_timeline
    requests = []

    def handler(request):
        timeline.append(("request", request.url.host))
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return _lookup(stream)
        if len(requests) == 3:
            if retry_succeeds:
                advance(61)  # Let this provider participate in the next normal cascade.
                return _lookup(stream, "Dallas")
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        return _quota_error("2" if len(requests) == 2 else "0")

    install(handler, primary_only=True)
    _exhaustion_detail(client, stream, "quota-once")
    expected = [
        ("request", "primary.test"), ("tool", "Austin"), ("request", "primary.test"),
        ("sleep", 2), ("request", "primary.test"),
    ]
    if retry_succeeds:
        expected.extend([("tool", "Dallas"), ("request", "primary.test")])
        assert requests[-1]["messages"][-1]["tool_call_id"] == "lookup-Dallas"
    assert timeline == expected


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    "synthesis_response, retry_after, max_wait",
    [
        ("answer", "12", 10),
        ("tool-call", "12", 10),
        ("another-429", "12", 10),
        pytest.param("answer", "3", 10, id="short-tpm-answer"),
        pytest.param("another-429", "3", 10, id="short-tpm-another-429"),
        pytest.param("answer", "3", 0, id="wait-disabled"),
    ],
)
def test_groq_tpm_synthesizes_with_completed_tool_evidence(
    provider_client, load_configured_providers, quota_timeline, monkeypatch,
    stream, synthesis_response, retry_after, max_wait,
):
    client, install = provider_client
    timeline, _ = quota_timeline
    request_bodies = []
    session_id = "groq-tpm-synthesis"
    prior_history = [
        {"role": "user", "content": "Which campus are we discussing?"},
        {"role": "assistant", "content": "The Austin campus."},
    ]
    db.append_turn(session_id, prior_history[0]["content"], prior_history)
    question = "Which entrance should I use after 6 p.m.?"
    attachment = {"type": "text", "filename": "hours.txt", "content": "Closes at 8 p.m."}
    user_message = {"role": "user", "content": [
        {"type": "text", "text": "[File: hours.txt]\nCloses at 8 p.m."},
        {"type": "text", "text": question},
    ]}
    memory = "Prefers the accessible entrance."
    source = "https://campus.test/entrances?access=step-free#south"
    search_result = f'  Réception: "South entrance"\n{source}\n'
    fetch_result = "  The ramp stays open until 8 p.m.\nRoute: A\\B\n"
    raw_results = [search_result, fetch_result]

    async def prefetch(_, __):
        return [memory]

    def search(query):
        timeline.append(("tool", query))
        return search_result

    def fetch(url):
        timeline.append(("fetch", url))
        return fetch_result

    def handler(request):
        body = json.loads(request.content)
        model = body["model"]
        timeline.append(("request", model))
        request_bodies.append(body)
        if len(request_bodies) == 1:
            return _lookup(stream)
        if len(request_bodies) == 2:
            return _tool_call_response(
                stream, call_id="fetch-entrance", name="fetch_url", arguments={"url": source},
            )
        if model == _GROQ_PRIMARY_MODEL:
            if retry_after == "3":
                return _quota_error("5")
            return httpx.Response(403, json={"error": {"message": "denied"}})
        if len(request_bodies) == 4:
            if retry_after == "3":
                return _quota_error(retry_after, _GROQ_SHORT_TPM, remaining_tokens="2745")
            return _quota_error(retry_after, _GROQ_TPM)
        if synthesis_response == "tool-call":
            return _lookup(body.get("stream", False), "Must not dispatch")
        if synthesis_response == "another-429":
            return _quota_error("2", _GROQ_TPM)
        return _answer(body.get("stream", False))

    monkeypatch.setattr(agent, "_prefetch_memories", prefetch)
    monkeypatch.setattr(agent.config, "AGENT_PARALLEL_TOOL_CALLS", True)
    monkeypatch.setattr(agent.config, "PROVIDER_TOOL_RETRY_MAX_WAIT_S", max_wait)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "fetch_url", fetch)
    install(handler, providers=load_configured_providers(
        GEMINI_API_KEY=None, CEREBRAS_API_KEY=None,
        GROQ_MODEL=_GROQ_PRIMARY_MODEL, GROQ_FALLBACK_MODEL=_GROQ_FALLBACK_MODEL,
    ))
    if stream:
        events = _stream_turn(client, session_id, message=question, attachments=[attachment])
    else:
        response = client.post("/chat", json={
            "session_id": session_id, "message": question, "attachments": [attachment],
        })

    assert timeline == [
        ("request", _GROQ_PRIMARY_MODEL), ("tool", "Austin"),
        ("request", _GROQ_PRIMARY_MODEL), ("fetch", source),
        ("request", _GROQ_PRIMARY_MODEL), ("request", _GROQ_FALLBACK_MODEL),
        ("request", _GROQ_FALLBACK_MODEL),
    ]
    throttled, synthesis = request_bodies[-2:]
    normal_messages = throttled["messages"]
    assert normal_messages[1:3] == prior_history
    assert all(key in throttled for key in ("tools", "tool_choice", "parallel_tool_calls"))
    memory_message, original_user = normal_messages[3:5]
    assert memory_message["role"] == "user" and memory in memory_message["content"]
    assert original_user == user_message
    native_trace = normal_messages[5:]
    assert [message["role"] for message in native_trace] == ["assistant", "tool"] * 2
    calls = [message["tool_calls"][0] for message in native_trace[::2]]
    results = native_trace[1::2]
    assert [call["id"] for call in calls] == [result["tool_call_id"] for result in results]
    assert [result["content"] for result in results] == raw_results

    assert synthesis["model"] == throttled["model"]
    assert synthesis["max_tokens"] == throttled["max_tokens"] == 8192
    assert {"tools", "tool_choice", "parallel_tool_calls"}.isdisjoint(synthesis)
    assert len(json.dumps(synthesis)) < len(json.dumps(throttled))
    messages = synthesis["messages"]
    assert messages[0]["role"] == "system"
    assert len(messages[0]["content"]) < len(normal_messages[0]["content"])
    assert messages[1:-3] == []
    assert messages[-3:-1] == [memory_message, user_message]
    evidence = messages[-1]
    assert evidence["role"] == "user"
    header = "Completed tool evidence:\n"
    assert evidence["content"].startswith(header)
    assert json.loads(evidence["content"][len(header):]) == [
        {"name": "web_search", "arguments": json.dumps({"query": "Austin"}), "output": search_result},
        {"name": "fetch_url", "arguments": json.dumps({"url": source}), "output": fetch_result},
    ]

    if synthesis_response == "answer":
        if stream:
            assert events[-1]["type"] == "done" and events[-1]["provider"] == "groq-fallback"
            assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Fallback answer."]
        else:
            assert response.status_code == 200, response.text
            assert response.json()["provider"] == "groq-fallback"
            assert response.json()["response"] == "Fallback answer."
    else:
        if stream:
            assert events[-1]["type"] == "error"
        else:
            assert response.status_code == 500, response.text

    if stream or synthesis_response == "answer":
        history = db.get_history(session_id)
        assert history[:2] == prior_history
        assert history[2] == {
            **user_message, "_display_files": [{"type": "text", "filename": "hours.txt"}],
        }
        stored_trace = history[3:-1]
        assert [message["role"] for message in stored_trace] == ["assistant", "tool"] * 2
        assert [message["tool_calls"] for message in stored_trace[::2]] == [[call] for call in calls]
        assert [message["tool_call_id"] for message in stored_trace[1::2]] == [call["id"] for call in calls]
        assert [message["content"] for message in stored_trace[1::2]] == raw_results
        assert history[-1]["role"] == "assistant"
        assert "tool_calls" not in history[-1]
        if stream and events[-1]["type"] == "error":
            assert history[-1]["content"] == f"**Error:** {events[-1]['detail']}"


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_groq_tpm_prefers_normal_provider_fallback(provider_client, quota_timeline, stream):
    client, install = provider_client
    timeline, _ = quota_timeline
    request_bodies = []

    def handler(request):
        host = request.url.host
        timeline.append(("request", host))
        request_bodies.append(json.loads(request.content))
        if len(request_bodies) == 1:
            return _lookup(stream)
        if host == "primary.test":
            return httpx.Response(403, json={"error": {"message": "denied"}})
        if host == "fallback.test":
            return _quota_error("3", _GROQ_SHORT_TPM, remaining_tokens="2745")
        return _answer(stream)

    install(handler, include_cerebras=True)
    _assert_answer(client, stream, "groq-tpm-normal-fallback", "cerebras")
    assert timeline == [
        ("request", "primary.test"), ("tool", "Austin"),
        ("request", "primary.test"), ("request", "fallback.test"), ("request", "cerebras.test"),
    ]
    assert request_bodies[-1] == request_bodies[-2]
    assert request_bodies[-1]["tools"] and request_bodies[-1]["tool_choice"] == "auto"
    tool_request, tool_result = request_bodies[-1]["messages"][-2:]
    assert tool_request["tool_calls"][0]["id"] == tool_result["tool_call_id"]
    assert tool_result["role"] == "tool" and tool_result["content"] == "Search results for Austin."


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    "message, remaining_tokens",
    [
        pytest.param(_GROQ_TPM, None, id="no-token-header"),
        pytest.param(_GROQ_SHORT_TPM, "3130", id="sufficient-tokens"),
        pytest.param(_GROQ_SHORT_TPM, "unavailable", id="invalid-token-header"),
        pytest.param(
            "Rate limit reached on tokens per minute (TPM): Requested unavailable.",
            "2745", id="invalid-reported-cost",
        ),
        pytest.param(
            "Rate limit reached on requests per minute (RPM): Requested 3130.",
            "2745", id="requests-per-minute",
        ),
    ],
)
def test_groq_tpm_short_quota_retry_uses_shared_budget(
    provider_client, quota_timeline, stream, message, remaining_tokens,
):
    client, install = provider_client
    timeline, advance = quota_timeline
    request_bodies = []

    def handler(request):
        timeline.append(("request", request.url.host))
        request_bodies.append(json.loads(request.content))
        if len(request_bodies) == 1:
            return _lookup(stream)
        if len(request_bodies) == 2:
            return _quota_error("2", message, remaining_tokens=remaining_tokens)
        if len(request_bodies) == 3:
            advance(61)
            return _lookup(stream, "Dallas")
        return _quota_error("12", _GROQ_TPM)

    install(handler)
    agent._provider_cooldowns["gemini-gemma4-26b"] = agent.time.monotonic() + 120
    _exhaustion_detail(client, stream, "groq-tpm-shared-budget")
    assert timeline == [
        ("request", "fallback.test"), ("tool", "Austin"), ("request", "fallback.test"),
        ("sleep", 2), ("request", "fallback.test"), ("tool", "Dallas"), ("request", "fallback.test"),
    ]
    assert request_bodies[1] == request_bodies[2]
    assert request_bodies[-1]["messages"][-1]["tool_call_id"] == "lookup-Dallas"


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    ("message", "code", "current_tool"),
    [
        ("Rate limit reached for model on requests per minute (RPM)", "rate_limit_exceeded", True),
        (_GROQ_TPM, "insufficient_quota", True),
        (_GROQ_TPM, "context_length_exceeded", True),
        (_GROQ_SHORT_TPM, "rate_limit_exceeded", False),
    ],
    ids=["ordinary-429", "permanent-quota", "context-error", "before-tool-batch"],
)
def test_groq_tpm_synthesis_skips_ineligible_failures(
    provider_client, quota_timeline, stream, message, code, current_tool
):
    client, install = provider_client
    timeline, _ = quota_timeline
    rejected_requests = []

    def handler(request):
        timeline.append(("request", request.url.host))
        if current_tool and len(timeline) == 1:
            return _lookup(stream)
        rejected_requests.append(json.loads(request.content))
        if not current_tool:
            return _quota_error("3", message, remaining_tokens="2745", code=code)
        return _quota_error("12", message, code=code)

    install(handler)
    agent._provider_cooldowns["gemini-gemma4-26b"] = agent.time.monotonic() + 60
    detail = _exhaustion_detail(client, stream, "groq-tpm-ineligible")
    size_rejection = code == "context_length_exceeded"
    assert ("too large" if size_rejection else "quota or rate limit") in detail
    expected = [("request", "fallback.test"), ("tool", "Austin")] if current_tool else []
    assert timeline == expected + [("request", "fallback.test")] * (2 if size_rejection else 1)
    if size_rejection:
        _assert_compact_retry_keeps_tools(*rejected_requests)
        assert "groq" not in agent._provider_cooldowns


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_groq_tpm_synthesis_respects_later_concurrent_cooldown(
    provider_client, load_configured_providers, quota_timeline, stream,
):
    client, install = provider_client
    timeline, _ = quota_timeline
    groq = ("request", "api.groq.com")
    expected = [groq, ("tool", "Austin"), groq]
    later_reset = agent.time.monotonic() + 90

    def handler(request):
        timeline.append(("request", request.url.host))
        if timeline == [groq]:
            return _lookup(stream)
        if timeline == expected:
            # Another turn cooled down Groq while this request was in flight.
            agent._provider_cooldowns["groq"] = later_reset
            return _quota_error("25", _GROQ_TPM, code="rate_limit_exceeded")
        return _answer(stream)

    install(handler, providers=load_configured_providers(GEMINI_API_KEY=None, CEREBRAS_API_KEY=None))
    detail = _exhaustion_detail(client, stream, "groq-tpm-concurrent-cooldown")
    assert "Groq reached a chat quota or rate limit" in detail
    assert timeline == expected
    assert agent._provider_cooldowns["groq"] == later_reset


def test_short_quota_recovers_after_fallback_stream_interrupts(provider_client, quota_timeline):
    client, install = provider_client
    timeline, advance = quota_timeline

    class IdleStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b""
            advance(2)
            raise httpx.ReadTimeout("fallback stream went idle before output")

    def handler(request):
        host = request.url.host
        timeline.append(("request", host))
        if len(timeline) == 1:
            return _lookup(stream=True)
        if host == "fallback.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=IdleStream())
        if len(timeline) == 3:
            return _quota_error("5")
        return _answer()

    install(handler)
    _assert_answer(client, True, "quota-stream-interruption", "gemini-gemma4-26b")
    assert timeline == [
        ("request", "primary.test"), ("tool", "Austin"), ("request", "primary.test"),
        ("request", "fallback.test"), ("sleep", 3), ("request", "primary.test"),
    ]


def _stop_after_tool_result(client, session_id, release, *, provider_waiting=None, **request):
    async def scenario():
        observed = asyncio.Event()

        async def observe_app(scope, receive, send):
            async def observe_send(message):
                body = message.get("body", b"")
                if body.startswith(b"data: ") and json.loads(body[6:])["type"] == "tool_result":
                    observed.set()
                await send(message)

            await main.app(scope, receive, observe_send)

        transport = httpx.ASGITransport(app=observe_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            turn = asyncio.create_task(api.post("/chat/stream", json={"session_id": session_id, **request}))
            try:
                await asyncio.wait_for(observed.wait(), timeout=2)
                if provider_waiting is not None:
                    await asyncio.wait_for(provider_waiting.wait(), timeout=2)
                cancel = await api.post("/chat/stream/cancel", json={"session_id": session_id})
                assert cancel.status_code == 200
                assert cancel.json() == {"cancelled": True}
                response = await asyncio.wait_for(turn, timeout=2)
            finally:
                release.set()
                if not turn.done():
                    await asyncio.wait_for(turn, timeout=2)

        assert response.status_code == 200, response.text
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    return client.portal.call(scenario)


def _stopped_tool_result(client, session_id, user, call):
    history = db.get_history(session_id)
    assert db.get_turn_count(session_id) == 1
    assert history[0] == user
    footer = history[-1]
    assert footer["role"] == "assistant"
    assert footer["content"] == "**Stopped by user.**"
    assert not footer.get("_failed")

    response = client.get(f"/sessions/{session_id}/history")
    assert response.status_code == 200
    display = response.json()
    assert display["active"] is False
    assert "recoverable_turn_id" not in display
    assert display["messages"][-1]["content"] == footer["content"]
    return _native_tool_result(history[1:-1], call)


def _native_tool_result(messages, call):
    assistant, tool = messages
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"] == [call]
    assert tool["role"] == "tool"
    assert tool["name"] == call["function"]["name"]
    assert tool["tool_call_id"] == call["id"]
    return tool["content"]


def _assert_followup_replays_evidence(client, session_id, requests, user, call, result):
    followup = "What did you find out from the previous request?"
    previous_request_count = len(requests)
    events = _stream_turn(client, session_id, message=followup)
    assert events[-1]["type"] == "done", events
    assert len(requests) == previous_request_count + 1
    replay = [
        message for message in requests[-1] if message["role"] in {"user", "tool"} or message.get("tool_calls")
    ]
    assert replay[0] == user
    assert replay[-1] == {"role": "user", "content": followup}
    assert _native_tool_result(replay[1:-1], call) == result


@pytest.mark.usefixtures("tmp_system_prompt")
def test_stop_after_completed_tool_preserves_question_attachment_and_evidence(provider_client, monkeypatch):
    client, install = provider_client
    session_id = "stop-after-completed-tool"
    question = "What does the library page say about its hours?"
    attachment = {"type": "text", "filename": "note.txt", "content": "Check the main library."}
    args = {"url": "https://library.test/hours"}
    call = _native_call("fetch-library", "fetch_url", args)
    page_prefix = "The main library closes at 8 p.m.\n"
    pagination = "[… 2,000 more chars — call fetch_url with offset=12000 to continue]"
    result = page_prefix + "Library policies.\n" * 700 + "\n" + pagination
    fetches = []
    requests = []
    waiting_for_answer = asyncio.Event()
    release_answer = asyncio.Event()

    class HeldAnswer(httpx.AsyncByteStream):
        async def __aiter__(self):
            waiting_for_answer.set()
            await release_answer.wait()
            yield b"data: [DONE]\n\n"

    def fetch(url):
        fetches.append(url)
        return result

    def handler(request):
        requests.append(json.loads(request.content)["messages"])
        if len(requests) == 1:
            return _tool_call_response(True, call_id=call["id"], name="fetch_url", arguments=args)
        if len(requests) == 2:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=HeldAnswer())
        return _answer(answer="The main library closes at 8 p.m.", stream_finish_reason="stop")

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "fetch_url", fetch)
    monkeypatch.setattr(agent, "summarize_gemma", lambda *args: "")
    install(handler, primary_only=True)
    events = _stop_after_tool_result(
        client, session_id, release_answer, provider_waiting=waiting_for_answer,
        message=question, attachments=[attachment],
    )

    initial, interrupted = requests
    assert _native_tool_result(interrupted[len(initial):], call) == result
    assert [event["result"] for event in events if event["type"] == "tool_result"] == [result]

    user = {"role": "user", "content": [
        {"type": "text", "text": "[File: note.txt]\nCheck the main library."},
        {"type": "text", "text": question},
    ]}
    stored_user = {**user, "_display_files": [{"type": "text", "filename": "note.txt"}]}
    saved = _stopped_tool_result(client, session_id, stored_user, call)
    assert len(saved) <= 8_000
    assert saved.startswith(page_prefix)
    assert "truncat" in saved.casefold()
    assert pagination in saved
    assert events[-1] == {"type": "cancelled", "retained": True}
    _assert_followup_replays_evidence(client, session_id, requests, user, call, saved)
    assert fetches == [args["url"]]


@pytest.mark.usefixtures("tmp_system_prompt")
def test_stop_during_parallel_batch_replays_only_completed_call(provider_client, monkeypatch):
    client, install = provider_client
    session_id = "stop-during-parallel-tools"
    user = {"role": "user", "content": "Compare the two notes."}
    pending = _native_call("read-first", "workspace_read", {"path": "first.txt"})
    completed = _native_call("read-second", "workspace_read", {"path": "second.txt"})
    result = "The second note reports 24 items."
    requests = []
    pending_started = asyncio.Event()
    pending_cancelled = asyncio.Event()
    release_pending = asyncio.Event()

    async def read(name, args):
        assert name == "workspace_read"
        if args["path"] == "second.txt":
            await pending_started.wait()
            return result
        assert args["path"] == "first.txt"
        pending_started.set()
        try:
            await release_pending.wait()
        except asyncio.CancelledError:
            pending_cancelled.set()
            raise
        return "The first note reports 39 items."

    def handler(request):
        requests.append(json.loads(request.content)["messages"])
        if len(requests) == 1:
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"},
                content=_sse_chunk(tool_calls=[{"index": 0, **pending}, {"index": 1, **completed}])
                + _sse_chunk(finish_reason="tool_calls") + b"data: [DONE]\n\n",
            )
        return _answer(answer=result, stream_finish_reason="stop")

    monkeypatch.setattr(agent.config, "AGENT_PARALLEL_TOOL_CALLS", True)
    monkeypatch.setattr(agent, "_run_tool_async", read)
    install(handler, primary_only=True)
    events = _stop_after_tool_result(client, session_id, release_pending, message=user["content"])

    assert pending_cancelled.is_set()
    assert len(requests) == 1
    assert [event["tool_call_id"] for event in events if event["type"] == "tool_call"] == [
        pending["id"], completed["id"],
    ]
    assert [event for event in events if event["type"] == "tool_result"] == [
        {"type": "tool_result", "tool_call_id": completed["id"], "name": "workspace_read", "result": result},
    ]
    assert _stopped_tool_result(client, session_id, user, completed) == result
    assert events[-1] == {"type": "cancelled", "retained": True}
    _assert_followup_replays_evidence(client, session_id, requests, user, completed, result)


@pytest.mark.usefixtures("tmp_system_prompt")
def test_cancel_stream_during_short_quota_wait(provider_client, quota_timeline, monkeypatch):
    client, install = provider_client
    timeline, _ = quota_timeline
    session_id = "quota-cancel"

    def handler(request):
        timeline.append(("request", request.url.host))
        if len(timeline) == 1:
            return _lookup(stream=True)
        return _quota_error("5")

    async def scenario():
        wait_started = asyncio.Event()
        wait_cancelled = asyncio.Event()
        release_wait = asyncio.Event()
        record_sleep = agent.asyncio.sleep

        async def hold_quota_wait(delay):
            if delay != 5:
                await record_sleep(delay)
                return
            timeline.append(("sleep", delay))
            wait_started.set()
            try:
                await release_wait.wait()
            except asyncio.CancelledError:
                wait_cancelled.set()
                raise

        monkeypatch.setattr(agent.asyncio, "sleep", hold_quota_wait)
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            turn = asyncio.create_task(api.post("/chat/stream", json={"message": "hello", "session_id": session_id}))
            try:
                await asyncio.wait_for(wait_started.wait(), timeout=5)
                assert db.get_history(session_id) == [{"role": "user", "content": "hello"}]
                cancel = await api.post("/chat/stream/cancel", json={"session_id": session_id})
                assert cancel.status_code == 200
                assert cancel.json() == {"cancelled": True}
                response = await asyncio.wait_for(turn, timeout=5)
                assert wait_cancelled.is_set()
            finally:
                release_wait.set()
                if not turn.done():
                    turn.cancel()
                    await asyncio.gather(turn, return_exceptions=True)

        assert response.status_code == 200
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        return events[-1]

    install(handler, primary_only=True)
    terminal = client.portal.call(scenario)
    assert timeline == [
        ("request", "primary.test"), ("tool", "Austin"), ("request", "primary.test"), ("sleep", 5),
    ]
    assert _stopped_tool_result(
        client, session_id, {"role": "user", "content": "hello"},
        _native_call("lookup-Austin", "web_search", {"query": "Austin"}),
    ) == "Search results for Austin."
    assert terminal == {"type": "cancelled", "retained": True}


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_chat_tries_fallback_before_transient_retries(provider_client, recorded_backoffs, stream):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        return _answer(stream)

    install(handler)
    _assert_answer(client, stream, "transient-fallback", "groq")
    assert requests == ["primary.test", "fallback.test"]
    assert recorded_backoffs == []


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    "status, defer_s, mode, stronger, during_window",
    [
        (503, 10, "responsive", False, "groq"),
        (503, 0, "responsive", False, "gemini-gemma4-26b"),
        (500, 10, "responsive", False, "gemini-gemma4-26b"),
        (503, 10, "responsive", True, "gemini-gemma4-26b"),
        (503, 10, "quality", False, "gemini-gemma4-26b"),
    ],
    ids=["defer-503", "disabled", "other-5xx", "stronger", "quality"],
)
def test_provider_overload_defers_ordinary_followup_until_expiry(
    provider_client, quota_timeline, monkeypatch, stream, status, defer_s, mode, stronger, during_window,
):
    client, install = provider_client
    timeline, advance = quota_timeline
    monkeypatch.setattr(agent.config, "PROVIDER_OVERLOAD_DEFER_S", defer_s, raising=False)
    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", "gemini-gemma4-26b")

    def handler(request):
        timeline.append(("request", request.url.host))
        if len(timeline) == 1:
            return httpx.Response(status, json={"error": {"message": "unavailable"}})
        return _answer(stream)

    install(handler)
    _assert_answer(client, stream, "overload-first", "groq")
    assert timeline == [("request", "primary.test"), ("request", "fallback.test")]

    advance(9.75)
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", mode)
    _assert_answer(client, stream, "overload-followup", during_window, stronger=stronger)
    expected_host = "fallback.test" if during_window == "groq" else "primary.test"
    assert timeline[2:] == [("request", expected_host)]

    advance(0.5)
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "responsive")
    _assert_answer(client, stream, "overload-expired", "gemini-gemma4-26b")
    assert timeline[3:] == [("request", "primary.test")]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_overload_deferred_provider_is_tried_and_retried_after_alternative_fails(
    provider_client, quota_timeline, monkeypatch, stream,
):
    client, install = provider_client
    timeline, advance = quota_timeline
    monkeypatch.setattr(agent.config, "PROVIDER_OVERLOAD_DEFER_S", 10, raising=False)
    primary_attempts = 0
    fallback_attempts = 0

    def handler(request):
        nonlocal primary_attempts, fallback_attempts
        host = request.url.host
        timeline.append(("request", host))
        if host == "primary.test":
            primary_attempts += 1
            if primary_attempts <= 2:
                return httpx.Response(503, json={"error": {"message": "unavailable"}})
        else:
            fallback_attempts += 1
            if fallback_attempts == 2:
                return _quota_error(None)
        return _answer(stream)

    install(handler)
    _assert_answer(client, stream, "overload-start", "groq")
    timeline.clear()
    advance(1)

    _assert_answer(client, stream, "overload-alternative-rejects", "gemini-gemma4-26b")
    assert timeline == [
        ("request", "fallback.test"),
        ("request", "primary.test"),
        ("sleep", 1),
        ("request", "primary.test"),
    ]

    timeline.clear()
    _assert_answer(client, stream, "overload-alternative-unavailable", "gemini-gemma4-26b")
    assert timeline == [("request", "primary.test")]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_chat_fallback_time_counts_toward_transient_backoff(provider_client, quota_timeline, monkeypatch, stream):
    client, install = provider_client
    timeline, advance = quota_timeline
    monkeypatch.setattr(agent.config, "PROVIDER_OVERLOAD_DEFER_S", 10, raising=False)
    primary_attempts = 0

    def handler(request):
        nonlocal primary_attempts
        timeline.append(("request", request.url.host))
        if request.url.host == "fallback.test":
            advance(0.75)
            return httpx.Response(400, json={"error": {"message": "bad request"}})
        primary_attempts += 1
        if primary_attempts == 1:
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        if primary_attempts == 2:
            return _lookup(stream)
        return _answer(stream)

    install(handler)
    _assert_answer(client, stream, "transient-elapsed", "gemini-gemma4-26b")
    assert timeline == [
        ("request", "primary.test"),
        ("request", "fallback.test"),
        ("sleep", 0.25),
        ("request", "primary.test"),
        ("tool", "Austin"),
        ("request", "primary.test"),
    ]


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_chat_retries_one_provider_with_backoff(provider_client, quota_timeline, stream):
    client, install = provider_client
    timeline, _ = quota_timeline
    attempts = 0

    def handler(request):
        nonlocal attempts
        timeline.append(("request", request.url.host))
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, headers={"Retry-After": "0.001"}, json={"error": {"message": "unavailable"}})
        if attempts == 2:
            raise httpx.ConnectError("connection failed", request=request)
        return _answer(stream)

    install(handler, primary_only=True)
    _assert_answer(client, stream, "transient-single-provider", "gemini-gemma4-26b")
    assert timeline == [
        ("request", "primary.test"),
        ("sleep", 1),
        ("request", "primary.test"),
        ("sleep", 2),
        ("request", "primary.test"),
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_chat_request_timeout_falls_through_and_cools_down(provider_client, recorded_backoffs, stream):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            raise httpx.ReadTimeout("response headers went idle", request=request)
        return _answer(stream)

    def turn():
        if stream:
            result = _stream_turn(client, "request-timeout")[-1]
            assert result["type"] == "done"
        else:
            response = client.post("/chat", json={"message": "hello", "session_id": "request-timeout"})
            assert response.status_code == 200
            result = response.json()
        assert result["provider"] == "groq"

    install(handler)
    turn()
    assert requests == ["primary.test", "fallback.test"]
    assert recorded_backoffs == []

    requests.clear()
    turn()
    assert requests == ["fallback.test"]


@pytest.mark.parametrize(
    ("partial", "primary_only", "cooldown"),
    [("", False, 10), ("", False, 0), ("Partial answer.", False, 10), ("", True, 10)],
    ids=["before-output", "no-cooldown", "partial", "single-provider"],
)
def test_stream_idle_timeout_recovers_or_preserves_partial(
    provider_client, monkeypatch, partial, primary_only, cooldown
):
    client, install = provider_client
    requests = []
    read_timeouts = []
    closed = []
    monkeypatch.setattr(agent.config, "PROVIDER_IDLE_READ_TIMEOUT_S", 7.5, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_STREAM_INTERRUPT_COOLDOWN_S", cooldown)

    class IdleStream(httpx.AsyncByteStream):
        def __init__(self, request):
            self.request = request

        async def __aiter__(self):
            if partial:
                yield _sse_chunk(content=partial)
            # MockTransport supplies the read exception after the SDK accepts the headers.
            raise httpx.ReadTimeout("", request=self.request)

        async def aclose(self):
            closed.append(True)

    def handler(request):
        requests.append(request.url.host)
        read_timeouts.append(request.extensions["timeout"]["read"])
        if request.url.host == "primary.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=IdleStream(request))
        return _answer()

    install(handler, primary_only=primary_only)
    events = _stream_turn(client, "idle")
    text = [e["text"] for e in events if e["type"] == "text_chunk"]
    if partial or primary_only:
        assert requests == ["primary.test"]
        assert text == ([partial] if partial else [])
        assert events[-1]["type"] == "error"
        assert "timed out" in events[-1]["detail"]
        saved = db.get_history("idle")[-1]["content"]
        assert saved == "\n\n".join([*text, f"**Error:** {events[-1]['detail']}"])
    else:
        assert requests == ["primary.test", "fallback.test"]
        assert any(e.get("stage") == "fallback" for e in events)
        assert text == ["Fallback answer."]
        assert events[-1]["type"] == "done"
        assert events[-1]["provider"] == "groq"

    assert read_timeouts == [7.5] * len(requests)
    assert closed == [True]


def _groq_stream_error(**first_delta):
    error = {"error": {"message": "Internal server error", "code": "internal_server_error"}}
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        content=_sse_chunk(**first_delta) + f"data: {json.dumps(error)}\n\n".encode(),
    )


def test_groq_embedded_stream_error_falls_through_before_visible_output(provider_client):
    client, install = provider_client
    requests = []

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "fallback.test":
            return _groq_stream_error(role="assistant")
        return _answer()

    install(handler, include_cerebras=True)
    agent._provider_cooldowns["gemini-gemma4-26b"] = agent.time.monotonic() + 60

    _assert_answer(client, True, "groq-embedded-stream-error", "cerebras")
    assert requests == ["fallback.test", "cerebras.test"]


def test_groq_embedded_stream_error_falls_through_with_completed_tool_result(provider_client, quota_timeline):
    client, install = provider_client
    timeline, _ = quota_timeline
    request_messages = []

    def handler(request):
        host = request.url.host
        timeline.append(("request", host))
        request_messages.append(json.loads(request.content)["messages"])
        if host == "fallback.test":
            if len(request_messages) == 1:
                return _lookup(stream=True)
            return _groq_stream_error(role="assistant")
        return _answer()

    install(handler, include_cerebras=True)
    agent._provider_cooldowns["gemini-gemma4-26b"] = agent.time.monotonic() + 60

    events = _stream_turn(client, "groq-embedded-stream-error-after-tool")
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == "cerebras"
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Fallback answer."]
    assert timeline == [
        ("request", "fallback.test"), ("tool", "Austin"),
        ("request", "fallback.test"), ("request", "cerebras.test"),
    ]
    assert [event["type"] for event in events if event["type"] in {"tool_call", "tool_result"}] == [
        "tool_call", "tool_result",
    ]
    assert request_messages[2] == request_messages[1]
    assert request_messages[2][-1] == {
        "role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin",
        "content": "Search results for Austin.",
    }


def test_groq_embedded_stream_error_preserves_partial_without_fallback(provider_client):
    client, install = provider_client
    requests = []
    partial = "Partial answer."
    session_id = "groq-embedded-stream-error-partial"

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "fallback.test":
            return _groq_stream_error(content=partial)
        return _answer()

    install(handler, include_cerebras=True)
    agent._provider_cooldowns["gemini-gemma4-26b"] = agent.time.monotonic() + 60

    events = _stream_turn(client, session_id)
    assert requests == ["fallback.test"]
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == [partial]
    assert events[-1]["type"] == "error", events[-1]
    saved = db.get_history(session_id)[-1]
    assert saved.get("_failed") is True
    assert saved["content"] == f"{partial}\n\n**Error:** {events[-1]['detail']}"


def test_stream_revisits_provider_whose_cooldown_expires_during_fallback(provider_client, quota_timeline):
    client, install = provider_client
    timeline, advance = quota_timeline
    agent._provider_cooldowns["gemini-gemma4-26b"] = agent.time.monotonic() + 1

    class IdleStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": keep-alive\n\n"
            advance(2)
            raise httpx.ReadTimeout("response body went idle")

        async def aclose(self):
            timeline.append(("close", "fallback.test"))

    def handler(request):
        host = request.url.host
        timeline.append(("request", host))
        if host == "fallback.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=IdleStream())
        return _answer()

    install(handler)
    _assert_answer(client, True, "cooldown-expires-during-fallback", "gemini-gemma4-26b")
    assert timeline == [
        ("request", "fallback.test"),
        ("close", "fallback.test"),
        ("request", "primary.test"),
    ]


@pytest.mark.parametrize("include_cerebras", [True, False], ids=["with-cerebras", "without-cerebras"])
def test_stream_tries_remaining_fallback_before_retrying_setup_failure(
    provider_client, quota_timeline, monkeypatch, include_cerebras
):
    client, install = provider_client
    timeline, advance = quota_timeline
    started_at = agent.time.monotonic()
    monkeypatch.setattr(agent, "MAX_TOOL_ITERATIONS", 1)

    class IdleStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": keep-alive\n\n"
            advance(0.75)
            raise httpx.ReadTimeout("response body went idle")

        async def aclose(self):
            timeline.append(("close", "fallback.test"))

    def handler(request):
        host = request.url.host
        timeline.append(("request", host, agent.time.monotonic()))
        if host == "primary.test" and len(timeline) == 1:
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        if host == "fallback.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=IdleStream())
        return _answer()

    install(handler, include_cerebras=include_cerebras)
    events = _stream_turn(client, "transient-then-stream-idle")

    expected = [
        ("request", "primary.test", started_at),
        ("request", "fallback.test", started_at),
        ("close", "fallback.test"),
    ]
    if include_cerebras:
        expected.append(("request", "cerebras.test", started_at + 0.75))
        provider = "cerebras"
    else:
        expected.extend([("sleep", 0.25), ("request", "primary.test", started_at + 1)])
        provider = "gemini-gemma4-26b"
    assert timeline == expected
    assert any(event["type"] == "status" and event.get("stage") == "fallback" for event in events)
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Fallback answer."]
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == provider


@pytest.mark.parametrize(
    ("deadline", "provider", "answer"),
    [(0.4, "groq", "Fallback answer."), (0, "gemini-gemma4-26b", "Primary answer.")],
    ids=["enabled", "disabled"],
)
def test_first_output_deadline_includes_request_opening(provider_client, monkeypatch, deadline, provider, answer):
    client, install = provider_client
    timeline = []
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", deadline, raising=False)

    # Each 250 ms wait fits the 400 ms budget on its own, even when SDK setup runs first.
    class DelayedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            timeline.append("primary body read")
            await asyncio.sleep(0.25)
            timeline.append("primary output ready")
            yield _sse_chunk(content="Primary answer.")

    async def handler(request):
        timeline.append(request.url.host)
        if request.url.host == "primary.test":
            await asyncio.sleep(0.25)
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=DelayedStream())
        return _answer()

    install(handler)
    events = _stream_turn(client, "first-output-opening")
    next_step = "fallback.test" if deadline else "primary output ready"
    assert timeline == ["primary.test", "primary body read", next_step]
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == [answer]
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == provider


def test_first_output_deadline_reuses_raw_tool_result_after_metadata_stall(provider_client, monkeypatch):
    client, install = provider_client
    timeline = []
    request_messages = []
    tool_queries = []
    tool_result = "Search results for Austin:\n" + ("  raw evidence π\n" * 600) + "Final source.\n"
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 0.03, raising=False)

    def search(query):
        tool_queries.append(query)
        return tool_result

    async def summarize(name, args, user_text, result):
        timeline.append("summary finished")
        return "Condensed search results."

    class MetadataStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": keep-alive\n\n"
            yield _sse_chunk(role="assistant")
            yield b": keep-alive\n\n"
            timeline.append("primary waiting after metadata")
            await asyncio.sleep(0.15)
            timeline.append("primary output ready")
            yield _sse_chunk(content="Late primary answer.") + b"data: [DONE]\n\n"

        async def aclose(self):
            timeline.append("primary stream closed")

    def handler(request):
        request_messages.append(json.loads(request.content)["messages"])
        timeline.append(request.url.host)
        if len(request_messages) == 1:
            return _lookup(stream=True)
        if request.url.host == "primary.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=MetadataStream())
        return _answer()

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    monkeypatch.setattr(agent, "_summarize_for_history", summarize)
    install(handler)
    events = _stream_turn(client, "first-output-metadata-stall")

    assert timeline == [
        "primary.test", "summary finished", "primary.test", "primary waiting after metadata",
        "primary stream closed", "fallback.test",
    ]
    assert request_messages[2] == request_messages[1]
    assert request_messages[2][1:] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "lookup-Austin", "type": "function",
            "function": {"name": "web_search", "arguments": json.dumps({"query": "Austin"})},
        }]},
        {"role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin", "content": tool_result},
    ]
    assert tool_queries == ["Austin"]
    assert any(event.get("stage") == "fallback" for event in events)
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Fallback answer."]
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == "groq"


@pytest.mark.parametrize(
    "first_delta",
    [
        {"content": "Primary "},
        {"reasoning_content": "Considering the answer."},
        {"tool_calls": [{
            "index": 0, "id": "lookup-Austin", "type": "function",
            "function": {"name": "web_search", "arguments": '{"query":'},
        }]},
    ],
    ids=["text", "reasoning", "tool-fragment"],
)
def test_first_output_deadline_stops_at_meaningful_delta(provider_client, monkeypatch, first_delta):
    client, install = provider_client
    requests = []
    tool_queries = []
    calls_tool = "tool_calls" in first_delta
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 0.03, raising=False)

    def search(query):
        tool_queries.append(query)
        return "Search result."

    class StartedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(**first_delta)
            await asyncio.sleep(0.09)
            if calls_tool:
                yield _sse_chunk(tool_calls=[{"index": 0, "function": {"arguments": '"Austin"}'}}])
                yield _sse_chunk(finish_reason="tool_calls")
            else:
                yield _sse_chunk(content="answer." if "content" in first_delta else "Primary answer.")
            yield b"data: [DONE]\n\n"

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "fallback.test":
            return _answer()
        if len(requests) == 1:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=StartedStream())
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_chunk(content="Primary answer.") + b"data: [DONE]\n\n",
        )

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler)
    events = _stream_turn(client, "first-output-meaningful")

    assert requests == ["primary.test"] * (2 if calls_tool else 1)
    assert tool_queries == (["Austin"] if calls_tool else [])
    assert "".join(event["text"] for event in events if event["type"] == "text_chunk") == "Primary answer."
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == "gemini-gemma4-26b"


@pytest.mark.parametrize(
    ("route", "inline"),
    [("responsive", False), ("responsive", True), ("stronger", False), ("quality", False)],
    ids=["native", "split-inline", "stronger", "quality"],
)
def test_first_visible_deadline_falls_back_with_completed_tool_evidence(provider_client, monkeypatch, route, inline):
    client, install = provider_client
    ordinary = route == "responsive"
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "quality" if route == "quality" else "responsive")
    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", "gemini-gemma4-26b")
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 4)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_VISIBLE_TIMEOUT_S", 0.2 if ordinary else 0, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_STRONGER_FIRST_VISIBLE_TIMEOUT_S", 0 if ordinary else 0.2, raising=False)
    release_answer = asyncio.Event()
    primary_closed = asyncio.Event()
    requests = []
    tool_runs = []
    fallback_state = []
    call = _native_call("read-evidence", "workspace_read", {"path": "evidence.txt"})
    result = "Raw evidence:\n  Austin π.\n"

    class ReasoningStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            # The late answer is a watchdog so the pre-fix request also finishes.
            watchdog = asyncio.get_running_loop().call_later(0.8, release_answer.set)
            try:
                if inline:
                    yield _sse_chunk(content="<thi")
                    yield _sse_chunk(content="nking>")
                    yield _sse_chunk(content="Private reasoning.")
                    yield _sse_chunk(content="</think")
                    yield _sse_chunk(content="ing>")
                    reasoning = _sse_chunk(content="<thinking>Private reasoning.</thinking>")
                else:
                    reasoning = _sse_chunk(reasoning_content="Private reasoning.")
                    yield reasoning
                yield _sse_chunk(role="assistant")
                yield _sse_chunk(content=" \n\t")
                while not release_answer.is_set():
                    yield reasoning
                    try:
                        await asyncio.wait_for(release_answer.wait(), timeout=0.05)
                    except TimeoutError:
                        continue
                yield _sse_chunk(content="Late primary answer.", finish_reason="stop") + b"data: [DONE]\n\n"
            finally:
                watchdog.cancel()

        async def aclose(self):
            primary_closed.set()

    def read(path):
        tool_runs.append(path)
        return result

    def handler(request):
        host = request.url.host
        messages = json.loads(request.content)["messages"]
        requests.append((host, messages))
        if messages[-1]["content"] == "New stronger turn":
            return _answer(answer="Fresh answer.")
        if len(requests) == 1:
            return _tool_call_response(
                True, call_id=call["id"], name="workspace_read", arguments={"path": "evidence.txt"},
            )
        if host == "primary.test":
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=ReasoningStream(),
            )
        fallback_state.append((primary_closed.is_set(), release_answer.is_set()))
        return _answer()

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "workspace_read", read)
    install(handler)
    events = _stream_turn(client, "first-visible-tool-evidence", stronger=route == "stronger")

    assert [host for host, _ in requests] == ["primary.test", "primary.test", "fallback.test"]
    assert fallback_state == [(True, False)]
    assert requests[2][1] == requests[1][1]
    assert _native_tool_result(requests[2][1][-2:], call) == result
    assert tool_runs == ["evidence.txt"]
    assert [e["tool_call_id"] for e in events if e["type"] == "tool_result"] == [call["id"]]
    assert [e["text"] for e in events if e["type"] == "text_chunk" and e["text"].strip()] == ["Fallback answer."]
    fallback_index = next(i for i, event in enumerate(events) if event.get("stage") == "fallback")
    if inline:
        assert any(e["type"] in {"thinking_chars", "thinking_done"} for e in events[:fallback_index])
    else:
        assert any(e.get("stage") == "reasoning" for e in events[:fallback_index])
    assert (events[-1]["type"], events[-1]["provider"]) == ("done", "groq")
    if ordinary:
        _assert_answer(
            client, True, "first-visible-tool-evidence", "gemini-gemma4-26b",
            answer="Fresh answer.", message="New stronger turn", stronger=True,
        )
        assert len(requests) == 4 and requests[-1][0] == "primary.test"


@pytest.mark.parametrize("gate_after", ["text", "tool-fragment", "metadata", "disabled", "stronger", "quality"])
def test_first_visible_deadline_keeps_eligible_primary(provider_client, monkeypatch, gate_after):
    client, install = provider_client
    monkeypatch.setattr(agent.config, "AGENT_PROVIDER_MODE", "quality" if gate_after == "quality" else "responsive")
    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", "gemini-gemma4-26b")
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 4)
    ordinary_budget = 0 if gate_after == "disabled" else 0.2
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_VISIBLE_TIMEOUT_S", ordinary_budget, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_STRONGER_FIRST_VISIBLE_TIMEOUT_S", 2, raising=False)
    release_tail = asyncio.Event()
    calls_tool = gate_after == "tool-fragment"
    requests = []
    tool_runs = []

    class GatedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            if gate_after != "metadata":
                yield _sse_chunk(reasoning_content="Private reasoning.")
            if gate_after == "text":
                yield _sse_chunk(content="Primary ")
            if calls_tool:
                yield _sse_chunk(tool_calls=[{
                    "index": 0, "id": "read-evidence", "type": "function",
                    "function": {"name": "workspace_read"},
                }])
            # Hold the tail beyond the short budget and within the longer budget.
            timer = asyncio.get_running_loop().call_later(0.55, release_tail.set)
            try:
                await release_tail.wait()
            finally:
                timer.cancel()
            if calls_tool:
                yield _sse_chunk(tool_calls=[{"index": 0, "function": {"arguments": '{"path":"evidence.txt"}'}}])
                yield _sse_chunk(finish_reason="tool_calls") + b"data: [DONE]\n\n"
            else:
                text = "answer." if gate_after == "text" else "Primary answer."
                yield _sse_chunk(content=text, finish_reason="stop") + b"data: [DONE]\n\n"

    def read(path):
        assert release_tail.is_set()
        tool_runs.append(path)
        return "Evidence."

    def handler(request):
        requests.append(request.url.host)
        if len(requests) == 1:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=GatedStream())
        return _answer(answer="Primary answer." if request.url.host == "primary.test" else "Fallback answer.")

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "workspace_read", read)
    install(handler)
    events = _stream_turn(client, "first-visible-keeps-primary", stronger=gate_after == "stronger")

    assert requests == ["primary.test"] * (2 if calls_tool else 1)
    assert tool_runs == (["evidence.txt"] if calls_tool else [])
    assert "".join(e["text"] for e in events if e["type"] == "text_chunk") == "Primary answer."
    assert (events[-1]["type"], events[-1]["provider"]) == ("done", "gemini-gemma4-26b")


@pytest.mark.parametrize("primary_finishes", [False, True], ids=["stalled", "role-only-end"])
def test_startup_hedge_commits_meaningful_secondary_before_tool_dispatch(
    provider_client, monkeypatch, primary_finishes
):
    client, install = provider_client
    delay, deadline = 0.05, 1.0
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", delay, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", deadline)
    secondary_requested = asyncio.Event()
    primary_closed = asyncio.Event()
    timeline = []
    request_times = []

    class PrimaryStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            if primary_finishes:
                await secondary_requested.wait()
                yield b"data: [DONE]\n\n"
            else:
                await asyncio.Future()

        async def aclose(self):
            timeline.append("close primary")
            primary_closed.set()

    def search(query):
        timeline.append(f"search {query}")
        return "Search result."

    async def handler(request):
        host = request.url.host
        timeline.append(host)
        request_times.append(time.monotonic())
        if host == "primary.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=PrimaryStream())
        if host == "fallback.test" and not secondary_requested.is_set():
            secondary_requested.set()
            if primary_finishes:
                # The empty primary reaches EOF before the secondary has any output.
                await primary_closed.wait()
            return _lookup(stream=True)
        return _answer()

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, include_cerebras=True)
    _assert_answer(client, True, "startup-hedge-secondary", "groq")

    assert timeline == ["primary.test", "fallback.test", "close primary", "search Austin", "fallback.test"]
    assert request_times[1] - request_times[0] < deadline / 2
    if not primary_finishes:
        assert "gemini-gemma4-26b" not in agent._provider_cooldowns


@pytest.mark.parametrize(("status", "reject_replacement"), [
    pytest.param(429, False, id="quota"),
    pytest.param(402, False, id="payment"),
    pytest.param(401, False, id="authentication"),
    pytest.param(403, False, id="permission"),
    pytest.param(404, False, id="unavailable"),
    pytest.param(429, True, id="one-replacement-limit"),
])
def test_startup_hedge_replaces_rejected_backup_before_dispatching_tools(
    provider_client, load_configured_providers, monkeypatch, status, reject_replacement,
):
    client, install = provider_client
    primary_model = "gemma-startup-primary"
    answer = "The Austin library closes at 8 p.m."
    evidence = "Library hours: closes at 8 p.m. Source: https://campus.example/library"
    timeline = []
    requests = []
    primary_reading = asyncio.Event()

    class SlowPrimaryStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            primary_reading.set()
            yield _sse_chunk(reasoning_content="Still thinking.")
            await asyncio.Future()

        async def aclose(self):
            timeline.append("close primary")

    def search(query):
        timeline.append(f"search {query}")
        return evidence

    async def handler(request):
        body = json.loads(request.content)
        model = body["model"]
        requests.append(body)
        timeline.append(model)
        if model == primary_model:
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=SlowPrimaryStream(),
            )
        if model == _GROQ_PRIMARY_MODEL:
            await primary_reading.wait()
            return httpx.Response(status, json={"error": {"message": "Rejected at request open."}})
        if model == _GROQ_FALLBACK_MODEL and reject_replacement:
            return _quota_error(None)
        if model == _GROQ_FALLBACK_MODEL and body["messages"][-1]["role"] == "user":
            return _lookup(stream=True)
        return _answer(answer=answer)

    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0.01)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 2)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_VISIBLE_TIMEOUT_S", 1)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    install(handler, providers=load_configured_providers(
        GEMINI_CHAT_MODEL=primary_model, GROQ_MODEL=_GROQ_PRIMARY_MODEL, GROQ_FALLBACK_MODEL=_GROQ_FALLBACK_MODEL,
    ))
    events = _stream_turn(client, "startup-hedge-replacement")

    startup = [primary_model, _GROQ_PRIMARY_MODEL, _GROQ_FALLBACK_MODEL, "close primary"]
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == [answer]
    if reject_replacement:
        # Cerebras is available, but the next request comes from the normal cascade.
        assert timeline == [*startup, "gemma-4-26b-a4b-it"]
        assert (events[-1]["type"], events[-1]["provider"]) == ("done", "gemini-gemma4-26b")
        return

    assert timeline == [
        *startup, "search Austin", _GROQ_FALLBACK_MODEL,
    ]
    primary, rejected, replacement, followup = requests
    assert primary["messages"] == rejected["messages"] == replacement["messages"] == followup["messages"][:-2]
    assistant, result = followup["messages"][-2:]
    assert assistant["tool_calls"] == [_native_call("lookup-Austin", "web_search", {"query": "Austin"})]
    assert result == {
        "role": "tool", "name": "web_search", "tool_call_id": "lookup-Austin", "content": evidence,
    }
    assert (events[-1]["type"], events[-1]["provider"]) == ("done", "groq-fallback")


@pytest.mark.parametrize("backup_outcome", ["thinking-only", "open-timeout"])
def test_startup_hedge_does_not_replace_thinking_only_or_timed_out_backup(
    provider_client, load_configured_providers, monkeypatch, backup_outcome,
):
    client, install = provider_client
    primary_model = "gemma-4-26b-a4b-it"
    thinking = "<thinking>Private fixture reasoning.</thinking>"
    answer = "Final answer."
    requests = []
    primary_closed = asyncio.Event()

    class SlowPrimaryStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(reasoning_content="Still thinking.")
            await asyncio.Future()

        async def aclose(self):
            primary_closed.set()

    def handler(request):
        body = json.loads(request.content)
        model, stream = body["model"], body.get("stream", False)
        requests.append((model, stream, primary_closed.is_set()))
        if model == primary_model:
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=SlowPrimaryStream(),
            )
        if model == _GROQ_PRIMARY_MODEL and stream:
            if backup_outcome == "open-timeout":
                raise httpx.ReadTimeout("Startup backup timed out.", request=request)
            return _answer(answer=thinking, stream_finish_reason="stop")
        return _answer(stream, answer=answer)

    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0.01)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 2)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_VISIBLE_TIMEOUT_S", 1)
    install(handler, providers=load_configured_providers(
        GROQ_MODEL=_GROQ_PRIMARY_MODEL, GROQ_FALLBACK_MODEL=_GROQ_FALLBACK_MODEL,
    ))
    session_id = "startup-hedge-no-replacement"
    if backup_outcome == "thinking-only":
        _assert_answer(client, True, session_id, "groq", answer=answer)
        completion = (_GROQ_PRIMARY_MODEL, False, True)
    else:
        _assert_answer(client, True, session_id, "groq-fallback", answer=answer)
        completion = (_GROQ_FALLBACK_MODEL, True, True)
    assert requests == [(primary_model, True, False), (_GROQ_PRIMARY_MODEL, True, False), completion]


@pytest.mark.parametrize(
    "hidden_deltas",
    [
        [{"reasoning_content": "Private fixture reasoning."}],
        [{"content": part} for part in ("<thi", "nking>", "Private fixture reasoning.", "</think", "ing>")],
    ],
    ids=["native-reasoning", "split-thinking-tags"],
)
@pytest.mark.parametrize("fallback_calls_tool", [False, True], ids=["text", "tool-fragment"])
def test_startup_hedge_prefers_visible_fallback_over_primary_reasoning(
    provider_client, monkeypatch, hidden_deltas, fallback_calls_tool,
):
    client, install = provider_client
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0.05)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 1)
    fallback_requested = asyncio.Event()
    primary_closed = asyncio.Event()
    timeline = []

    class PrimaryStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for delta in hidden_deltas:
                yield _sse_chunk(**delta)
            yield _sse_chunk(content=" \n\t")
            try:
                await asyncio.wait_for(fallback_requested.wait(), timeout=0.3)
            except TimeoutError:
                pass
            else:
                # Give the fallback's first frame time to arrive while the primary is still thinking.
                await asyncio.sleep(0.15)
            yield _sse_chunk(content="Late primary answer.") + b"data: [DONE]\n\n"

        async def aclose(self):
            timeline.append("close primary")
            primary_closed.set()

    class FallbackToolStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(tool_calls=[{
                "index": 0, "id": "lookup-Austin", "type": "function",
                "function": {"name": "web_search", "arguments": '{"query":'},
            }])
            # The fragment must win before the fallback can finish its tool call.
            await asyncio.wait_for(primary_closed.wait(), timeout=1)
            yield _sse_chunk(tool_calls=[{"index": 0, "function": {"arguments": '"Austin"}'}}])
            yield _sse_chunk(finish_reason="tool_calls") + b"data: [DONE]\n\n"

    def search(query):
        timeline.append(f"search {query}")
        return "Search result."

    async def summarize(*args):
        return "Search result."

    def handler(request):
        host = request.url.host
        timeline.append(host)
        headers = {"Content-Type": "text/event-stream"}
        if host == "primary.test":
            return httpx.Response(200, headers=headers, stream=PrimaryStream())
        if not fallback_requested.is_set():
            fallback_requested.set()
            if fallback_calls_tool:
                return httpx.Response(200, headers=headers, stream=FallbackToolStream())
        return _answer()

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "web_search", search)
    monkeypatch.setattr(agent, "_summarize_for_history", summarize)
    install(handler)
    _assert_answer(client, True, "startup-hedge-visible-fallback", "groq")

    expected = ["primary.test", "fallback.test", "close primary"]
    if fallback_calls_tool:
        expected.extend(["search Austin", "fallback.test"])
    assert timeline == expected


def test_startup_hedge_primary_reasoning_satisfies_deadline_when_fallback_fails(provider_client, monkeypatch):
    client, install = provider_client
    deadline = 0.3
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0.05)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", deadline)
    timeline = []

    class PrimaryStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(reasoning_content="Starting to reason.")
            await asyncio.sleep(0.75 * deadline)
            yield _sse_chunk(reasoning_content="Still reasoning.")
            await asyncio.sleep(0.75 * deadline)
            timeline.append("reasoning after deadline")
            yield _sse_chunk(reasoning_content="Finishing reasoning.")
            yield _sse_chunk(content="Primary answer.") + b"data: [DONE]\n\n"

    class FailedFallbackStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            raise httpx.ReadTimeout("Fallback response body timed out")

        async def aclose(self):
            timeline.append("close fallback")

    def handler(request):
        host = request.url.host
        timeline.append(host)
        stream = PrimaryStream() if host == "primary.test" else FailedFallbackStream()
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=stream)

    install(handler)
    _assert_answer(client, True, "startup-hedge-reasoning-deadline", "gemini-gemma4-26b", answer="Primary answer.")
    assert timeline == ["primary.test", "fallback.test", "close fallback", "reasoning after deadline"]


def test_startup_hedge_sends_only_primary_request_when_output_starts_before_delay(provider_client, monkeypatch):
    client, install = provider_client
    delay = 0.2
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", delay, raising=False)
    requests = []

    class StartedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(content="Primary ")
            # The stream stays open beyond the hedge delay after its first text.
            await asyncio.sleep(1.5 * delay)
            yield _sse_chunk(content="answer.") + b"data: [DONE]\n\n"

    def handler(request):
        requests.append(request.url.host)
        if request.url.host == "primary.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=StartedStream())
        return _answer()

    install(handler)
    events = _stream_turn(client, "startup-hedge-primary")

    assert requests == ["primary.test"]
    assert "".join(event["text"] for event in events if event["type"] == "text_chunk") == "Primary answer."
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == "gemini-gemma4-26b"


@pytest.mark.parametrize("healthy_fails", [False, True], ids=["healthy-answers", "healthy-fails"])
def test_startup_hedge_waits_for_healthy_provider_before_trying_overload_deferred_model(
    provider_client, monkeypatch, healthy_fails,
):
    client, install = provider_client
    monkeypatch.setattr(agent.config, "PROVIDER_OVERLOAD_DEFER_S", 10, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 1)
    timeline = []
    delay = 0.025

    class SlowHealthyStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            await asyncio.sleep(3 * delay)
            timeline.append("healthy finished waiting")
            if healthy_fails:
                raise httpx.ReadTimeout("healthy provider stopped sending data")
            yield _sse_chunk(content="Fallback answer.", finish_reason="stop")

    followup = False

    def handler(request):
        host = request.url.host
        timeline.append(host)
        if not followup and host == "primary.test":
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        if followup and host == "fallback.test":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=SlowHealthyStream())
        return _answer()

    install(handler)
    _assert_answer(client, True, "hedge-overload-first", "groq")
    assert timeline == ["primary.test", "fallback.test"]
    timeline.clear()
    followup = True
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", delay)

    expected_provider = "gemini-gemma4-26b" if healthy_fails else "groq"
    _assert_answer(client, True, "hedge-overload-followup", expected_provider)
    expected_timeline = ["fallback.test", "healthy finished waiting"]
    if healthy_fails:
        expected_timeline.append("primary.test")
    assert timeline == expected_timeline


@pytest.mark.parametrize("stronger", [True, False], ids=["stronger", "same-gemini-pool-and-local"])
def test_startup_hedge_skips_ineligible_turn_or_alternatives(
    provider_client, load_configured_providers, monkeypatch, stronger
):
    client, install = provider_client
    delay = 0.05
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", delay, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 1)
    monkeypatch.setattr(agent.config, "AGENT_STRONGER_PROVIDER", "gemini-gemma4-31b")
    if stronger:
        providers = load_configured_providers()
        primary = "gemini-gemma4-31b"
    else:
        providers = load_configured_providers(**_LOCAL_ENV, GROQ_API_KEY=None, CEREBRAS_API_KEY=None)
        primary = "gemini-gemma4-26b"
    primary_model = next(entry["model"] for entry in providers if entry["name"] == primary)
    requested_models = []

    class SlowPrimaryStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            await asyncio.sleep(3 * delay)
            yield _sse_chunk(content="Primary answer.") + b"data: [DONE]\n\n"

    def handler(request):
        model = json.loads(request.content)["model"]
        requested_models.append(model)
        if model == primary_model:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=SlowPrimaryStream())
        return _answer()

    install(handler, providers=providers)
    events = _stream_turn(client, "startup-hedge-ineligible", stronger=stronger)

    assert requested_models == [primary_model]
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Primary answer."]
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == primary


@pytest.mark.parametrize("secondary_outcome", ["body-timeout", "malformed-json", "cancelled-while-pending"])
def test_startup_hedge_keeps_primary_when_secondary_has_no_output(provider_client, monkeypatch, secondary_outcome):
    client, install = provider_client
    now, cooldown = 100.0, 7.0
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0.05, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 1)
    monkeypatch.setattr(agent.config, "PROVIDER_STREAM_INTERRUPT_COOLDOWN_S", cooldown)
    monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=lambda: now))
    secondary_waiting = asyncio.Event()
    secondary_closed = asyncio.Event()
    requests = []

    class PrimaryStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            if secondary_outcome == "malformed-json":
                await secondary_closed.wait()
            else:
                await secondary_waiting.wait()
            yield _sse_chunk(content="Primary answer.") + b"data: [DONE]\n\n"

    class SecondaryStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            secondary_waiting.set()
            if secondary_outcome == "body-timeout":
                raise httpx.ReadTimeout("Secondary response body timed out")
            if secondary_outcome == "malformed-json":
                yield b"data: {invalid JSON}\n\n"
            else:
                await asyncio.Future()

        async def aclose(self):
            secondary_closed.set()

    def handler(request):
        host = request.url.host
        requests.append(host)
        if host == "primary.test":
            stream = PrimaryStream()
        elif host == "fallback.test":
            stream = SecondaryStream()
        else:
            return _answer()
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=stream)

    install(handler, include_cerebras=True)
    events = _stream_turn(client, "startup-hedge-secondary-failure")

    assert requests == ["primary.test", "fallback.test"]
    assert secondary_closed.is_set()
    assert [event["text"] for event in events if event["type"] == "text_chunk"] == ["Primary answer."]
    assert events[-1]["type"] == "done", events[-1]
    assert events[-1]["provider"] == "gemini-gemma4-26b"
    if secondary_outcome in ("body-timeout", "malformed-json"):
        assert agent._provider_cooldowns == {"groq": now + cooldown}
    elif secondary_outcome == "cancelled-while-pending":
        assert agent._provider_cooldowns == {}


def test_startup_hedge_repairs_thinking_only_primary_after_fallback_fails(provider_client, monkeypatch):
    client, install = provider_client
    session_id = "startup-hedge-thinking-only-repair"
    thinking = "<thinking>Private fixture reasoning.</thinking>"
    answer = "Repaired answer."
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0.05)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 1)
    fallback_pending = asyncio.Event()
    primary_closed = asyncio.Event()
    timeline = []
    repair_requests = []

    class ThinkingOnlyStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(content=thinking)
            await asyncio.wait_for(fallback_pending.wait(), timeout=1)
            timeline.append("primary ends")
            yield _sse_chunk(finish_reason="stop")

        async def aclose(self):
            primary_closed.set()

    class FailingFallbackStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            fallback_pending.set()
            await primary_closed.wait()
            timeline.append("fallback fails")
            raise httpx.ReadTimeout("Fallback response body timed out")

    def handler(request):
        host = request.url.host
        body = json.loads(request.content)
        if not body.get("stream"):
            timeline.append(f"repair {host}")
            repair_requests.append(body)
            return httpx.Response(200, json={
                "id": "repair", "object": "chat.completion", "created": 0, "model": "test",
                "choices": [{
                    "index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop",
                }],
            })
        timeline.append(host)
        stream = ThinkingOnlyStream() if host == "primary.test" else FailingFallbackStream()
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=stream)

    install(handler)
    _assert_answer(client, True, session_id, "gemini-gemma4-26b", answer=answer)

    assert timeline == ["primary.test", "fallback.test", "primary ends", "fallback fails", "repair primary.test"]
    repair, = repair_requests
    assert "tools" not in repair and "tool_choice" not in repair
    assert repair["messages"][-2:] == [
        {"role": "assistant", "content": thinking},
        {"role": "user", "content": agent._REPAIR_USER},
    ]
    assert db.get_history(session_id) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": answer},
    ]


def test_stop_during_startup_hedge_loser_close_closes_both_streams(provider_client, monkeypatch):
    client, install = provider_client
    session_id = "stop-during-hedge-close"
    monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0.05)
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 3)
    loser_waiting = asyncio.Event()
    loser_closing = asyncio.Event()
    release_close = asyncio.Event()
    loser_closed = asyncio.Event()
    winner_closed = asyncio.Event()

    class WinnerStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            await loser_waiting.wait()
            yield _sse_chunk(content="This answer must stay buffered.")
            await asyncio.Future()

        async def aclose(self):
            winner_closed.set()

    class LoserStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_chunk(role="assistant")
            loser_waiting.set()
            await asyncio.Future()

        async def aclose(self):
            loser_closing.set()
            await release_close.wait()
            loser_closed.set()

    def handler(request):
        stream = WinnerStream() if request.url.host == "primary.test" else LoserStream()
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=stream)

    async def scenario():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            turn = asyncio.create_task(api.post("/chat/stream", json={"message": "hello", "session_id": session_id}))
            try:
                await asyncio.wait_for(loser_closing.wait(), timeout=1)
                assert not loser_closed.is_set()
                cancel = await api.post("/chat/stream/cancel", json={"session_id": session_id})
                assert cancel.status_code == 200
                assert cancel.json() == {"cancelled": True}
                # Let cancellation reach the blocked close before releasing it.
                await asyncio.wait({turn}, timeout=0.05)
            finally:
                release_close.set()
                response = await asyncio.wait_for(turn, timeout=1)

        assert loser_closed.is_set()
        assert winner_closed.is_set()
        assert response.status_code == 200
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert events[-1]["type"] == "cancelled"
        assert not {"text_chunk", "tool_call", "tool_result", "done"}.intersection(event["type"] for event in events)
        assert db.get_history(session_id) == []

    install(handler)
    client.portal.call(scenario)


@pytest.mark.parametrize(
    ("hedged", "stage"),
    [(False, "waiting"), (True, "waiting"), (False, "reasoning")],
    ids=["single-stream", "startup-hedge", "native-reasoning"],
)
def test_stop_closes_stream_while_waiting_after_provider_metadata(provider_client, monkeypatch, hedged, stage):
    client, install = provider_client
    requests = []
    session_id = "stop-before-visible-output"
    hidden_reasoning = "Private fixture reasoning."
    monkeypatch.setattr(agent.config, "PROVIDER_FIRST_OUTPUT_TIMEOUT_S", 3, raising=False)
    monkeypatch.setattr(agent.config, "PROVIDER_WAIT_STATUS_INTERVAL_S", 0.01)
    if hedged:
        monkeypatch.setattr(agent.config, "PROVIDER_STARTUP_HEDGE_DELAY_S", 0.05, raising=False)
    expected_hosts = ["primary.test", "fallback.test"] if hedged else ["primary.test"]
    body_waiting = {host: asyncio.Event() for host in expected_hosts}
    release_body = asyncio.Event()
    body_drained = set()
    drained_at_close = {}

    class StalledStream(httpx.AsyncByteStream):
        def __init__(self, host):
            self.host = host

        async def __aiter__(self):
            yield b": keep-alive\n\n"
            yield _sse_chunk(role="assistant")
            if stage == "reasoning":
                yield _sse_chunk(reasoning_content=hidden_reasoning)
            body_waiting[self.host].set()
            try:
                await asyncio.wait_for(release_body.wait(), timeout=4)
            finally:
                # Distinguish requesting cancellation from awaiting the read's cleanup.
                await asyncio.sleep(0)
                body_drained.add(self.host)
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            drained_at_close.setdefault(self.host, self.host in body_drained)

    def handler(request):
        host = request.url.host
        requests.append(host)
        if host in body_waiting:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=StalledStream(host))
        return _answer()

    async def scenario():
        elapsed_updates = []
        # Native reasoning emits a status on entry, then periodic updates.
        required_updates = 3 if stage == "reasoning" else 2
        progress = asyncio.Event()

        async def observe_app(scope, receive, send):
            async def observe_send(message):
                body = message.get("body", b"")
                if body_waiting["primary.test"].is_set() and body.startswith(b"data: "):
                    event = json.loads(body[6:])
                    if event["type"] == "status" and event.get("stage") == stage:
                        elapsed_updates.append(event["elapsed_ms"])
                        if len(elapsed_updates) == required_updates:
                            progress.set()
                await send(message)

            await main.app(scope, receive, observe_send)

        transport = httpx.ASGITransport(app=observe_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            turn = asyncio.create_task(api.post("/chat/stream", json={"message": "hello", "session_id": session_id}))
            try:
                ready = asyncio.gather(progress.wait(), *(event.wait() for event in body_waiting.values()))
                await asyncio.wait_for(ready, timeout=1)
                assert elapsed_updates == sorted(set(elapsed_updates))
                assert not body_drained
                assert not drained_at_close
                cancel = await asyncio.wait_for(api.post("/chat/stream/cancel", json={"session_id": session_id}), timeout=1)
                assert cancel.status_code == 200
                assert cancel.json() == {"cancelled": True}
                response = await asyncio.wait_for(turn, timeout=1)
                assert drained_at_close == dict.fromkeys(expected_hosts, True), (
                    "Every provider must close after its pending body read drains."
                )
            finally:
                release_body.set()
                if not turn.done():
                    await asyncio.wait_for(turn, timeout=1)

        assert response.status_code == 200
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert events[0] == {"type": "status", "stage": "started"}
        assert events[-1] == {"type": "cancelled"}
        assert all(event["type"] == "status" and event["stage"] != "fallback" for event in events[:-1])
        assert hidden_reasoning not in response.text
        assert db.get_history(session_id) == []

    install(handler)
    client.portal.call(scenario)
    assert requests == expected_hosts
