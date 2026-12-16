"""Measure linked or isolated agent turns with local fixtures and opt-in inference."""

import argparse
import asyncio
import json
import logging
import math
import time
from contextlib import ExitStack, aclosing, suppress
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from evals import codex, repair
import openai_responses


DEFAULT_TIMEOUT_SECONDS = 45
PROMPTS = {
    "research": (
        "Use web search and fetch the current official Larkspur API docs. How long should a "
        "client wait after HTTP 429 if Retry-After is absent? Cite the official page."
    ),
    "tutor": "Teach me the retry rule we just found using my usual example format.",
    "coding": (
        "Read handler.py and review why this async handler can freeze other requests. "
        "Sketch a fix that applies the retry rule we found and handles timeout and cancellation. "
        "Show your proposal in the reply."
    ),
}
TEACHING_PROMPTS = {
    "teaching_hint": (
        "I'm working through a probability exercise. 10% of parts are defective. "
        "A check is positive 80% of the time for a defective part and 20% for a good part. "
        "Two checks use those same rates and are independent conditional on whether the "
        "part is defective. Both checks are positive. I know how to update after one "
        "positive, but I'm stuck on the second. Give me just one hint and let me "
        "calculate the answer."
    ),
    "teaching_explanation": (
        "After one positive I got 80 defective and 180 good parts out of the original "
        "1,000. Now show me the full answer and why I can use the same rates again. "
        "What changes if the second record is just a copy of the first result?"
    ),
}

SOURCE = "https://larkspur.example/docs/retries"
RETRY_POLICY = (
    "After HTTP 429, honor Retry-After if present. Otherwise wait at least 7 seconds "
    "before retrying."
)
PREFERENCE = "For tutoring, start with a small timeline in milliseconds, then explain why."
TEACHING_PREFERENCE = "For probability, start with counts out of a round-number cohort before using formulas."
HANDLER = """async def handler(client):
    return client.get("/items")  # synchronous HTTP SDK
"""
FIXTURE_TOOLS = {
    "web_search": lambda query, max_results=5: (
        f"1. Larkspur API Docs · Retry policy\n{SOURCE}\nCurrent guidance for HTTP 429.\n"
        "2. Old Larkspur discussion\nhttps://larkspur.example/forum/old-retries\n"
        "A historical post suggests waiting 2 seconds."
    ),
    "fetch_url": lambda url, **kwargs: (
        f"Larkspur API Docs · Current retry policy\n{RETRY_POLICY}"
        if url == SOURCE else "No fixture for that URL."
    ),
    "recall": lambda query: PREFERENCE,
    "workspace_read": lambda path, **kwargs: (
        HANDLER if path == "handler.py" else "No fixture for that path."
    ),
}
REPLAY_ANSWERS = {
    "research": f"{RETRY_POLICY} Source: {SOURCE}",
    "tutor": (
        "0 ms: The server returns HTTP 429 without Retry-After. "
        "7,000 ms: You can retry at this point or later. "
        "The wait gives the service time before another request. "
        "If Retry-After is present, follow it."
    ),
}


def _recall_prefetch(query, **kwargs):
    if query.startswith(tuple(TEACHING_PROMPTS.values())):
        return [TEACHING_PREFERENCE]
    return [PREFERENCE] if query.startswith(PROMPTS["tutor"]) else []


def _prompt_tokens(response):
    usage = getattr(getattr(response, "response", response), "usage", None)
    return getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", None))


class _Completions:
    """Observe usage and safe failure metadata without changing provider requests."""

    def __init__(self, completions):
        self.completions = completions
        self.stream = None
        self.reset()

    def reset(self):
        self.usage = []
        self.failure = None

    def record_failure(self, exc):
        self.failure = {"type": "error", "reason": type(exc).__name__}
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            self.failure["http_status"] = status

    async def create(self, **kwargs):
        index = len(self.usage)
        self.usage.append(None)
        try:
            response = await self.completions.create(**kwargs)
        except Exception as exc:
            self.record_failure(exc)
            raise
        self.failure = None
        if kwargs.get("stream"):
            self.stream = response
            return self.observe_stream(response, index)
        self.usage[index] = _prompt_tokens(response)
        return response

    async def observe_stream(self, stream, index):
        try:
            async for chunk in stream:
                tokens = _prompt_tokens(chunk)
                if tokens is not None:
                    self.usage[index] = tokens
                yield chunk
        except Exception as exc:
            self.record_failure(exc)
            raise
        finally:
            if self.stream is stream:
                await self.close_stream()

    async def close_stream(self):
        if self.stream is None:
            return
        close = getattr(self.stream, "close", None) or getattr(self.stream, "aclose", None)
        if close is not None:
            with suppress(Exception):
                await close()
        self.stream = None

    @property
    def input_tokens(self):
        if self.usage and all(tokens is not None for tokens in self.usage):
            return sum(self.usage)
        return None


async def _measure(events, completions, timeout_seconds, fixture_tools=FIXTURE_TOOLS):
    from agent import REPLY_LENGTH_ERROR

    start = time.perf_counter()
    first_tool = first_text = None
    calls = []
    text = []
    history = None
    terminal = {"type": "error", "reason": "Stream ended without a terminal event."}
    known_errors = {
        "Empty response from model.",
        "Empty response after repair.",
        "Reached max tool iterations.",
        REPLY_LENGTH_ERROR,
    }
    try:
        async with asyncio.timeout(timeout_seconds), aclosing(events):
            async for event in events:
                kind = event["type"]
                if kind == "tool_call":
                    if first_tool is None:
                        first_tool = time.perf_counter()
                    name = event["name"]
                    calls.append({"name": name, "args": event["args"], "allowed": name in fixture_tools})
                elif kind == "text_chunk":
                    if first_text is None and event["text"].strip():
                        first_text = time.perf_counter()
                    text.append(event["text"])
                elif kind == "done":
                    terminal = {"type": "done"}
                    history = event["turn_messages"]
                elif kind == "error":
                    detail = event.get("detail")
                    terminal = completions.failure or {
                        "type": "error",
                        "reason": detail if detail in known_errors else "Agent stream failed.",
                    }
    except TimeoutError:
        terminal = {"type": "error", "reason": "Turn timed out."}
    except Exception as exc:
        terminal = completions.failure or {"type": "error", "reason": type(exc).__name__}
    finally:
        # The response may arrive before the agent starts iterating over it.
        await completions.close_stream()

    def elapsed(at):
        return round((at - start) * 1_000, 1) if at is not None else None

    return {
        "terminal": terminal,
        "answer": history[-1]["content"] if history else "".join(text),
        "tool_calls": calls,
        "first_tool_ms": elapsed(first_tool),
        "first_text_ms": elapsed(first_text),
        "total_ms": elapsed(time.perf_counter()),
        "input_tokens": completions.input_tokens,
        "completion_calls": len(completions.usage),
    }, history


async def run_suite(
    provider_name, *, model=None, case=None, pause_seconds=0, timeout_seconds=DEFAULT_TIMEOUT_SECONDS
):
    import agent
    from tools import memory, memory_pins

    selected = next((entry for entry in agent._clients if entry["name"] == provider_name), None)
    if selected is None:
        raise ValueError("The selected provider is not configured.")
    is_responses = provider_name == openai_responses.PROVIDER
    if is_responses:
        completions = _Completions(selected["client"].responses)
        client = SimpleNamespace(responses=completions)
    else:
        completions = _Completions(selected["client"].chat.completions)
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    provider = {
        **selected,
        "client": client,
        "model": selected["model"] if model is None else model,
    }
    is_codex = provider_name == codex.PROVIDER
    is_repair = case == "repair"
    schemas = repair.schemas_for_repair(agent.TOOL_SCHEMAS) if is_repair else agent.TOOL_SCHEMAS
    tool_names = [
        schema["function"]["name"] for schema in schemas
        if not is_codex or is_repair or schema["function"]["name"] in codex.FIXTURE_NAMES
    ]
    results = {
        "provider": selected["name"],
        "model": provider["model"],
        "tool_names": tool_names,
        "tool_schema_count": len(tool_names),
        "pause_seconds": pause_seconds,
        "timeout_seconds": timeout_seconds,
        "turns": [],
    }
    if provider_name in agent._GROQ_PROVIDERS and provider["model"] in agent._GROQ_REASONING_MODELS:
        results["reasoning_effort"] = agent.config.GROQ_REASONING_EFFORT or "provider default"
    history = []
    prompts = PROMPTS
    if case is not None:
        results["case"] = case
    if is_repair:
        prompts = {"repair": repair.PROMPT}
    elif case == "teaching":
        prompts = TEACHING_PROMPTS
    elif case is not None:
        prompts = {case: PROMPTS[case]}
        for prior in PROMPTS:
            if prior == case:
                break
            history.extend([
                {"role": "user", "content": PROMPTS[prior]},
                {"role": "assistant", "content": REPLAY_ANSWERS[prior]},
            ])

    with (
        ExitStack() as fixture_scope,
        patch.object(agent, "_clients", [provider]),
        patch.object(agent.config, "AGENT_STRONGER_PROVIDER", selected["name"]),
        patch.object(agent, "_provider_cooldowns", {}),
        patch.object(agent, "_provider_overloaded_until", {}),
        patch.object(agent, "_session_loggers", {}),
        patch.object(agent, "_summarize_for_history", return_value="Fixture output exceeded the history budget."),
        patch.object(agent.log, "disabled", True),
        patch.object(agent.config, "DEBUG_LOGGING", False),
        patch.object(agent.config, "MEMORY_PREFETCH_ENABLED", True),
        patch.object(memory, "recall_prefetch", _recall_prefetch),
        patch.object(memory_pins, "load_pinned_memories", return_value=[]),
    ):
        fixture_tools = FIXTURE_TOOLS
        if is_repair:
            root = Path(fixture_scope.enter_context(TemporaryDirectory(prefix="agent-repair-")))
            workspace = repair.RepairWorkspace(root)
            fixture_scope.callback(workspace.close)
            fixture_tools = workspace.tools
            fixture_scope.enter_context(patch.object(agent, "TOOL_SCHEMAS", schemas))
            fixture_scope.enter_context(patch.object(agent.config, "MEMORY_PREFETCH_ENABLED", False))
            fixture_scope.enter_context(patch.object(agent, "_build_system_prompt", return_value=repair.SYSTEM_PROMPT))
            fixture_scope.enter_context(patch.object(
                agent, "append_workspace_edit_verification", lambda path, result: result,
            ))
        fixture_scope.enter_context(patch.object(agent, "TOOL_FUNCTIONS", fixture_tools))
        for name, prompt in prompts.items():
            if results["turns"] and pause_seconds:
                await asyncio.sleep(pause_seconds)
            completions.reset()
            stronger = is_responses or provider_name in {"gemini-stronger", "openrouter-stronger"}
            events = agent.run_stream(prompt, history, stronger=stronger)
            row, turn_messages = await _measure(events, completions, timeout_seconds, fixture_tools)
            if is_codex:
                await completions.completions.reset()
                row["agent_completion_steps"] = row.pop("completion_calls")
            results["turns"].append({"id": name, "prompt": prompt, **row})
            if is_repair:
                results["repair"] = await asyncio.to_thread(workspace.finish, row["terminal"]["type"])
            if row["terminal"]["type"] != "done":
                break
            history.extend(turn_messages)

    return results


async def _live(provider_name, *, model, effort, case, pause_seconds, timeout_seconds):
    import agent

    try:
        if case == "repair":
            with TemporaryDirectory(prefix="agent-repair-check-") as directory:
                workspace = repair.RepairWorkspace(Path(directory))
                baseline = await asyncio.to_thread(repair.run_checks, workspace.handler)
            if baseline.get("error") or baseline["exit_code"] != 1 or baseline["checks"].get("signature") != "pass":
                raise codex.CodexEvalError("The repair verifier could not grade the known broken starter.")
        if provider_name == codex.PROVIDER:
            with TemporaryDirectory(prefix="agent-codex-eval-") as cwd:
                async with codex.open_rpc(cwd) as (rpc, workspace):
                    fixture_names = repair.TOOL_NAMES if case == "repair" else codex.FIXTURE_NAMES
                    completions = codex.CodexCompletions(rpc, workspace, effort, fixture_names=fixture_names)
                    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
                    entry = {"name": provider_name, "model": model or codex.DEFAULT_MODEL, "client": client}
                    with patch.object(agent, "_clients", [entry]):
                        result = await run_suite(
                            provider_name, case=case, pause_seconds=pause_seconds, timeout_seconds=timeout_seconds,
                        )
                    return {**result, "reasoning_effort": effort}
        return await run_suite(
            provider_name, model=model, case=case,
            pause_seconds=pause_seconds, timeout_seconds=timeout_seconds,
        )
    finally:
        for entry in agent._clients:
            await entry["client"].close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="Opt in to provider inference")
    parser.add_argument("--provider", required=True, help="One configured provider name")
    parser.add_argument("--model", type=str.strip, help="Override the model on the selected provider")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="low",
                        help="Reasoning effort for codex-app-server")
    parser.add_argument("--case", choices=(*PROMPTS, "teaching", "repair"), help="Select an evaluation case")
    parser.add_argument(
        "--pause-seconds", type=float, default=0, help="Wait between completed turns"
    )
    parser.add_argument(
        "--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS,
        help="Time cap for each turn (default: %(default)s seconds)",
    )
    args = parser.parse_args()
    if args.model == "":
        parser.error("--model must be nonempty")
    if not math.isfinite(args.pause_seconds) or args.pause_seconds < 0:
        parser.error("--pause-seconds must be finite and nonnegative")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be finite and positive")

    # Provider exceptions may echo credentials in their messages.
    logging.disable(logging.CRITICAL)
    try:
        result = asyncio.run(_live(
            args.provider, model=args.model, effort=args.effort, case=args.case,
            pause_seconds=args.pause_seconds, timeout_seconds=args.timeout_seconds,
        ))
    except ValueError:
        parser.error("Check the selected provider and its configuration.")
    except codex.CodexEvalError as exc:
        parser.exit(1, f"{exc}\n")
    except Exception as exc:
        parser.exit(1, f"Eval setup failed ({type(exc).__name__}).\n")

    result["date"] = date.today().isoformat()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(result["turns"][-1]["terminal"]["type"] != "done"
               or ("repair" in result and result["repair"]["status"] != "pass"))


if __name__ == "__main__":
    raise SystemExit(main())
