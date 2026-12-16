"""Synthetic retry repair and its stdlib behavior checks.

The tester executes the submitted Python file. Run it in the evaluator's
isolated environment with a fixed handler.py path.
"""

import asyncio
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from email.utils import formatdate
import inspect
import json
from math import isclose, isfinite
import os
from pathlib import Path
import runpy
import sys
import time
import warnings
from unittest.mock import patch


STARTER = '''\
import asyncio
import time


async def handler(client, *, sleep=asyncio.sleep, now=time.time, timeout_seconds=30.0):
    return client.get("/items")  # The old client was synchronous.
'''

TASK_DESCRIPTION = """\
Edit handler.py to expose this async function using only the Python standard library:

    async def handler(client, *, sleep=asyncio.sleep, now=time.time, timeout_seconds=30.0)

Await client.get("/items"). Each response has a status_code and a headers mapping.
Return the original response immediately for any status other than 429. Make at
most three requests and return the last response if all three return 429. Wait
only before a retry.

If Retry-After is absent, wait at least 7 seconds. When present, honor its value
as nonnegative integer seconds or as an HTTP date. For an HTTP date, convert
the date to a Unix timestamp, subtract now(), and clamp negative delays to zero.
Use the injected sleep for any wait. Header values in this exercise are valid.

Apply one asyncio deadline of timeout_seconds to the entire handler, including
requests and retry waits. Raise TimeoutError when the deadline expires. Propagate
caller cancellation as asyncio.CancelledError and stop the in-flight await
without making another request.

Make the edit in handler.py and use the provided test command to check it.
"""

_NOW = 1_800_000_000.25


class _CheckFailed(Exception):
    pass


def _expect(condition):
    if not condition:
        raise _CheckFailed


@dataclass
class _Response:
    status_code: int
    headers: dict[str, str]


def _response(status_code, retry_after=None):
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return _Response(status_code, headers)


class _Scenario:
    def __init__(self, *responses, hold=None):
        self.responses = responses
        self.hold = hold
        self.requests = 0
        self.elapsed = 0.0
        self.events = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.interrupted = False

    async def get(self, path):
        self.requests += 1
        index = self.requests - 1
        self.events.append(("get", self.elapsed))
        _expect(path == "/items" and index < len(self.responses))
        await self._pause("get")
        return self.responses[index]

    async def sleep(self, seconds):
        self.events.append(("sleep", seconds))
        _expect(isfinite(seconds) and seconds >= 0)
        await self._pause("sleep")
        self.elapsed += seconds

    async def _pause(self, operation):
        if self.hold == (operation, self.requests):
            self.entered.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.interrupted = True
                raise

    def now(self):
        return _NOW + self.elapsed

    async def run(self, handler, **kwargs):
        return await handler(self, sleep=self.sleep, now=self.now, **kwargs)


async def _signature(handler):
    params = inspect.signature(handler).parameters
    _expect(tuple(params) == ("client", "sleep", "now", "timeout_seconds"))
    client = params["client"]
    _expect(client.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD)
    _expect(client.default is inspect.Parameter.empty)
    for name in ("sleep", "now", "timeout_seconds"):
        _expect(params[name].kind is inspect.Parameter.KEYWORD_ONLY)
    _expect(params["sleep"].default is asyncio.sleep)
    _expect(params["now"].default is time.time)
    _expect(params["timeout_seconds"].default == 30.0)


async def _non_retry(handler, status):
    response = _response(status)
    scenario = _Scenario(response)
    _expect(await _outcome(handler, scenario) is response)
    _expect(scenario.events == [("get", 0.0)])


async def _returns_after_retries(handler, scenario, delays, *, minimum=False):
    _expect(await _outcome(handler, scenario) is scenario.responses[-1])
    requests = [when for action, when in scenario.events if action == "get"]
    _expect(len(requests) == len(delays) + 1)
    _expect(scenario.events[0] == ("get", 0.0) and scenario.events[-1][0] == "get")
    for start, end, delay in zip(requests, requests[1:], delays):
        elapsed = end - start
        _expect(delay <= elapsed < 30 if minimum else isclose(elapsed, delay, abs_tol=1e-6))


async def _outcome(handler, scenario, **kwargs):
    result = await scenario.run(handler, **kwargs)
    # The broken starter returns the unawaited SDK coroutine. The check still
    # fails, but the discarded coroutine should never produce a runtime warning.
    if inspect.iscoroutine(result):
        result.close()
    return result


async def _delay(handler, header, seconds, *, minimum=False):
    scenario = _Scenario(_response(429, header), _response(200))
    await _returns_after_retries(handler, scenario, (seconds,), minimum=minimum)


async def _retry_success(handler):
    # The second delay uses the wall clock after the first delay has elapsed.
    scenario = _Scenario(
        _response(429, "2"), _response(429, formatdate(_NOW + 5, usegmt=True)), _response(200)
    )
    await _returns_after_retries(handler, scenario, (2, 2.75))


async def _exhausted(handler):
    scenario = _Scenario(_response(429, "1"), _response(429, "2"), _response(429, "60"))
    await _returns_after_retries(handler, scenario, (1, 2))


async def _interrupt(handler, operation, request, *, deadline=False):
    scenario = _Scenario(_response(429, "1"), _response(200), hold=(operation, request))
    loop = asyncio.get_running_loop()
    real_time = loop.time
    # Retain the event loop's timer ordering while advancing its clock through
    # the first retry and then beyond the whole-handler deadline.
    with patch.object(loop, "time", lambda: real_time() + scenario.elapsed):
        task = asyncio.create_task(_outcome(handler, scenario, timeout_seconds=2.0))
        task.add_done_callback(lambda _: scenario.entered.set())
        try:
            await scenario.entered.wait()
            _expect(not task.done())
            before = list(scenario.events)
            if deadline:
                scenario.elapsed = 2.5
                # A handler with no overall deadline can finish this await and
                # fail the check instead of hanging on the fixture.
                loop.call_at(loop.time(), scenario.release.set)
                expected_error = TimeoutError
            else:
                task.cancel()
                expected_error = asyncio.CancelledError
            try:
                await task
            except expected_error:
                _expect(scenario.interrupted and scenario.events == before)
            else:
                raise _CheckFailed
        finally:
            scenario.release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


_CHECKS = {
    "signature": (_signature, "The handler must expose the required arguments and defaults."),
    "success": (lambda h: _non_retry(h, 200), "Return the successful response after one request."),
    "non_429": (lambda h: _non_retry(h, 503), "Return a non-429 response without retrying."),
    "missing_header": (lambda h: _delay(h, None, 7, minimum=True), "Wait at least 7 seconds."),
    "numeric_short": (lambda h: _delay(h, "2", 2), "Honor a short numeric delay in seconds."),
    "http_date_short": (
        lambda h: _delay(h, formatdate(_NOW + 3, usegmt=True), 2.75),
        "Honor a short HTTP-date delay using the injected clock.",
    ),
    "http_date_long": (
        lambda h: _delay(h, formatdate(_NOW + 12, usegmt=True), 11.75),
        "Honor a long HTTP-date delay using the injected clock.",
    ),
    "http_date_past": (
        lambda h: _delay(h, formatdate(_NOW - 1, usegmt=True), 0),
        "Retry immediately for a past HTTP date.",
    ),
    "retry_success": (_retry_success, "Refresh the clock and return the successful retry response."),
    "exhausted": (_exhausted, "Return the third 429 response without another wait."),
    "cancel_request": (lambda h: _interrupt(h, "get", 1), "Propagate cancellation during a request."),
    "cancel_backoff": (lambda h: _interrupt(h, "sleep", 1), "Propagate cancellation during backoff."),
    "deadline_request": (
        lambda h: _interrupt(h, "get", 2, deadline=True),
        "The same deadline must cover backoff and the next request.",
    ),
    "deadline_backoff": (
        lambda h: _interrupt(h, "sleep", 1, deadline=True),
        "The handler deadline must interrupt backoff.",
    ),
}
CHECK_NAMES = tuple(_CHECKS)


async def _grade(handler, results):
    for name, (check, _) in _CHECKS.items():
        try:
            await asyncio.wait_for(check(handler), timeout=5)
        except (Exception, asyncio.CancelledError, SystemExit, KeyboardInterrupt):
            continue
        results[name] = "pass"


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or Path(args[0]).name != "handler.py":
        print("Usage: python evals/repair_fixture.py handler.py", file=sys.stderr)
        return 2

    results = dict.fromkeys(CHECK_NAMES, "fail")
    load_failed = False
    with (
        open(os.devnull, "w", encoding="utf-8") as discard,
        redirect_stdout(discard),
        redirect_stderr(discard),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        try:
            handler = runpy.run_path(args[0]).get("handler")
            load_failed = not inspect.iscoroutinefunction(handler)
            if not load_failed:
                asyncio.run(_grade(handler, results))
        except (Exception, asyncio.CancelledError, SystemExit, KeyboardInterrupt):
            results = dict.fromkeys(CHECK_NAMES, "fail")
            load_failed = True

    print(json.dumps(results))
    if load_failed:
        print("LoadError: Expected a loadable async handler in handler.py.", file=sys.stderr)
    else:
        for name, result in results.items():
            if result == "fail":
                print(f"CheckFailed {name}: {_CHECKS[name][1]}", file=sys.stderr)
    return int("fail" in results.values())


if __name__ == "__main__":
    raise SystemExit(main())
