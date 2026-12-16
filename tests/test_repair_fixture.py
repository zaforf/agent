"""Exercise the repair grader with handwritten source and fake I/O."""

import json

import pytest

from evals import repair_fixture


_REFERENCE = """\
import asyncio
import sys
import time
from email.utils import parsedate_to_datetime

print("candidate stdout")
print("candidate stderr", file=sys.stderr)


async def handler(client, *, sleep=asyncio.sleep, now=time.time, timeout_seconds=30.0):
    async with asyncio.timeout(timeout_seconds):
        for attempt in range(3):
            response = await client.get("/items")
            if response.status_code != 429 or attempt == 2:
                return response

            header = response.headers.get("Retry-After")
            if header is None:
                delay = 7
            elif header.isdigit():
                delay = int(header)
            else:
                delay = max(0, parsedate_to_datetime(header).timestamp() - now())
            if delay:
                await sleep(delay)
"""
_NUMERIC_ONLY = _REFERENCE.replace(
    "delay = max(0, parsedate_to_datetime(header).timestamp() - now())",
    "delay = 7",
)


@pytest.mark.parametrize(
    ("source", "failures"),
    [
        pytest.param(_REFERENCE, set(), id="reference"),
        pytest.param(
            _NUMERIC_ONLY,
            {"http_date_short", "http_date_long", "http_date_past", "retry_success"},
            id="numeric-only",
        ),
        pytest.param(
            repair_fixture.STARTER,
            set(repair_fixture.CHECK_NAMES) - {"signature"},
            id="starter",
        ),
    ],
)
def test_repair_grader(source, failures, tmp_path, capsys):
    candidate = tmp_path / "handler.py"
    candidate.write_text(source, encoding="utf-8")

    assert repair_fixture.main([str(candidate)]) == int(bool(failures))
    output = capsys.readouterr()
    assert json.loads(output.out) == {
        name: "fail" if name in failures else "pass" for name in repair_fixture.CHECK_NAMES
    }
    diagnostic_names = {line.split()[1].removesuffix(":") for line in output.err.splitlines()}
    assert diagnostic_names == failures
