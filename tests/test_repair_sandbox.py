import json

import pytest

from evals.repair_fixture import CHECK_NAMES
from evals.repair_sandbox import _result


@pytest.mark.parametrize("exit_code", [0, 1])
def test_checker_result_accepts_complete_consistent_results(exit_code):
    checks = dict.fromkeys(CHECK_NAMES, "pass")
    if exit_code:
        checks[CHECK_NAMES[0]] = "fail"

    assert _result(exit_code, json.dumps(checks).encode()) == {
        "exit_code": exit_code,
        "checks": checks,
    }


@pytest.mark.parametrize("defect", ["truncated", "missing", "extra", "status", "duplicate", "exit_mismatch"])
def test_checker_result_fails_closed_for_invalid_stdout(defect):
    checks = dict.fromkeys(CHECK_NAMES, "pass")
    name = CHECK_NAMES[0]
    if defect == "missing":
        del checks[name]
    elif defect == "extra":
        checks["extra"] = "pass"
    elif defect == "status":
        checks[name] = True
    elif defect == "exit_mismatch":
        checks[name] = "fail"
    stdout = json.dumps(checks).encode()
    if defect == "truncated":
        stdout = stdout[:-1]
    elif defect == "duplicate":
        stdout = stdout[:-1] + f', "{name}": "pass"}}'.encode()

    assert _result(0, stdout) == {"exit_code": None, "checks": {}, "error": "Invalid checker result."}


def test_checker_result_cannot_pass_with_a_signal_exit():
    stdout = json.dumps(dict.fromkeys(CHECK_NAMES, "pass")).encode()

    assert _result(-9, stdout) == {
        "exit_code": -9,
        "checks": {},
        "error": "Sandbox or checker exited unexpectedly.",
    }
