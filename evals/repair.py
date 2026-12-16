"""Tool callbacks for the isolated coding repair fixture."""

from functools import wraps
from hashlib import sha256
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from evals.repair_fixture import STARTER, TASK_DESCRIPTION
from tools import workspace_patch


COMMAND = "python -m unittest test_handler.py"
TOOL_NAMES = frozenset({"workspace_read", "workspace_search_replace", "workspace_edit", "shell_exec"})
FIXTURE_VERSION = "retry-handler-v1"
PROMPT = f"""{TASK_DESCRIPTION}
Inspect handler.py with workspace_read before editing it. After your last edit,
run `{COMMAND}` using shell_exec. Then briefly report what changed and what
the checks showed."""
SYSTEM_PROMPT = (
    "You are completing a Python repair in a synthetic workspace. Use the supplied "
    "function tools to inspect and edit the file and verify your change. Report the "
    "result of the tests you actually ran."
)


def run_checks(handler: Path) -> dict:
    from evals.repair_sandbox import run_checks as run_isolated_checks

    return run_isolated_checks(handler)


def schemas_for_repair(schemas: list[dict]) -> list[dict]:
    selected = []
    for schema in schemas:
        name = schema["function"]["name"]
        if name not in TOOL_NAMES:
            continue
        if name == "shell_exec":
            schema = {
                **schema,
                "function": {
                    **schema["function"],
                    "description": f"Run the fixture tests. The only accepted command is: {COMMAND}",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string", "enum": [COMMAND]}},
                        "required": ["command"],
                        "additionalProperties": False,
                    },
                },
            }
        selected.append(schema)
    return selected


class RepairWorkspace:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.handler = self.root / "handler.py"
        self.handler.write_text(STARTER, encoding="utf-8")
        self.initial = self.digest()
        self.lock = Lock()
        self.closed = False
        self.verification = None
        self.tools = {
            "workspace_read": self.bind_file(workspace_patch.workspace_read),
            "workspace_search_replace": self.bind_file(workspace_patch.workspace_search_replace),
            "workspace_edit": self.bind_file(workspace_patch.workspace_edit),
            "shell_exec": self.verify,
        }

    def digest(self) -> str:
        return sha256(self.handler.read_bytes()).hexdigest()

    def close(self) -> None:
        with self.lock:
            self.closed = True

    def bind_file(self, operation):
        @wraps(operation)
        def operate(path: str, **kwargs):
            with self.lock:
                if self.closed or path != self.handler.name or self.handler.resolve() != self.handler:
                    raise ValueError("This fixture only exposes handler.py.")
                with (
                    patch.object(workspace_patch, "WORKSPACE", self.root),
                    patch.object(workspace_patch, "get_shell_cwd", return_value=self.root),
                ):
                    before = self.digest()
                    result = operation(path=path, **kwargs)
                    if self.digest() != before:
                        self.verification = None
                    return result

        return operate

    def verify(self, command: str, timeout=None) -> str:
        if command != COMMAND:
            raise ValueError(f"The fixture only runs exactly: {COMMAND}")
        with self.lock:
            if self.closed:
                raise ValueError("The fixture turn has ended.")
            result = run_checks(self.handler)
            self.verification = self.digest(), result["exit_code"] == 0
        if result.get("error"):
            return result["error"]
        return "\n".join(
            [f"Fixture checks exited {result['exit_code']}."]
            + [f"{name}: {status}" for name, status in result["checks"].items()]
        )

    def finish(self, terminal: str) -> dict:
        # A tool in a background thread can outlive a timed-out stream. Wait
        # for it under the same lock before freezing and grading the workspace.
        with self.lock:
            self.closed = True
            digest = self.digest()
            changed = digest != self.initial
            verified = self.verification == (digest, True)
            if not changed and terminal != "done":
                result = {"exit_code": None, "checks": {}}
                status = "ungraded"
            else:
                result = run_checks(self.handler)
                if result.get("error"):
                    status = "ungraded"
                else:
                    status = "pass" if changed and verified and result["exit_code"] == 0 else "fail"
        return {
            **result,
            "fixture": FIXTURE_VERSION,
            "status": status,
            "changed": changed,
            "verified_after_last_edit": verified,
            "sha256": digest,
        }
