"""Run the synthetic repair checker in a disposable macOS Seatbelt sandbox."""

import json
import os
from pathlib import Path
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import time

from .repair_fixture import CHECK_NAMES


_SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_CHECKER = Path(__file__).with_name("repair_fixture.py")
_SOURCE_LIMIT = 64 * 1024
_OUTPUT_LIMIT = 32 * 1024
_WALL_SECONDS = 6

# dyld needs to open the root directory. The checker opens /dev/null to
# discard normal Python prints from the handler. No regular file is writable.
_PROFILE = """\
(version 1)
(deny default (with no-report))
(deny network* (with no-report))
(deny process-fork (with no-report))
(allow process-exec (literal (param "PYTHON")))
(allow file-read* (literal (param "PYTHON") (param "ROOT"))
                  (literal (param "CHECKER") (param "HANDLER"))
                  (subpath (param "STDLIB")))
(deny file-read* (subpath (param "SITE_PACKAGES")) (with no-report))
(allow file-read-data (literal "/"))
(allow file-read* file-write-data (literal "/dev/null"))
"""

_BOOTSTRAP = """\
import resource
import runpy
import sys

resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _command(root: Path) -> list[str]:
    prefix = Path(sys.base_prefix).resolve(strict=True)
    python = Path(sys._base_executable).resolve(strict=True)
    stdlib = (prefix / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}").resolve(strict=True)
    profile = _PROFILE
    params = {
        "ROOT": root,
        "CHECKER": root / "repair_fixture.py",
        "HANDLER": root / "handler.py",
        "STDLIB": stdlib,
        "SITE_PACKAGES": stdlib / "site-packages",
    }
    if prefix.parent.parent.name == "Python.framework":
        # Homebrew's bin/python launcher re-execs this Mach-O executable.
        python = (prefix / "Resources/Python.app/Contents/MacOS/Python").resolve(strict=True)
        params["FRAMEWORK"] = (prefix / "Python").resolve(strict=True)
        profile += '(allow file-read* (literal (param "FRAMEWORK")))\n'
        if prefix.is_relative_to("/opt/homebrew/Cellar"):
            for name in ("ssl", "crypto"):
                param = name.upper()
                params[param] = Path(f"/opt/homebrew/opt/openssl@3/lib/lib{name}.3.dylib").resolve(strict=True)
                profile += f'(allow file-read* (literal (param "{param}")))\n'
    if not python.is_relative_to(prefix) or not stdlib.is_relative_to(prefix):
        raise ValueError("Unexpected Python installation layout.")
    params["PYTHON"] = python
    command = [_SANDBOX_EXEC, "-p", profile]
    for name, path in params.items():
        command.extend(("-D", f"{name}={path}"))
    return [*command, str(python), "-I", "-S", "-B", "-c", _BOOTSTRAP, "repair_fixture.py", "handler.py"]


def _read_handler(handler: Path) -> bytes:
    # Do not follow links or block on pipes when copying the model's source.
    fd = os.open(handler, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Expected a regular handler file with one link.")
        contents = source.read(_SOURCE_LIMIT + 1)
    if len(contents) > _SOURCE_LIMIT:
        raise ValueError("Handler exceeds the 64 KiB source limit.")
    return contents


def _collect(process, deadline):
    stdout = bytearray()
    remaining = _OUTPUT_LIMIT
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        selector.register(process.stderr, selectors.EVENT_READ)
        while selector.get_map():
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                raise TimeoutError
            for key, _ in selector.select(timeout):
                chunk = os.read(key.fd, min(8192, remaining + 1))
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError("Checker exceeded the 32 KiB output limit.")
                if key.fileobj is process.stdout:
                    stdout.extend(chunk)
    process.wait(timeout=max(0, deadline - time.monotonic()))
    return stdout


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate checker result keys.")
    return result


def _result(exit_code, stdout):
    if exit_code not in (0, 1):
        return {"exit_code": exit_code, "checks": {}, "error": "Sandbox or checker exited unexpectedly."}
    try:
        checks = json.loads(stdout, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        checks = None
    if (
        not isinstance(checks, dict)
        or checks.keys() != set(CHECK_NAMES)
        or any(value not in ("pass", "fail") for value in checks.values())
        or exit_code != int("fail" in checks.values())
    ):
        return {"exit_code": None, "checks": {}, "error": "Invalid checker result."}
    return {"exit_code": exit_code, "checks": checks}


def run_checks(handler: Path) -> dict:
    """Grade a caller-owned fixture file. Child output is never returned verbatim."""
    if sys.platform != "darwin" or not os.access(_SANDBOX_EXEC, os.X_OK):
        return {"exit_code": None, "checks": {}, "error": "macOS sandbox-exec is required."}
    try:
        contents = _read_handler(handler)
    except ValueError as exc:
        return {"exit_code": None, "checks": {}, "error": str(exc)}
    except OSError:
        return {"exit_code": None, "checks": {}, "error": "Could not read the handler snapshot."}

    try:
        with tempfile.TemporaryDirectory(prefix="agent-repair-", dir="/private/tmp") as directory:
            root = Path(directory).resolve(strict=True)
            for name, source in (("handler.py", contents), ("repair_fixture.py", _CHECKER.read_bytes())):
                target = root / name
                target.write_bytes(source)
                target.chmod(0o400)
            command = _command(root)
            root.chmod(0o500)
            try:
                deadline = time.monotonic() + _WALL_SECONDS
                with subprocess.Popen(
                    command,
                    cwd=root,
                    env={"HOME": str(root), "TMPDIR": str(root), "LC_ALL": "C", "TZ": "UTC0"},
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    close_fds=True,
                    start_new_session=True,
                ) as process:
                    try:
                        stdout = _collect(process, deadline)
                    finally:
                        if process.returncode is None:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                    return _result(process.returncode, stdout)
            finally:
                root.chmod(0o700)
    except (TimeoutError, subprocess.TimeoutExpired):
        return {"exit_code": None, "checks": {}, "error": "Checker exceeded the 6 second wall timeout."}
    except ValueError as exc:
        return {"exit_code": None, "checks": {}, "error": str(exc)}
    except OSError:
        return {"exit_code": None, "checks": {}, "error": "Could not launch the sandboxed checker."}
