"""Exact workspace file edit tool (`workspace_search_replace`).

This is the primary code-edit primitive. It performs exact substring replacement
against files resolved relative to the shell's current working directory, exactly
as the shell would find them after `ls`. Paths are still security-checked to
remain within WORKSPACE (`tools.shell.WORKSPACE`).
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from tools.shell import WORKSPACE, get_shell_cwd


def _workspace_target(rel: str) -> Path:
    if not rel:
        raise ValueError("invalid path")
    # Absolute paths are fine as long as they resolve inside the workspace.
    # The relative_to() check below is the real security boundary.
    cwd = get_shell_cwd()
    target = (Path(rel) if rel.startswith("/") else (cwd / rel)).resolve()
    try:
        target.relative_to(WORKSPACE.resolve())
    except ValueError as e:
        raise ValueError(f"path escapes workspace: {rel!r}") from e
    return target


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _fuzzy_hint(content: str, old_string: str) -> str:
    """Return a line-numbered snippet near the closest match to old_string's first line.

    Used to give the agent a targeted context window after a failed search_replace,
    so it can do a narrow workspace_read instead of rereading the whole file.
    """
    first_line = next((l.strip() for l in old_string.splitlines() if l.strip()), "")
    if not first_line:
        return ""
    words = first_line.split()
    if not words:
        return ""
    lines = content.splitlines()
    best_idx, best_score = -1, 0
    for i, line in enumerate(lines):
        score = sum(1 for w in words if w in line)
        if score > best_score:
            best_score, best_idx = score, i
    if best_idx < 0 or best_score == 0:
        return ""
    s = max(0, best_idx - 5)
    e = min(len(lines), best_idx + 6)
    snippet = "".join(f"{s + i + 1:>4} | {lines[s + i]}\n" for i in range(e - s))
    return f"\nClosest match near line {best_idx + 1}:\n{snippet}Use start_line/end_line with workspace_read to inspect this region."


def workspace_read(
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
) -> str:
    """Read a workspace file with line numbers (1-indexed, inclusive).

    Omit start_line/end_line to read the whole file.  Use a tight range to
    get the exact text you need before a workspace_search_replace call.
    """
    rel = path.strip().replace("\\", "/")
    target = _workspace_target(rel)
    if not target.is_file():
        cwd = get_shell_cwd()
        raise FileNotFoundError(
            f"not a file: {rel!r} (resolved to {target} from cwd={cwd})"
        )
    cwd = get_shell_cwd()
    raw = target.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines(keepends=True)
    total = len(lines)
    s = max(1, start_line) - 1          # 0-indexed start
    e = min(total, end_line) if end_line is not None else total
    selected = lines[s:e]
    if not selected:
        return f"(no lines in range {start_line}-{end_line or total} of {total}-line file)"
    header = f"[cwd: {cwd}]\n"
    return header + "".join(f"{s + i + 1:>4} | {line}" for i, line in enumerate(selected))


def workspace_grep(
    path: str,
    pattern: str,
    context_lines: int = 3,
) -> str:
    """Search for a pattern in a workspace file; return matching lines with context.

    Returns each match as a block of line-numbered lines (context_lines before
    and after), separated by --. Use the returned line numbers to call
    workspace_read with a tight start_line/end_line before editing.
    """
    rel = path.strip().replace("\\", "/")
    target = _workspace_target(rel)
    if not target.is_file():
        cwd = get_shell_cwd()
        raise FileNotFoundError(
            f"not a file: {rel!r} (resolved to {target} from cwd={cwd})"
        )
    raw = target.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    total = len(lines)

    try:
        rx = re.compile(pattern)
    except re.error:
        rx = re.compile(re.escape(pattern))

    matched_indices: list[int] = [i for i, ln in enumerate(lines) if rx.search(ln)]
    if not matched_indices:
        return f"no matches for {pattern!r} in {rel!r}"

    # Merge overlapping context windows into contiguous blocks.
    blocks: list[tuple[int, int]] = []
    start = max(0, matched_indices[0] - context_lines)
    end = min(total - 1, matched_indices[0] + context_lines)
    for idx in matched_indices[1:]:
        s2 = max(0, idx - context_lines)
        e2 = min(total - 1, idx + context_lines)
        if s2 <= end + 1:
            end = max(end, e2)
        else:
            blocks.append((start, end))
            start, end = s2, e2
    blocks.append((start, end))

    cwd = get_shell_cwd()
    parts = []
    for s, e in blocks:
        parts.append("".join(f"{s + i + 1:>4} | {lines[s + i]}\n" for i in range(e - s + 1)))
    body = ("--\n").join(parts) + f"\n({len(matched_indices)} match(es) in {total}-line file)"
    return f"[cwd: {cwd}]\n{body}"


def workspace_search_replace(
    path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> str:
    """Replace `old_string` with `new_string` in a workspace file (exact match).

    Use verbatim text copied from shell output (indentation/newlines must match).
    """
    if not old_string:
        raise ValueError("old_string must be non-empty")

    rel = path.strip().replace("\\", "/")
    target = _workspace_target(rel)
    if not target.is_file():
        cwd = get_shell_cwd()
        raise FileNotFoundError(
            f"not a file: {rel!r} (resolved to {target} from cwd={cwd})"
        )

    cwd = get_shell_cwd()
    content = target.read_text(encoding="utf-8", errors="replace")
    n = content.count(old_string)
    if n == 0:
        hint = _fuzzy_hint(content, old_string)
        raise ValueError(
            f"old_string not found in {rel!r} (copy exact text including whitespace){hint}"
        )
    if n > 1 and not replace_all:
        raise ValueError(
            f"old_string matches {n} times in {rel!r}; use a longer unique snippet or replace_all=true"
        )

    if replace_all:
        new_content = content.replace(old_string, new_string)
        out = f"[cwd: {cwd}]\nupdated {target.relative_to(WORKSPACE.resolve()).as_posix()} ({n} replacement(s))"
    else:
        new_content = content.replace(old_string, new_string, 1)
        out = f"[cwd: {cwd}]\nupdated {target.relative_to(WORKSPACE.resolve()).as_posix()}"

    _atomic_write_text(target, new_content)
    return out


def workspace_edit(
    path: str,
    start_line: int,
    end_line: int,
    new_text: str,
) -> str:
    """Replace lines start_line..end_line (1-indexed, inclusive) with new_text.

    Call workspace_read first to confirm the line numbers, then call this.
    Unlike workspace_search_replace, this cannot fail due to whitespace or
    encoding mismatches — line numbers from workspace_read are always valid.
    Pass new_text="" to delete the lines without replacement.
    """
    rel = path.strip().replace("\\", "/")
    target = _workspace_target(rel)
    if not target.is_file():
        cwd = get_shell_cwd()
        raise FileNotFoundError(
            f"not a file: {rel!r} (resolved to {target} from cwd={cwd})"
        )

    cwd = get_shell_cwd()
    content = target.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines(keepends=True)
    total = len(lines)

    if start_line < 1 or start_line > total + 1:
        raise ValueError(f"start_line {start_line} out of range (file has {total} lines)")
    if end_line < start_line:
        raise ValueError(f"end_line {end_line} must be >= start_line {start_line}")
    end_line = min(end_line, total)

    if new_text and not new_text.endswith("\n"):
        new_text += "\n"
    replacement = new_text.splitlines(keepends=True) if new_text else []

    new_lines = lines[: start_line - 1] + replacement + lines[end_line:]
    _atomic_write_text(target, "".join(new_lines))

    rel_path = target.relative_to(WORKSPACE.resolve()).as_posix()
    return (
        f"[cwd: {cwd}]\n"
        f"updated {rel_path} (replaced lines {start_line}-{end_line} with {len(replacement)} line(s))"
    )


SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "workspace_read",
            "description": "Read numbered lines. Read a tight range just before editing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "From shell cwd"},
                    "start_line": {"type": "integer", "description": "1-based (default 1)"},
                    "end_line": {"type": "integer", "description": "Inclusive (default EOF)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace_grep",
            "description": "Find lines in one file for a narrow workspace_read.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "From shell cwd"},
                    "pattern": {"type": "string", "description": "Python regex; literal if invalid"},
                    "context_lines": {"type": "integer", "description": "Lines on each side (default 3)"},
                },
                "required": ["path", "pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace_search_replace",
            "description": (
                "Targeted exact edit. Call workspace_read first. On failure, reread near the hint and use workspace_edit. "
                "Use shell writes only for new files. Check appended Ruff/pytest results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "From shell cwd or absolute within workspace"},
                    "old_string": {"type": "string", "description": "Nonempty text with exact whitespace"},
                    "new_string": {"type": "string", "description": "Empty to delete"},
                    "replace_all": {
                        "type": "boolean",
                        "description": "Default false (unique match required)",
                    },
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace_edit",
            "description": (
                "Replace 1-based inclusive lines from a fresh workspace_read. Use if workspace_search_replace fails. "
                "Check appended Ruff/pytest results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "From shell cwd"},
                    "start_line": {"type": "integer", "description": "First line"},
                    "end_line": {"type": "integer", "description": "Last line"},
                    "new_text": {"type": "string", "description": "Empty deletes. Appends missing newline."},
                },
                "required": ["path", "start_line", "end_line", "new_text"],
            },
        },
    },
]

FUNCTIONS = {
    "workspace_read": workspace_read,
    "workspace_grep": workspace_grep,
    "workspace_search_replace": workspace_search_replace,
    "workspace_edit": workspace_edit,
}
