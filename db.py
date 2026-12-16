"""SQLite-backed conversation history.

One row per turn. Each row stores:
- `content`: the user message text (used for session preview queries)
- `turn_messages`: the full message sequence added on this turn (user +
  intermediate assistant w/ tool_calls + tool results + final assistant)

`get_history()` expands `turn_messages` back into a flat message list for the
LLM; `get_display_history()` collapses the same data into user/assistant pairs
with tool steps synthesized from tool_calls/tool messages for the UI.
"""
import json
import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "history.db"


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id     TEXT    NOT NULL,
                role           TEXT    NOT NULL,
                content        TEXT    NOT NULL,
                turn_messages  TEXT    DEFAULT NULL,
                ts             INTEGER DEFAULT (unixepoch())
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS session_titles (
                session_id  TEXT    PRIMARY KEY,
                title       TEXT    NOT NULL,
                turn_count  INTEGER NOT NULL DEFAULT 0,
                ts          INTEGER DEFAULT (unixepoch())
            )
        """)
        # Startup cleanup: remove any pending turns left over from a server crash/restart.
        # These rows have turn_messages=NULL and would otherwise corrupt LLM context.
        c.execute("DELETE FROM messages WHERE turn_messages IS NULL")
        c.commit()


def create_pending_turn(session_id: str, user_message: str) -> int:
    """Insert a user message immediately to ensure durability before the turn begins."""
    with _conn() as c:
        return _insert_pending_turn(c, session_id, user_message)


def _insert_pending_turn(c: sqlite3.Connection, session_id: str, user_message: str) -> int:
    cur = c.execute(
        "INSERT INTO messages (session_id, role, content, turn_messages) VALUES (?, ?, ?, ?)",
        (session_id, "user", user_message, None),
    )
    return cur.lastrowid


def delete_pending_turn(row_id: int) -> None:
    """Remove a pending turn that was never completed."""
    with _conn() as c:
        c.execute("DELETE FROM messages WHERE id = ?", (row_id,))


def append_turn(session_id: str, user_message: str, turn_messages: list[dict]) -> int:
    """Store a complete turn as a single row. Returns the inserted row ID.

    turn_messages is the full slice starting from the user message through to
    the final assistant reply, including all intermediate tool-call and
    tool-result messages. get_history() expands this back into the full
    sequence when building LLM context; get_display_history() collapses it
    into UI-shaped user/assistant pairs.

    The row ID is returned so callers can later `update_turn_messages()` the
    same row — this is how post-turn summarization patches the stored form
    after the response has already been delivered to the user (DESIGN §6.5).
    """
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO messages (session_id, role, content, turn_messages) VALUES (?, ?, ?, ?)",
            (session_id, "user", user_message, json.dumps(turn_messages)),
        )
        return cur.lastrowid


def update_turn_messages(row_id: int, turn_messages: list[dict]) -> bool:
    """Overwrite the stored `turn_messages` blob for a single row.

    Return whether the row was updated.

    Used by the post-turn summary finalizer in main.py: after a turn completes
    with unfinished summary tasks, the finalizer awaits them, patches the
    in-memory `turn_messages` in place, then calls this to make the change
    durable.
    """
    with _conn() as c:
        cur = c.execute(
            "UPDATE messages SET turn_messages = ? WHERE id = ?",
            (json.dumps(turn_messages), row_id),
        )
        return cur.rowcount == 1


def get_recoverable_turn_id(session_id: str) -> int | None:
    """Return the latest turn's ID if it has a marked failure and saved tool replies."""
    with _conn() as c:
        return _latest_recoverable_turn_id(c, session_id)


def _latest_saved_turn(c: sqlite3.Connection, session_id: str) -> tuple[int, list] | None:
    row = c.execute(
        "SELECT id, turn_messages FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 1",
        (session_id,),
    ).fetchone()
    if row is None or not isinstance(row["turn_messages"], str):
        return None
    try:
        turn = json.loads(row["turn_messages"])
    except (ValueError, RecursionError):
        return None
    return (row["id"], turn) if isinstance(turn, list) else None


def _can_recover_turn(turn: list) -> bool:
    match turn:
        case [
            {"role": "user", "content": str() | list()},
            *steps,
            {"role": "assistant", "content": str() as content, "_failed": True} as final,
        ]:
            return (
                final["_failed"] is True and bool(content.strip()) and final.get("tool_calls") in (None, [])
                and bool(steps) and _complete_tool_exchanges(steps)
            )
        case _:
            return False


def can_review_turn(turn: list) -> bool:
    match turn:
        case [
            {"role": "user", "content": str() | list()} as user,
            *steps,
            {"role": "assistant", "content": str() as content} as final,
        ]:
            content = content.strip()
            return (
                bool(content) and not content.startswith("**Error:**")
                and not content.endswith("**Stopped by user.**")
                and not final.get("_failed") and final.get("tool_calls") in (None, [])
                and not user.get("_saved_work_action")
                and user["content"] != "Finish from saved tool results"
                and _complete_tool_exchanges(steps)
            )
        case _:
            return False


def _complete_tool_exchanges(steps: list) -> bool:
    pending_call_ids: set[str] = set()
    for step in steps:
        match step:
            case {"role": "assistant", "tool_calls": [_, *_] as calls} if not pending_call_ids:
                for call in calls:
                    match call:
                        case {
                            "id": str() as call_id,
                            "type": "function",
                            "function": {"name": str() as name, "arguments": str()},
                        } if call_id and name and call_id not in pending_call_ids:
                            pending_call_ids.add(call_id)
                        case _:
                            return False
            case {
                "role": "tool", "content": str(), "tool_call_id": str() as call_id,
            } if call_id in pending_call_ids:
                pending_call_ids.remove(call_id)
            case _:
                return False
    return not pending_call_ids


def _latest_recoverable_turn_id(c: sqlite3.Connection, session_id: str) -> int | None:
    latest = _latest_saved_turn(c, session_id)
    return latest[0] if latest is not None and _can_recover_turn(latest[1]) else None


def get_saved_turn_actions(session_id: str) -> dict[str, int]:
    with _conn() as c:
        latest = _latest_saved_turn(c, session_id)
    if latest is not None:
        row_id, turn = latest
        if _can_recover_turn(turn):
            return {"recoverable_turn_id": row_id}
        if can_review_turn(turn):
            return {"reviewable_turn_id": row_id}
    return {}


def reserve_recovery_turn(
    session_id: str, failed_turn_id: int, user_message: str,
) -> tuple[int, list[dict]] | None:
    return _reserve_saved_turn(session_id, failed_turn_id, user_message, _can_recover_turn)


def reserve_review_turn(session_id: str, turn_id: int, user_message: str) -> tuple[int, list[dict]] | None:
    return _reserve_saved_turn(session_id, turn_id, user_message, can_review_turn)


def _reserve_saved_turn(
    session_id: str, turn_id: int, user_message: str, eligible: Callable[[list], bool],
) -> tuple[int, list[dict]] | None:
    """Reserve against the latest saved turn and return the pre-insert history."""
    with _conn() as c:
        c.execute("BEGIN IMMEDIATE")
        latest = _latest_saved_turn(c, session_id)
        if latest is None or latest[0] != turn_id or not eligible(latest[1]):
            return None

        history = _read_history(c, session_id)
        pending_id = _insert_pending_turn(c, session_id, user_message)
        return pending_id, history


def get_history(session_id: str) -> list[dict]:
    """Flat message list for LLM context, concatenated across all turns."""
    with _conn() as c:
        return _read_history(c, session_id)


def _read_history(c: sqlite3.Connection, session_id: str) -> list[dict]:
    rows = c.execute(
        "SELECT id, role, content, turn_messages FROM messages WHERE session_id = ? ORDER BY id",
        (session_id,),
    ).fetchall()
    result: list[dict] = []
    for r in rows:
        tm_raw = r["turn_messages"]
        if tm_raw:
            try:
                result.extend(json.loads(tm_raw))
                continue
            except Exception:
                logging.warning(f"Corrupted turn_messages blob in session {session_id} row {r['id']}")
                continue
        
        # Pending turns (turn_messages is NULL) are included as a single user message
        # This ensures the LLM sees the most recent input even if the turn is incomplete.
        result.append({"role": r["role"], "content": r["content"]})
    return result


def get_display_history(session_id: str) -> list[dict]:
    """Return conversation history in a display-friendly format for the frontend.

    Collapses the full message sequence (user, intermediate assistant with tool_calls,
    tool results, final assistant) into paired user/assistant messages where tool
    call/result pairs are attached as `steps` on the assistant message.

    The LLM always receives the full sequence via get_history(); this function is
    only for rendering the conversation in the UI.
    """
    messages = get_history(session_id)
    result: list[dict] = []
    pending_tcs: dict = {}   # tool_call_id → tool_call dict
    pending_steps: list = [] # accumulated steps for the current assistant turn
    current_user: dict | None = None

    for msg in messages:
        role = msg.get("role")

        if role == "user":
            content = msg["content"]
            display_files = msg.get("_display_files", [])
            if isinstance(content, list):
                # Multimodal turn — extract only the user's typed message text;
                # file contents were injected as "[File: name]\n..." prefixed parts
                # and are represented by display_files chips instead.
                text_parts = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        text = part["text"]
                        if not text.startswith("[File: "):
                            text_parts.append(text)
                content = " ".join(text_parts)
            current_user: dict = {"role": "user", "content": content}
            if display_files:
                current_user["attachments"] = display_files
            pending_tcs = {}
            pending_steps = []

        elif role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                pending_tcs[tc["id"]] = tc

        elif role == "tool":
            tc = pending_tcs.get(msg.get("tool_call_id", ""))
            args: dict = {}
            if tc:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except Exception:
                    pass
            pending_steps.append({
                "type": "tool_call",
                "name": msg.get("name") or (tc["function"]["name"] if tc else "tool"),
                "args": args,
            })
            pending_steps.append({
                "type": "tool_result",
                "name": msg.get("name", "tool"),
                "result": msg.get("content", ""),
            })

        elif role == "assistant":
            if current_user is not None:
                result.append(current_user)
                current_user = None
            entry: dict = {"role": "assistant", "content": msg.get("content") or ""}
            if pending_steps:
                entry["steps"] = list(pending_steps)
                pending_steps = []
            result.append(entry)

    if current_user is not None:
        result.append(current_user)

    return result


def clear(session_id: str) -> None:
    with _conn() as c:
        c.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        c.execute("DELETE FROM session_titles WHERE session_id = ?", (session_id,))


def get_turn_count(session_id: str) -> int:
    with _conn() as c:
        row = c.execute(
            "SELECT COUNT(*) as n FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    return row["n"] if row else 0


def get_session_title(session_id: str) -> dict | None:
    with _conn() as c:
        row = c.execute(
            "SELECT title, turn_count FROM session_titles WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    return {"title": row["title"], "turn_count": row["turn_count"]} if row else None


def set_session_title(session_id: str, title: str, turn_count: int) -> None:
    with _conn() as c:
        c.execute(
            """INSERT INTO session_titles (session_id, title, turn_count)
               VALUES (?, ?, ?)
               ON CONFLICT(session_id) DO UPDATE
               SET title=excluded.title, turn_count=excluded.turn_count, ts=unixepoch()""",
            (session_id, title, turn_count),
        )


def get_sessions() -> list[dict]:
    with _conn() as c:
        rows = c.execute("""
            SELECT
                m.session_id,
                COUNT(*) as count,
                MAX(m.ts) as last_ts,
                (SELECT content FROM messages m2
                 WHERE m2.session_id = m.session_id AND m2.role = 'user'
                 ORDER BY id DESC LIMIT 1) as preview,
                st.title
            FROM messages m
            LEFT JOIN session_titles st ON st.session_id = m.session_id
            GROUP BY m.session_id
            ORDER BY last_ts DESC
        """).fetchall()
    return [
        {
            "session_id": r["session_id"],
            "count":      r["count"],
            "last_ts":    r["last_ts"],
            "preview":    (r["preview"] or "")[:72],
            "title":      r["title"],
        }
        for r in rows
    ]
