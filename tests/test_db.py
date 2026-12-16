"""SQLite roundtrip + display-history collapse tests.

All tests use the `tmp_db` fixture so nothing touches data/history.db.
"""
from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

import db


def _sample_turn(user="hi"):
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "tc_1", "type": "function",
             "function": {"name": "recall", "arguments": '{"query":"x"}'}},
        ]},
        {"role": "tool", "name": "recall", "tool_call_id": "tc_1", "content": "result A"},
        {"role": "assistant", "content": "Final answer."},
    ]


def test_append_turn_round_trip(tmp_db):
    sid = "s1"
    turn = _sample_turn()
    db.append_turn(sid, "hi", turn)
    got = db.get_history(sid)
    assert got == turn, f"round-trip mismatch:\n  want={turn}\n  got={got}"


def test_update_turn_messages_reports_whether_row_exists(tmp_db):
    row_id = db.create_pending_turn("s1", "hi")
    turn = _sample_turn()

    assert db.update_turn_messages(row_id, turn) is True
    assert db.get_history("s1") == turn
    db.clear("s1")
    assert db.update_turn_messages(row_id, turn) is False


def test_multiple_turns_concatenate(tmp_db):
    sid = "s2"
    db.append_turn(sid, "one", _sample_turn("one"))
    db.append_turn(sid, "two", _sample_turn("two"))
    got = db.get_history(sid)
    # 4 messages per turn × 2 turns = 8
    assert len(got) == 8
    assert got[0]["content"] == "one"
    assert got[4]["content"] == "two"


def _failed_tool_turn():
    turn = _sample_turn()
    turn[-1] = {"role": "assistant", "content": "Interrupted.", "_failed": True}
    return turn


def test_recoverable_turn_is_latest_for_requested_session(tmp_db):
    db.append_turn("s1", "hi", _failed_tool_turn())
    row_id = db.append_turn("s1", "hi", _failed_tool_turn())
    db.create_pending_turn("s2", "working")

    assert db.get_recoverable_turn_id("s1") == row_id
    assert db.get_recoverable_turn_id("s2") is None
    assert db.get_recoverable_turn_id("missing") is None


def test_pending_turn_blocks_recovery_until_it_is_removed(tmp_db):
    row_id = db.append_turn("s1", "hi", _failed_tool_turn())
    pending_id = db.create_pending_turn("s1", "next")

    assert db.get_recoverable_turn_id("s1") is None
    db.delete_pending_turn(pending_id)
    assert db.get_recoverable_turn_id("s1") == row_id


@pytest.mark.parametrize("newer_turn", [
    _sample_turn(),
    [*_sample_turn()[:-1], {"role": "assistant", "content": "**Error:** Interrupted."}],
    [_failed_tool_turn()[0], _failed_tool_turn()[-1]],
    [*_failed_tool_turn()[:2], _failed_tool_turn()[-1]],
    [*_failed_tool_turn()[:2], {"role": "tool"}, _failed_tool_turn()[-1]],
    [_failed_tool_turn()[0], *_failed_tool_turn()[2:]],
    [_failed_tool_turn()[0], {"role": "assistant", "tool_calls": [None]}, *_failed_tool_turn()[2:]],
    [*_failed_tool_turn()[:-1], {**_failed_tool_turn()[-1], "_failed": 1}],
    [*_failed_tool_turn()[:-1], {**_failed_tool_turn()[-1], "content": " "}],
    [*_failed_tool_turn(), {"role": "user", "content": "next"}],
], ids=[
    "success", "legacy-error", "no-tool-reply", "tool-call-only", "malformed-tool-reply",
    "orphan-tool-reply", "malformed-tool-call", "numeric-marker", "invisible-failure",
    "failure-is-not-final",
])
def test_newer_ineligible_turn_blocks_recovery(tmp_db, newer_turn):
    db.append_turn("s1", "hi", _failed_tool_turn())
    latest_id = db.append_turn("s1", "next", newer_turn)

    assert db.get_recoverable_turn_id("s1") is None
    assert db.reserve_recovery_turn("s1", latest_id, "recover") is None


@pytest.mark.parametrize("reply_ids, eligible", [
    (("tc_1", "tc_2"), True),
    (("tc_1",), False),
    (("tc_1", "unknown"), False),
    (("tc_1", "tc_1"), False),
], ids=["complete", "missing-reply", "unknown-call-id", "duplicate-reply"])
def test_recovery_requires_all_tool_calls_in_a_batch_to_have_matching_replies(
    tmp_db, reply_ids, eligible,
):
    user, tool_request, reply, footer = _failed_tool_turn()
    second_call = {**tool_request["tool_calls"][0], "id": "tc_2"}
    tool_request["tool_calls"].append(second_call)
    replies = [{**reply, "tool_call_id": call_id} for call_id in reply_ids]
    row_id = db.append_turn("s1", "hi", [user, tool_request, *replies, footer])

    assert db.get_recoverable_turn_id("s1") == (row_id if eligible else None)


def test_incomplete_later_batch_blocks_recovery(tmp_db):
    turn = _failed_tool_turn()
    later_call = {**turn[1]["tool_calls"][0], "id": "tc_2"}
    turn.insert(-1, {"role": "assistant", "content": None, "tool_calls": [later_call]})
    row_id = db.append_turn("s1", "hi", turn)

    assert db.get_recoverable_turn_id("s1") is None
    assert db.reserve_recovery_turn("s1", row_id, "recover") is None


@pytest.mark.parametrize("blob", [
    "{",
    '{"role":"assistant","_failed":true}',
    json.dumps([*_failed_tool_turn()[:-1], None, _failed_tool_turn()[-1]]),
], ids=["invalid-json", "not-a-turn-list", "not-a-message"])
def test_corrupt_latest_row_blocks_recovery(tmp_db, blob):
    db.append_turn("s1", "hi", _failed_tool_turn())
    row_id = db.create_pending_turn("s1", "next")
    with sqlite3.connect(tmp_db) as conn:
        conn.execute("UPDATE messages SET turn_messages = ? WHERE id = ?", (blob, row_id))

    assert db.get_recoverable_turn_id("s1") is None
    assert db.reserve_recovery_turn("s1", row_id, "recover") is None


def test_reserve_recovery_turn_returns_history_before_pending_insert(tmp_db):
    earlier_turn = _sample_turn("earlier")
    failed_turn = _failed_tool_turn()
    db.append_turn("s1", "earlier", earlier_turn)
    failed_id = db.append_turn("s1", "hi", failed_turn)
    db.append_turn("s2", "other", _sample_turn("other"))

    pending_id, history = db.reserve_recovery_turn("s1", failed_id, "recover")

    assert history == earlier_turn + failed_turn
    assert db.get_history("s1") == earlier_turn + failed_turn + [
        {"role": "user", "content": "recover"},
    ]
    assert db.reserve_recovery_turn("s1", pending_id, "retry") is None
    assert db.reserve_recovery_turn("s1", failed_id, "retry") is None
    db.delete_pending_turn(pending_id)
    assert db.get_recoverable_turn_id("s1") == failed_id


def test_reserve_recovery_turn_rejects_stale_or_foreign_ids(tmp_db):
    stale_id = db.append_turn("s1", "hi", _failed_tool_turn())
    latest_id = db.append_turn("s1", "hi", _failed_tool_turn())
    foreign_id = db.append_turn("s2", "hi", _failed_tool_turn())

    assert db.reserve_recovery_turn("s1", stale_id, "recover") is None
    assert db.reserve_recovery_turn("s1", foreign_id, "recover") is None
    assert db.reserve_recovery_turn("missing", latest_id, "recover") is None
    assert db.get_recoverable_turn_id("s1") == latest_id
    assert db.get_turn_count("s1") == 2


def test_reserve_recovery_turn_allows_only_one_concurrent_request(tmp_db):
    failed_turn = _failed_tool_turn()
    failed_id = db.append_turn("s1", "hi", failed_turn)
    ready = Barrier(2)

    def reserve():
        ready.wait(timeout=5)
        return db.reserve_recovery_turn("s1", failed_id, "recover")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(reserve)
        second = pool.submit(reserve)
        reservations = [result for result in (first.result(), second.result()) if result is not None]

    [(pending_id, history)] = reservations
    assert history == failed_turn
    assert db.get_turn_count("s1") == 2
    db.delete_pending_turn(pending_id)
    assert db.get_recoverable_turn_id("s1") == failed_id


def test_display_history_collapses_tool_turn(tmp_db):
    sid = "s3"
    db.append_turn(sid, "hi", _sample_turn("hi"))
    disp = db.get_display_history(sid)
    assert len(disp) == 2
    assert disp[0] == {"role": "user", "content": "hi"}
    assert disp[1]["role"] == "assistant"
    assert disp[1]["content"] == "Final answer."
    step_types = [s["type"] for s in disp[1]["steps"]]
    assert step_types == ["tool_call", "tool_result"]
    assert disp[1]["steps"][0]["name"] == "recall"
    assert disp[1]["steps"][0]["args"] == {"query": "x"}
    assert disp[1]["steps"][1]["result"] == "result A"


def test_display_history_multi_tool_call_turn(tmp_db):
    """Two tool calls in a single turn should produce two step pairs."""
    sid = "s4"
    turn = [
        {"role": "user", "content": "dual"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function",
             "function": {"name": "recall", "arguments": '{"query":"1"}'}},
            {"id": "b", "type": "function",
             "function": {"name": "list_memories", "arguments": "{}"}},
        ]},
        {"role": "tool", "name": "recall", "tool_call_id": "a", "content": "r1"},
        {"role": "tool", "name": "list_memories", "tool_call_id": "b", "content": "r2"},
        {"role": "assistant", "content": "done"},
    ]
    db.append_turn(sid, "dual", turn)
    disp = db.get_display_history(sid)
    steps = disp[1]["steps"]
    types = [s["type"] for s in steps]
    assert types == ["tool_call", "tool_result", "tool_call", "tool_result"]
    assert steps[0]["name"] == "recall"
    assert steps[2]["name"] == "list_memories"


def test_sessions_preview_is_latest_user(tmp_db):
    sid = "s5"
    db.append_turn(sid, "older user line", _sample_turn("older user line"))
    db.append_turn(sid, "newest user preview text",
                   _sample_turn("newest user preview text"))
    rows = {s["session_id"]: s for s in db.get_sessions()}
    prev = rows[sid]["preview"]
    assert "newest" in prev
    assert "older" not in prev


def test_sessions_ordered_by_last_ts(tmp_db):
    db.append_turn("a", "first", _sample_turn("first"))
    db.append_turn("b", "second", _sample_turn("second"))
    sessions = db.get_sessions()
    # b was appended last so it should appear first (DESC by last_ts)
    assert sessions[0]["session_id"] == "b"


def test_clear_removes_session(tmp_db):
    sid = "s6"
    db.append_turn(sid, "hi", _sample_turn("hi"))
    assert db.get_history(sid)
    db.clear(sid)
    assert db.get_history(sid) == []


def test_legacy_append_function_removed():
    """`append()` was the legacy single-message insert; DESIGN §6.6 removed it."""
    assert not hasattr(db, "append"), "db.append() should be removed (legacy)"
