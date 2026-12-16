import asyncio
import datetime
import io
import inspect
import json
import logging
import os
import stat
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictBool
import agent
import config
import db
import telemetry
from summarizer import summarize_gemma
from tools import shell
from tools.memory import delete_memory
from tools.memory_pins import (
    MemoryNotFound,
    MemoryPinLimit,
    MemoryStoreUnavailable,
    list_saved_memories,
    set_memory_pinned,
)

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="asyncio.threads")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="google.genai")

logging.basicConfig(
    level=getattr(logging, os.environ.get("LOGLEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
# Suppress third-party noise; keep agent + tools logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    memory_warm_task: asyncio.Task | None = None
    if config.MEMORY_PREFETCH_ENABLED and config.MEMORY_WARM_ON_STARTUP:
        # Mem0 may import spaCy and inspect/create Qdrant collections on first
        # use. Warm it outside the request path so enabled ambient memory does
        # not make the first personal-assistant turn appear idle.
        from tools.memory import warm as warm_memory

        memory_warm_task = asyncio.create_task(
            asyncio.to_thread(warm_memory), name="memory-warm"
        )

        def _report_memory_warm(task: asyncio.Task) -> None:
            with suppress(asyncio.CancelledError):
                try:
                    task.result()
                except Exception:
                    log.warning("background memory warm-up failed", exc_info=True)

        memory_warm_task.add_done_callback(_report_memory_warm)
    tg_task: asyncio.Task | None = None
    if config.TELEGRAM_BOT_TOKEN:
        from telegram_transport import run_telegram_polling

        tg_task = asyncio.create_task(run_telegram_polling(), name="telegram-poll")
    yield
    if tg_task is not None:
        tg_task.cancel()
        with suppress(asyncio.CancelledError):
            await tg_task
    if memory_warm_task is not None and memory_warm_task.done():
        with suppress(Exception):
            memory_warm_task.result()


app = FastAPI(title="Agent", lifespan=lifespan)

# In-memory cache: session_id → history list
_cache: dict[str, list[dict]] = {}

# Keep refs to background summary-finalizer tasks alive until they complete;
# without this, Python may garbage-collect an in-flight fire-and-forget task.
_background_tasks: set[asyncio.Task] = set()




class _WebStreamEvents:
    """Replayable SSE frames for one active web turn."""

    def __init__(self):
        self.frames: list[str] = []
        self.changed = asyncio.Event()
        self.closed = False

    def publish(self, event: dict) -> None:
        # Freeze the frame before any post-turn summary updates its messages.
        self.frames.append(f"data: {json.dumps(event)}\n\n")
        self.changed.set()

    def close(self) -> None:
        self.closed = True
        self.changed.set()

    async def subscribe(self):
        cursor = 0
        try:
            yield "data: {\"type\":\"status\",\"stage\":\"started\"}\n\n"
            while True:
                if cursor < len(self.frames):
                    frame = self.frames[cursor]
                    cursor += 1
                    yield frame
                elif self.closed:
                    return
                else:
                    # Producer and readers share an event loop. No suspension occurs
                    # between checking the cursor, clearing the signal, and waiting.
                    self.changed.clear()
                    await self.changed.wait()
        except asyncio.CancelledError:
            # Disconnecting this reader leaves the producer and other readers running.
            return


class _StreamTurnState:
    """Server-owned lifecycle for a streaming turn."""

    def __init__(
        self,
        session_id: str,
        req_message: str,
        display_files: list[dict],
        pending_row_id: int,
        *,
        user_content: "str | list | None" = None,
        web_events: _WebStreamEvents | None = None,
        request_attachments: list["Attachment"] | None = None,
        from_saved_tools: bool = False,
        stronger: bool = False,
        review_answer: bool = False,
    ):
        self.session_id = session_id
        self.req_message = req_message
        self.display_files = display_files
        self.pending_row_id = pending_row_id
        self.user_content = user_content if user_content is not None else req_message
        self.request_attachments = request_attachments
        self.queue: asyncio.Queue[dict | None] = asyncio.Queue()
        self.web_events = web_events
        self.from_saved_tools = from_saved_tools
        self.stronger = stronger
        self.review_answer = review_answer
        self.turn_messages: list[dict] = []
        self.pending: list[tuple[dict, asyncio.Task]] = []
        self.full_response = ""
        self.nuke_summary: str | None = None
        self.abort_detail: str | None = None
        self.stream_error_detail: str | None = None
        self.error_turn_messages: list[dict] | None = None
        self.completed = False
        self.terminal_published = False
        self.was_cancelled = False
        self.stop_requested = False
        self.retained_on_stop = False
        self.tool_batches: list[dict[str, tuple[dict, dict | None]]] = []
        self.tool_batch_returned = False
        self.task: asyncio.Task | None = None

    def record_tool_event(self, event: dict) -> None:
        call_id = event.get("tool_call_id")
        if not call_id:
            return
        if event["type"] == "tool_call":
            # The agent announces every call in a batch before yielding any results.
            if not self.tool_batches or self.tool_batch_returned:
                self.tool_batches.append({})
                self.tool_batch_returned = False
            self.tool_batches[-1][call_id] = (event, None)
        elif self.tool_batches and call_id in self.tool_batches[-1]:
            batch = self.tool_batches[-1]
            call, _ = batch[call_id]
            batch[call_id] = (call, event)
            self.tool_batch_returned = True

    def publish(self, event: dict) -> None:
        if event["type"] in {"done", "error", "cancelled"}:
            self.terminal_published = True
        if self.web_events is None:
            self.queue.put_nowait(event)
        else:
            self.web_events.publish(event)


_active_stream_turns: dict[str, _StreamTurnState] = {}


def _synthetic_failed_turn_messages(
    user_content: "str | list",
    display_files: list[dict],
    partial_visible: str,
    error_detail: str,
) -> list[dict]:
    """Build a minimal turn for DB/cache when streaming stops with an error.

    Mirrors a normal ``turn_messages`` slice: user (with optional ``_display_files``)
    then assistant text combining any streamed visible prefix and a final error line.
    """
    user_msg: dict = {"role": "user", "content": user_content}
    if display_files:
        user_msg["_display_files"] = list(display_files)
    chunks: list[str] = []
    pv = (partial_visible or "").strip()
    if pv:
        chunks.append(pv)
    chunks.append(f"**Error:** {error_detail.strip()}")
    return [user_msg, {"role": "assistant", "content": "\n\n".join(chunks)}]


def _stopped_turn_messages(state: _StreamTurnState) -> list[dict]:
    user_msg: dict = {"role": "user", "content": state.user_content}
    messages = [user_msg]
    for batch in state.tool_batches:
        calls = []
        results = []
        for call_id, (call, result) in batch.items():
            if result is None or call["name"] == "nuke_chat":
                continue
            calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["args"])},
            })
            results.append({
                "role": "tool", "tool_call_id": call_id,
                "name": call["name"],
                "content": agent.stopped_tool_result_for_history(call["name"], result["result"]),
            })
        if calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": calls})
            messages.extend(results)

    partial = state.full_response.strip()
    if len(messages) == 1 and not partial:
        return []
    footer = f"{partial}\n\n**Stopped by user.**" if partial else "**Stopped by user.**"
    messages.append({"role": "assistant", "content": footer})
    _patch_display_files(messages, state.display_files)
    return messages


async def _persist_stream_turn(state: _StreamTurnState, recovery_done: dict | None = None) -> None:
    """Persist or reset history after producer completion (disconnect-safe)."""
    if state.from_saved_tools:
        action = "review" if state.review_answer else "recovery"
        if state.was_cancelled or state.abort_detail is not None or state.stream_error_detail is not None:
            recovery_done = None
        if recovery_done is not None and state.turn_messages:
            try:
                saved = db.update_turn_messages(state.pending_row_id, state.turn_messages)
            except Exception:
                log.exception("Could not persist %s for session %s", action, state.session_id)
            else:
                if saved:
                    _cache.pop(state.session_id, None)
                    state.publish(recovery_done)
                    return

        # Release the reservation so the saved answer or failure remains available.
        try:
            db.delete_pending_turn(state.pending_row_id)
        except Exception:
            log.exception("Could not release %s reservation %s", action, state.pending_row_id)
        if recovery_done is not None:
            detail = "Could not save the rechecked reply." if state.review_answer else "Could not save the recovered reply."
            state.publish({"type": "error", "detail": detail})
        return

    if state.was_cancelled and not state.terminal_published:
        stopped = _stopped_turn_messages(state) if state.stop_requested else []
        if not stopped:
            db.delete_pending_turn(state.pending_row_id)
            return

        try:
            state.retained_on_stop = db.update_turn_messages(state.pending_row_id, stopped)
        except Exception:
            log.exception("Could not persist stopped turn for session %s", state.session_id)
            db.delete_pending_turn(state.pending_row_id)
        if state.retained_on_stop and (history := _cache.get(state.session_id)) is not None:
            history.extend(stopped)
        return

    history = _get_history(state.session_id)

    if state.nuke_summary is not None:
        # Nuke explicitly clears session; we just need to make sure the pending row is gone.
        db.delete_pending_turn(state.pending_row_id)
        _apply_nuke(state.session_id, history, state.nuke_summary)
        return

    if state.turn_messages:
        history.extend(state.turn_messages)
        db.update_turn_messages(state.pending_row_id, state.turn_messages)
        _spawn_finalizer(state.pending, state.turn_messages, state.pending_row_id)
        _spawn_title_update(state.session_id, state.req_message)
        return

    err = (state.abort_detail or state.stream_error_detail or "").strip()
    if err:
        if state.error_turn_messages:
            synthetic = state.error_turn_messages
        else:
            synthetic = _synthetic_failed_turn_messages(
                state.user_content,
                state.display_files,
                state.full_response,
                err,
            )
        _patch_display_files(synthetic, state.display_files)
        footer = synthetic[-1]
        if footer.get("role") == "assistant" and not footer.get("tool_calls"):
            footer["_failed"] = True
            if state.stronger:
                footer["_stronger"] = True
        history.extend(synthetic)
        db.update_turn_messages(state.pending_row_id, synthetic)
        _spawn_title_update(state.session_id, state.req_message)
        return

    # No completion, no error — drop the pending row (should be rare).
    db.delete_pending_turn(state.pending_row_id)


async def _run_stream_turn(
    state: _StreamTurnState,
    user_content: "str | list",
    history: list[dict],
    *,
    output_channel: str = "default",
) -> None:
    """Run the agent, publish events, and persist on completion."""
    started = asyncio.get_running_loop().time()
    timing: dict = {
        "session_id": state.session_id,
        "first_event_ms": None,
        "first_provider_event_ms": None,
        "memory_ms": None,
        "first_visible_ms": None,
        "done_ms": None,
        "provider": None,
        "tool_count": 0,
    }

    def elapsed_ms() -> float:
        return round((asyncio.get_running_loop().time() - started) * 1000, 1)

    recovery_done: dict | None = None
    try:
        run_stream_sig = inspect.signature(agent.run_stream)
        kwargs = {"output_channel": output_channel} if "output_channel" in run_stream_sig.parameters else {}
        if state.from_saved_tools:
            kwargs["from_saved_tools"] = True
        if state.stronger:
            kwargs["stronger"] = True
        if state.review_answer:
            kwargs["review_answer"] = True
        async for event in agent.run_stream(user_content, history, session_id=state.session_id, **kwargs):
            event_type = event.get("type")
            if timing["first_event_ms"] is None:
                timing["first_event_ms"] = elapsed_ms()
            if event_type == "memory_prefetch" and timing["memory_ms"] is None:
                timing["memory_ms"] = elapsed_ms()
            if event_type in {"thinking_chars", "thinking_done", "text_chunk", "tool_call"} or (
                event_type == "status" and event.get("stage") == "reasoning"
            ):
                if timing["first_provider_event_ms"] is None:
                    timing["first_provider_event_ms"] = elapsed_ms()
            if event_type == "text_chunk" and timing["first_visible_ms"] is None:
                timing["first_visible_ms"] = elapsed_ms()
            if event_type == "tool_call":
                timing["tool_count"] += 1
            if event_type in {"tool_call", "tool_result"} and state.web_events is not None and not state.from_saved_tools:
                state.record_tool_event(event)
            if event_type == "done":
                timing["provider"] = event.get("provider")
                timing["done_ms"] = elapsed_ms()
            if event.get("type") == "text_chunk":
                state.full_response += event.get("text", "")
            elif event.get("type") == "done":
                state.turn_messages = event.get("turn_messages", [])
                state.pending = event.pop("pending_summaries", [])
                state.nuke_summary = _extract_nuke_summary(state.turn_messages)
                if state.nuke_summary is None:
                    _patch_display_files(state.turn_messages, state.display_files)
                if state.from_saved_tools:
                    if state.review_answer and state.turn_messages and state.turn_messages[0].get("role") == "user":
                        state.turn_messages = [
                            {**state.turn_messages[0], "_saved_work_action": True},
                            *state.turn_messages[1:],
                        ]
                    # Publish completion only after SQLite accepts the new reply.
                    recovery_done = event
                    continue
                if state.nuke_summary is None and db.can_review_turn(state.turn_messages):
                    event["reviewable_turn_id"] = state.pending_row_id
            elif event.get("type") == "error":
                state.stream_error_detail = str(event.get("detail") or "Unknown error")
                tms = event.pop("turn_messages", None)
                if isinstance(tms, list) and tms:
                    state.error_turn_messages = tms
            state.publish(event)
    except asyncio.CancelledError:
        state.was_cancelled = True
        raise
    except Exception as e:
        state.abort_detail = str(e)
        state.publish({"type": "error", "detail": str(e)})
    finally:
        with suppress(Exception):
            await _persist_stream_turn(state, recovery_done)
        if timing["done_ms"] is None:
            timing["done_ms"] = elapsed_ms()
        timing["total_ms"] = timing["done_ms"]
        telemetry.record(timing)
        state.completed = True
        if state.was_cancelled and not state.terminal_published:
            cancelled = {"type": "cancelled"}
            if state.retained_on_stop:
                cancelled["retained"] = True
            state.publish(cancelled)
        if state.web_events is None:
            state.queue.put_nowait(None)

def _get_history(session_id: str) -> list[dict]:
    if session_id not in _cache:
        _cache[session_id] = db.get_history(session_id)
    return _cache[session_id]


async def _finalize_summaries(
    pending: list[tuple[dict, asyncio.Task]],
    turn_messages: list[dict],
    row_id: int,
) -> None:
    """Drain pending summary tasks after a turn has already been returned to
    the user, then overwrite the stored row with the summarized content.

    The tool message dicts in `turn_messages` are the same objects referenced
    by `pending[*][0]` and by the session's in-memory history cache, so the
    patch here propagates to every view that still has them.
    """
    try:
        results = await asyncio.gather(
            *(t for _, t in pending), return_exceptions=True
        )
        for (msg_dict, _), summary in zip(pending, results):
            if isinstance(summary, str):
                msg_dict["content"] = summary
        db.update_turn_messages(row_id, turn_messages)
    except Exception:
        log.exception("post-turn summary finalization failed")


def _spawn_finalizer(pending, turn_messages, row_id) -> None:
    """Fire-and-forget wrapper — holds a strong ref so the task isn't GC'd."""
    if not pending:
        return
    task = asyncio.create_task(_finalize_summaries(pending, turn_messages, row_id))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


# ── Session titles ────────────────────────────────────────────────────────────

_TITLE_SYSTEM = (
    "You are a conversation titler. "
    "Reply with only a short title (4–6 words). No quotes, no punctuation at the end."
)
_TITLE_REVISION_EVERY = 10


def _recent_turns_text(session_id: str, n: int = 5) -> str:
    messages = db.get_display_history(session_id)
    parts = []
    for m in messages[-(n * 2):]:
        role = "User" if m["role"] == "user" else "Assistant"
        parts.append(f"{role}: {(m.get('content') or '')[:400]}")
    return "\n".join(parts)


def _write_title_to_debug_log(session_id: str, title: str, updated: bool) -> None:
    if not config.DEBUG_LOGGING:
        return
    log_path = Path("logs") / f"debug_{session_id}.log"
    log_path.parent.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    tag = "TITLE UPDATED" if updated else "TITLE"
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] [{tag}] {title}\n")
    except OSError:
        pass


async def _maybe_update_title(session_id: str, user_text: str) -> None:
    try:
        turn_count = db.get_turn_count(session_id)
        existing   = db.get_session_title(session_id)

        if existing is None:
            if turn_count > 1:
                recent = _recent_turns_text(session_id, n=5)
                prompt = f"Title this conversation based on the following exchange:\n{recent}"
            else:
                prompt = f"Title this conversation: {user_text[:400]}"
            title  = await asyncio.get_event_loop().run_in_executor(
                None, summarize_gemma, _TITLE_SYSTEM, prompt, 20
            )
            title = title.strip().strip("\"'").strip()
            db.set_session_title(session_id, title, turn_count)
            _write_title_to_debug_log(session_id, title, updated=False)

        elif turn_count % _TITLE_REVISION_EVERY == 0:
            recent = _recent_turns_text(session_id, n=5)
            prompt = (
                f'Current title: "{existing["title"]}"\n\n'
                f"Recent exchange:\n{recent}\n\n"
                f"Give an updated 4–6 word title. "
                f'If the topic has shifted significantly, use "OldTopic → NewTopic" format.'
            )
            title = await asyncio.get_event_loop().run_in_executor(
                None, summarize_gemma, _TITLE_SYSTEM, prompt, 20
            )
            title = title.strip().strip("\"'").strip()
            db.set_session_title(session_id, title, turn_count)
            _write_title_to_debug_log(session_id, title, updated=True)

    except Exception:
        log.exception("title generation failed for session %s", session_id)


def _spawn_title_update(session_id: str, user_text: str) -> None:
    task = asyncio.create_task(_maybe_update_title(session_id, user_text))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


# ── File upload ───────────────────────────────────────────────────────────────

_MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Extract text from an uploaded PDF (only MIME accepted server-side).

    Text files and images are handled entirely client-side; this endpoint
    exists solely for PDF extraction via pypdf (DESIGN §13).
    """
    data = await file.read()
    if len(data) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 5 MB limit")

    content_type = (file.content_type or "").split(";")[0].strip()
    if content_type != "application/pdf":
        raise HTTPException(
            status_code=415,
            detail=f"Only PDFs are processed server-side; got {content_type!r}",
        )

    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        # pypdf can produce lone surrogates from malformed/encoded PDFs; strip them
        text = text.encode("utf-8", errors="ignore").decode("utf-8")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"PDF text extraction failed: {e}")

    return {"filename": file.filename, "type": "text", "content": text}


# ── Request / response models ─────────────────────────────────────────────────

class Attachment(BaseModel):
    type:     Literal["text", "image", "workspace"]
    filename: str
    content:  str   # text, an image data URL, or empty for workspace files


class ChatRequest(BaseModel):
    message:     str
    session_id:  str             = "default"
    attachments: list[Attachment] = []
    stronger:    bool = False


class StreamCancelRequest(BaseModel):
    session_id: str


class RecoverChatRequest(BaseModel):
    session_id: str
    failed_turn_id: int


class ReviewChatRequest(BaseModel):
    session_id: str
    turn_id: int


class MemoryPinRequest(BaseModel):
    pinned: StrictBool


def _patch_display_files(turn_messages: list[dict], display_files: list[dict]) -> None:
    """Attach display-only file metadata to the user message in turn_messages.

    Stored as `_display_files` on the user message dict so db.get_display_history()
    can render chips without re-exposing raw file content. The field is stripped by
    agent._sanitize_message (whitelist-based) before it reaches the LLM.
    """
    if not display_files:
        return
    for msg in turn_messages:
        if msg.get("role") == "user":
            msg["_display_files"] = display_files
            return




def _extract_nuke_summary(turn_messages: list[dict]) -> str | None:
    if len(turn_messages) != 1:
        return None
    msg = turn_messages[0]
    if msg.get("role") != "assistant" or not msg.get("_nuke"):
        return None
    return (msg.get("content") or "").strip() or None




def _format_nuke_summary(summary: str) -> str:
    summary = summary.strip()
    return f"Chat reset via nuke. Summary:\n{summary}" if summary else "Chat reset via nuke."

def _apply_nuke(session_id: str, history: list[dict], summary: str) -> None:
    """Replace entire session history with one assistant summary message."""
    formatted = _format_nuke_summary(summary)
    clean_turn = [{"role": "assistant", "content": formatted}]
    db.clear(session_id)
    history.clear()
    history.extend(clean_turn)
    db.append_turn(session_id, formatted, clean_turn)

_WORKSPACE_FILE_MAX_BYTES = 64 * 1024
_WORKSPACE_ATTACHMENTS_MAX_BYTES = 128 * 1024


def _read_workspace_attachment(filename: str) -> bytes:
    path = Path(filename)
    if not path.parts or path.is_absolute() or ".." in path.parts or any(ord(char) < 32 for char in filename):
        raise HTTPException(422, "Use a file path relative to the workspace root.")
    try:
        root = shell.WORKSPACE.resolve()
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise HTTPException(422, "The file must be inside the workspace.")
        # Nonblocking open also avoids waiting on a pipe if a file is replaced
        # between resolution and opening. Only read regular files.
        fd = os.open(target, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as file:
            if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                raise HTTPException(422, f"Workspace path is not a regular file: {filename}")
            data = file.read(_WORKSPACE_FILE_MAX_BYTES + 1)
    except FileNotFoundError as error:
        raise HTTPException(422, f"Workspace file not found: {filename}") from error
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(422, f"Could not read workspace file: {filename}") from error
    if len(data) > _WORKSPACE_FILE_MAX_BYTES:
        raise HTTPException(422, f"Workspace file exceeds 64 KiB: {filename}")
    return data


def _build_user_content(message: str, attachments: list[Attachment]) -> "str | list":
    """Return a plain string when there are no attachments (backward-compat).

    With attachments, return a multimodal content list (OpenAI vision format):
    file context parts first, then the user's text message.
    """
    if not attachments:
        return message
    parts: list[dict] = []
    workspace_bytes = 0
    for att in attachments:
        if att.type == "text":
            parts.append({"type": "text", "text": f"[File: {att.filename}]\n{att.content}"})
        elif att.type == "image":
            parts.append({"type": "image_url", "image_url": {"url": att.content}})
        elif att.type == "workspace":
            data = _read_workspace_attachment(att.filename)
            workspace_bytes += len(data)
            if workspace_bytes > _WORKSPACE_ATTACHMENTS_MAX_BYTES:
                raise HTTPException(422, "Workspace attachments exceed 128 KiB in total.")
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as error:
                raise HTTPException(422, f"Workspace file must be UTF-8 text: {att.filename}") from error
            if "\x00" in text:
                raise HTTPException(422, f"Workspace file must be UTF-8 text: {att.filename}")
            parts.append({"type": "text", "text": f"[File: {att.filename}]\n{text}"})
    if message:
        parts.append({"type": "text", "text": message})
    return parts


async def _prepare_user_content(message: str, attachments: list[Attachment]) -> "str | list":
    if any(attachment.type == "workspace" for attachment in attachments):
        return await asyncio.to_thread(_build_user_content, message, attachments)
    return _build_user_content(message, attachments)


class ChatResponse(BaseModel):
    response:   str
    session_id: str
    provider:   str = ""


async def complete_chat_turn(
    message: str,
    session_id: str,
    *,
    attachments: list[Attachment] | None = None,
    output_channel: str = "default",
    stronger: bool = False,
) -> tuple[str, str]:
    """Run one non-streaming agent turn: same persistence rules as ``POST /chat``.

    Returns ``(assistant_visible_text, provider_name)``. Mutates ``_cache`` / SQLite.

    Use ``output_channel="telegram"`` for the Telegram bot (plain-text-friendly system prompt);
    the web UI uses the default.
    """
    attachments = attachments or []
    user_content = await _prepare_user_content(message, attachments)
    history = _get_history(session_id)
    display_files = [{"type": a.type, "filename": a.filename} for a in attachments]
    options = {"stronger": True} if stronger else {}
    response, provider, turn_messages, pending = await agent.run(
        user_content, history, session_id=session_id, output_channel=output_channel, **options,
    )

    nuke_summary = _extract_nuke_summary(turn_messages)
    if nuke_summary is not None:
        _apply_nuke(session_id, history, nuke_summary)
        return _format_nuke_summary(nuke_summary), provider

    _patch_display_files(turn_messages, display_files)
    history.extend(turn_messages)
    row_id = db.append_turn(session_id, message, turn_messages)
    _spawn_finalizer(pending, turn_messages, row_id)
    _spawn_title_update(session_id, message)

    return response, provider


# ── Chat (non-streaming, kept for compat / testing) ───────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        response, provider = await complete_chat_turn(
            req.message, req.session_id, attachments=req.attachments, stronger=req.stronger,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(response=response, session_id=req.session_id, provider=provider)


# ── Chat (streaming SSE) ───────────────────────────────────────────────────────

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    state = _active_stream_turns.get(req.session_id)
    if state is None or state.completed:
        user_content = await _prepare_user_content(req.message, req.attachments)
        # File I/O can allow another request to start a turn for this session.
        state = _active_stream_turns.get(req.session_id)
    if state is not None and not state.completed:
        if state.from_saved_tools or (req.message, req.attachments, req.stronger) != (
            state.req_message, state.request_attachments, state.stronger,
        ):
            raise HTTPException(
                status_code=409,
                detail="A turn is already running for this session. Wait for it to finish, then retry your message.",
            )
    else:
        display_files = [{"type": a.type, "filename": a.filename} for a in req.attachments]
        state = _start_web_stream(
            req.session_id, req.message, user_content, display_files, _get_history(req.session_id),
            request_attachments=req.attachments, stronger=req.stronger,
        )
    return _web_stream_response(state)


def _start_web_stream(
    session_id: str,
    message: str,
    user_content: str | list,
    display_files: list[dict],
    history: list[dict],
    *,
    recovery_row_id: int | None = None,
    request_attachments: list[Attachment] | None = None,
    stronger: bool = False,
    review_answer: bool = False,
) -> _StreamTurnState:
    pending_row_id = recovery_row_id if recovery_row_id is not None else db.create_pending_turn(session_id, message)
    web_events = _WebStreamEvents()
    state = _StreamTurnState(
        session_id, message, display_files, pending_row_id,
        user_content=user_content, web_events=web_events, from_saved_tools=recovery_row_id is not None,
        request_attachments=request_attachments, stronger=stronger, review_answer=review_answer,
    )

    def finish_stream(task: asyncio.Task) -> None:
        if task.cancelled() and not state.completed:
            # A task cancelled before its first step never runs its finally block.
            with suppress(Exception):
                db.delete_pending_turn(state.pending_row_id)
            web_events.publish({"type": "cancelled"})
        if _active_stream_turns.get(session_id) is state:
            _active_stream_turns.pop(session_id)
        state.web_events = None
        web_events.close()

    state.task = asyncio.create_task(_run_stream_turn(state, user_content, history))
    _active_stream_turns[session_id] = state
    state.task.add_done_callback(finish_stream)
    return state


def _web_stream_response(state: _StreamTurnState) -> StreamingResponse:
    # SSE must reach the browser incrementally.  These headers prevent reverse
    # proxies and response transformers from buffering or rewriting status and
    # token events into an apparently silent request.
    assert state.web_events is not None
    return StreamingResponse(
        state.web_events.subscribe(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/chat/stream/recover")
async def recover_chat_stream(req: RecoverChatRequest):
    state = _active_stream_turns.get(req.session_id)
    if state is not None and not state.completed:
        raise HTTPException(status_code=409, detail="A reply is already running in this session.")
    message = "Finish from saved tool results"
    reservation = db.reserve_recovery_turn(req.session_id, req.failed_turn_id, message)
    if reservation is None:
        raise HTTPException(status_code=409, detail="This turn is no longer the latest recoverable reply.")

    pending_row_id, history = reservation
    # The last record is the synthetic error footer. Keep the original question,
    # complete tool exchanges and earlier context for the model.
    stronger = history[-1].get("_stronger") is True
    state = _start_web_stream(
        req.session_id, message, message, [], history[:-1], recovery_row_id=pending_row_id,
        stronger=stronger,
    )
    return _web_stream_response(state)


@app.post("/chat/stream/review")
async def review_chat_stream(req: ReviewChatRequest):
    state = _active_stream_turns.get(req.session_id)
    if state is not None and not state.completed:
        raise HTTPException(status_code=409, detail="A reply is already running in this session.")
    message = "Recheck with stronger model"
    reservation = db.reserve_review_turn(req.session_id, req.turn_id, message)
    if reservation is None:
        raise HTTPException(status_code=409, detail="This turn is no longer the latest reply available to recheck.")

    pending_row_id, history = reservation
    state = _start_web_stream(
        req.session_id, message, message, [], history, recovery_row_id=pending_row_id,
        stronger=True, review_answer=True,
    )
    return _web_stream_response(state)


@app.post("/chat/stream/cancel")
async def chat_stream_cancel(req: StreamCancelRequest):
    state = _active_stream_turns.get(req.session_id)
    if (
        state is None or state.task is None or state.task.done() or state.completed
        or state.terminal_published
    ):
        return {"cancelled": False}
    if not state.stop_requested:
        state.stop_requested = True
        state.task.cancel()
    return {"cancelled": True}


# ── History / sessions ────────────────────────────────────────────────────────

@app.get("/sessions/{session_id}/history")
def session_history(session_id: str):
    # Return history and a signal if the session has an active producer.
    s = _active_stream_turns.get(session_id)
    is_active = s is not None and not s.completed
    response = {"messages": db.get_display_history(session_id), "active": is_active}
    if not is_active:
        response.update(db.get_saved_turn_actions(session_id))
    return response


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str):
    _cache.pop(session_id, None)
    db.clear(session_id)
    return {"cleared": session_id}


@app.get("/sessions")
def list_sessions():
    return {"sessions": db.get_sessions()}


# ── Memories ──────────────────────────────────────────────────────────────────

@app.get("/memories")
def list_memories_api():
    try:
        return {"memories": list_saved_memories()}
    except MemoryStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail="Could not load memories. Try again shortly.") from exc


@app.patch("/memories/{memory_id}")
def pin_memory_api(memory_id: str, req: MemoryPinRequest):
    try:
        set_memory_pinned(memory_id, req.pinned)
    except MemoryNotFound as exc:
        raise HTTPException(status_code=404, detail="Memory not found. Refresh memories and try again.") from exc
    except MemoryPinLimit as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MemoryStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail="Could not update the pin. Try again shortly.") from exc
    return {"pinned": req.pinned}


@app.delete("/memories/{memory_id}")
def delete_memory_api(memory_id: str):
    try:
        delete_memory(memory_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"deleted": memory_id}


# ── Health ────────────────────────────────────────────────────────────────────

class ContextualQueryRequest(BaseModel):
    selection: str
    context:   str
    query:     str = ""


@app.post("/contextual_query")
async def contextual_query_endpoint(req: ContextualQueryRequest):
    from contextual_query import contextual_query
    try:
        result = await contextual_query(req.selection, req.context, req.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"result": result}


def _history_to_gemini_contents(history: list[dict]) -> list[dict]:
    """Convert OpenAI-format history to Gemini contents for countTokens."""
    contents = []
    for msg in history:
        role = msg.get("role")
        if role == "system":
            continue
        gemini_role = "model" if role == "assistant" else "user"
        parts: list[dict] = []
        if role == "tool":
            parts = [{"functionResponse": {
                "name": msg.get("name", ""),
                "response": {"output": msg.get("content", "")},
            }}]
        else:
            content = msg.get("content") or ""
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        if t := part.get("text", ""):
                            parts.append({"text": t})
            elif content:
                parts.append({"text": str(content)})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                parts.append({"functionCall": {"name": fn.get("name", ""), "args": args}})
        if parts:
            contents.append({"role": gemini_role, "parts": parts})
    return contents


@app.get("/tokens/{session_id}")
async def get_token_count(session_id: str):
    import httpx
    system_prompt = agent._build_system_prompt()
    history = _get_history(session_id)
    # countTokens only works with Gemini models, not Gemma. Use a lightweight
    # Gemini model regardless of which provider is active for chat.
    count_model = "gemini-2.0-flash"
    api_key = config.GEMINI_API_KEY
    if api_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{count_model}:countTokens"
            contents = _history_to_gemini_contents(history)
            body = {
                "generateContentRequest": {
                    "model": f"models/{count_model}",
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": contents or [{"role": "user", "parts": [{"text": " "}]}],
                }
            }
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=body)
                if resp.is_success:
                    return {"tokens": resp.json()["totalTokens"]}
                log.warning("countTokens returned HTTP %d; using heuristic", resp.status_code)
        except Exception as e:
            log.warning("countTokens failed (%s); using heuristic", type(e).__name__)
    # Fallback: char heuristic
    total_chars = len(system_prompt)
    for msg in history:
        content = msg.get("content") or ""
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    total_chars += len(part.get("text", ""))
        else:
            total_chars += len(content)
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            total_chars += len(fn.get("name", "")) + len(fn.get("arguments", ""))
    return {"tokens": total_chars // 4}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "providers": [
            {
                "name": p["name"],
                "model": p["model"],
                "configured": bool(p["api_key"]),
            }
            for p in config.PROVIDERS
        ],
        "web_search_configured": bool(config.BRAVE_SEARCH_API_KEY),
    }


@app.get("/latency")
def latency(limit: int = 50):
    """Recent bounded stream timings for diagnosing responsiveness."""
    return {"samples": telemetry.recent(limit)}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
