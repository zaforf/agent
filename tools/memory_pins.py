"""Read saved Qdrant memories and pin up to four for ambient context.

Each pin can contribute up to 500 characters. Pins live on the original point,
so every read reflects the same collection as memory writes and deletes.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from itertools import islice
from threading import Lock
from uuid import UUID

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException, UnexpectedResponse

import config

MAX_PINNED_MEMORIES = 4
MAX_PINNED_MEMORY_CHARS = 500

_PIN_FIELD = "ambient_pinned"
_PIN_PAYLOAD = ["data", _PIN_FIELD]
_USER_FIELDS = ("user_id", "agent_id", "run_id", "actor_id", "role")
_METADATA_EXCLUDES = {
    "id", "data", "hash", "created_at", "updated_at", "text_lemmatized", "attributed_to",
    *_USER_FIELDS,
}
_pin_lock = Lock()


class MemoryNotFound(Exception):
    """The ID does not identify a point in the current user's memories."""


class MemoryPinLimit(Exception):
    """The current user already has the maximum number of pinned memories."""


class MemoryStoreUnavailable(Exception):
    """The memory store could not complete the operation."""


@cache
def _qdrant_client(host: str, port: int) -> QdrantClient:
    return QdrantClient(host=host, port=port, timeout=1, check_compatibility=False)


@contextmanager
def _client() -> Iterator[QdrantClient]:
    try:
        yield _qdrant_client(config.QDRANT_HOST, config.QDRANT_PORT)
    except (ApiException, httpx.HTTPError) as exc:
        raise MemoryStoreUnavailable("Memory store is unavailable.") from exc


def _point_id(memory_id: str) -> str | int:
    error = "Memory ID must be a UUID or an unsigned 64-bit integer string."
    if not isinstance(memory_id, str):
        raise ValueError(error)
    if memory_id.isascii() and memory_id.isdecimal():
        digits = memory_id.lstrip("0") or "0"
        if len(digits) <= 20 and (number := int(digits)) < 2**64:
            return number
        raise ValueError(error)
    try:
        return str(UUID(memory_id))
    except ValueError:
        raise ValueError(error) from None


def _scope(*conditions: models.Condition) -> models.Filter:
    user = models.FieldCondition(key="user_id", match=models.MatchValue(value=config.MEM0_USER_ID))
    return models.Filter(must=[user, *conditions])


def _scroll(
    client: QdrantClient,
    scope: models.Filter,
    *,
    limit: int,
    payload: bool | list[str] = True,
    offset: str | int | None = None,
) -> tuple[list[models.Record], str | int | None]:
    try:
        return client.scroll(
            collection_name=config.MEM0_QDRANT_COLLECTION,
            scroll_filter=scope,
            limit=limit,
            offset=offset,
            with_payload=payload,
            with_vectors=False,
        )
    except UnexpectedResponse as exc:
        if exc.status_code == 404:
            # On a fresh install Mem0 has not created its collection yet.
            return [], None
        raise


def _points(
    client: QdrantClient, scope: models.Filter, *, page_size: int, payload: bool | list[str] = True
) -> Iterator[models.Record]:
    offset = None
    while True:
        records, offset = _scroll(client, scope, limit=page_size, payload=payload, offset=offset)
        yield from records
        if offset is None:
            return


def _pinned_payloads(client: QdrantClient) -> Iterator[dict]:
    pinned = models.FieldCondition(key=_PIN_FIELD, match=models.MatchValue(value=True))
    for record in _points(client, _scope(pinned), page_size=MAX_PINNED_MEMORIES, payload=_PIN_PAYLOAD):
        payload = record.payload or {}
        if payload.get(_PIN_FIELD) is True:
            yield payload


def load_pinned_memories() -> list[str]:
    """Return up to four pinned texts for this user, capped at 500 characters each."""
    with _client() as client:
        texts = (
            text[:MAX_PINNED_MEMORY_CHARS]
            for payload in _pinned_payloads(client)
            if isinstance(text := payload.get("data"), str) and text.strip()
        )
        return list(islice(texts, MAX_PINNED_MEMORIES))


def list_saved_memories() -> list[dict]:
    """Return all saved memories for this user in the Mem0 GET response shape."""
    with _client() as client:
        result = []
        for record in _points(client, _scope(), page_size=100):
            payload = record.payload or {}
            metadata = {key: value for key, value in payload.items() if key not in _METADATA_EXCLUDES}
            result.append({
                "id": str(record.id),
                "memory": payload.get("data", ""),
                "hash": payload.get("hash"),
                "created_at": payload.get("created_at"),
                "updated_at": payload.get("updated_at"),
                "metadata": metadata or None,
                **{key: payload[key] for key in _USER_FIELDS if key in payload},
            })
        return result


def _existing_payload(client: QdrantClient, scope: models.Filter) -> dict:
    records, _ = _scroll(client, scope, limit=1, payload=_PIN_PAYLOAD)
    if not records:
        raise MemoryNotFound("Memory not found.")
    return records[0].payload or {}


def set_memory_pinned(memory_id: str, pinned: bool) -> None:
    """Set the pin flag on an existing memory without changing its text or vector."""
    point_id = _point_id(memory_id)
    if not isinstance(pinned, bool):
        raise ValueError("Pinned must be a boolean.")

    scope = _scope(models.HasIdCondition(has_id=[point_id]))
    # Serialize the capacity check and update in the app's single worker.
    with _pin_lock, _client() as client:
        payload = _existing_payload(client, scope)
        if payload.get(_PIN_FIELD) is pinned:
            return
        if pinned:
            text = payload.get("data")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Pinned memory must have text.")
            if len(text) > MAX_PINNED_MEMORY_CHARS:
                raise ValueError(f"Pinned memory must be at most {MAX_PINNED_MEMORY_CHARS} characters.")
            existing_pins = list(islice(_pinned_payloads(client), MAX_PINNED_MEMORIES))
            if len(existing_pins) == MAX_PINNED_MEMORIES:
                raise MemoryPinLimit(f"At most {MAX_PINNED_MEMORIES} memories can be pinned.")

        try:
            client.set_payload(
                collection_name=config.MEM0_QDRANT_COLLECTION,
                payload={_PIN_FIELD: pinned},
                points=scope,
                wait=True,
            )
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                raise MemoryNotFound("Memory not found.") from None
            raise
        # A filtered write can match zero points if a delete raced the update.
        if _existing_payload(client, scope).get(_PIN_FIELD) is not pinned:
            raise MemoryStoreUnavailable("Memory store is unavailable.")
