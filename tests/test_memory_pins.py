from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from uuid import UUID

import httpx
import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from tools import memory_pins

COLLECTION = "test_saved_memories"
PIN = "ambient_pinned"


@pytest.fixture
def qdrant(monkeypatch):
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
    )
    monkeypatch.setattr(memory_pins.config, "MEM0_QDRANT_COLLECTION", COLLECTION)
    monkeypatch.setattr(memory_pins, "_client", lambda: nullcontext(client))
    yield client
    client.close()


def add(client, point_id, text, *, user_id="user", **metadata):
    client.upsert(
        COLLECTION,
        [models.PointStruct(
            id=point_id,
            vector=[1.0, 0.0],
            payload={"user_id": user_id, "data": text, "category": "preference", **metadata},
        )],
    )


def test_pin_and_unpin_preserve_existing_point(qdrant):
    point_id = str(UUID(int=42))
    add(qdrant, point_id, "Use worked examples.", hash="text-hash", labels=["tutoring"])
    before, = qdrant.retrieve(COLLECTION, [point_id], with_vectors=True)

    assert memory_pins.set_memory_pinned(point_id.upper(), True) is None
    flagged, = qdrant.retrieve(COLLECTION, [point_id], with_vectors=True)
    assert flagged.id == before.id
    assert flagged.vector == before.vector
    assert flagged.payload == {**before.payload, PIN: True}
    assert memory_pins.load_pinned_memories() == ["Use worked examples."]

    memory_pins.set_memory_pinned(point_id, False)
    memory_pins.set_memory_pinned(point_id, False)
    assert memory_pins.load_pinned_memories() == []
    unpinned, = qdrant.retrieve(COLLECTION, [point_id], with_vectors=True)
    assert unpinned.payload == {**before.payload, PIN: False}
    assert unpinned.vector == before.vector


def test_load_filters_scope_and_flag_and_observes_delete(qdrant):
    add(qdrant, 1, "Owned, pinned.", ambient_pinned=True)
    add(qdrant, 2, "Owned, unpinned.", ambient_pinned=False)
    add(qdrant, 3, "Owned, no flag.")
    add(qdrant, 4, "Someone else's pin.", user_id="other", ambient_pinned=True)
    add(qdrant, 5, "Truthy strings do not pin.", ambient_pinned="true")
    add(qdrant, 6, "Truthy integers do not pin.", ambient_pinned=1)

    assert memory_pins.load_pinned_memories() == ["Owned, pinned."]
    qdrant.delete(COLLECTION, [1], wait=True)
    assert memory_pins.load_pinned_memories() == []


@pytest.mark.parametrize("pinned", [True, False])
def test_missing_or_other_users_point_is_not_modified(qdrant, pinned):
    add(qdrant, 1, "Another user's memory.", user_id="other")

    for memory_id in ("1", "2"):
        with pytest.raises(memory_pins.MemoryNotFound, match="Memory not found"):
            memory_pins.set_memory_pinned(memory_id, pinned)

    untouched, = qdrant.retrieve(COLLECTION, [1, 2])
    assert PIN not in untouched.payload


@pytest.mark.parametrize(
    "memory_id", ["", "not-a-uuid", " 1", "-1", "1.0", "١", str(2**64), "9" * 5000]
)
def test_malformed_point_ids_fail_before_client_creation(monkeypatch, memory_id):
    monkeypatch.setattr(memory_pins, "_client", lambda: pytest.fail("Unexpected client call"))
    with pytest.raises(ValueError):
        memory_pins.set_memory_pinned(memory_id, True)


def test_pin_limit_and_text_boundaries(qdrant):
    for point_id in range(1, 5):
        add(qdrant, point_id, "x" * 500)
        memory_pins.set_memory_pinned(str(point_id), True)
    add(qdrant, 5, "Fifth memory.")
    add(qdrant, 2**64 - 1, "y" * 501)

    memory_pins.set_memory_pinned("4", True)
    with pytest.raises(memory_pins.MemoryPinLimit):
        memory_pins.set_memory_pinned("5", True)
    with pytest.raises(ValueError, match="500"):
        memory_pins.set_memory_pinned(str(2**64 - 1), True)
    assert memory_pins.load_pinned_memories() == ["x" * 500] * 4

    memory_pins.set_memory_pinned("1", False)
    memory_pins.set_memory_pinned("5", True)
    assert memory_pins.load_pinned_memories() == ["x" * 500] * 3 + ["Fifth memory."]

    memory_pins.set_memory_pinned("2", False)
    memory_pins.set_memory_pinned(str(2**64 - 1), False)


def test_load_caps_oversized_and_excess_existing_flags(qdrant):
    for point_id in range(1, 6):
        add(qdrant, point_id, "x" * 501, ambient_pinned=True)

    assert memory_pins.load_pinned_memories() == ["x" * 500] * 4


def test_concurrent_pins_respect_limit(qdrant):
    for point_id in range(1, 6):
        add(qdrant, point_id, f"Memory {point_id}.")

    def pin(point_id):
        try:
            memory_pins.set_memory_pinned(str(point_id), True)
        except memory_pins.MemoryPinLimit:
            return False
        return True

    with ThreadPoolExecutor(max_workers=5) as pool:
        assert sum(pool.map(pin, range(1, 6))) == 4
    assert len(memory_pins.load_pinned_memories()) == 4


def test_delete_between_pin_lookup_and_write(qdrant, monkeypatch):
    add(qdrant, 1, "Deleted during pinning.")
    set_payload = qdrant.set_payload

    def delete_then_set(*args, **kwargs):
        qdrant.delete(COLLECTION, [1], wait=True)
        return set_payload(*args, **kwargs)

    monkeypatch.setattr(qdrant, "set_payload", delete_then_set)
    with pytest.raises(memory_pins.MemoryNotFound, match="Memory not found"):
        memory_pins.set_memory_pinned("1", True)
    assert qdrant.retrieve(COLLECTION, [1]) == []


def test_list_saved_memories_paginates_and_matches_get_shape(qdrant):
    for point_id in range(1, 126):
        add(qdrant, point_id, f"Saved fact {point_id}.")
    qdrant.delete(COLLECTION, [125], wait=True)
    add(qdrant, 126, "Hidden", user_id="other", ambient_pinned=True)
    add(
        qdrant, 127, "Older saved fact " + "x" * 500, ambient_pinned=True,
        hash="abc", created_at="2024-01-01T00:00:00Z", updated_at="2025-01-01T00:00:00Z",
        agent_id="agent", run_id="run", actor_id="zafir", role="user", custom={"a": 1},
        text_lemmatized="internal", attributed_to="internal",
    )

    results = memory_pins.list_saved_memories()
    assert [result["id"] for result in results] == [str(n) for n in range(1, 125)] + ["127"]
    assert results[0] == {
        "id": "1", "memory": "Saved fact 1.", "hash": None, "created_at": None,
        "updated_at": None, "user_id": "user", "metadata": {"category": "preference"},
    }
    assert results[-1] == {
        "id": "127", "memory": "Older saved fact " + "x" * 500, "hash": "abc",
        "created_at": "2024-01-01T00:00:00Z", "updated_at": "2025-01-01T00:00:00Z",
        "user_id": "user", "agent_id": "agent", "run_id": "run", "actor_id": "zafir",
        "role": "user",
        "metadata": {"category": "preference", PIN: True, "custom": {"a": 1}},
    }


@pytest.mark.parametrize("status", [404, 503])
def test_remote_store_errors_and_bounded_client(monkeypatch, request, status):
    memory_pins._qdrant_client.cache_clear()
    request.addfinalizer(memory_pins._qdrant_client.cache_clear)
    constructor_calls = []
    scroll_calls = []
    response = UnexpectedResponse(status, "", b"private backend details", httpx.Headers())

    class Remote:
        def __init__(self, **kwargs):
            constructor_calls.append(kwargs)

        def scroll(self, **kwargs):
            scroll_calls.append(kwargs)
            raise response

    monkeypatch.setattr(memory_pins, "QdrantClient", Remote)
    monkeypatch.setattr(memory_pins.config, "QDRANT_HOST", "test-qdrant")
    monkeypatch.setattr(memory_pins.config, "QDRANT_PORT", 6334)
    monkeypatch.setattr(memory_pins.config, "MEM0_QDRANT_COLLECTION", COLLECTION)
    if status == 404:
        assert memory_pins.list_saved_memories() == []
        assert memory_pins.load_pinned_memories() == []
        with pytest.raises(memory_pins.MemoryNotFound, match="^Memory not found"):
            memory_pins.set_memory_pinned("1", True)
    else:
        for read in (memory_pins.list_saved_memories, memory_pins.load_pinned_memories):
            with pytest.raises(memory_pins.MemoryStoreUnavailable, match="^Memory store is unavailable"):
                read()
        with pytest.raises(memory_pins.MemoryStoreUnavailable):
            memory_pins.set_memory_pinned("1", False)

    assert constructor_calls == [
        {"host": "test-qdrant", "port": 6334, "check_compatibility": False, "timeout": 1}
    ]
    assert len(scroll_calls) == 3
    assert all(call["collection_name"] == COLLECTION and call["with_vectors"] is False
               for call in scroll_calls)
