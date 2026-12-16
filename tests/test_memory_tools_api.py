"""Mem0 2.x API and Qdrant-backed recall behavior."""
from __future__ import annotations

from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

import tools.memory as memory

_COLLECTION = "test_recall_memories"
_ENTITIES = f"{_COLLECTION}_entities"
_QUERY = "What did Ada work on?"
_ENTITY = "Ada"
_SCOPE = {"user_id": memory.USER_ID, "agent_id": "assistant", "run_id": "session"}
_FILTERS = {**_SCOPE, "category": "project"}
_MEMORIES = ["Ada's research notes", "Ada's project plans"]


def test_warm_initializes_memory(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(memory, "_memory", sentinel)
    memory.warm()
    assert memory._memory is sentinel


def test_recall_calls_search_with_filters_and_top_k():
    mock_mem = MagicMock()
    mock_mem.search.return_value = {"results": [{"memory": "x"}]}

    with patch.object(memory, "_get_memory", return_value=mock_mem):
        memory.recall("q")

    mock_mem.search.assert_called_once_with(
        "q",
        filters={"user_id": memory.USER_ID},
        top_k=5,
    )


def test_list_memories_calls_get_all_with_filters():
    mock_mem = MagicMock()
    mock_mem.get_all.return_value = {"results": []}

    with patch.object(memory, "_get_memory", return_value=mock_mem):
        memory.list_memories()

    mock_mem.get_all.assert_called_once_with(filters={"user_id": memory.USER_ID})


def test_remember_persists_with_infer_false():
    """infer=False guarantees Qdrant write of the tool string; infer=True can no-op."""
    mock_mem = MagicMock()
    mock_mem.add.return_value = {"results": [{"id": "1", "memory": "x", "event": "ADD"}]}

    with patch.object(memory, "_get_memory", return_value=mock_mem):
        memory.remember("favorite color is blue", category="preference")

    mock_mem.add.assert_called_once_with(
        "favorite color is blue",
        user_id=memory.USER_ID,
        metadata={"category": "preference"},
        infer=False,
    )


def test_remember_schema_mentions_atomic_memories():
    remember_schema = next(
        s for s in memory.SCHEMAS if s["function"]["name"] == "remember"
    )
    desc = remember_schema["function"]["description"]
    assert "Prefer atomic memories" in desc
    assert "one distinct fact/preference per call" in desc


@pytest.fixture
def local_recall(monkeypatch, tmp_path):
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    monkeypatch.setenv("MEM0_DIR", str(tmp_path))
    from mem0.memory import main as mem0_main
    from mem0.vector_stores.qdrant import Qdrant

    embedded = []

    def embed(text, _action):
        embedded.append(text)
        return [1.0, 0.0]

    def embed_batch(texts, action):
        return [embed(text, action) for text in texts]

    embedder = Mock(embed=embed, embed_batch=embed_batch)
    monkeypatch.setattr(mem0_main.EmbedderFactory, "create", Mock(return_value=embedder))
    monkeypatch.setattr(mem0_main.LlmFactory, "create", Mock())
    monkeypatch.setattr(mem0_main, "SQLiteManager", Mock())
    monkeypatch.setattr(mem0_main, "MEM0_TELEMETRY", False)
    monkeypatch.setattr(mem0_main, "capture_event", Mock())
    monkeypatch.setattr(mem0_main, "extract_entities", lambda _: [("PERSON", _ENTITY)])
    monkeypatch.setattr(mem0_main, "lemmatize_for_bm25", lambda text: text)

    sparse = models.SparseVector(indices=[1], values=[1.0])
    monkeypatch.setattr(Qdrant, "_encode_bm25", lambda self, text: sparse)

    client = QdrantClient(":memory:")
    # The Mem0 adapter attempts remote payload indexes on supplied clients.
    monkeypatch.setattr(client, "create_payload_index", Mock())
    original_init = mem0_main.Memory.__init__

    def init_with_local_qdrant(self, config):
        config.vector_store.config.client = client
        original_init(self, config)

    monkeypatch.setattr(mem0_main.Memory, "__init__", init_with_local_qdrant)
    monkeypatch.setattr(memory, "_memory", None)
    monkeypatch.setattr(memory.config, "MEM0_QDRANT_COLLECTION", _COLLECTION)
    monkeypatch.setattr(memory.config, "GEMINI_EMBEDDING_DIMS", 2)

    try:
        memory.warm()
        client.upsert(_COLLECTION, [
            models.PointStruct(
                id=point_id,
                vector={"": vector, "bm25": sparse},
                payload={**_FILTERS, "data": text},
            )
            for point_id, (text, vector) in enumerate(
                zip(_MEMORIES, ([1.0, 0.0], [0.8, 0.6]), strict=True), start=1
            )
        ])
        yield client, embedded
    finally:
        client.close()


def _create_entity_collection(client):
    client.create_collection(
        _ENTITIES,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        sparse_vectors_config={"bm25": models.SparseVectorParams()},
    )


def _add_entity(client, **scope):
    client.upsert(_ENTITIES, [
        models.PointStruct(
            id=1,
            vector=[1.0, 0.0],
            payload={**_SCOPE, **scope, "data": _ENTITY, "linked_memory_ids": ["2"]},
        )
    ])


@pytest.mark.parametrize(
    "outside_scope", [None, "user_id", "agent_id", "run_id"],
    ids=["empty", "other-user", "other-agent", "other-run"],
)
def test_recall_skips_entity_embeddings_outside_scope(local_recall, monkeypatch, outside_scope):
    client, embedded = local_recall
    _create_entity_collection(client)
    if outside_scope:
        _add_entity(client, **{outside_scope: "someone-else"})
    query_points = Mock(wraps=client.query_points)
    monkeypatch.setattr(client, "query_points", query_points)

    results = memory._get_memory().search(_QUERY, filters=_FILTERS)["results"]

    assert [result["memory"] for result in results] == _MEMORIES
    assert embedded == [_QUERY]
    reads = [
        (call.kwargs["collection_name"], call.kwargs.get("using"))
        for call in query_points.call_args_list
    ]
    assert reads == [(_COLLECTION, None), (_COLLECTION, "bm25")]


def test_recall_skips_missing_entity_collection_without_creating_it(local_recall, monkeypatch):
    client, embedded = local_recall
    # Local Qdrant raises ValueError for a missing collection. Its REST API returns 404.
    scroll = Mock(side_effect=UnexpectedResponse(404, "Not Found", b"", httpx.Headers()))
    monkeypatch.setattr(client, "scroll", scroll)

    assert memory.recall(_QUERY) == "\n".join(f"- {text}" for text in _MEMORIES)
    assert embedded == [_QUERY]
    assert not client.collection_exists(_ENTITIES)
    scroll.assert_called_once()
    assert scroll.call_args.kwargs["collection_name"] == _ENTITIES


@pytest.mark.parametrize("user_id", [memory.USER_ID, "*"], ids=["user", "wildcard"])
def test_recall_observes_entity_insert_and_delete(local_recall, monkeypatch, user_id):
    from mem0 import Memory

    client, embedded = local_recall
    _create_entity_collection(client)
    subject = memory._get_memory()
    stock = Memory.from_config(memory.mem0_config_dict())
    # The probe follows the initialized store's name on every lookup.
    monkeypatch.setattr(memory.config, "MEM0_QDRANT_COLLECTION", "different_collection")
    filters = {**_FILTERS, "user_id": user_id}

    unboosted = stock.search(_QUERY, filters=filters)
    embedded.clear()
    assert subject.search(_QUERY, filters=filters) == unboosted
    assert embedded == [_QUERY]

    _add_entity(client)
    boosted = stock.search(_QUERY, filters=filters)
    assert [result["memory"] for result in boosted["results"]] == _MEMORIES[::-1]
    embedded.clear()
    assert subject.search(_QUERY, filters=filters) == boosted
    assert embedded == [_QUERY, _ENTITY]

    client.delete(_ENTITIES, [1], wait=True)
    embedded.clear()
    assert subject.search(_QUERY, filters=filters) == unboosted
    assert embedded == [_QUERY]


@pytest.mark.parametrize("failure", ["http", "transport"])
def test_recall_retries_probe_and_uses_mem0_ranking_on_failure(local_recall, monkeypatch, failure):
    from mem0 import Memory

    client, embedded = local_recall
    _create_entity_collection(client)
    _add_entity(client)
    stock = Memory.from_config(memory.mem0_config_dict())
    boosted = stock.search(_QUERY, filters=_FILTERS)
    embedded.clear()

    if failure == "http":
        error = UnexpectedResponse(503, "Service Unavailable", b"", httpx.Headers())
    else:
        error = ResponseHandlingException(TimeoutError("Qdrant probe timed out"))
    scroll = Mock(side_effect=error)
    monkeypatch.setattr(client, "scroll", scroll)

    subject = memory._get_memory()
    for _ in range(2):
        assert subject.search(_QUERY, filters=_FILTERS) == boosted
    assert embedded == [_QUERY, _ENTITY] * 2
    assert scroll.call_count == 2
