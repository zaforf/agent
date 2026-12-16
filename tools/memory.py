from __future__ import annotations

import threading

import config


def mem0_config_dict() -> dict:
    """Mem0 configuration (embeddings + vector store + LLM). Exposed for tests."""
    return {
        "llm": {
            "provider": "gemini",
            "config": {
                "model": config.MEM0_LLM_MODEL,
                "api_key": config.GEMINI_API_KEY or None,
                "max_tokens": 2048,
                "temperature": 0.1,
            },
        },
        "embedder": {
            "provider": "gemini",
            "config": {
                "model": config.GEMINI_EMBEDDING_MODEL,
                "embedding_dims": config.GEMINI_EMBEDDING_DIMS,
                "api_key": config.GEMINI_API_KEY or None,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "host": config.QDRANT_HOST,
                "port": config.QDRANT_PORT,
                "collection_name": config.MEM0_QDRANT_COLLECTION,
                "embedding_model_dims": config.GEMINI_EMBEDDING_DIMS,
            },
        },
    }


USER_ID = config.MEM0_USER_ID
_memory = None
_memory_lock = threading.Lock()


def _create_memory():
    from mem0 import Memory
    from qdrant_client.http.exceptions import UnexpectedResponse

    class QdrantMemory(Memory):
        def _compute_entity_boosts(self, query_entities, filters):
            if not query_entities:
                return {}
            # Match Mem0's scope for entity searches. Stored memories enter
            # through infer=False, which may leave this auxiliary index empty.
            scope = {
                key: value
                for key, value in filters.items() if key in ("user_id", "agent_id", "run_id") and value
            }
            store = self.vector_store
            try:
                points, _ = store.client.scroll(
                    collection_name=f"{self.collection_name}_entities",
                    scroll_filter=store._create_filter(scope),
                    limit=1,
                    with_payload=False,
                    with_vectors=False,
                    timeout=1,
                )
            except UnexpectedResponse as error:
                if error.status_code == 404:
                    return {}
            except Exception:
                # If the probe is unavailable, let Mem0 handle the lookup.
                pass
            else:
                if not points:
                    return {}
            return super()._compute_entity_boosts(query_entities, filters)

    return QdrantMemory.from_config(mem0_config_dict())


def _get_memory():
    global _memory
    if _memory is None:
        with _memory_lock:
            if _memory is None:
                # Mem0 is a large optional dependency and can initialize/migrate
                # Qdrant collections on first use. Keep one-time initialization
                # serialized so concurrent requests cannot initialize it twice.
                _memory = _create_memory()
    return _memory


def warm() -> None:
    """Initialize Mem0 without performing a read or write operation."""
    _get_memory()


def remember(content: str, category: str = "fact") -> str:
    # infer=False: embed and persist the string as-is. With infer=True (mem0 default),
    # LLM extraction can fail or return no facts — then nothing is written to Qdrant
    # but the tool still looked "successful", so recall/list stay empty.
    _get_memory().add(
        content,
        user_id=USER_ID,
        metadata={"category": category},
        infer=False,
    )
    return f"Stored: {content}"


def recall(query: str) -> str:
    # mem0ai >=2.0: session scope via filters=; use top_k (not limit).
    results = _get_memory().search(
        query,
        filters={"user_id": USER_ID},
        top_k=5,
    )
    entries = results.get("results", [])
    if not entries:
        return "No relevant memories found."
    return "\n".join(f"- {r['memory']}" for r in entries)


def list_memories() -> str:
    results = _get_memory().get_all(filters={"user_id": USER_ID})
    entries = results.get("results", [])
    if not entries:
        return "No memories stored."
    return "\n".join(f"[{r['id']}] ({r.get('metadata', {}).get('category','?')}) {r['memory']}" for r in entries)


def delete_memory(memory_id: str) -> str:
    _get_memory().delete(memory_id=memory_id)
    return f"Deleted memory {memory_id}"


def recall_prefetch(query: str, *, top_k: int, threshold: float) -> list[str]:
    """Return memory strings scoring above `threshold` for `query`.

    Not a tool — called by the agent loop before the first LLM call each turn
    to inject ambient context. Returns an empty list when nothing qualifies or
    when the memory store is unavailable.
    """
    results = _get_memory().search(query, filters={"user_id": USER_ID}, top_k=top_k)
    entries = results.get("results", [])
    return [r["memory"] for r in entries if r.get("score", 0) >= threshold]


SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": (
                "Store durable, grounded facts. Prefer atomic memories (one distinct fact/preference per call "
                "unless inseparable). Skip Q&A, transient context and duplicates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Stored verbatim"},
                    "category": {
                        "type": "string",
                        "enum": ["user", "preference", "fact", "project"],
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall",
            "description": (
                "Find up to 5 relevant memories when needed context is missing or unclear in chat history "
                "and prefetched memory, or when the user asks for a memory lookup."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Entities and intent"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_memories",
            "description": "List memories with IDs and categories.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_memory",
            "description": "Delete one memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "Full ID from list_memories"}
                },
                "required": ["memory_id"],
            },
        },
    },
]

FUNCTIONS = {
    "remember": remember,
    "recall": recall,
    "list_memories": list_memories,
    "delete_memory": delete_memory,
}
