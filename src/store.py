"""ChromaDB-backed vector store for agent memories."""

import json
from typing import Any

import chromadb

from src.models import Memory


class MemoryStore:
    """Thin wrapper around a ChromaDB collection."""

    def __init__(
        self,
        collection_name: str = "agent_memories",
        persist_dir: str | None = None,
    ) -> None:
        if persist_dir:
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.Client()   # ephemeral (in-memory)

        self._col = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Write ────────────────────────────────────────────────────────────────

    def add(self, memory: Memory, embedding: list[float]) -> None:
        meta: dict[str, Any] = {
            "memory_type": memory.memory_type,
            "importance": memory.importance,
            "tags": json.dumps(memory.tags),
            "created_at": memory.created_at,
            "last_accessed": memory.last_accessed,
            "access_count": memory.access_count,
            "is_summarized": str(memory.is_summarized),
            "summary": memory.summary,
        }
        self._col.add(
            ids=[memory.memory_id],
            embeddings=[embedding],
            documents=[memory.content],
            metadatas=[meta],
        )

    def delete(self, memory_id: str) -> None:
        self._col.delete(ids=[memory_id])

    # ── Read ─────────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: list[float],
        limit: int = 10,
        memory_types: list[str] | None = None,
    ) -> list[tuple[Memory, float]]:
        """Return (memory, cosine_distance) sorted by distance ascending."""
        total = self._col.count()
        if total == 0:
            return []

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(limit, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if memory_types:
            kwargs["where"] = (
                {"memory_type": memory_types[0]}
                if len(memory_types) == 1
                else {"memory_type": {"$in": memory_types}}
            )

        res = self._col.query(**kwargs)
        if not res["ids"] or not res["ids"][0]:
            return []

        out = []
        for i, mid in enumerate(res["ids"][0]):
            out.append((_row_to_memory(mid, res["documents"][0][i], res["metadatas"][0][i]),
                        res["distances"][0][i]))
        return out

    def get_all(self, memory_types: list[str] | None = None) -> list[Memory]:
        if self._col.count() == 0:
            return []

        kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if memory_types:
            kwargs["where"] = (
                {"memory_type": memory_types[0]}
                if len(memory_types) == 1
                else {"memory_type": {"$in": memory_types}}
            )
        res = self._col.get(**kwargs)
        return [
            _row_to_memory(res["ids"][i], res["documents"][i], res["metadatas"][i])
            for i in range(len(res["ids"]))
        ]

    def count(self) -> int:
        return self._col.count()

    def clear(self) -> None:
        ids = self._col.get()["ids"]
        if ids:
            self._col.delete(ids=ids)


def _row_to_memory(mem_id: str, doc: str, meta: dict[str, Any]) -> Memory:
    return Memory(
        memory_id=mem_id,
        content=doc,
        memory_type=meta.get("memory_type", "episodic"),
        importance=float(meta.get("importance", 0.5)),
        tags=json.loads(meta.get("tags", "[]")),
        created_at=float(meta.get("created_at", 0.0)),
        last_accessed=float(meta.get("last_accessed", 0.0)),
        access_count=int(meta.get("access_count", 0)),
        is_summarized=meta.get("is_summarized", "False") == "True",
        summary=meta.get("summary", ""),
    )
