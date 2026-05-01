"""MemoryWeaver — main long-term memory orchestrator for AI agents.

Usage (4 lines):
    weaver = MemoryWeaver(use_mock=True)              # offline / testing
    weaver.remember("User prefers dark mode", memory_type="semantic", importance=0.8)
    memories = weaver.recall("UI preferences")
    prompt = weaver.inject_context(original_prompt, "UI preferences")
"""

import json
import time
from typing import Any

from src.config import DEFAULT_COMPRESS_AFTER_DAYS, DEFAULT_PERSIST_DIR, DEFAULT_RECALL_LIMIT
from src.embedder import EmbedderProtocol, MockEmbedder, OpenAIEmbedder
from src.models import Memory, MemoryType
from src.retriever import ScoredMemory, score_memories
from src.store import MemoryStore
from src.summarizer import MockSummarizer, OpenAISummarizer, SummarizerProtocol


class MemoryWeaver:
    """Long-term memory layer for AI agents.

    Args:
        embedder: Custom embedder (defaults to OpenAI or Mock).
        summarizer: Custom summarizer (defaults to OpenAI or Mock).
        persist_dir: Directory for ChromaDB persistence. None = in-memory.
        collection_name: ChromaDB collection name.
        use_mock: If True, use offline mock embedder and summarizer.
    """

    def __init__(
        self,
        embedder: EmbedderProtocol | None = None,
        summarizer: SummarizerProtocol | None = None,
        persist_dir: str | None = DEFAULT_PERSIST_DIR,
        collection_name: str = "agent_memories",
        use_mock: bool = False,
    ) -> None:
        self._embedder: EmbedderProtocol = (
            embedder if embedder is not None
            else (MockEmbedder() if use_mock else OpenAIEmbedder())
        )
        self._summarizer: SummarizerProtocol = (
            summarizer if summarizer is not None
            else (MockSummarizer() if use_mock else OpenAISummarizer())
        )
        self._store = MemoryStore(
            collection_name=collection_name,
            persist_dir=persist_dir,
        )

    # ── Public API ───────────────────────────────────────────────────────────

    def remember(
        self,
        content: str,
        memory_type: MemoryType = "episodic",
        importance: float = 0.5,
        tags: list[str] | None = None,
    ) -> Memory:
        """Store a new memory.

        Args:
            content: Text to remember.
            memory_type: "episodic" | "semantic" | "procedural"
            importance: 0.0 (trivial) → 1.0 (critical)
            tags: Optional labels for filtering.

        Returns:
            The stored Memory object.
        """
        memory = Memory(
            content=content,
            memory_type=memory_type,
            importance=max(0.0, min(1.0, importance)),
            tags=tags or [],
        )
        embedding = self._embedder.embed(content)
        self._store.add(memory, embedding)
        return memory

    def recall(
        self,
        query: str,
        limit: int = DEFAULT_RECALL_LIMIT,
        memory_types: list[str] | None = None,
    ) -> list[ScoredMemory]:
        """Retrieve memories relevant to a query, ranked by composite score.

        Args:
            query: Natural language query.
            limit: Max memories to return.
            memory_types: Filter by type (None = all types).

        Returns:
            Ranked list of ScoredMemory objects.
        """
        if self._store.count() == 0:
            return []

        query_vec = self._embedder.embed(query)
        raw = self._store.search(query_vec, limit=limit * 2, memory_types=memory_types)
        return score_memories(raw)[:limit]

    def forget(self, memory_id: str) -> bool:
        """Delete a specific memory. Returns True if successful."""
        try:
            self._store.delete(memory_id)
            return True
        except Exception:
            return False

    def compress(
        self,
        older_than_days: float = DEFAULT_COMPRESS_AFTER_DAYS,
        memory_type: MemoryType | None = None,
    ) -> int:
        """Summarize old unsummarized memories into a single compressed entry.

        Args:
            older_than_days: Only compress memories older than this.
            memory_type: Compress only this type (None = all types).

        Returns:
            Number of memories compressed (0 if nothing to compress).
        """
        all_mems = self._store.get_all(
            memory_types=[memory_type] if memory_type else None
        )
        cutoff = time.time() - older_than_days * 86400
        old = [m for m in all_mems if m.created_at < cutoff and not m.is_summarized]

        if len(old) < 2:
            return 0

        summary_text = self._summarizer.summarize(old)
        avg_importance = sum(m.importance for m in old) / len(old)
        all_tags = list({t for m in old for t in m.tags})

        for m in old:
            self._store.delete(m.memory_id)

        compressed = Memory(
            content=summary_text,
            memory_type=memory_type or "episodic",
            importance=avg_importance,
            tags=all_tags,
            is_summarized=True,
            summary=summary_text,
        )
        self._store.add(compressed, self._embedder.embed(summary_text))
        return len(old)

    def inject_context(
        self,
        prompt: str,
        query: str,
        max_memories: int = 3,
        header: str = "Relevant context from previous sessions",
    ) -> str:
        """Prepend relevant memories to a prompt.

        Args:
            prompt: The original agent prompt.
            query: Query used to find relevant memories.
            max_memories: Maximum number of memories to inject.
            header: Section header label.

        Returns:
            Augmented prompt string.
        """
        scored = self.recall(query, limit=max_memories)
        if not scored:
            return prompt

        block = f"[{header}]\n"
        for sm in scored:
            m = sm.memory
            block += f"- [{m.memory_type.upper()}] {m.content}\n"
        block += "\n"

        return block + prompt

    def stats(self) -> dict[str, Any]:
        """Return summary statistics about the memory store."""
        mems = self._store.get_all()
        by_type: dict[str, int] = {}
        for m in mems:
            by_type[m.memory_type] = by_type.get(m.memory_type, 0) + 1
        return {
            "total": len(mems),
            "by_type": by_type,
            "summarized": sum(1 for m in mems if m.is_summarized),
        }

    def export_json(self, path: str) -> int:
        """Export all memories to JSON file. Returns count exported."""
        mems = self._store.get_all()
        with open(path, "w", encoding="utf-8") as f:
            json.dump([m.to_dict() for m in mems], f, indent=2, ensure_ascii=False)
        return len(mems)

    def clear(self) -> None:
        """Remove all memories from the store."""
        self._store.clear()
