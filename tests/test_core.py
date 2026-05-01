"""Offline tests for MemoryWeaver — no API keys required.

All tests use MockEmbedder + MockSummarizer + ephemeral ChromaDB.
"""

import json
import os
import tempfile
import time
import uuid

import pytest

from src.embedder import MockEmbedder
from src.models import Memory, MEMORY_TYPES
from src.retriever import score_memories
from src.store import MemoryStore
from src.summarizer import MockSummarizer
from src.weaver import MemoryWeaver


def _unique_col() -> str:
    """Return a unique collection name to isolate tests from each other."""
    return f"test_{uuid.uuid4().hex[:12]}"


# ─── Models ───────────────────────────────────────────────────────────────────

class TestMemory:
    def test_default_type(self):
        m = Memory(content="test")
        assert m.memory_type == "episodic"

    def test_memory_id_generated(self):
        m = Memory(content="test")
        assert len(m.memory_id) == 36  # UUID format

    def test_importance_stored(self):
        m = Memory(content="test", importance=0.9)
        assert m.importance == 0.9

    def test_to_dict_roundtrip(self):
        m = Memory(content="hello", memory_type="semantic", importance=0.7, tags=["a", "b"])
        d = m.to_dict()
        m2 = Memory.from_dict(d)
        assert m2.content == m.content
        assert m2.memory_id == m.memory_id
        assert m2.tags == ["a", "b"]

    def test_memory_types_constant(self):
        assert "episodic" in MEMORY_TYPES
        assert "semantic" in MEMORY_TYPES
        assert "procedural" in MEMORY_TYPES


# ─── MockEmbedder ─────────────────────────────────────────────────────────────

class TestMockEmbedder:
    def test_returns_correct_dim(self):
        emb = MockEmbedder(dim=128)
        v = emb.embed("hello world")
        assert len(v) == 128

    def test_deterministic(self):
        emb = MockEmbedder()
        v1 = emb.embed("same text")
        v2 = emb.embed("same text")
        assert v1 == v2

    def test_different_texts_differ(self):
        emb = MockEmbedder()
        v1 = emb.embed("apple")
        v2 = emb.embed("orange")
        assert v1 != v2

    def test_values_in_range(self):
        emb = MockEmbedder()
        v = emb.embed("test")
        assert all(-1.0 <= x <= 1.0 for x in v)


# ─── MemoryStore ─────────────────────────────────────────────────────────────

class TestMemoryStore:
    def setup_method(self):
        self.emb = MockEmbedder(dim=128)
        self.store = MemoryStore(collection_name=_unique_col())

    def test_add_and_count(self):
        m = Memory(content="test memory")
        self.store.add(m, self.emb.embed(m.content))
        assert self.store.count() == 1

    def test_add_multiple(self):
        for i in range(5):
            m = Memory(content=f"memory {i}")
            self.store.add(m, self.emb.embed(m.content))
        assert self.store.count() == 5

    def test_search_returns_results(self):
        m = Memory(content="Python programming language")
        self.store.add(m, self.emb.embed(m.content))
        results = self.store.search(self.emb.embed("Python"), limit=5)
        assert len(results) == 1
        assert results[0][0].content == "Python programming language"

    def test_delete(self):
        m = Memory(content="to delete")
        self.store.add(m, self.emb.embed(m.content))
        assert self.store.count() == 1
        self.store.delete(m.memory_id)
        assert self.store.count() == 0

    def test_get_all(self):
        for content in ["a", "b", "c"]:
            m = Memory(content=content, memory_type="semantic")
            self.store.add(m, self.emb.embed(content))
        all_mems = self.store.get_all()
        assert len(all_mems) == 3

    def test_get_all_with_type_filter(self):
        m1 = Memory(content="episodic mem", memory_type="episodic")
        m2 = Memory(content="semantic mem", memory_type="semantic")
        self.store.add(m1, self.emb.embed(m1.content))
        self.store.add(m2, self.emb.embed(m2.content))
        semantic = self.store.get_all(memory_types=["semantic"])
        assert len(semantic) == 1
        assert semantic[0].memory_type == "semantic"

    def test_clear(self):
        m = Memory(content="test")
        self.store.add(m, self.emb.embed(m.content))
        self.store.clear()
        assert self.store.count() == 0

    def test_search_empty_store_returns_empty(self):
        results = self.store.search(self.emb.embed("query"))
        assert results == []

    def test_tags_preserved(self):
        m = Memory(content="test", tags=["x", "y", "z"])
        self.store.add(m, self.emb.embed(m.content))
        all_mems = self.store.get_all()
        assert all_mems[0].tags == ["x", "y", "z"]

    def test_importance_preserved(self):
        m = Memory(content="test", importance=0.85)
        self.store.add(m, self.emb.embed(m.content))
        all_mems = self.store.get_all()
        assert abs(all_mems[0].importance - 0.85) < 0.001


# ─── Retriever ────────────────────────────────────────────────────────────────

class TestRetriever:
    def test_score_sorts_descending(self):
        now = time.time()
        memories = [
            (Memory(content="a", importance=0.9, created_at=now), 0.1),
            (Memory(content="b", importance=0.1, created_at=now), 0.9),
        ]
        scored = score_memories(memories)
        assert scored[0].final_score >= scored[1].final_score

    def test_recent_memory_scores_higher(self):
        now = time.time()
        old = Memory(content="old", created_at=now - 30 * 86400)
        new = Memory(content="new", created_at=now)
        scored = score_memories([(old, 0.2), (new, 0.2)])
        new_scores = [s for s in scored if s.memory.content == "new"]
        old_scores = [s for s in scored if s.memory.content == "old"]
        assert new_scores[0].recency_score > old_scores[0].recency_score

    def test_all_scores_in_range(self):
        now = time.time()
        memories = [(Memory(content=f"m{i}", created_at=now), 0.5) for i in range(5)]
        scored = score_memories(memories)
        for s in scored:
            assert 0.0 <= s.final_score <= 1.0

    def test_empty_input_returns_empty(self):
        assert score_memories([]) == []


# ─── MockSummarizer ───────────────────────────────────────────────────────────

class TestMockSummarizer:
    def test_summarize_returns_string(self):
        s = MockSummarizer()
        mems = [Memory(content="fact one"), Memory(content="fact two")]
        result = s.summarize(mems)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_summarize_empty_returns_empty(self):
        s = MockSummarizer()
        assert s.summarize([]) == ""

    def test_summarize_mentions_count(self):
        s = MockSummarizer()
        mems = [Memory(content=f"mem {i}") for i in range(4)]
        result = s.summarize(mems)
        assert "4" in result


# ─── MemoryWeaver Integration ─────────────────────────────────────────────────

class TestMemoryWeaver:
    def setup_method(self):
        self.weaver = MemoryWeaver(use_mock=True, collection_name=_unique_col())

    def test_remember_returns_memory(self):
        m = self.weaver.remember("User likes dark mode")
        assert isinstance(m, Memory)
        assert m.content == "User likes dark mode"

    def test_remember_stores_type(self):
        m = self.weaver.remember("fact", memory_type="semantic")
        assert m.memory_type == "semantic"

    def test_remember_clamps_importance(self):
        m = self.weaver.remember("test", importance=1.5)
        assert m.importance == 1.0
        m2 = self.weaver.remember("test2", importance=-0.5)
        assert m2.importance == 0.0

    def test_recall_returns_scored(self):
        self.weaver.remember("Python is my favorite language")
        results = self.weaver.recall("programming language")
        assert len(results) >= 1

    def test_recall_empty_store(self):
        results = self.weaver.recall("anything")
        assert results == []

    def test_recall_respects_limit(self):
        for i in range(10):
            self.weaver.remember(f"memory {i}")
        results = self.weaver.recall("memory", limit=3)
        assert len(results) <= 3

    def test_recall_type_filter(self):
        self.weaver.remember("episodic thing", memory_type="episodic")
        self.weaver.remember("semantic fact", memory_type="semantic")
        results = self.weaver.recall("thing", memory_types=["episodic"])
        assert all(sm.memory.memory_type == "episodic" for sm in results)

    def test_forget(self):
        m = self.weaver.remember("to forget")
        ok = self.weaver.forget(m.memory_id)
        assert ok
        assert self.weaver.stats()["total"] == 0

    def test_forget_invalid_id(self):
        result = self.weaver.forget("non-existent-id")
        assert isinstance(result, bool)

    def test_stats_counts(self):
        self.weaver.remember("ep", memory_type="episodic")
        self.weaver.remember("sem", memory_type="semantic")
        self.weaver.remember("proc", memory_type="procedural")
        s = self.weaver.stats()
        assert s["total"] == 3
        assert s["by_type"]["episodic"] == 1

    def test_compress_reduces_count(self):
        for i in range(5):
            m = self.weaver.remember(f"old memory {i}")
            # Backdate to simulate old memories
            m.created_at = 0
            self.weaver._store.delete(m.memory_id)
            emb = self.weaver._embedder.embed(m.content)
            self.weaver._store.add(m, emb)
        n = self.weaver.compress(older_than_days=0)
        assert n == 5
        assert self.weaver.stats()["total"] == 1  # 5 → 1 summary

    def test_compress_marks_summarized(self):
        for i in range(3):
            m = self.weaver.remember(f"old {i}")
            m.created_at = 0
            self.weaver._store.delete(m.memory_id)
            self.weaver._store.add(m, self.weaver._embedder.embed(m.content))
        self.weaver.compress(older_than_days=0)
        mems = self.weaver._store.get_all()
        assert mems[0].is_summarized is True

    def test_compress_nothing_when_fresh(self):
        self.weaver.remember("fresh memory")
        n = self.weaver.compress(older_than_days=7)
        assert n == 0

    def test_inject_context_augments_prompt(self):
        self.weaver.remember("User prefers Python", memory_type="semantic", importance=0.9)
        result = self.weaver.inject_context("Help me code.", "Python preference")
        assert "Help me code." in result

    def test_inject_context_empty_store(self):
        result = self.weaver.inject_context("original prompt", "query")
        assert result == "original prompt"

    def test_export_json(self):
        self.weaver.remember("export test")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            n = self.weaver.export_json(path)
            assert n == 1
            with open(path) as f:
                data = json.load(f)
            assert len(data) == 1
            assert data[0]["content"] == "export test"
        finally:
            os.unlink(path)

    def test_clear(self):
        self.weaver.remember("mem 1")
        self.weaver.remember("mem 2")
        self.weaver.clear()
        assert self.weaver.stats()["total"] == 0
