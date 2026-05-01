# 🧠 MemoryWeaver

Long-term memory layer for AI agents — semantic storage, importance scoring, automatic summarization, and context injection powered by ChromaDB.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![ChromaDB](https://img.shields.io/badge/vector_db-ChromaDB-orange.svg)](https://www.trychroma.com/)

---

## The Problem

Every LLM session starts with a blank slate. Your agent forgets:
- User preferences learned in previous conversations
- Domain facts established during onboarding
- Decisions made in past sessions
- How this user likes to receive information

**MemoryWeaver** gives agents a persistent, searchable, auto-summarizing memory that survives across sessions.

---

## How It Works

```
sequenceDiagram
    participant A as Agent
    participant MW as MemoryWeaver
    participant DB as ChromaDB
    participant LLM as OpenAI

    A->>MW: remember("User prefers Python", importance=0.9)
    MW->>LLM: embed(text) → vector
    MW->>DB: store(vector, metadata)

    A->>MW: inject_context(prompt, "coding preferences")
    MW->>LLM: embed(query) → vector
    MW->>DB: cosine search → top-K matches
    MW->>MW: rank by relevance × recency × importance
    MW-->>A: augmented_prompt with memory block

    Note over MW,DB: After 7 days...
    A->>MW: compress(older_than_days=7)
    MW->>DB: fetch old memories
    MW->>LLM: summarize(old_memories)
    MW->>DB: replace N entries with 1 summary
```

---

## Memory Types

| Type | Description | Example |
|------|-------------|---------|
| **episodic** | Specific events & conversations | "Discussed Q4 revenue on Nov 15" |
| **semantic** | General facts & preferences | "User prefers Python over JS" |
| **procedural** | How-to knowledge | "Always use bullet points" |

---

## Ranking Formula

Every recalled memory gets a composite score:

```
final_score = relevance × 0.5 + recency × 0.3 + importance × 0.2

relevance  = 1 - cosine_distance(query, memory)
recency    = 2^(-age_days / 7)        ← 7-day half-life
importance = user-assigned [0.0, 1.0]
```

---

## Quick Start

```bash
# Install
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Offline demo (no API key needed)
python main.py --mock demo

# Store a memory (needs OPENAI_API_KEY for production)
python main.py remember "User prefers dark mode" --type semantic --importance 0.8

# Search memories
python main.py recall "UI preferences" --limit 5

# Compress old memories
python main.py compress --days 7

# Streamlit dashboard
streamlit run app.py
```

---

## Python API — 4 lines

```python
from src.weaver import MemoryWeaver

weaver = MemoryWeaver()   # uses OpenAI by default; add use_mock=True for offline

# Store
weaver.remember("User prefers Python", memory_type="semantic", importance=0.9)
weaver.remember("Q4 revenue was $2.4M", memory_type="episodic", tags=["finance"])

# Retrieve (ranked by relevance + recency + importance)
memories = weaver.recall("programming language preference", limit=3)

# Inject into prompt
augmented = weaver.inject_context(original_prompt, "coding preferences")
```

---

## Project Structure

```
memory-weaver/
├── src/
│   ├── models.py       # Memory dataclass (episodic/semantic/procedural)
│   ├── embedder.py     # OpenAIEmbedder + MockEmbedder (offline)
│   ├── store.py        # ChromaDB vector storage
│   ├── retriever.py    # Composite ranking (relevance + recency + importance)
│   ├── summarizer.py   # OpenAISummarizer + MockSummarizer (offline)
│   ├── weaver.py       # Main MemoryWeaver class
│   └── config.py       # Default settings
├── tests/
│   └── test_core.py    # 40+ offline unit tests
├── main.py             # CLI (remember / recall / compress / export / demo)
└── app.py              # Streamlit dashboard
```

---

## Offline Mode

All core functionality works without any API key using built-in mocks:

```python
weaver = MemoryWeaver(use_mock=True)   # MockEmbedder + MockSummarizer
```

- **MockEmbedder** — deterministic SHA-256 hash-based vectors (no model download)
- **MockSummarizer** — rule-based compression (no LLM calls)

---

## References

- [ChromaDB Docs](https://docs.trychroma.com/)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)
- [Generative Agents: Interactive Simulacra (Park et al., 2023)](https://arxiv.org/abs/2304.03442)
