"""MemoryWeaver Streamlit Dashboard."""

import os
import streamlit as st
from src.weaver import MemoryWeaver
from src.models import MEMORY_TYPES

st.set_page_config(page_title="MemoryWeaver", page_icon="🧠", layout="wide")
st.title("🧠 MemoryWeaver")
st.caption("Long-term memory layer for AI agents — store, retrieve, compress, inject")

# Session state
if "weaver" not in st.session_state:
    st.session_state.weaver = MemoryWeaver(use_mock=not bool(os.getenv("OPENAI_API_KEY")))

weaver: MemoryWeaver = st.session_state.weaver

tab1, tab2, tab3, tab4 = st.tabs(["💾 Store Memory", "🔍 Recall", "⚙️ Manage", "ℹ️ About"])

# ─── Tab 1: Store ─────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Store a new memory")
    content = st.text_area("Memory content", height=100,
                            placeholder="User prefers concise bullet-point answers...")
    col1, col2, col3 = st.columns(3)
    with col1:
        mtype = st.selectbox("Type", MEMORY_TYPES)
    with col2:
        importance = st.slider("Importance", 0.0, 1.0, 0.5, 0.05)
    with col3:
        tags_input = st.text_input("Tags (comma-separated)", placeholder="style, preference")

    if st.button("💾 Store", type="primary") and content:
        tags = [t.strip() for t in tags_input.split(",") if t.strip()]
        mem = weaver.remember(content, memory_type=mtype, importance=importance, tags=tags)
        st.success(f"Stored! id=`{mem.memory_id[:12]}…`")
        st.rerun()

    st.divider()
    s = weaver.stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Memories", s["total"])
    c2.metric("Summarized", s["summarized"])
    c3.metric("Types", len(s["by_type"]))
    if s["by_type"]:
        st.bar_chart(s["by_type"])

# ─── Tab 2: Recall ────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Search memories")
    query = st.text_input("Query", placeholder="programming language preference")
    col1, col2 = st.columns(2)
    with col1:
        limit = st.slider("Max results", 1, 10, 5)
    with col2:
        type_filter = st.multiselect("Filter by type", list(MEMORY_TYPES))

    if st.button("🔍 Search", type="primary") and query:
        results = weaver.recall(query, limit=limit,
                                memory_types=type_filter if type_filter else None)
        if not results:
            st.info("No memories found.")
        else:
            for i, sm in enumerate(results, 1):
                m = sm.memory
                with st.expander(
                    f"#{i} [{m.memory_type}] score={sm.final_score:.3f} "
                    f"— {m.content[:60]}…",
                    expanded=(i == 1),
                ):
                    st.write(m.content)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Relevance", f"{sm.relevance_score:.3f}")
                    c2.metric("Recency", f"{sm.recency_score:.3f}")
                    c3.metric("Importance", f"{m.importance:.2f}")
                    if m.tags:
                        st.write("Tags:", ", ".join(m.tags))
                    if st.button("🗑 Forget", key=f"forget_{m.memory_id}"):
                        weaver.forget(m.memory_id)
                        st.rerun()

    st.divider()
    st.subheader("Context Injection Preview")
    inject_prompt = st.text_area("Original prompt", height=80,
                                  placeholder="Help me design the data layer for my project.")
    inject_query = st.text_input("Query for memory retrieval", placeholder="database architecture")
    if st.button("Inject Context") and inject_prompt and inject_query:
        augmented = weaver.inject_context(inject_prompt, inject_query)
        st.code(augmented, language=None)

# ─── Tab 3: Manage ────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Compression & Export")

    col1, col2 = st.columns(2)
    with col1:
        days = st.number_input("Compress memories older than (days)", value=7.0, step=1.0)
        compress_type = st.selectbox("Memory type to compress", ["all"] + list(MEMORY_TYPES))
        if st.button("⚙️ Compress"):
            n = weaver.compress(
                older_than_days=days,
                memory_type=None if compress_type == "all" else compress_type,
            )
            if n:
                st.success(f"Compressed {n} memories into 1 summary.")
            else:
                st.info("Nothing to compress.")
            st.rerun()

    with col2:
        export_path = st.text_input("Export path", value="memories.json")
        if st.button("📤 Export JSON"):
            n = weaver.export_json(export_path)
            st.success(f"Exported {n} memories to {export_path}")

    st.divider()
    if st.button("🗑 Clear All Memories", type="secondary"):
        weaver.clear()
        st.warning("All memories cleared.")
        st.rerun()

# ─── Tab 4: About ─────────────────────────────────────────────────────────────
with tab4:
    st.subheader("About MemoryWeaver")
    st.markdown("""
MemoryWeaver gives AI agents a long-term memory that persists across sessions.

### Memory Types

| Type | Description | Example |
|------|-------------|---------|
| **episodic** | Specific events & conversations | "Discussed Q4 on Nov 15" |
| **semantic** | General facts & preferences | "User prefers Python" |
| **procedural** | How-to knowledge | "Use bullet points for answers" |

### Ranking Formula

```
final_score = relevance × 0.5 + recency × 0.3 + importance × 0.2
```

- **relevance** — cosine similarity between query and memory embeddings
- **recency** — exponential decay with 7-day half-life
- **importance** — user-assigned priority (0.0 → 1.0)

### Tech Stack

| Component | Technology |
|-----------|-----------|
| Vector storage | ChromaDB (in-memory or persistent) |
| Embeddings | OpenAI text-embedding-3-small (or Mock offline) |
| Summarization | GPT-4o-mini (or Mock offline) |
| Dashboard | Streamlit |
    """)
