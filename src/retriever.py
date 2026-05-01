"""Memory retriever — ranks results by relevance, recency, and importance."""

import time
from dataclasses import dataclass

from src.models import Memory


@dataclass
class ScoredMemory:
    memory: Memory
    relevance_score: float   # cosine similarity (0–1)
    recency_score: float     # exponential decay
    final_score: float       # weighted composite


def score_memories(
    raw: list[tuple[Memory, float]],   # (memory, cosine_distance)
    relevance_weight: float = 0.5,
    recency_weight: float = 0.3,
    importance_weight: float = 0.2,
    recency_halflife_days: float = 7.0,
) -> list[ScoredMemory]:
    """Rank memories by a composite score.

    Score = relevance * 0.5 + recency * 0.3 + importance * 0.2

    Recency uses exponential decay: score = 2^(-age_days / halflife)
    """
    now = time.time()
    scored = []

    for memory, distance in raw:
        relevance = max(0.0, 1.0 - distance)
        age_days = (now - memory.created_at) / 86400.0
        recency = 2.0 ** (-age_days / recency_halflife_days)
        final = (
            relevance_weight * relevance
            + recency_weight * recency
            + importance_weight * memory.importance
        )
        scored.append(ScoredMemory(
            memory=memory,
            relevance_score=round(relevance, 4),
            recency_score=round(recency, 4),
            final_score=round(final, 4),
        ))

    return sorted(scored, key=lambda s: s.final_score, reverse=True)
