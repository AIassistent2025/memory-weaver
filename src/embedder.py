"""Embedding interface — OpenAI in production, Mock for offline testing."""

import hashlib
import os
from typing import Protocol, runtime_checkable

from src.config import DEFAULT_EMBEDDING_MODEL


@runtime_checkable
class EmbedderProtocol(Protocol):
    dim: int
    def embed(self, text: str) -> list[float]: ...


class OpenAIEmbedder:
    """Calls OpenAI text-embedding-3-small (1536 dims)."""

    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL) -> None:
        from openai import OpenAI
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.dim = 1536

    def embed(self, text: str) -> list[float]:
        response = self.client.embeddings.create(input=[text], model=self.model)
        return response.data[0].embedding


class MockEmbedder:
    """Deterministic embedder — no API key, no downloads.

    Generates a stable vector from text hash. Not semantically meaningful,
    but sufficient for testing all storage and retrieval plumbing.
    """

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        raw = hashlib.sha256(text.encode()).digest()
        repeated = (raw * (self.dim // len(raw) + 1))[: self.dim]
        return [(b - 128) / 128.0 for b in repeated]
