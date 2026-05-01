"""Configuration defaults for MemoryWeaver."""

DEFAULT_PERSIST_DIR: str | None = None          # None = ephemeral (in-memory)
DEFAULT_RECALL_LIMIT: int = 5
DEFAULT_COMPRESS_AFTER_DAYS: float = 7.0
DEFAULT_EMBEDDING_MODEL: str = "text-embedding-3-small"
DEFAULT_SUMMARIZER_MODEL: str = "gpt-4o-mini"
