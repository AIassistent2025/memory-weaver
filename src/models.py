"""Memory data model."""

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

# Supported memory types
MEMORY_TYPES = ("episodic", "semantic", "procedural")
MemoryType = str


@dataclass
class Memory:
    """A single agent memory entry."""

    content: str
    memory_type: MemoryType = "episodic"
    importance: float = 0.5          # 0.0 (trivial) → 1.0 (critical)
    tags: list[str] = field(default_factory=list)

    # Auto-assigned
    memory_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    is_summarized: bool = False
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "content": self.content,
            "memory_type": self.memory_type,
            "importance": self.importance,
            "tags": self.tags,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "is_summarized": self.is_summarized,
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Memory":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})
