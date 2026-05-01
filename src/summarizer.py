"""Memory summarizer — compresses multiple memories via LLM."""

import os
from typing import Protocol, runtime_checkable

from src.config import DEFAULT_SUMMARIZER_MODEL
from src.models import Memory


@runtime_checkable
class SummarizerProtocol(Protocol):
    def summarize(self, memories: list[Memory]) -> str: ...


class OpenAISummarizer:
    """Calls GPT-4o-mini to compress a list of memories into one paragraph."""

    def __init__(self, model: str = DEFAULT_SUMMARIZER_MODEL) -> None:
        from openai import OpenAI
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model

    def summarize(self, memories: list[Memory]) -> str:
        if not memories:
            return ""
        combined = "\n".join(
            f"- [{m.memory_type}] {m.content}" for m in memories
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize these agent memories into a single concise paragraph. "
                        "Preserve all key facts, preferences, and context. "
                        "Be specific — do not omit important details."
                    ),
                },
                {"role": "user", "content": combined},
            ],
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()


class MockSummarizer:
    """Deterministic summarizer for offline testing."""

    def summarize(self, memories: list[Memory]) -> str:
        if not memories:
            return ""
        snippets = " | ".join(m.content[:50] for m in memories[:5])
        return f"[Compressed {len(memories)} memories]: {snippets}"
