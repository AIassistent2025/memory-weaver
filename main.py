"""MemoryWeaver CLI — long-term memory for AI agents."""

import argparse
import json
import sys

from src.weaver import MemoryWeaver


def _make_weaver(args: argparse.Namespace) -> MemoryWeaver:
    use_mock = getattr(args, "mock", False)
    persist = getattr(args, "db", None)
    return MemoryWeaver(use_mock=use_mock, persist_dir=persist)


def cmd_remember(args: argparse.Namespace) -> None:
    weaver = _make_weaver(args)
    mem = weaver.remember(
        content=args.content,
        memory_type=args.type,
        importance=args.importance,
        tags=args.tags or [],
    )
    print(f"✓ Stored [{mem.memory_type}] id={mem.memory_id[:8]}…")


def cmd_recall(args: argparse.Namespace) -> None:
    weaver = _make_weaver(args)
    results = weaver.recall(args.query, limit=args.limit)
    if not results:
        print("No memories found.")
        return
    print(f"\nTop {len(results)} memories for: '{args.query}'\n")
    for i, sm in enumerate(results, 1):
        m = sm.memory
        print(f"  {i}. [{m.memory_type}] score={sm.final_score:.3f}")
        print(f"     {m.content}")
        print(f"     id={m.memory_id[:8]}… importance={m.importance}")
    print()


def cmd_stats(args: argparse.Namespace) -> None:
    weaver = _make_weaver(args)
    s = weaver.stats()
    print(f"\nMemory Store Stats")
    print(f"  Total     : {s['total']}")
    print(f"  Summarized: {s['summarized']}")
    for t, count in s["by_type"].items():
        print(f"  {t:12}: {count}")
    print()


def cmd_compress(args: argparse.Namespace) -> None:
    weaver = _make_weaver(args)
    n = weaver.compress(older_than_days=args.days)
    if n:
        print(f"✓ Compressed {n} memories into 1 summary entry.")
    else:
        print("Nothing to compress (need 2+ memories older than threshold).")


def cmd_export(args: argparse.Namespace) -> None:
    weaver = _make_weaver(args)
    n = weaver.export_json(args.output)
    print(f"✓ Exported {n} memories to {args.output}")


def cmd_demo(args: argparse.Namespace) -> None:
    print("\n=== MemoryWeaver Demo (offline / mock mode) ===\n")
    weaver = MemoryWeaver(use_mock=True)

    # Store memories
    weaver.remember("User prefers Python over JavaScript for backend work",
                    memory_type="semantic", importance=0.9, tags=["language", "preference"])
    weaver.remember("Discussed Q4 revenue analysis on 2024-11-15; result: $2.4M (+12%)",
                    memory_type="episodic", importance=0.8, tags=["finance", "Q4"])
    weaver.remember("User's company uses PostgreSQL 15 on AWS RDS",
                    memory_type="semantic", importance=0.7, tags=["infra", "database"])
    weaver.remember("Prefer concise bullet-point answers over long paragraphs",
                    memory_type="procedural", importance=0.85, tags=["style"])
    weaver.remember("User is building a multi-agent orchestration system",
                    memory_type="episodic", importance=0.9, tags=["project"])

    print(f"Stored 5 memories.")
    print(f"Stats: {weaver.stats()}\n")

    # Recall
    print("Recall: 'programming language preference'")
    for sm in weaver.recall("programming language preference", limit=3):
        print(f"  [{sm.memory.memory_type}] score={sm.final_score:.3f} — {sm.memory.content}")

    print("\nRecall: 'database infrastructure'")
    for sm in weaver.recall("database infrastructure", limit=3):
        print(f"  [{sm.memory.memory_type}] score={sm.final_score:.3f} — {sm.memory.content}")

    # Inject context
    original = "Help me design the data layer for my project."
    augmented = weaver.inject_context(original, "database project architecture")
    print(f"\nInjected context:\n{augmented}")

    # Compress
    n = weaver.compress(older_than_days=0)   # compress all (age=0 for demo)
    print(f"\nCompressed {n} memories into 1 summary.")
    print(f"Stats after: {weaver.stats()}")
    print("\n=== Demo complete ===\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="MemoryWeaver — long-term memory for AI agents")
    parser.add_argument("--db", metavar="DIR", help="ChromaDB persist directory (default: in-memory)")
    parser.add_argument("--mock", action="store_true", help="Use offline mock embedder/summarizer")
    sub = parser.add_subparsers(dest="command", required=True)

    # remember
    p = sub.add_parser("remember", help="Store a new memory")
    p.add_argument("content", help="Memory text")
    p.add_argument("--type", default="episodic", choices=["episodic", "semantic", "procedural"])
    p.add_argument("--importance", type=float, default=0.5)
    p.add_argument("--tags", nargs="*", metavar="TAG")

    # recall
    p = sub.add_parser("recall", help="Search memories")
    p.add_argument("query", help="Search query")
    p.add_argument("--limit", type=int, default=5)

    # stats
    sub.add_parser("stats", help="Show memory store statistics")

    # compress
    p = sub.add_parser("compress", help="Compress old memories via LLM summarization")
    p.add_argument("--days", type=float, default=7.0, help="Compress memories older than N days")

    # export
    p = sub.add_parser("export", help="Export all memories to JSON")
    p.add_argument("--output", default="memories.json", metavar="FILE")

    # demo
    sub.add_parser("demo", help="Run offline demo scenario")

    args = parser.parse_args()
    {
        "remember": cmd_remember,
        "recall": cmd_recall,
        "stats": cmd_stats,
        "compress": cmd_compress,
        "export": cmd_export,
        "demo": cmd_demo,
    }[args.command](args)


if __name__ == "__main__":
    main()
