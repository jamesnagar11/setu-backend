"""Manual inspection of the campus retriever. Run from the backend root."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.rag.services.retrieval import Filters, Retriever
from app.rag.services.vectordb.store import Store


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--context-size", type=int, default=2)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--setup-indexes",
        action="store_true",
        help="Create missing payload indexes for an existing collection",
    )
    for f in fields(Filters):
        parser.add_argument(
            "--" + f.name.replace("_", "-"), type=int if f.name == "page" else str
        )
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    if args.setup_indexes:
        store = Store()
        try:
            await store.validate_collection()
            await store.ensure_indexes()
            print("Payload indexes ready.", file=sys.stderr)
        finally:
            await store.client.close()
        if not args.query:
            return
    if not args.query:
        parser.error("provide a question")
    filters = Filters(**{f.name: getattr(args, f.name) for f in fields(Filters)})
    async with Retriever.open() as service:
        hits = await service.retrieve(
            args.query, args.k, filters=filters, context_size=args.context_size
        )
    if args.json:
        print(json.dumps([asdict(h) for h in hits], ensure_ascii=False, indent=2))
        return
    if not hits:
        print("No matching chunks.")
    for i, hit in enumerate(hits, 1):
        for part in (hit, *hit.context):
            print(
                f"\n{i}. {part.relation}  cosine={part.score:.4f}  {part.metadata.get('source_url', '')}"
            )
            print(part.text)


if __name__ == "__main__":
    asyncio.run(main())
