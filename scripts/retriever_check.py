"""Inspect raw dense cosine scores. For workflow support scores use hybrid_check.py."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client.http.exceptions import ResponseHandlingException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.rag.services.retrieval import Filters, Retriever
from app.rag.services.vectordb.store import Store, dns_failure


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?")
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Ask multiple questions in one process",
    )
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--context-size", type=int, default=2)
    parser.add_argument(
        "--exact",
        action="store_true",
        help="Use exhaustive cosine search for comparison",
    )
    parser.add_argument(
        "--remote-only",
        action="store_true",
        help="Bypass the optional local context index",
    )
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
        if not args.query and not args.interactive:
            return
    if not args.query and not args.interactive:
        parser.error("provide a question")
    if not args.json:
        print(
            "Raw cosine only. Use scripts/hybrid_check.py for workflow evidence and support scores.",
            file=sys.stderr,
        )
    filters = Filters(**{f.name: getattr(args, f.name) for f in fields(Filters)})
    async with Retriever.open(local_context=not args.remote_only) as service:
        query = args.query
        while True:
            if query:
                try:
                    hits = await service.retrieve(
                        query,
                        args.k,
                        filters=filters,
                        context_size=args.context_size,
                        exact=args.exact,
                    )
                except ValueError as exc:
                    if not args.interactive:
                        raise
                    print(exc, file=sys.stderr)
                else:
                    show_results(hits, args.json)
            if not args.interactive:
                break
            print("Question (/quit to exit)> ", file=sys.stderr, end="", flush=True)
            line = sys.stdin.readline()
            if not line or line.strip().lower() in {"/quit", "/exit"}:
                break
            query = line.strip()


def show_results(hits, as_json):
    if as_json:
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
    if hasattr(sys.stdout, "reconfigure") and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        asyncio.run(main())
    except ResponseHandlingException as exc:
        if not dns_failure(exc):
            raise
        sys.exit(
            "DNS lookup failed while connecting to Qdrant. Check your network, "
            "DNS settings and QDRANT_CLUSTER_ENDPOINT in .env, then retry. "
            "The local context index requires a live Qdrant connection."
        )
