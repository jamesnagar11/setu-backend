"""Inspect one hybrid search without an account, LLM calls or chat writes."""

import argparse
import asyncio
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import settings
from app.rag.services.retrieval import Retriever
from app.rag.services.retrieval.hybrid import CrossEncoder, fuse
from app.workflow.intent import Decision, Intent, open_classifier
from app.workflow.nodes.retrieval import choose
from app.workflow.policy import POLICIES
from app.workflow.support import assess


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--full", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--intent", type=Intent, choices=list(Intent), default=Intent.OTHER
    )
    group.add_argument(
        "--classify",
        action="store_true",
        help="Send each question to TypeSafe Jev for paid classification",
    )
    args = parser.parse_args()
    encoder = CrossEncoder()
    k, n = settings.SEARCH_CANDIDATES, settings.SEARCH_ANCHORS
    async with Retriever.open() as search, AsyncExitStack() as stack:
        classifier = await open_classifier(stack) if args.classify else None
        if args.classify and not classifier:
            parser.error("Enable INTENT_ENABLED and set TYPESAFE_API_KEY")

        async def ranked(question):
            (vector, dense), sparse = await asyncio.gather(
                search.dense(question, k), search.sparse(question, k)
            )
            candidates = fuse(dense, sparse, k)
            merged = perf_counter()
            hits = (
                await encoder.rank(question, candidates, n)
                if settings.SEARCH_RERANK
                else candidates[:n]
            )
            return vector, hits, merged, perf_counter()

        for query in args.questions:
            start = perf_counter()
            async with asyncio.TaskGroup() as tasks:
                task = tasks.create_task(ranked(query))
                classify = (
                    tasks.create_task(classifier.classify(query, []))
                    if classifier
                    else None
                )
            vector, ranking, merged, done = task.result()
            decision = (
                classify.result()
                if classify
                else Decision(args.intent, reason="manual")
            )
            policy = POLICIES[decision.intent]
            scored = assess(ranking, decision.intent, query)
            best = choose(scored, decision.intent, query)
            joined = perf_counter()
            hits = await search.expand(
                best,
                vector,
                min(settings.SEARCH_SUPPORT, policy.supports),
                relations=policy.relations,
                forward=decision.intent == Intent.PROCEDURE,
            )
            print(
                f"{query} | {decision.intent} ({decision.reason}, confidence={decision.confidence})"
            )
            print(
                f"ranked={len(ranking)} anchors={len(hits)} supports={sum(len(h.context) for h in hits)} soft_target={policy.target}"
            )
            print(
                f"search+fusion={merged - start:.3f}s rerank={done - merged:.3f}s join={joined - done:.3f}s expand={perf_counter() - joined:.3f}s total={perf_counter() - start:.3f}s"
            )
            if args.full:
                for h in scored:
                    print(
                        "candidate",
                        h.id,
                        "dense cosine (when present)",
                        h.score if h.score else None,
                        "rrf",
                        h.fusion_score,
                        "support",
                        h.support_score,
                        "ranking signal (not confidence)",
                        h.relevance,
                        "raw cross-encoder logit",
                        h.rerank_score,
                    )
            if scored and not hits:
                print(
                    "Insufficient support. Nearest matches are diagnostic only and cannot be cited."
                )
                for h in scored[:3]:
                    print(
                        "weak",
                        h.id,
                        "support",
                        round(h.support_score or 0, 3),
                        h.metadata.get("source_url"),
                    )
                    if args.full:
                        print(h.metadata.get("original_text") or h.text)
            for h in hits:
                print(
                    h.id,
                    h.metadata.get("source_url"),
                    "support",
                    round(h.support_score, 3)
                    if h.support_score is not None
                    else "unscored",
                    "body match" if h.lexical_match else "",
                )
                if args.full:
                    for part in (h, *h.context):
                        print(part.relation, part.id, part.text)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
