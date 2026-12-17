"""Compare warm retrieval with and without local context. Optional JSONL rows:
{"query": "When is registration?", "relevant_ids": ["verified-chunk-id"]}
Use exhaustive relevance labels for meaningful precision/recall.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag.services.retrieval import Retriever

QUESTIONS = [
    "Hostel fee structure for BTech",
    "How to apply for PhD admission?",
    "Academic calendar semester dates",
    "Training and placement contact",
    "Mess fees kitni hai?",
    "Scholarship eligibility for students",
]


class MeasuredRetriever(Retriever):
    used_index = False

    async def _local_context(self, *args):
        result = await super()._local_context(*args)
        self.used_index = result is not None
        return result


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    cases = [{"query": q} for q in QUESTIONS]
    if args.cases:
        cases = [
            json.loads(line)
            for line in args.cases.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
    if not cases or args.repeat < 1:
        parser.error("Provide at least one question and a positive repeat count")
    times = {"remote": [], "optimized": []}
    async with MeasuredRetriever.open() as service:
        if not service.index_count:
            parser.error("Build the local context index first")
        remote = Retriever(service.client, service.embedder)
        await service.retrieve("campus", 1, context_size=0)
        for iteration in range(args.repeat):
            for i, case in enumerate(cases):
                service.used_index = False
                result = {}
                pair = [("remote", remote), ("optimized", service)]
                if (i + iteration) % 2:
                    pair.reverse()
                for name, runner in pair:
                    start = perf_counter()
                    hits = await runner.retrieve(case["query"], args.k)
                    elapsed = round((perf_counter() - start) * 1000)
                    times[name].append(elapsed)
                    anchors = [h.id for h in hits]
                    contexts = [(h.id, c.id) for h in hits for c in h.context]
                    result[name] = (anchors, contexts)
                a, c = result["remote"]
                b, d = result["optimized"]
                row = {
                    "query": case["query"],
                    "used_index": service.used_index,
                    "remote_ms": times["remote"][-1],
                    "optimized_ms": times["optimized"][-1],
                    "same_order": a == b and c == d,
                    "anchor_overlap": len(set(a) & set(b)),
                    "remote_anchors": len(a),
                    "context_overlap": len(set(c) & set(d)),
                    "remote_contexts": len(c),
                }
                gold = set(case.get("relevant_ids", []))
                if gold:
                    for name, (anchors, ctx) in result.items():
                        row[name + "_precision_at_k"] = (
                            len(gold.intersection(anchors)) / args.k
                        )
                        row[name + "_evidence_recall"] = len(
                            gold.intersection(set(anchors) | {pid for _, pid in ctx})
                        ) / len(gold)
                print(json.dumps(row), flush=True)
    print(
        json.dumps(
            {"median_ms": {name: median(values) for name, values in times.items()}}
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
