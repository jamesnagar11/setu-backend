"""Read-only parser comparison with the existing corpus as distractors."""

import csv
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag.ingestion.chunkings.rules import chunks
from app.rag.ingestion.loaders.html import extract_html
from app.rag.ingestion.loaders.layout import assemble_rows
from app.rag.services.embed.local import Embedder
from app.rag.services.passages import heading
from app.rag.services.retrieval import Chunk
from app.rag.services.retrieval.hybrid import CrossEncoder, fuse
from app.rag.services.retrieval.index import readonly
from app.rag.services.retrieval.lexical import rank_bodies
from app.rag.services.retrieval.terms import abbreviations, phonetic_index
from app.workflow.intent import Intent
from app.workflow.nodes.retrieval import select_anchors
from scripts.campus_cases import CASES as BASE_CASES

CASES = list(BASE_CASES)
ROOT = Path("data/ingestion-fresh")


def key(url):
    return url.replace("/index.php/", "/")


def fixed(rows, tokenizer, width=144):
    # Same de-noised extracted text, non-overlapping tokenizer windows per URL.
    from itertools import groupby

    for url, records in groupby(rows, key=lambda r: r[0]):
        group = list(records)
        title = group[0][3].split(" › ")[0]
        text = "\n".join(r[1] for r in group)
        offsets = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        for i in range(0, len(offsets), width):
            body = text[offsets[i][0] : offsets[min(i + width, len(offsets)) - 1][1]]
            yield (url, body, title + "\n" + body, title, "prose")


def sample(db, model):
    with Path("data/iiitbh_urls.csv").open(encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    first = [r["url"] for r in manifest[:20]]
    print(
        "first 20 targets",
        Counter(
            db.execute("select status from jobs where url=?", (u,)).fetchone()
            for u in first
        ),
        flush=True,
    )
    urls = list(dict.fromkeys(r["found_on"] for r in manifest))[:20]
    urls += first
    if "--compare" in sys.argv:
        urls = []
    urls += [
        u
        for (u,) in db.execute("select url from extracted")
        if any(u.endswith("/" + r[0]) for r in CASES)
    ]
    selected = set()
    variants = [[], []]
    for url in sorted(set(urls), key=lambda s: (len(s), s)):
        if key(url) in selected:
            continue
        result = db.execute(
            "select title,blocks,mime,digest from extracted join assets using(url) where url=?",
            (url,),
        ).fetchone()
        if not result:
            continue
        title, raw, mime, digest = result
        blocks = json.loads(raw)
        selected.add(key(url))
        for i, out in enumerate(variants):
            if i and mime == "text/html":
                src = ROOT / "originals" / digest
                if src.is_file():
                    title, blocks, _ = extract_html(src.read_bytes(), url)
            elif i and mime == "application/pdf":
                blocks = assemble_rows(blocks)
            for r in chunks(
                url,
                title,
                blocks,
                model.tokenizer,
                target_tokens=144,
                structured=bool(i),
            ):
                if (
                    not i
                    and r["kind"] == "list"
                    and r["heading_path"]
                    and r["heading_path"][-1].casefold()
                    in {"breadcrumb", "useful links", "visitors", "connect with us"}
                ):
                    continue
                if r["search_role"] == "body":
                    out.append(
                        (
                            url,
                            r["original_text"],
                            r["text"],
                            heading(title, r["heading_path"]),
                            r["kind"],
                        )
                    )
    print("sample", len(selected), "sources", list(map(len, variants)), flush=True)
    if "--compare" in sys.argv:
        variants = [list(fixed(variants[1], model.tokenizer)), variants[1]]
        print("fixed vs structured", list(map(len, variants)))
    return selected, variants


def run():
    if "--compare" in sys.argv:
        from scripts.campus_cases import EXTRA

        CASES.extend(EXTRA)
    torch.set_num_threads(4)
    model = Embedder()
    ranker = CrossEncoder()
    with closing(readonly(ROOT / "live/catalog.sqlite")) as db:
        selected, variants = sample(db, model)
    rows = []
    vectors = []
    with (
        closing(readonly(Path("data/context.sqlite"))) as ctx,
        closing(readonly(Path("data/bm25_v2.sqlite"))) as lex,
    ):
        meta = {
            pid: json.loads(m) for pid, m in lex.execute("select id,meta from passages")
        }
        for pid, vec in ctx.execute("select id,vector from points"):
            m = meta[pid]
            if key(m["source_url"]) in selected or m["search_role"] != "body":
                continue
            body = m.get("original_text")
            if not body:
                continue
            label = heading(m.get("title"), m.get("heading_path") or [])
            rows.append((m["source_url"], body, label + "\n" + body, label, m["kind"]))
            vectors.append(np.frombuffer(vec, dtype=np.float32))
    print("background", len(rows), flush=True)
    queries = [
        (suffix, terms.split("|"), q) for suffix, terms, *qs in CASES for q in qs
    ]
    positives = len(queries)
    negatives = [
        "Which lab has ZXQ99287?",
        "कौन सी लैब में XZY95777 है?",
        "ZXY83001 kit kis lab me hai?",
    ]
    queries.extend(("", [], q) for q in negatives)
    qv = np.array([model.encode_query(q) for _, _, q in queries], dtype="f")
    cache = {}
    for i, extra in enumerate(variants):
        inputs = sorted({x[2] for x in extra} - cache.keys(), key=lambda s: (len(s), s))
        directory = Path(".pytest_cache/setu-audit")
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (
            hashlib.sha256(json.dumps(inputs).encode()).hexdigest() + ".npy"
        )
        if target.exists():
            cache.update(zip(inputs, np.load(target, allow_pickle=False), strict=True))
        for start in range(0, 0 if target.exists() else len(inputs), 24):
            batch = inputs[start : start + 24]
            cache.update(zip(batch, model.encode(batch), strict=True))
        if not target.exists():
            np.save(target, np.array([cache[t] for t in inputs], dtype="f"))
        scores = qv @ np.asarray(vectors + [cache[x[2]] for x in extra], dtype="f").T
        if "--diagnose" in sys.argv and i == 0:
            continue
        records = rows + extra
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(
                "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, hash UNINDEXED, body, heading, tokenize='porter unicode61 categories ''L* N* M*'' ')"
            )
            db.executemany(
                "insert into docs values(?,'',?,?)",
                (
                    (j, r[1], r[3] + " " + abbreviations(r[1]))
                    for j, r in enumerate(records)
                ),
            )
            phonetic_index(db)
            results = []
            metrics = []
            elapsed = []
            for qi, (suffix, terms, q) in enumerate(queries):
                if "--diagnose" in sys.argv and qi not in [7, 9, 19, 22, 37]:
                    continue
                t = perf_counter()

                def part(j, qi=qi, records=records, scores=scores):
                    url, body, text, label, kind = records[j]
                    return Chunk(
                        str(j),
                        text,
                        float(scores[qi, j]),
                        {
                            "source_url": url,
                            "original_text": body,
                            "heading_path": [label],
                            "kind": kind,
                        },
                    )

                def hit(parts, suffix=suffix, terms=terms):
                    return any(
                        p.metadata["source_url"].endswith("/" + suffix)
                        and all(
                            re.search(
                                re.escape(term.casefold())
                                + (r"(?!\d)" if term.endswith(".") else ""),
                                " ".join(
                                    p.metadata["original_text"].casefold().split()
                                ),
                            )
                            for term in terms
                        )
                        for p in parts
                    )

                dense = [part(j) for j in np.argsort(-scores[qi])[:20]]
                sparse = [
                    replace(part(int(j)), lexical_match=complete)
                    for j, _, complete in rank_bodies(db, q, 20)
                ]
                fused = fuse(dense, sparse, 20, q)
                ranked = ranker._rank(q, fused, 12)
                chosen = select_anchors(
                    ranked, Intent.LIST if qi // 3 in (0, 4) else Intent.FACT, q
                )
                if "--diagnose" in sys.argv:
                    from app.rag.services.retrieval.terms import groups
                    from app.workflow.support import assess

                    print(suffix, q, groups(q))
                    print(
                        "best dense rank",
                        next(
                            (
                                r
                                for r, j in enumerate(np.argsort(-scores[qi]), 1)
                                if hit([part(j)])
                            ),
                            None,
                        ),
                    )
                    print(
                        [
                            (
                                p.metadata["source_url"].split("/")[-1],
                                round(p.support_score, 3),
                                hit([p]),
                                p.metadata["original_text"][:42],
                            )
                            for p in assess(ranked, Intent.FACT, q)[:5]
                        ]
                    )
                    continue
                if qi >= 39 and qi < positives:
                    gold = [
                        p
                        for p in chosen
                        if p.metadata["source_url"].endswith("/" + suffix)
                    ]
                    content = " ".join(
                        " ".join(p.metadata["original_text"].casefold().split())
                        for p in gold
                    )
                    elapsed.append(1000 * (perf_counter() - t))
                    metrics.append(
                        [
                            hit(chosen[:1]),
                            hit(chosen),
                            sum(t.casefold() in content for t in terms) / len(terms),
                            sum(hit([p]) for p in chosen),
                            len(chosen),
                            next(
                                (1 / r for r, p in enumerate(chosen, 1) if hit([p])), 0
                            ),
                            sum(len(p.metadata["original_text"]) for p in chosen),
                        ]
                    )
                if qi >= positives:
                    print(
                        "negative",
                        i,
                        qi - positives,
                        "anchors",
                        len(chosen),
                        flush=True,
                    )
                    continue
                if qi < 3:
                    print(
                        "diagnostic",
                        [
                            (
                                p.metadata["source_url"].split("/")[-1],
                                p.text[:32],
                                round(p.support_score, 3),
                            )
                            for p in chosen
                        ],
                        flush=True,
                    )
                results.append(
                    [
                        int(hit(stage))
                        for stage in (dense, sparse, fused, ranked[:5], chosen)
                    ]
                )
                if qi % 3 == 2:
                    print(
                        i,
                        suffix,
                        ["".join(map(str, a)) for a in results[-3:]],
                        round((perf_counter() - t) * 1000),
                        flush=True,
                    )
            if metrics:
                m = np.array(metrics)
                print(
                    "top1 hit completeness matching selected reciprocal_rank characters"
                )
                print("offline stage ms p50 p95", np.percentile(elapsed, [50, 95]))
                print(
                    "new cases",
                    m.sum(axis=0),
                    "per-language",
                    m.reshape(-1, 3, 7).sum(axis=0),
                )
                print(
                    "new stages", np.array(results[39:]).reshape(-1, 3, 5).sum(axis=0)
                )
            if not results:
                continue
            print(
                "held out",
                np.array(results[3:39]).reshape(-1, 3, 5).sum(axis=0),
                flush=True,
            )


if __name__ == "__main__":
    run()
