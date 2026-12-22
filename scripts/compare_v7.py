"""Frozen, source-labelled multilingual retrieval test. No live writes."""

import csv
import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import parser_audit as a
from scripts.chunk_review import check

HOLDOUT = "--holdout" in sys.argv


def resolved(q):
    from types import SimpleNamespace

    from app.chat.models import TurnStatus
    from app.workflow.resolution import resolve

    if " >> " not in q:
        return q
    prior, question = q.split(" >> ")
    turn = SimpleNamespace(
        seq=1,
        status=TurnStatus.completed,
        question=prior,
        messages=[{"content": "prior response"}],
        workflow_context={},
    )
    return resolve(SimpleNamespace(question=question, recent=[turn]))[0]


def variants(model, cases):
    with closing(a.readonly(a.ROOT / "live/catalog.sqlite")) as db:
        urls = {}
        for url, digest in db.execute(
            "select url,digest from assets where mime IN ('text/html','application/pdf') order by length(url),url"
        ):
            suffix = url.split("/")[-1]
            if suffix in cases and (a.ROOT / "originals" / digest).exists():
                urls.setdefault(suffix, (url, digest))
        if not HOLDOUT:
            Path("data/v7-required.json").write_text(
                json.dumps(
                    {urls[s][0]: cases[s][0] for s in urls},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf8",
            )
        assert cases.keys() == urls.keys(), cases.keys() - urls.keys()
        rows = []
        docs = []
        for url, digest in urls.values():
            if url.lower().endswith(".pdf"):
                title, raw = db.execute(
                    "SELECT title,blocks FROM extracted WHERE url=?", (url,)
                ).fetchone()
                docs.append((url, title, a.assemble_rows(json.loads(raw))))
                continue
            title, blocks, _ = a.extract_html(
                (a.ROOT / "originals" / digest).read_bytes(), url
            )
            docs.append((url, title, blocks))
            if single or "--v7-only" in sys.argv:
                continue
            records = list(
                a.chunks(
                    url,
                    title,
                    blocks,
                    model.tokenizer,
                    target_tokens=144,
                    structured=True,
                )
            )
            for r in records:
                r.update(mime="text/html", source_aliases=[url])
                if r["search_role"] == "body":
                    rows.append(row(r))
    if rows:
        yield "fixed", list(a.fixed(rows, model.tokenizer)), urls
        yield "v6", rows, urls
    from app.rag.ingestion.publication import prepare, project, separate_assets

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table evidence(url text primary key,data text)")
        for url, title, blocks in docs:
            records = list(
                a.chunks(
                    url,
                    title,
                    list(separate_assets(blocks, url)),
                    model.tokenizer,
                    target_tokens=144,
                    structured=True,
                )
            )
            for r in records:
                r.update(mime="text/html", source_aliases=[url])
            prepare(records, model.tokenizer)
            db.execute("insert into evidence values(?,?)", (url, json.dumps(records)))
        report = project(db)
        print(report, flush=True)
        cleaned = [
            row(p)
            for (data,) in db.execute("select data from evidence")
            for p in json.loads(data)
            if p["search_role"] == "body"
        ]
        yield "v7", cleaned, urls
        if single:
            return
        yield "fixed-clean", list(a.fixed(cleaned, model.tokenizer)), urls


def row(r):
    return (
        r["source_url"],
        r["original_text"],
        r["text"],
        a.heading(r["title"], r["heading_path"]),
        r["kind"],
        r["source_aliases"],
    )


single = HOLDOUT or "--development" in sys.argv


def run():
    with Path(__file__).with_name("v7_cases.tsv").open(encoding="utf8") as f:
        cases = {
            s: (terms.split("|"), qs) for s, terms, *qs in csv.reader(f, delimiter="\t")
        }
    queries = [(s, terms, q) for s, (terms, qs) in cases.items() for q in qs]
    intents = {}
    originals = []
    if HOLDOUT:
        with (
            Path(__file__)
            .with_name("iteration4_holdout.tsv")
            .open(encoding="utf8") as f
        ):
            rows = list(csv.reader(f, delimiter="\t"))
        cases = {s: (t.split("|"), qs) for s, _, t, *qs in rows if s != "-"}
        intents = {s: a.Intent[i] for s, i, *_ in rows}
        queries = [(s, t.split("|"), resolved(q)) for s, _, t, *qs in rows for q in qs]
        originals = [q for _, _, _, *qs in rows for q in qs]
    torch.set_num_threads(4)
    model = a.Embedder()
    ranker = a.CrossEncoder()
    background = []
    vectors = []
    with (
        closing(a.readonly(Path("data/context.sqlite"))) as ctx,
        closing(a.readonly(Path("data/bm25_v2.sqlite"))) as lex,
    ):
        meta = {
            pid: json.loads(m) for pid, m in lex.execute("select id,meta from passages")
        }
        for pid, vec in ctx.execute("select id,vector from points"):
            m = meta[pid]
            if (
                m["source_url"].split("/")[-1] in cases
                or m["search_role"] != "body"
                or not m.get("original_text")
            ):
                continue
            label = a.heading(m.get("title"), m.get("heading_path") or [])
            background.append(
                (
                    m["source_url"],
                    m["original_text"],
                    m["text"] if "text" in m else label + "\n" + m["original_text"],
                    label,
                    m["kind"],
                )
            )
            vectors.append(np.frombuffer(vec, dtype=np.float32))
    print(len(background), "background", flush=True)
    qv = np.array([model.encode_query(q) for _, _, q in queries], dtype="f")
    cache = {}
    for name, extra, urls in variants(model, cases):
        print(name, len(extra), flush=True)
        inputs = sorted({x[2] for x in extra} - cache.keys(), key=lambda s: (len(s), s))
        if inputs:
            cache.update(zip(inputs, model.encode(inputs), strict=True))
        scores = qv @ np.asarray(vectors + [cache[x[2]] for x in extra], dtype="f").T
        records = background + extra
        metrics = []
        trace = []
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(
                "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, hash UNINDEXED, body, heading, tokenize='porter unicode61 categories ''L* N* M*'' ')"
            )
            db.executemany(
                "insert into docs values(?,'',?,?)",
                (
                    (j, r[1], r[3] + " " + a.abbreviations(r[1]))
                    for j, r in enumerate(records)
                ),
            )
            a.phonetic_index(db)
            for qi, (suffix, terms, q) in enumerate(queries):
                url = urls.get(suffix, ("-",))[0]

                def part(j, qi=qi, records=records, scores=scores):
                    u, body, text, label, kind, *aliases = records[j]
                    return a.Chunk(
                        str(j),
                        text,
                        float(scores[qi, j]),
                        {
                            "source_url": u,
                            "source_aliases": aliases[0] if aliases else [u],
                            "original_text": body,
                            "heading_path": [label],
                            "kind": kind,
                        },
                    )

                def hit(parts, url=url, terms=terms):
                    return (
                        check(
                            [
                                p.metadata["original_text"]
                                for p in parts
                                if url in p.metadata["source_aliases"]
                            ],
                            terms,
                        )
                        == "together"
                    )

                t = perf_counter()
                dense = [part(j) for j in np.argsort(-scores[qi])[:20]]
                sparse = [
                    replace(part(int(j)), lexical_match=c)
                    for j, _, c in a.rank_bodies(db, q, 20)
                ]
                fused = a.fuse(dense, sparse, 20, q)
                ranked = ranker._rank(q, fused, 12)
                chosen = a.select_anchors(ranked, intents.get(suffix, a.Intent.FACT), q)
                ms = (perf_counter() - t) * 1000
                if single:
                    stages = [dense, sparse, fused, ranked, chosen]
                    ranks = [
                        next((j for j, p in enumerate(stage, 1) if hit([p])), 0)
                        for stage in stages
                    ]
                    trace.append(
                        {
                            "source": suffix,
                            "question": originals[qi] if originals else q,
                            "query": q,
                            "ranks": ranks,
                            "selected": len(chosen),
                            "ms": ms,
                            "best": [
                                (
                                    p.metadata["source_url"].split("/")[-1],
                                    round(p.relevance or 0, 3),
                                    p.metadata["heading_path"][0][:55],
                                    p.metadata["original_text"][:85],
                                    hit([p]),
                                )
                                for p in ranked
                                if p in ranked[:3] or hit([p])
                            ]
                            if not hit(chosen) and not HOLDOUT
                            else [],
                        }
                    )
                content = [
                    p.metadata["original_text"]
                    for p in chosen
                    if url in p.metadata["source_aliases"]
                ]
                metrics.append(
                    [
                        hit([part(j) for j in range(len(background), len(records))]),
                        hit(fused),
                        hit(chosen[:1]),
                        hit(chosen),
                        sum(check(content, [term]) == "together" for term in terms)
                        / len(terms),
                        sum(hit([p]) for p in chosen),
                        len(chosen),
                        ms,
                    ]
                )
        if single:
            label = "holdout" if HOLDOUT else "development"
            Path(f"data/{label}-trace.json").write_text(
                json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf8"
            )
            negative = [r for r in trace if r["source"] == "-"]
            if negative:
                print(
                    "abstained", sum(not r["selected"] for r in negative), len(negative)
                )
                metrics = metrics[: -len(negative)]
        m = np.array(metrics)
        print(
            name,
            m.sum(axis=0),
            m.reshape(-1, 3, 8).sum(axis=0)[:, 3],
            np.percentile(m[:, -1], [50, 95]),
            flush=True,
        )
        if single:
            continue
        Path(f"data/{name}-comparison.json").write_text(
            json.dumps(
                dict(zip([q for _, _, q in queries], metrics, strict=True)),
                ensure_ascii=False,
            ),
            encoding="utf8",
        )


def report():
    names = ["fixed", "v6", "fixed-clean", "v7"]
    results = [
        json.loads(Path(f"data/{name}-comparison.json").read_text(encoding="utf8"))
        for name in names
    ]

    def stage(r):
        if not r[0]:
            return "Missing in preparation"
        if not r[1]:
            return "Outside fused 20"
        if not r[3]:
            return "Lost after fusion"
        return "First" if r[2] else "Selected"

    with Path("data/v7-comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "Question",
                "Language",
                *names,
                "v7 selected count",
                "v7 matching count",
                "v7 fragment coverage",
            ]
        )
        for i, q in enumerate(results[0]):
            v = results[-1][q]
            writer.writerow(
                [
                    q,
                    ["English", "Hindi", "Hinglish"][i % 3],
                    *(stage(r[q]) for r in results),
                    v[6],
                    v[5],
                    v[4],
                ]
            )


if __name__ == "__main__":
    if "--report-only" not in sys.argv:
        run()
    if not single and "--v7-only" not in sys.argv:
        report()
