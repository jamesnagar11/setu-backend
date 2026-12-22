"""Offline, read-only audit on a mixed slice of the published campus snapshot."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag.ingestion.chunkings.rules import chunks
from app.rag.services.embed.local import Embedder
from app.rag.services.passages import heading
from app.rag.services.retrieval import Chunk
from app.rag.services.retrieval.hybrid import CrossEncoder, fuse
from app.rag.services.retrieval.index import readonly
from app.rag.services.retrieval.lexical import rank_bodies
from app.rag.services.retrieval.terms import expanded

# A hit must contain every excerpt from the annotated source in one body.
# These are evidence checks for the local snapshot, not current campus policy.
CASES = [
    (
        "What branches are available at the college?",
        "/btech-admission",
        ("(CSE)", "(MAE)", "(MNC)", "(ECE)"),
    ),
    (
        "Undergraduate engineering programmes offered",
        "/btech-admission",
        ("(MNC)", "(ECE)"),
    ),
    ("BTech mein kaun se branches hain?", "/btech-admission", ("(MAE)", "(CSE)")),
    (
        "Do my parents have to be at physical reporting?",
        "/btech-admission",
        ("parents/guardians", "not mandatory"),
    ),
    (
        "How much balance is payable after CSAB adjustment for SC/ST?",
        "/btech-admission",
        ("SC/ST/PwD", "1,48,621"),
    ),
    (
        "GEN EWS OBC first semester fee balance",
        "/btech-admission",
        ("GEN/EWS", "1,08,621"),
    ),
    (
        "Is there Wi-Fi and badminton in the girls hostel?",
        "/girls-hostel",
        ("Wi-Fi", "Badminton"),
    ),
    ("Where is the hostel leave form?", "/academic-form", ("Hostel Leave Form",)),
    (
        "Who manages the Hostel Management Committees?",
        "/hostels",
        ("Hostel Affairs Board", "HMC"),
    ),
    (
        "How can I email BTech admissions?",
        "/contact-us",
        ("Admission Queries", "admission[AT]"),
    ),
    (
        "When is the final BTech project presentation in spring 2027?",
        "Spring%20Academic%20Calendar.pdf",
        ("31-May-2027", "Project Presentation"),
    ),
    (
        "Where is the physical reporting venue?",
        "/btech-admission",
        ("Venue:", "Lecture Hall Complex"),
    ),
]
SOURCES = sorted(
    {x[1] for x in CASES}
    | {
        "/btech-fee-structure",
        "/recruitment-2024",
        "/fee-structure",
        "Autumn%20Academic%20Calendar.pdf",
        "/Tender_Insurance.pdf",
        "/Banner4.png",
        "151024-Facilities+for+Senior+Citizens+updated+August+2024.pdf",
    }
)


EXTRA = [
    (
        "Do first year backlogs block semester 5 registration?",
        "B.Tech-ordinance2026.pdf",
        ("first-year courses", "5th Semester"),
    ),
    (
        "BTech attendance ka minimum percent kya hai?",
        "B.Tech-ordinance2026.pdf",
        ("75%", "Attendance"),
    ),
    (
        "एनसीसी किस मंत्रालय के अधीन काम करती है?",
        "/index.php/ncc",
        ("Ministry of Defence",),
    ),
    (
        "How many NCC state directorates are there?",
        "/index.php/ncc",
        ("17 State Directorates",),
    ),
    (
        "Non-GATE students ko M.Tech financial assistance milti hai?",
        "IIITBH_Mtech_INFORMATION%20BROCHURE.docx",
        ("Non-Gate Students", "not be offered"),
    ),
    (
        "Are sponsored M.Tech candidates eligible for assistantships?",
        "IIITBH_Mtech_INFORMATION%20BROCHURE.docx",
        ("Sponsored/Self-financed", "NOT eligible"),
    ),
]


def sample(db, tokenizer, compare=False):
    strategies: dict[str, list[tuple[str, str, str, str]]] = {
        "published": [],
        "fixed": [],
        "structural": [],
    }
    urls = [url for (url,) in db.execute("SELECT url FROM evidence")]
    sources = set(SOURCES)
    if compare:
        strategies["adaptive"] = []
        strategies["focused"] = []
        strategies["compact_local"] = []
    if compare:
        sources.update(x[1] for x in EXTRA)
        strategies.update(
            {
                name: []
                for name in (
                    "fixed_overlap",
                    "compact",
                    "wide",
                    "body_only",
                    "local_heading",
                )
            }
        )
    for suffix in sorted(sources):
        url = min((u for u in urls if u.endswith(suffix)), key=len, default=None)
        if not url:
            raise ValueError(f"Missing sample {suffix}. Use the original snapshot.")
        title, raw, stored = db.execute(
            "SELECT title,blocks,data FROM extracted JOIN evidence USING(url) WHERE url=?",
            (url,),
        ).fetchone()
        blocks = json.loads(raw)

        def add(name, body, text, row=None, suffix=suffix):
            label = (
                heading(row.get("title"), row.get("heading_path") or []) if row else ""
            )
            strategies[name].append((suffix, body, text, label))

        for row in json.loads(stored):
            add("published", row["original_text"], row["text"], row)
        full = "\n".join(b["text"] for b in blocks)
        offsets = tokenizer(
            full,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )["offset_mapping"]
        for i in range(0, len(offsets), 224):
            text = full[offsets[i][0] : offsets[min(i + 223, len(offsets) - 1)][1]]
            add("fixed", text, text)
        if compare:
            for i in range(0, len(offsets), 192):
                text = full[offsets[i][0] : offsets[min(i + 223, len(offsets) - 1)][1]]
                add("fixed_overlap", text, text)
                if i + 224 >= len(offsets):
                    break
            for row in chunks(url, title, blocks, tokenizer, adaptive=True):
                if row["search_role"] == "body":
                    add("adaptive", row["original_text"], row["text"], row)
            for mode, size in (("compact", 144), ("wide", 320)):
                for row in chunks(url, title, blocks, tokenizer, target_tokens=size):
                    if row["search_role"] == "body":
                        body = row["original_text"]
                        add(mode, body, row["text"], row)
                        if mode == "compact":
                            label = (
                                row["text"].removesuffix(body).strip().split(" › ")[-1]
                            )
                            add("compact_local", body, (label + "\n" + body).strip())
        for row in chunks(url, title, blocks, tokenizer):
            if row["search_role"] == "body":
                body = row["original_text"]
                add("structural", body, row["text"], row)
                if compare:
                    add("body_only", body, body)
                    label = row["text"].removesuffix(body).strip().split(" › ")[-1]
                    add("local_heading", body, (label + "\n" + body).strip())
                    add(
                        "focused",
                        body,
                        row["text"]
                        if row["kind"] == "prose"
                        else (label + "\n" + body).strip(),
                    )
    return strategies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, default=Path("data/ingestion-fresh/live/catalog.sqlite")
    )
    parser.add_argument("--structural-only", action="store_true")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare multiple structural and overlapping layouts on additional documents",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Compare shortlisted strategies with local mMARCO reranking",
    )
    args = parser.parse_args()
    if args.rerank:
        args.compare = True
    encoder = CrossEncoder() if args.rerank else None
    cases = CASES + EXTRA if args.compare else CASES
    torch.set_num_threads(4)
    model = Embedder()
    with closing(readonly(args.catalog)) as db:
        strategies = sample(db, model.tokenizer, args.compare)
    print(
        "Sources",
        len(set(SOURCES) | {s for _, s, _ in cases}),
        "queries",
        len(cases),
        flush=True,
    )
    queries = np.array([model.encode_query(q) for q, _, _ in cases])
    variants = [("literal", queries)]
    if not args.compare:
        variants.append(
            ("campus", np.array([model.encode_query(expanded(q)) for q, _, _ in cases]))
        )
    cache: dict[str, list[float]] = {}
    for name, rows in strategies.items():
        if encoder and name not in {
            "structural",
            "adaptive",
            "fixed_overlap",
            "fixed",
            "compact",
        }:
            continue
        if args.structural_only and name != "structural":
            continue
        inputs = sorted({t for _, _, t, _ in rows} - cache.keys(), key=len)
        for i in range(0, len(inputs), 16):
            batch = inputs[i : i + 16]
            cache.update(zip(batch, model.encode(batch), strict=True))
        vectors = np.array([cache[text] for _, _, text, _ in rows])
        for mode, features in variants:
            scores = features @ vectors.T
            evaluate(name, mode, scores, rows, cases)
            if args.compare:
                matrix = fused(cases, rows, scores)
                evaluate(name, "fusion", matrix, rows, cases)
                if encoder:
                    result = np.full_like(matrix, -np.inf)
                    for j, (question, _, _) in enumerate(cases):
                        hits = []
                        for idx in np.argsort(-matrix[j], kind="stable")[:20]:
                            if np.isfinite(matrix[j, idx]):
                                _, body, text, label = rows[idx]
                                hits.append(
                                    Chunk(
                                        str(idx),
                                        text,
                                        float(scores[j, idx]),
                                        {
                                            "original_text": body,
                                            "heading_path": [label],
                                        },
                                    )
                                )
                        for hit in encoder._rank(question, hits, len(hits)):
                            result[j, int(hit.id)] = hit.relevance
                    evaluate(name, "reranked", result, rows, cases)


def fused(cases, rows, scores):
    """Dense and BM25 top 20 + reciprocal rank fusion without a reranker."""
    out = np.zeros_like(scores)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, hash UNINDEXED, body, heading, tokenize='porter unicode61 categories ''L* N* M*'' ')"
        )
        db.executemany(
            "INSERT INTO docs VALUES (?, '', ?, ?)",
            ((i, b, label) for i, (_, b, t, label) in enumerate(rows)),
        )
        for i, (q, _, _) in enumerate(cases):

            def chunk(j, i=i):
                _, body, text, label = rows[j]
                return Chunk(
                    str(j),
                    text,
                    float(scores[i, j]),
                    {"original_text": body, "heading_path": [label]},
                )

            dense = [chunk(j) for j in np.argsort(-scores[i], kind="stable")[:20]]
            sparse = [chunk(int(j)) for j, _, _ in rank_bodies(db, q, 20)]
            # Encode stable tie order as ranks for evaluate() and the top-20 cut.
            for pos, hit in enumerate(fuse(dense, sparse, 20)):
                out[i, int(hit.id)] = 20 - pos
    out[out == 0] = -np.inf
    return out


def evaluate(name, mode, matrix, rows, cases):
    ranks = []
    for (_, suffix, targets), scores in zip(cases, matrix, strict=True):
        ranks.append(
            next(
                (
                    rank
                    for rank, i in enumerate(np.argsort(-scores, kind="stable"), 1)
                    if np.isfinite(scores[i])
                    and rows[i][0] == suffix
                    and all(term in " ".join(rows[i][1].split()) for term in targets)
                ),
                0,
            )
        )
    print(
        name,
        mode,
        len(rows),
        "ranks",
        ranks,
        "hit@5",
        sum(0 < x <= 5 for x in ranks),
        "hit@1",
        sum(x == 1 for x in ranks),
        "hit@3",
        sum(0 < x <= 3 for x in ranks),
        "MRR",
        round(sum(1 / x for x in ranks if x) / len(ranks), 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
