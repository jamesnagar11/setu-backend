"""Read-only BM25 over acknowledged passages. Qdrant remains authoritative."""

import codecs
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from ..passages import heading, role
from ..structure import fingerprint
from . import index
from .terms import abbreviations, groups, phonetic_index, phonetic_terms

DEFAULT = index.DEFAULT_INDEX.with_name("bm25_v2.sqlite")
# Verify every candidate against live Qdrant, without transferring repeated
# HTML locators, referrer paragraphs or complete parsing inventories.
VERIFY = [
    "text",
    "content_hash",
    "position",
    "section_id",
    "parent_id",
    "document_id",
    "source_url",
]


def projection(row):
    locators = row.get("locators") or []
    path = row.get("heading_path") or []
    body = row.get("original_text") or row["text"]
    kind = row.get("kind", "")
    metadata = {
        k: row[k]
        for k in (
            "original_text",
            "title",
            "kind",
            "mime",
            "heading_path",
            "related_assets",
            "section_ids",
            "section_size",
            "group_id",
            "span_ids",
            "quality_flags",
            "text_hash",
            "source_aliases",
            "source_scope",
        )
        if k in row
    }
    metadata["references"] = bool(row.get("references"))
    metadata["related_assets"] = [
        u
        for u in row.get("related_assets") or []
        if u.startswith(("https://", "http://"))
    ]
    links = sorted(
        {
            u
            for loc in locators
            for u in loc.get("links") or []
            if u.startswith(("https://", "http://"))
        }
    )
    metadata["locators"] = [{"links": links}] + [
        {"pages": list(pages), "scope": scope}
        for scope, pages in index.scopes(row).items()
    ]
    metadata["search_role"] = row.get("search_role") or role(kind, body, path, locators)
    return metadata


def hydrate(points, count, path=DEFAULT):
    with closing(index.readonly(path)) as db:
        if not index.current(db, count):
            raise IndexUnavailable("Stale lexical index")
        for point in points:
            live = point.payload or {}
            row = db.execute(
                "SELECT hash,meta FROM passages WHERE id=?", (str(point.id),)
            ).fetchone()
            if not row or not live.get("text") or fingerprint(live["text"]) != row[0]:
                raise IndexUnavailable("Published documents and lexical index differ")
            meta = json.loads(row[1])
            if any(meta.pop(k, None) != live.get(k) for k in VERIFY[1:]):
                raise IndexUnavailable("Published source metadata changed")
            live.update(meta)
            live["projection"] = True
    return points


def usable_support(options, count, path=DEFAULT):
    """Remove non-evidence before it can use a limited support slot."""
    ids = {item.id for group in options for item in group}
    if not ids:
        return options
    with closing(index.readonly(path)) as db:
        if not index.current(db, count):
            raise IndexUnavailable("Stale lexical index")
        rows = dict(
            db.execute(
                "SELECT id,json_extract(meta,'$.search_role') FROM passages WHERE id IN (SELECT value FROM json_each(?))",
                (json.dumps(list(ids)),),
            )
        )
        if rows.keys() != ids:
            raise IndexUnavailable("Incomplete lexical index")
    return [
        [item for item in group if rows[item.id] in ("body", "reference")]
        for group in options
    ]


def records(src, rowid):
    """Incrementally read an array so a large source never occupies RAM in full."""
    decoder = json.JSONDecoder()
    utf8 = codecs.getincrementaldecoder("utf-8")()
    buf = ""
    with src.blobopen("evidence", "data", rowid, readonly=True) as stream:
        while block := stream.read(256 * 1024):
            buf += utf8.decode(block)
            pos = 0
            while True:
                while pos < len(buf) and buf[pos] in " [,\r\n\t":
                    pos += 1
                if pos == len(buf) or buf[pos] == "]":
                    break
                try:
                    obj, pos = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break
                yield obj
            buf = buf[pos:]
        if (buf + utf8.decode(b"", final=True)).strip() != "]":
            raise ValueError("Malformed catalog record")


def build(context: Path = index.DEFAULT_INDEX, output: Path = DEFAULT) -> int:
    with closing(index.readonly(context)) as db:
        source, version, count = db.execute("SELECT * FROM info").fetchone()
        if not index.current(db, count):
            raise ValueError(
                "Rebuild the structural index from the current catalog first"
            )
        hashes = {
            pid: json.loads(meta)["text_hash"]
            for pid, meta in db.execute("SELECT id,meta FROM points")
        }
    with NamedTemporaryFile(dir=output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with (
            closing(index.readonly(Path(source))) as src,
            closing(sqlite3.connect(tmp)) as dst,
        ):
            dst.executescript("""
            CREATE TABLE info(source TEXT, stamp TEXT, count INTEGER);
            CREATE TABLE passages(id TEXT PRIMARY KEY, hash TEXT, meta TEXT);
            CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, hash UNINDEXED, body, heading, tokenize='porter unicode61 categories ''L* N* M*''');
            """)
            dst.execute("INSERT INTO info VALUES (?,?,?)", (source, version, count))
            for (rowid,) in src.execute("SELECT rowid FROM evidence"):
                for row in records(src, rowid):
                    digest = hashes.pop(row["id"], None)
                    if not digest:
                        continue
                    if fingerprint(row["text"]) != digest:
                        raise ValueError("Passage changed during indexing")
                    meta = projection(row)
                    meta.update({k: row.get(k) for k in VERIFY[1:]})
                    body = row.get("original_text") or row["text"]
                    if meta["search_role"] == "body":
                        dst.execute(
                            "INSERT INTO docs VALUES (?,?,?,?)",
                            (
                                row["id"],
                                digest,
                                body,
                                heading(row.get("title"), row.get("heading_path") or [])
                                + " "
                                + abbreviations(body),
                            ),
                        )
                    dst.execute(
                        "INSERT INTO passages VALUES(?,?,?)",
                        (row["id"], digest, json.dumps(meta, ensure_ascii=False)),
                    )
            if hashes or not index.current(dst, count):
                raise ValueError("Source index is incomplete or changed")
            dst.create_function("hostname", 1, lambda url: urlsplit(url or "").hostname)
            # Repeated UI fragments survive for provenance. Require many distinct
            # pages on one site, and spare data rows, numeric facts and documents.
            dst.executescript("""
            CREATE TEMP TABLE boilerplate AS
              SELECT d.rowid AS n,d.id AS id,d.body AS body,hostname(json_extract(p.meta,'$.source_url')) AS host,json_extract(p.meta,'$.source_url') AS url
              FROM docs d JOIN passages p ON p.id=d.id
              WHERE json_extract(p.meta,'$.mime')='text/html'
              AND json_extract(p.meta,'$.kind') IN ('list','layout','prose','asset')
              AND length(d.body)<480 AND d.body NOT GLOB '*[0-9]*';
            CREATE TEMP TABLE repeated AS
              SELECT host,body FROM boilerplate GROUP BY host,body HAVING count(DISTINCT url)>=24;
            UPDATE passages SET meta=json_set(meta,'$.search_role','repeated')
              WHERE id IN (SELECT id FROM boilerplate JOIN repeated USING(host,body));
            DELETE FROM docs WHERE rowid IN (SELECT n FROM boilerplate JOIN repeated USING(host,body));
            """)
            phonetic_index(dst)
            dst.execute("INSERT INTO docs(docs) VALUES ('optimize')")
            if not index.current(dst, count):
                raise ValueError("Catalog changed during lexical build")
            dst.commit()
        os.replace(tmp, output)
        return count
    finally:
        tmp.unlink(missing_ok=True)


class IndexUnavailable(ValueError):
    """Local BM25 index is missing or doesn't match the published snapshot."""


def search(
    query: str, k: int, count: int, path: Path = DEFAULT
) -> list[tuple[str, str, bool]]:
    try:
        if path == DEFAULT and not path.is_file():
            path = DEFAULT.with_name("bm25.sqlite")
        return _search(query, k, count, path)
    except (sqlite3.DatabaseError, OSError, TypeError, json.JSONDecodeError) as exc:
        raise IndexUnavailable("Rebuild the lexical index") from exc


def _search(
    query: str, k: int, count: int, path: Path = DEFAULT
) -> list[tuple[str, str, bool]]:
    with closing(index.readonly(path)) as db:
        if not index.current(db, count):
            raise IndexUnavailable("Stale lexical index")

        return rank_bodies(db, query, k)


def rank_bodies(
    db: sqlite3.Connection, query: str, k: int
) -> list[tuple[str, str, bool]]:
    """Use identical FTS candidate generation in production and local comparisons."""
    words = dict.fromkeys(re.findall(r"[\w\u0900-\u097f]+", query.casefold()))
    alternatives, ambiguous = phonetic_terms(db, query, with_ambiguous=True)
    concepts = [(*g, *alternatives.get(g[0], ())) for g in groups(query)]
    terms = [
        "(" + " OR ".join(f'"{word}"' for word in group) + ")" for group in concepts
    ]
    if not terms:
        terms = [f'"{word}"' for word in list(words)[:8]]
    if not terms:
        return []

    def ranked(expr):
        return db.execute(
            "SELECT id,hash FROM docs WHERE docs MATCH ? ORDER BY bm25(docs,0,0,1,0.32),id LIMIT ?",
            (expr, k),
        ).fetchall()

    # Exact conjunction first, then broaden within the same sparse branch.
    strongest = ranked(" AND ".join(terms)) if len(terms) > 1 else []
    # Preserve a high-specificity passage when all lexical terms occur in its body.
    complete = (
        set(ranked("body : (" + " AND ".join(terms) + ")"))
        if strongest and len(terms) >= 3
        else set()
    )
    # Preserve literal phrases alongside the Porter stemmer (e.g. recruit
    # and recruitment share a stem). Reserve bounded space for synonyms.
    aliases = [group[0] for group in concepts if len(group) > 1]
    if aliases:
        targeted = ranked(
            "body : (" + " AND ".join(f'"{word}"' for word in aliases) + ")"
        )
        strongest = list(
            dict.fromkeys(
                [
                    *strongest[: max(1, k // 3)],
                    *targeted[: max(1, k // 3)],
                    *strongest,
                ]
            )
        )
    if len(strongest) < k and 3 <= len(terms) <= 7:
        # Allow one unmatched word (disfluency, spelling error, conversational filler).
        relaxed = " OR ".join(
            "(" + " AND ".join(terms[:i] + terms[i + 1 :]) + ")"
            for i in range(len(terms))
        )
        strongest = list(dict.fromkeys([*strongest, *ranked(relaxed)]))
    # A section containing several distinct concepts can be more specific
    # than an overview mentioning a single term many times.
    if 3 <= len(terms) <= 7 and not complete:
        headings = ranked("heading : (" + " OR ".join(terms) + ")")
        if headings:
            strongest = list(
                dict.fromkeys(
                    [
                        *strongest[: max(1, k // 4)],
                        *headings[: max(1, k // 6)],
                        *strongest,
                    ]
                )
            )
    if len(strongest) < k:
        strongest.extend(ranked(" OR ".join(terms)))
    if alternatives or ambiguous:
        # Reserve slots for co-occurring transliterated terms. Common words
        # such as "lab" otherwise exhaust the candidate set on a large campus.
        phrases = [
            "(" + " OR ".join(f'"{t}"' for t in options) + ")"
            for options in (alternatives | ambiguous).values()
        ]
        targeted = ranked("body : (" + " AND ".join(phrases) + ")")
        if targeted:
            strongest = strongest[:1] + targeted[: max(2, k // 3)] + strongest[1:]
    # Keep compound numeric references intact even when surrounding words
    # are in another script. FTS phrases may also match nearby digits.
    refs = re.findall(r"(?<!\w)\d+(?:\.\d+){1,4}(?!\w)", query)
    if refs:
        exact = ranked("body : (" + " OR ".join(f'"{ref}"' for ref in refs[:3]) + ")")
        strongest = exact[: max(1, k // 4)] + strongest
    return [
        (pid, digest, (pid, digest) in complete)
        for pid, digest in list(dict.fromkeys(strongest))[:k]
    ]
