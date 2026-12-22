"""Optional local context index. Only Qdrant can supply returned evidence."""

import hashlib
import heapq
import json
import os
import sqlite3
from contextlib import closing
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

from ...corpus import corpus
from ..structure import fingerprint
from .context import locations

DEFAULT_INDEX = corpus.directory / "context.sqlite"


def edge_key(value):
    return hashlib.sha256(value.encode()).digest()


def stamp(path):
    wal = Path(str(path) + "-wal")
    return [path.stat().st_mtime_ns, wal.stat().st_mtime_ns if wal.exists() else 0]


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def build(catalog, output=DEFAULT_INDEX):
    """Atomically publish a local index from acknowledged, unchanged records."""
    catalog = catalog.resolve()
    if output.resolve() == catalog:
        raise ValueError("Output must be separate from the ingestion catalog")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with closing(readonly(catalog)) as src, closing(sqlite3.connect(temp)) as dst:
            src.execute("BEGIN")
            corpus.check_catalog(src)
            src.execute("SELECT 1 FROM uploaded LIMIT 1").fetchone()
            before = stamp(catalog)
            uploaded = dict(src.execute("SELECT id,fingerprint FROM uploaded"))
            if not uploaded:
                raise ValueError("No acknowledged uploads")
            dst.executescript("""
                CREATE TABLE info(source TEXT, stamp TEXT, count INTEGER);
                CREATE TABLE points(id TEXT PRIMARY KEY, meta TEXT, vector BLOB);
                CREATE TABLE edges(kind TEXT, key BLOB, id TEXT, PRIMARY KEY(kind,key,id)) WITHOUT ROWID;
            """)
            dst.execute(
                "INSERT INTO info VALUES (?,?,?)",
                (str(catalog), json.dumps(before), len(uploaded)),
            )
            sources = {url for (url,) in src.execute("SELECT url FROM evidence")}
            for (data,) in src.execute("SELECT data FROM evidence"):
                for p in json.loads(data):
                    pid = p["id"]
                    if pid not in uploaded:
                        continue
                    digest = hashlib.sha256(
                        json.dumps(p, sort_keys=True, ensure_ascii=False).encode()
                    ).hexdigest()
                    if digest != uploaded.pop(pid):
                        raise ValueError(f"Unpublished changes for {pid}")
                    key = hashlib.sha256(
                        (p["embedding_model"] + "\0" + p["text"]).encode()
                    ).hexdigest()
                    row = src.execute(
                        "SELECT data FROM vectors WHERE cache_key=?", (key,)
                    ).fetchone()
                    if not row or len(row[0]) != 384 * 4:
                        raise ValueError(f"Missing cached embedding for {pid}")
                    meta = {
                        k: p.get(k)
                        for k in (
                            "source_url",
                            "content_hash",
                            "document_id",
                            "section_id",
                            "position",
                            "parent_id",
                            "group_id",
                            "heading_path",
                            "span_ids",
                        )
                    }
                    meta["text_hash"] = fingerprint(p["text"])
                    meta["locators"] = [
                        {"scope": scope, "pages": list(pages)}
                        for scope, pages in scopes(p).items()
                    ]
                    dst.execute(
                        "INSERT INTO points VALUES (?,?,?)",
                        (pid, json.dumps(meta), row[0]),
                    )
                    assets = set(p.get("related_assets") or [])
                    edges = {("section", p["section_id"]), ("source", p["source_url"])}
                    edges.update(("source", u) for u in p.get("source_aliases") or [])
                    edges.update(("asset", u) for u in assets)
                    edges.update(
                        ("link", u) for u in (locations(p, "links") | assets) & sources
                    )
                    dst.executemany(
                        "INSERT INTO edges VALUES (?,?,?)",
                        ((kind, edge_key(u), pid) for kind, u in edges),
                    )
            if uploaded or before != stamp(catalog):
                raise ValueError(
                    f"Catalog changed or incomplete ({len(uploaded)} missing). Finish ingestion and retry."
                )
            dst.commit()
            count = dst.execute("SELECT count(*) FROM points").fetchone()[0]
        os.replace(temp, output)
        return count
    finally:
        temp.unlink(missing_ok=True)


def scopes(p):
    result = {}
    for loc in p.get("locators") or []:
        result.setdefault(loc.get("scope"), set()).update(loc.get("pages") or [])
    return result


def current(db, expected_count):
    source, version, count = db.execute("SELECT * FROM info").fetchone()
    return count == expected_count and stamp(Path(source)) == json.loads(version)


class _WorstFirst:
    """Evict the lowest cosine first. On ties retain the smaller point ID."""

    __slots__ = ("item",)

    def __init__(self, item):
        self.item = item

    def __lt__(self, other):
        if self.item.score == other.item.score:
            return self.item.id > other.item.id
        return self.item.score < other.item.score


def _related_points(db, relations):
    # Read at most 64 vectors at a time and preserve posting order for small sections.
    for batch in batched(relations, 64):
        params = ",".join("?" for _ in batch)
        rows = {
            pid: (data, vector)
            for pid, data, vector in db.execute(
                f"SELECT id,meta,vector FROM points WHERE id IN ({params})", batch
            )
        }
        for pid in batch:
            yield pid, relations[pid], rows.get(pid)


def candidates(path, expected_count, anchors, vector, context_size):
    """Read only posting lists for the anchor relationships, never the whole corpus."""
    import numpy as np

    from ..structure import SECTION_LIMIT
    from .context import compatible, structural_relation
    from .retriever import Chunk

    with closing(readonly(path)) as db:
        if not current(db, expected_count):
            return None
        query = np.asarray(vector, dtype=np.float32)
        excluded = {a.id for a in anchors}
        support = []
        remaining = 8192
        for anchor in anchors:
            m = anchor.metadata
            row = db.execute(
                "SELECT meta FROM points WHERE id=?", (anchor.id,)
            ).fetchone()
            if not row or not matches(json.loads(row[0]), m, anchor.text):
                return None
            assets = set(m.get("related_assets") or [])
            urls = sorted(
                u
                for u in locations(m, "links") | assets
                if u.startswith(("http://", "https://"))
            )[:32]
            keys = [("section", m["section_id"])]
            keys.extend(("source", u) for u in urls)
            keys.extend(("asset", u) for u in (m.get("related_assets") or [])[:32])
            if m.get("references"):
                keys.append(("link", m["source_url"]))
            relations = {}
            for kind, key in keys:
                for (pid,) in db.execute(
                    "SELECT id FROM edges WHERE kind=? AND key=?", (kind, edge_key(key))
                ):
                    if pid not in excluded:
                        relations.setdefault(pid, set()).add(kind)
                    if len(relations) > min(remaining, 2048):
                        # A site-wide link is cheaper to rank remotely.
                        return None
            remaining -= len(relations)
            section_count = sum("section" in kinds for kinds in relations.values())
            # Preserve the remote candidate window for each relation separately.
            # A distant but relevant table row competes on cosine before distance.
            pools = {}
            span_ids = set((m.get("span_ids") or [])[:64])
            for pid, kinds, point in _related_points(db, relations):
                if point is None:
                    return None
                raw, data = point
                meta = json.loads(raw)
                labels = []
                if "section" in kinds:
                    rel = structural_relation(m, meta)
                    if section_count <= SECTION_LIMIT and rel:
                        labels.append(("probe", rel))
                    elif section_count > SECTION_LIMIT:
                        if not span_ids.isdisjoint(meta["span_ids"] or []):
                            labels.append(("continuation", "continuation"))
                        parent = m.get("parent_id") or m.get("group_id")
                        if parent and parent in (meta["parent_id"], meta["group_id"]):
                            labels.append(("parent", "parent"))
                        if abs(m["position"] - meta["position"]) <= 1:
                            labels.append(("neighbor", "neighbor"))
                        if m.get("heading_path"):
                            labels.append(("section", "section"))
                if "source" in kinds:
                    labels.append(("attachment", "attachment"))
                if "asset" in kinds and m["document_id"] == meta["document_id"]:
                    labels.append(("figure", "figure"))
                if "link" in kinds:
                    labels.append(("referrer", "referrer"))
                if labels:
                    score = float(np.dot(query, np.frombuffer(data, dtype=np.float32)))
                    for pool, relation in labels:
                        entries = pools.setdefault(pool, [])
                        candidate = _WorstFirst(Chunk(pid, "", score, meta, relation))
                        if pool == "probe":
                            entries.append(candidate)
                        elif len(entries) < context_size + 3:
                            heapq.heappush(entries, candidate)
                        else:
                            heapq.heappushpop(entries, candidate)
            options = []
            for pool, items in pools.items():
                if pool != "probe":
                    items.sort(reverse=True)
                options.extend(
                    entry.item for entry in items if compatible(anchor, entry.item)
                )
            support.append(options)
        return support


def matches(meta, payload, text):
    return meta["text_hash"] == fingerprint(text) and all(
        meta[k] == payload.get(k)
        for k in ("document_id", "section_id", "content_hash", "position", "parent_id")
    )
