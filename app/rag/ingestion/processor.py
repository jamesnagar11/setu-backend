import asyncio
import csv
import hashlib
import json
import os
import re
from typing import TypedDict
from urllib.parse import urlsplit

import httpx
from langgraph.graph import END, START, StateGraph
from pebble import ProcessPool

from ..corpus import corpus
from ..services.structure import annotate
from ..services.vectordb.store import Store
from .catalog import Catalog
from .chunkings.rules import chunks
from .fetch import AGENT, Fetcher, canonical
from .loaders.files import parse, parse_worker
from .quality import disposition

EVIDENCE = re.compile(
    r"\.(pdf|docx?|xlsx?|pptx?|jpe?g|png|svg|dwg|webp|mp[34])$", re.IGNORECASE
)


class Page(TypedDict, total=False):
    url: str
    path: str
    final: str
    mime: str
    digest: str


def manifest(path):
    parents = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            parents.setdefault(canonical(row["found_on"]), set()).add(
                canonical(row["url"])
            )
    return parents


def parser_workers(args):
    # Native OCR jobs can consume two threads each and retain a model per process.
    cpus = os.cpu_count() or 1
    return getattr(args, "parser_workers", None) or max(1, min(4, cpus // 2))


async def acquire(selected, seeds, catalog, blobs, args, publish):
    db = catalog.db
    workers = parser_workers(args)
    semaphore = asyncio.Semaphore(12)
    async with httpx.AsyncClient(timeout=20, headers={"User-Agent": AGENT}) as client:
        fetcher = Fetcher(client, blobs)
        with ProcessPool(max_workers=workers) as pool:

            async def fetch(state):
                if args.resume:
                    saved = db.execute(
                        "SELECT final,mime,digest FROM assets WHERE url=?",
                        (state["url"],),
                    ).fetchone()
                    if saved and (blobs / saved[2]).is_file():
                        return {
                            "path": str(blobs / saved[2]),
                            "final": saved[0],
                            "mime": saved[1],
                            "digest": saved[2],
                        }
                source = state["url"]
                match = re.fullmatch(
                    r"/file/d/([A-Za-z0-9_-]+)/view/?", urlsplit(source).path
                )
                if urlsplit(source).hostname == "drive.google.com" and match:
                    source = (
                        "https://drive.google.com/uc?export=download&id=" + match[1]
                    )
                async with semaphore:
                    path, final, mime, digest = await fetcher.fetch(source)
                db.execute(
                    "INSERT OR REPLACE INTO assets VALUES(?,?,?,?)",
                    (state["url"], final, mime, digest),
                )
                db.commit()
                return {"path": path, "final": final, "mime": mime, "digest": digest}

            async def extract(state):
                url = state["url"]
                args_parse = (state["path"], state["final"], state["mime"])
                try:
                    if state["mime"] == "text/html" and not corpus.curated:
                        title, blocks, links = await asyncio.to_thread(
                            parse, *args_parse
                        )
                    else:
                        title, blocks, links = await asyncio.wrap_future(
                            pool.schedule(parse_worker, args=args_parse, timeout=180)
                        )
                except Exception as exc:  # noqa: BLE001 - recover parsed pages from any parser plugin failure
                    from .loaders.files import asset_reference

                    title, blocks, links = asset_reference(
                        state["final"], state["mime"], type(exc).__name__
                    )
                    from .loaders.layout import recovered_pages

                    saved = recovered_pages(state["path"])
                    blocks = saved + [dict(blocks[0], unresolved=True)]
                if len(" ".join(b["text"] for b in blocks)) < 500 and any(
                    x in title.lower()
                    for x in (
                        "one moment, please",
                        "just a moment",
                        "access denied",
                        "page not found",
                    )
                ):
                    raise PermissionError("verification or error page")
                if state["mime"] == "text/html" and (
                    not blocks or any(b.get("needs_render") for b in blocks)
                ):
                    from .loaders.render import render_tabs

                    try:
                        _, extra, newlinks = await render_tabs(state["final"], fetcher)
                        known = {(tuple(b["path"]), b["text"]) for b in blocks}
                        blocks.extend(
                            b
                            for b in extra
                            if (tuple(b["path"]), b["text"]) not in known
                        )
                        links.extend(newlinks)
                    except Exception as exc:  # noqa: BLE001 - retain source references on renderer failures
                        blocks.append(
                            {
                                "kind": "asset",
                                "path": [],
                                "text": state["final"],
                                "reference_only": True,
                                "fallback_reason": f"render: {type(exc).__name__}",
                            }
                        )
                for edge in links:
                    try:
                        target = canonical(edge["url"])
                    except ValueError:
                        continue
                    catalog.edge(
                        url, target, edge["label"], edge["context"], edge["heading"]
                    )
                    if url in seeds and (
                        edge["embedded"] or EVIDENCE.search(urlsplit(target).path)
                    ):
                        db.execute("INSERT OR IGNORE INTO direct VALUES(?)", (target,))
                db.execute(
                    "INSERT OR REPLACE INTO extracted VALUES(?,?,?)",
                    (url, title, json.dumps(blocks, ensure_ascii=False)),
                )
                db.execute(
                    "INSERT OR REPLACE INTO extraction_versions VALUES(?,?)",
                    (
                        url,
                        0
                        if any(b.get("unresolved") for b in blocks)
                        else 6
                        if corpus.structured
                        else 4,
                    ),
                )
                catalog.mark(url, "ready")
                return {}

            graph = StateGraph(Page)
            graph.add_node("fetch", fetch)
            graph.add_node("extract", extract)
            graph.add_edge(START, "fetch")
            graph.add_edge("fetch", "extract")
            graph.add_edge("extract", END)
            workflow = graph.compile()

            async def process(url):
                if (
                    args.resume
                    and db.execute(
                        "SELECT 1 FROM extracted JOIN extraction_versions USING(url) WHERE url=? AND version IN (3,4,6)",
                        (url,),
                    ).fetchone()
                ):
                    return
                try:
                    await workflow.ainvoke({"url": url})
                except Exception as exc:  # noqa: BLE001 - isolate each URL and record its failure in the catalog
                    catalog.mark(
                        url,
                        "blocked" if isinstance(exc, PermissionError) else "failed",
                        detail=f"{type(exc).__name__}: {exc}"[:400],
                    )

            async def drain(urls):
                from itertools import islice

                iterator = iter(urls)
                if corpus.curated:
                    # As each worker finishes, admit one URL. A slow PDF no longer
                    # holds the next group of fetches behind a batch barrier.
                    async def consume():
                        for url in iterator:
                            await process(url)

                    async with asyncio.TaskGroup() as tasks:
                        for _ in range(12 + workers):
                            tasks.create_task(consume())
                    return
                while batch := list(islice(iterator, 24)):
                    await asyncio.gather(*(process(url) for url in batch))
                    if not getattr(args, "retry_transient", False):
                        await publish(set(batch))

            await drain(selected)
            if getattr(args, "retry_transient", False):
                new = [
                    row[0]
                    for row in db.execute(
                        "SELECT url FROM direct EXCEPT SELECT url FROM jobs"
                    )
                ]
                await drain(new)
                selected.extend(new)
            elif args.limit is None:
                direct = {r[0] for r in db.execute("SELECT url FROM direct")}
                await drain(sorted(direct - seeds))
                # A long crawl may outlive an outage. Retry temporary failures
                # once, after the initial sweep, with fresh robots checks.
                failed = set(retry_urls(db)).intersection(seeds | direct)
                if failed:
                    print(
                        f"Recovery pass for {len(failed)} transient failures.",
                        flush=True,
                    )
                    fetcher.unavailable.clear()
                    await drain(sorted(failed))
                    await drain(
                        [
                            u
                            for (u,) in db.execute(
                                "SELECT url FROM direct EXCEPT SELECT url FROM jobs"
                            )
                        ]
                    )


async def cached_vectors(db, embed, batch, model):
    from array import array

    keys = [
        hashlib.sha256((model + "\0" + p["text"]).encode()).hexdigest() for p in batch
    ]
    cache = {
        k: array("f", data).tolist()
        for k, data in db.execute(
            "SELECT cache_key,data FROM vectors WHERE cache_key IN (SELECT value FROM json_each(?))",
            (json.dumps(keys),),
        )
    }
    inputs = {
        key: p["text"] for key, p in zip(keys, batch, strict=True) if key not in cache
    }
    if inputs:
        encoded = await asyncio.to_thread(embed.encode, list(inputs.values()))
        for key, vector in zip(inputs, encoded, strict=True):
            cache[key] = vector
            db.execute(
                "INSERT OR REPLACE INTO vectors VALUES(?,?)",
                (key, array("f", vector).tobytes()),
            )
        db.commit()
    return [cache[key] for key in keys]


async def index(catalog, store, args, selected=None, embed=None, *, affected=None):
    from ..services.embed.local import MODEL, Embedder

    db = catalog.db
    groups = {}
    query = "SELECT a.*,e.title,e.blocks FROM assets a JOIN extracted e USING(url) JOIN jobs j USING(url) WHERE (j.status IN ('ready','indexed','partial','duplicate','reference-only') OR j.detail LIKE 'index:%')"
    params = ()
    if selected is not None:
        params = tuple(sorted(selected))
        query += " AND a.url IN (" + ",".join("?" for _ in params) + ")"
    for url, final, mime, digest, title, blocks in db.execute(
        query + " ORDER BY url", params
    ):
        key = (digest, final if mime == "text/html" else "")
        parsed = urlsplit(final)
        if mime == "text/html" and parsed.hostname in (
            "iiitbh.ac.in",
            "www.iiitbh.ac.in",
        ):
            public_path = parsed.path.removeprefix("/index.php/").lstrip("/")
            fingerprint = hashlib.sha256((title + "\0" + blocks).encode()).hexdigest()
            key = (fingerprint, (parsed.hostname, public_path, parsed.query))
        groups.setdefault(key, []).append((url, final, mime, digest))
    if not groups:
        return
    if embed is None:
        embed = await asyncio.to_thread(Embedder)
    for sources in groups.values():
        if affected is not None and not any(
            source[0] in affected for source in sources
        ):
            continue
        sources.sort(key=lambda source: ("/index.php/" in source[0], source[0]))
        url, final, mime, digest = sources[0]
        aliases = [s[0] for s in sources]
        try:
            title, raw = db.execute(
                "SELECT title,blocks FROM extracted WHERE url=?", (url,)
            ).fetchone()
            refs = catalog.references(aliases)
            blocks = json.loads(raw)
            version = db.execute(
                "SELECT version FROM extraction_versions WHERE url=?", (url,)
            ).fetchone()
            issue = disposition(title, blocks)
            if issue:
                for alias in aliases:
                    catalog.mark(alias, issue[0], detail=issue[1])
                continue
            for b in blocks:
                if b["kind"] == "asset":
                    b["caption"] = " ".join(
                        dict.fromkeys(
                            r[k]
                            for r in refs
                            for k in ("heading", "label", "context")
                            if r[k]
                        )
                    )
            from .publication import separate_assets

            records = list(
                chunks(
                    url,
                    title,
                    list(separate_assets(blocks, url)) if corpus.curated else blocks,
                    embed.tokenizer,
                    target_tokens=144 if corpus.compact else 208,
                    structured=corpus.structured,
                )
            )
            if corpus.curated:
                from .publication import prepare

                prepare(records, embed.tokenizer)
            else:
                annotate(records)
            by_parent = {}
            for record in records:
                by_parent.setdefault(record["parent_id"], []).extend(record["span_ids"])
            from .chunkings.rules import inventory

            spans = {b["span_id"]: b for b in inventory(url, blocks)}
            covered = set().union(*(set(ids) for ids in by_parent.values()))
            missing = set(spans) - covered
            if missing:
                raise ValueError(f"Coverage incomplete: {len(missing)} spans")
            db.execute(
                "INSERT OR REPLACE INTO coverage VALUES(?,?,?,?,?)",
                (
                    url,
                    len(spans),
                    len(missing),
                    len(records),
                    sum(bool(b.get("fallback_reason")) for b in blocks),
                ),
            )
            db.execute("DELETE FROM parents WHERE url=?", (url,))
            db.executemany(
                "INSERT INTO parents VALUES(?,?,?)",
                (
                    (
                        pid,
                        url,
                        json.dumps(
                            [spans[i] for i in dict.fromkeys(ids)], ensure_ascii=False
                        ),
                    )
                    for pid, ids in by_parent.items()
                ),
            )
            db.commit()
            points = []
            for record in records:
                record.update(
                    final_url=final,
                    source_aliases=aliases,
                    content_hash=digest,
                    mime=mime,
                    references=refs,
                    embedding_model=MODEL,
                    parser_version=version[0] if version else 1,
                    chunker_version=7
                    if corpus.curated
                    else 6
                    if corpus.structured
                    else 5
                    if corpus.compact
                    else 4,
                )
                points.append(record)
            serialized = json.dumps(records, ensure_ascii=False)
            previous = db.execute(
                "SELECT e.data,j.status FROM evidence e JOIN jobs j USING(url) WHERE url=?",
                (url,),
            ).fetchone()
            unchanged = (
                args.resume
                and previous
                and previous[0] == serialized
                and previous[1] in ("indexed", "partial")
            )
            if store and not unchanged:
                pending = catalog.pending(points)
                for i in range(0, len(pending), 32):
                    entries = pending[i : i + 32]
                    batch = [point for point, _ in entries]
                    vectors = await cached_vectors(db, embed, batch, MODEL)
                    await store.write(batch, vectors)
                    catalog.acknowledge(entries)
            if store and previous and points and not unchanged:
                retained = {p["id"] for p in points}
                obsolete = [
                    r["id"]
                    for r in json.loads(previous[0])
                    if r["id"] not in retained and r["source_url"] == url
                ]
                if obsolete:
                    await store.retire_alias(obsolete)
                    db.executemany(
                        "DELETE FROM uploaded WHERE id=?", ((i,) for i in obsolete)
                    )
            db.execute("INSERT OR REPLACE INTO evidence VALUES(?,?)", (url, serialized))
            reference_only = bool(blocks) and all(
                b.get("reference_only") for b in blocks
            )
            status = (
                "reference-only"
                if reference_only
                else (
                    "indexed" if points and len(points) == len(records) else "partial"
                )
            )
            if any(b.get("unresolved") for b in blocks):
                status = "partial"
            catalog.mark(
                url,
                status,
                len(points),
            )
            for alias in aliases[1:]:
                old = db.execute(
                    "SELECT data FROM evidence WHERE url=?", (alias,)
                ).fetchone()
                if corpus.curated and old:
                    db.execute("DELETE FROM evidence WHERE url=?", (alias,))
                if store and old and points:
                    ids = [
                        r["id"] for r in json.loads(old[0]) if r["source_url"] == alias
                    ]
                    if ids:
                        await store.retire_alias(ids)
                        db.executemany(
                            "DELETE FROM uploaded WHERE id=?", ((i,) for i in ids)
                        )
                        db.execute("DELETE FROM evidence WHERE url=?", (alias,))
                catalog.mark(alias, "duplicate", detail=url)
        except Exception as exc:  # noqa: BLE001 - isolate each document and record publication failures
            catalog.mark(
                url, "failed", detail=f"index: {type(exc).__name__}: {exc}"[:400]
            )


def retry_urls(db):
    """Recover temporary fetch failures and interrupted, already extracted jobs."""
    return [
        url
        for url, status, detail in db.execute(
            "SELECT url,status,detail FROM jobs WHERE status IN ('failed','ready') ORDER BY url"
        )
        if status == "ready"
        or (detail or "").startswith(
            (
                "gaierror:",
                "ConnectionError: robots unavailable:",
                "ReadTimeout:",
                "ConnectTimeout:",
                "ConnectError:",
                "ReadError:",
                "RemoteProtocolError:",
                "PoolTimeout:",
            )
        )
        or re.search(
            r"^HTTPStatusError: .*?\b(?:408|429|5[0-9]{2})\b",
            (detail or "").split(" for url")[0],
        )
    ]


async def run(args):
    root = args.output / ("preview" if args.dry_run else "live")
    blobs = args.output / "originals"
    for folder in (root, blobs):
        folder.mkdir(parents=True, exist_ok=True)
    parents = manifest(args.manifest)
    seeds = set(parents).union(*parents.values())
    selected = list(dict.fromkeys([*parents, *sorted(seeds)]))[: args.limit]
    catalog = Catalog(root / "catalog.sqlite")
    store = None
    try:
        corpus.check_catalog(catalog.db, initialize=True)
        if not args.dry_run:
            store = Store()
        retry = getattr(args, "retry_transient", False)
        if retry:
            selected = retry_urls(catalog.db)
            print(f"Retrying {len(selected)} temporary or interrupted jobs.")
            if not selected:
                return 0
        for p, targets in parents.items():
            for t in targets:
                catalog.edge(p, t)
        catalog.db.commit()
        from ..services.embed.local import Embedder

        if store and not corpus.curated:
            await store.prepare()
        # V7 never embeds until all parser processes have exited. Loading
        # the model here would keep its RAM occupied throughout acquisition.
        embed = None if corpus.curated else await asyncio.to_thread(Embedder)

        async def publish(batch):
            if corpus.curated:
                return
            await index(catalog, store, args, batch, embed)

        if not args.publish_only:
            await acquire(selected, seeds, catalog, blobs, args, publish)
        # Reconcile aliases and incoming links discovered in later batches.
        if corpus.curated:
            from .publication import publish_curated

            embed = await asyncio.to_thread(Embedder)
            await index(catalog, None, args, embed=embed)
            await publish_curated(
                catalog, store, embed, root, getattr(args, "quality_cases", None)
            )
        elif retry:
            # Group across all sources for correct canonical/alias handling, but
            # only publish recovered documents and their linked targets.
            affected = set()
            for url in selected:
                if catalog.db.execute(
                    "SELECT 1 FROM jobs WHERE url=? AND status='ready'", (url,)
                ).fetchone():
                    affected.add(url)
                    affected.update(
                        row[0]
                        for row in catalog.db.execute(
                            "SELECT target FROM edges WHERE parent=?", (url,)
                        )
                    )
            if affected:
                await index(catalog, store, args, embed=embed, affected=affected)
        else:
            await publish(set(selected) if args.limit is not None else None)
        with args.manifest.open(encoding="utf-8-sig", newline="") as manifest_file:
            manifest_rows = [
                {
                    "source_url": row["url"],
                    "canonical_url": canonical(row["url"]),
                    "parent": row["found_on"],
                    "category": row["category"],
                    "crawl_status": row["status"],
                }
                for row in csv.DictReader(manifest_file)
            ]
        report = catalog.report(seeds, root, manifest_rows)
        if store:
            from ..services.vectordb.store import COLLECTION

            print(
                "Verified collection points:",
                (await store.client.count(COLLECTION, exact=True)).count,
            )
        print(json.dumps(report["summary"]), root / "report.json")
        if retry:
            return int(
                any(
                    catalog.db.execute(
                        "SELECT status FROM jobs WHERE url=?", (url,)
                    ).fetchone()[0]
                    in ("failed", "blocked", "ready", "partial")
                    for url in selected
                )
            )
        return int(
            any(
                report["summary"].get(s)
                for s in ("failed", "blocked", "partial", "ready")
            )
        )
    finally:
        catalog.db.close()
        if store:
            await store.client.close()
