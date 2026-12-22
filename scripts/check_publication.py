"""Offline end-to-end v7 preflight on cached HTML. Uses a temporary Qdrant only."""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def main(root):
    os.environ["SETU_CORPUS"] = "structured-v7"
    import torch
    from pebble import ProcessPool
    from qdrant_client import AsyncQdrantClient

    from app.rag.ingestion.catalog import Catalog
    from app.rag.ingestion.loaders.files import parse_worker
    from app.rag.ingestion.processor import index, parser_workers
    from app.rag.ingestion.publication import publish_curated
    from app.rag.services.embed.local import Embedder
    from app.rag.services.retrieval import index as context
    from app.rag.services.retrieval import lexical
    from app.rag.services.vectordb.store import COLLECTION, Store

    class Local(Store):
        def __init__(self):
            self.client = AsyncQdrantClient(":memory:")

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    targets = ROOT / "data/v7-required.json"
    cache = ROOT / "data/ingestion-fresh"
    jobs = []
    db = context.readonly(cache / "live/catalog.sqlite")
    try:
        for url in json.loads(targets.read_text(encoding="utf8")):
            digest, final, mime = db.execute(
                "SELECT digest,final,mime FROM assets WHERE url=?", (url,)
            ).fetchone()
            assert mime == "text/html"
            jobs.append((url, final, mime, digest))
    finally:
        db.close()
    catalog = Catalog(root / "catalog.sqlite")
    store = Local()
    args = SimpleNamespace(resume=True)
    from app.rag.corpus import corpus

    corpus.check_catalog(catalog.db, initialize=True)
    try:
        start = perf_counter()
        with ProcessPool(max_workers=parser_workers(args)) as pool:
            for url, final, mime, digest in jobs:
                assert (cache / "originals" / digest).is_file()
            futures = [
                pool.schedule(
                    parse_worker,
                    args=(str(cache / "originals" / d), final, mime),
                    timeout=180,
                )
                for _, final, mime, d in jobs
            ]
            for job, future in zip(jobs, futures, strict=True):
                title, blocks, _ = await asyncio.wrap_future(future)
                catalog.db.execute("INSERT INTO assets VALUES(?,?,?,?)", job)
                catalog.db.execute(
                    "INSERT INTO extracted VALUES(?,?,?)",
                    (job[0], title, json.dumps(blocks)),
                )
                catalog.mark(job[0], "ready")
        parsed = perf_counter()
        embedder = Embedder()
        loaded = perf_counter()
        await index(catalog, None, args, embed=embedder)
        await publish_curated(catalog, store, embedder, root, targets)
        published = perf_counter()
        count = (await store.client.count(COLLECTION, exact=True)).count
        assert count > 0
        catalog.db.close()
        assert context.build(root / "catalog.sqlite", root / "context.sqlite") == count
        assert lexical.build(root / "context.sqlite", root / "bm25.sqlite") == count
        print(
            f"{len(jobs)} documents, {count} points. Parse {parsed - start:.2f}s, model load {loaded - parsed:.2f}s, prepare + local publish {published - loaded:.2f}s, indexes {perf_counter() - published:.2f}s."
        )
    finally:
        catalog.db.close()
        await store.client.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        asyncio.run(main(Path(temp)))
