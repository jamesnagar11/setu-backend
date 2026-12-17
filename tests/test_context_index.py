import hashlib
import json
import sqlite3
from array import array
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient, models

from app.rag.ingestion.catalog import Catalog
from app.rag.services.retrieval import Filters, Retriever, index
from app.rag.services.vectordb.store import COLLECTION


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    catalog = tmp_path / "catalog.sqlite"
    dest = tmp_path / "context.sqlite"
    monkeypatch.setattr(index, "DEFAULT_INDEX", dest)
    src = Catalog(catalog)
    points = []
    for i in range(4):
        pid = str(uuid4())
        payload = {
            "id": pid,
            "source_url": "campus",
            "text": str(i),
            "embedding_model": "e5",
            "content_hash": "a",
            "document_id": "doc",
            "parent_id": "rules",
            "section_id": "fees",
            "position": i,
            "heading_path": ["Fees"],
            "span_ids": ["same" if i != 2 else "other"],
            "kind": "table",
            "locators": [{"scope": "2024" if i == 1 else "2026"}],
        }
        vector = [0.0] * 384
        vector[i] = 1.0
        points.append(models.PointStruct(id=pid, payload=payload, vector=vector))
        key = hashlib.sha256(("e5\0" + str(i)).encode()).hexdigest()
        src.db.execute(
            "INSERT INTO vectors VALUES (?,?)", (key, array("f", vector).tobytes())
        )
    records = [p.payload for p in points]
    src.db.execute("INSERT INTO evidence VALUES (?,?)", ("campus", json.dumps(records)))
    src.acknowledge(src.pending(records))
    src.db.close()
    assert index.build(catalog, dest) == 4
    return catalog, points


@pytest.mark.asyncio
async def test_local_context_matches_remote_and_checks_live_points(snapshot):
    catalog, points = snapshot
    client = AsyncQdrantClient(":memory:")
    try:
        await client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=384, distance=models.Distance.COSINE
            ),
        )
        await client.upsert(COLLECTION, points)
        encoder = Mock()
        encoder.encode_query.return_value = points[0].vector
        service = Retriever(client, encoder)
        expected = await service.retrieve("fees", 1)
        service.index_count = 4
        client.retrieve = AsyncMock(wraps=client.retrieve)
        client.query_batch_points = AsyncMock(wraps=client.query_batch_points)
        assert await service.retrieve("fees", 1) == expected
        client.retrieve.assert_awaited_once()
        client.query_batch_points.assert_not_awaited()
        assert [p.text for p in expected[0].context] == ["3", "2"]
        await service.retrieve("fees", 1, filters=Filters(kind="table"))
        await service.retrieve("fees", 1, exact=True)
        assert client.query_batch_points.await_count == 2
        await client.delete(COLLECTION, models.PointIdsList(points=[points[3].id]))
        hits = await service.retrieve("fees", 1)
        assert [p.text for p in hits[0].context] == ["2"]
        assert client.query_batch_points.await_count == 3
        catalog.touch()
        await service.retrieve("fees", 1)
        assert client.retrieve.await_count == 2
        assert client.query_batch_points.await_count == 4
    finally:
        await client.close()


def test_unpublished_changes_never_replace_existing_index(snapshot):
    path, _ = snapshot
    dest = index.DEFAULT_INDEX
    original = dest.read_bytes()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE uploaded SET fingerprint='outdated'")
    db.close()
    with pytest.raises(ValueError, match="Unpublished"):
        index.build(path, dest)
    assert dest.read_bytes() == original


def test_retry_selection_skips_permanent_errors(tmp_path):
    from app.rag.ingestion.processor import retry_urls

    src = Catalog(tmp_path / "catalog.sqlite")
    try:
        for key, detail in [
            ("dns", "gaierror: lookup failed"),
            ("rate", "HTTPStatusError: Client error '429 Too Many Requests'"),
            ("missing", "HTTPStatusError: Client error '404 Not Found' for url 500"),
            ("bad", "ValueError: parse failure"),
        ]:
            src.mark(key, "failed", detail=detail)
        src.mark("done", "indexed")
        src.mark("policy", "blocked", detail="PermissionError: robots exclusion")
        src.mark("interrupted", "ready")
        assert retry_urls(src.db) == ["dns", "interrupted", "rate"]
    finally:
        src.db.close()
