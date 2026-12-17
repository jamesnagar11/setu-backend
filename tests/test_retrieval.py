from unittest.mock import Mock

import pytest
from qdrant_client import AsyncQdrantClient, models

from app.rag.services.retrieval import Retriever
from app.rag.services.vectordb.store import COLLECTION


@pytest.mark.asyncio
async def test_cosine_ranking_and_metadata():
    client = AsyncQdrantClient(":memory:")
    try:
        await client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        encoder = Mock()
        encoder.encode_query.return_value = [1.0, 0.0]
        service = Retriever(client, encoder)
        assert await service.retrieve("Fees?") == []
        await client.upsert(
            COLLECTION,
            [
                models.PointStruct(
                    id=i, vector=v, payload={"text": str(i), "source_url": "campus"}
                )
                for i, v in enumerate([[0.0, 5.0], [1.0, 0.0], [4.0, 3.0]])
            ],
        )
        hits = await service.retrieve("  Fees?  ", 2)
        encoder.encode_query.assert_called_with("Fees?")
        assert [h.id for h in hits] == ["1", "2"]
        assert [h.score for h in hits] == pytest.approx([1, 0.8])
        assert hits[0].metadata["source_url"] == "campus"
        assert len(await service.retrieve("Fees?", 10)) == 3
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,k", [(" ", 2), (None, 1), ("q", True), ("q", 0), ("q", 101), ("q", 1.5)]
)
async def test_invalid_input(query, k):
    encoder = Mock()
    with pytest.raises(ValueError):
        await Retriever(Mock(), encoder).retrieve(query, k)
    encoder.encode_query.assert_not_called()


@pytest.mark.asyncio
async def test_expansion_respects_filters_and_excludes_cross_scope():
    from app.rag.services.retrieval import Filters

    client = AsyncQdrantClient(":memory:")
    try:
        await client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        encoder = Mock()
        encoder.encode_query.return_value = [1.0, 0.0]
        service = Retriever(client, encoder)

        def point(i, score, **updates):
            payload = {
                "document_id": "policy",
                "section_id": "fees",
                "parent_id": "table",
                "heading_path": ["Fees"],
                "position": i,
                "source_url": "https://www.iiitbh.ac.in/fees",
                "kind": "table",
                "text": f"row {i}",
                "locators": [{"scope": "2026", "pages": [4]}],
            }
            payload.update(updates)
            return models.PointStruct(
                id=i, vector=[score, 1.0 - score], payload=payload
            )

        await client.upsert(
            COLLECTION,
            [
                point(1, 1.0),
                point(2, 0.1),
                point(3, 0.99, locators=[{"scope": "2024", "pages": [4]}]),
                point(4, 0.98, document_id="other"),
                point(5, 0.95, kind="list"),
                point(6, 0.2, parent_id="exception"),
            ],
        )
        filters = Filters(kind="table", page=4, heading="Fees", scope="2026")
        hits = await service.retrieve("Fees", 1, filters=filters)
        assert [p.id for p in hits] == ["1"]
        assert [(p.id, p.relation) for p in hits[0].context] == [
            ("2", "parent"),
            ("6", "section"),
        ]
        assert hits[0].context[0].score < 0.2
        assert (await service.retrieve("Fees", 1, context_size=0))[0].context == ()
        assert await service.retrieve("Fees", filters=Filters(page=8)) == []
        assert "3" not in [
            c.id for c in (await service.retrieve("Fees", 1, context_size=5))[0].context
        ]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_alias_deduplication_and_linked_evidence():
    client = AsyncQdrantClient(":memory:")
    try:
        await client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        encoder = Mock()
        encoder.encode_query.return_value = [1.0, 0.0]
        service = Retriever(client, encoder)
        await client.upsert(
            COLLECTION,
            [
                models.PointStruct(
                    id=1,
                    vector=[1.0, 0.0],
                    payload={
                        "text": "Form",
                        "source_url": "https://www.iiitbh.ac.in/form",
                        "locators": [{"links": ["https://example.org/form.pdf"]}],
                    },
                ),
                models.PointStruct(
                    id=2,
                    vector=[0.9, 0.1],
                    payload={
                        "text": "Form",
                        "source_url": "https://www.iiitbh.ac.in/index.php/form",
                    },
                ),
                models.PointStruct(
                    id=3,
                    vector=[0.0, 1.0],
                    payload={
                        "text": "Instructions",
                        "source_url": "https://example.org/form.pdf",
                    },
                ),
            ],
        )
        hits = await service.retrieve("Registration", 1)
        assert [(c.id, c.relation) for c in hits[0].context] == [("3", "attachment")]
        assert len(await service.retrieve("Registration", 3)) == 2
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("count,annotated", [(6, True), (18, True), (18, False)])
async def test_section_expansion_preserves_low_score_continuation(count, annotated):
    from unittest.mock import AsyncMock

    from app.rag.services.retrieval import Filters
    from app.rag.services.structure import annotate

    async_client = AsyncQdrantClient(":memory:")
    try:
        await async_client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        records = [
            {
                "id": str(i),
                "document_id": "doc",
                "section_id": "rules",
                "heading_path": ["Rules"],
                "position": i,
                "text": f"part {i}",
                "span_ids": ["same" if i in (0, 1, count - 1) else str(i)],
                "kind": "other" if i == 1 else "table",
            }
            for i in range(count)
        ]
        if annotated:
            annotate(records)
        await async_client.upsert(
            COLLECTION,
            [
                models.PointStruct(id=i, payload=m, vector=[1.0, float(i)])
                for i, m in enumerate(records)
            ],
        )
        encoder = Mock()
        encoder.encode_query.return_value = [1.0, 0.0]
        service = Retriever(async_client, encoder)
        async_client.query_batch_points = AsyncMock(
            wraps=async_client.query_batch_points
        )
        (hit,) = await service.retrieve(
            "rules", 1, context_size=1, filters=Filters(kind="table")
        )
        assert [(c.id, c.relation) for c in hit.context] == [
            (str(count - 1), "continuation")
        ]
        if count == 6:
            (req,) = async_client.query_batch_points.call_args.kwargs["requests"]
            assert isinstance(req.filter.must[-1], models.HasIdCondition)
    finally:
        await async_client.close()


@pytest.mark.asyncio
async def test_adaptive_overfetch_and_exact_control():
    from unittest.mock import AsyncMock

    from app.rag.services.structure import fingerprint

    client = AsyncMock()
    points = [
        Mock(id=i, score=1.0, payload={"text": "same  text", "source_url": "campus"})
        for i in range(5)
    ]
    points[0].payload.update(text_hash=fingerprint("same text"))
    points.append(
        Mock(id=5, score=0.7, payload={"text": "other", "source_url": "campus"})
    )
    client.query_points.side_effect = lambda **kw: Mock(points=points[: kw["limit"]])
    service = Retriever(client, Mock())
    results = await service.retrieve("query", 2, context_size=0)
    assert [r.id for r in results] == ["0", "5"]
    assert [c.kwargs["limit"] for c in client.query_points.call_args_list] == [4, 6]
    assert not client.query_points.call_args.kwargs["search_params"].exact
    await service.retrieve("query", 1, context_size=0, exact=True)
    assert client.query_points.call_args.kwargs["search_params"].exact
