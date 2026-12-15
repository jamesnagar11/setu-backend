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
            payload = dict(
                document_id="policy",
                section_id="fees",
                parent_id="table",
                heading_path=["Fees"],
                position=i,
                source_url="https://www.iiitbh.ac.in/fees",
                kind="table",
                text=f"row {i}",
                locators=[dict(scope="2026", pages=[4])],
            )
            payload.update(updates)
            return models.PointStruct(
                id=i, vector=[score, 1.0 - score], payload=payload
            )

        await client.upsert(
            COLLECTION,
            [
                point(1, 1.0),
                point(2, 0.1),
                point(3, 0.99, locators=[dict(scope="2024", pages=[4])]),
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
                    payload=dict(
                        text="Form",
                        source_url="https://www.iiitbh.ac.in/form",
                        locators=[dict(links=["https://example.org/form.pdf"])],
                    ),
                ),
                models.PointStruct(
                    id=2,
                    vector=[0.9, 0.1],
                    payload=dict(
                        text="Form",
                        source_url="https://www.iiitbh.ac.in/index.php/form",
                    ),
                ),
                models.PointStruct(
                    id=3,
                    vector=[0.0, 1.0],
                    payload=dict(
                        text="Instructions", source_url="https://example.org/form.pdf"
                    ),
                ),
            ],
        )
        hits = await service.retrieve("Registration", 1)
        assert [(c.id, c.relation) for c in hits[0].context] == [("3", "attachment")]
        assert len(await service.retrieve("Registration", 3)) == 2
    finally:
        await client.close()
