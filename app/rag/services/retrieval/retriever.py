"""Read-only cosine retrieval over the existing Setu campus collection."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv
from qdrant_client import AsyncQdrantClient, models

from ..vectordb.store import COLLECTION, Store
from .context import Filters, compatible, identity, relationships

if TYPE_CHECKING:
    from ..embed.local import Embedder


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    text: str
    score: float
    metadata: dict[str, Any]
    relation: str = "direct"
    context: tuple["Chunk", ...] = ()


def to_chunk(point, relation="direct"):
    metadata = dict(point.payload or {})
    text = metadata.pop("text", None)
    if not isinstance(text, str) or not text.strip():
        return None
    metadata.pop("id", None)
    return Chunk(str(point.id), text, point.score, metadata, relation)


class Retriever:
    """Reuse one instance across questions in the application's async lifespan."""

    def __init__(self, client: AsyncQdrantClient, embedder: "Embedder"):
        self.client = client
        self.embedder = embedder
        self._encoding = asyncio.Lock()

    @classmethod
    @asynccontextmanager
    async def open(cls):
        """Open the configured collection and release the client on shutdown."""
        load_dotenv()
        store = Store()
        try:
            await store.validate_collection()
            from ..embed.local import Embedder

            yield cls(store.client, await asyncio.to_thread(Embedder))
        finally:
            await store.client.close()

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        filters: Filters | None = None,
        context_size: int = 2,
    ) -> list[Chunk]:
        """Return up to k chunks, highest cosine first. Database errors propagate."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if type(k) is not int or not 1 <= k <= 100:
            raise ValueError("k must be an integer from 1 to 100")

        if type(context_size) is not int or not 0 <= context_size <= 5:
            raise ValueError("context_size must be an integer from 0 to 5")
        conditions = (filters or Filters()).conditions()
        async with self._encoding:
            vector = await asyncio.to_thread(self.embedder.encode_query, query.strip())
        anchors = []
        seen = set()
        # Overfetch to replace repeated URLs or empty legacy payloads.
        response = await self.client.query_points(
            collection_name=COLLECTION,
            query=vector,
            limit=k * 3,
            query_filter=models.Filter(must=conditions) if conditions else None,
            search_params=models.SearchParams(exact=True),
            with_payload=True,
            with_vectors=False,
        )
        for point in response.points:
            chunk = to_chunk(point)
            if chunk is None or identity(chunk) in seen:
                continue
            anchors.append(chunk)
            seen.add(identity(chunk))
            if len(anchors) == k:
                break
        if not context_size or not anchors:
            return anchors

        # One-hop expansion only. A neighbor competes within its own relationship,
        # so a low cosine score cannot exclude it from consideration globally.
        requests = []
        owners = []
        support = [[] for _ in anchors]
        excluded = models.HasIdCondition(
            has_id=[int(h.id) if h.id.isdecimal() else h.id for h in anchors]
        )
        for i, anchor in enumerate(anchors):
            for relation, condition in relationships(anchor.metadata):
                requests.append(
                    models.QueryRequest(
                        query=vector,
                        filter=models.Filter(
                            must=[*conditions, condition], must_not=[excluded]
                        ),
                        limit=context_size + 3,
                        with_payload=True,
                        with_vector=False,
                    )
                )
                owners.append((i, relation))
        for start in range(0, len(requests), 16):
            results = await self.client.query_batch_points(
                COLLECTION, requests=requests[start : start + 16]
            )
            for (i, relation), result in zip(
                owners[start : start + 16], results, strict=True
            ):
                for point in result.points:
                    chunk = to_chunk(point, relation)
                    if (
                        chunk
                        and identity(chunk) not in seen
                        and compatible(anchors[i], chunk)
                    ):
                        support[i].append(chunk)
        enriched = []
        for anchor, options in zip(anchors, support):
            chosen = []

            def priority(chunk):
                rank = {
                    "continuation": 0,
                    "figure": 1,
                    "attachment": 1,
                    "parent": 2,
                    "neighbor": 3,
                    "referrer": 4,
                    "section": 5,
                }
                distance = (
                    abs(
                        chunk.metadata.get("position", 0)
                        - anchor.metadata.get("position", 0)
                    )
                    if chunk.relation in ("continuation", "parent")
                    else 0
                )
                return rank[chunk.relation], distance, -chunk.score

            for chunk in sorted(options, key=priority):
                key = identity(chunk)
                if key in seen:
                    continue
                chosen.append(chunk)
                seen.add(key)
                if len(chosen) == context_size:
                    break
            enriched.append(replace(anchor, context=tuple(chosen)))
        return enriched
