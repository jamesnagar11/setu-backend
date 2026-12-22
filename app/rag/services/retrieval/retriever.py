"""Read-only cosine retrieval over the existing Setu campus collection."""

import asyncio
import logging
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import chain
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv
from qdrant_client import AsyncQdrantClient, models

from ..structure import SECTION_LIMIT, fingerprint
from ..vectordb.store import COLLECTION, Store
from . import index, lexical
from .context import (
    Filters,
    compatible,
    identity,
    match,
    relationships,
    structural_relation,
)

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
    lexical_match: bool = False
    rerank_score: float | None = None
    fusion_score: float | None = None
    relevance: float | None = None
    support_score: float | None = None


_verified: ContextVar[dict[tuple[int, str], Chunk] | None] = ContextVar(
    "verified_points", default=None
)


@contextmanager
def verified_points():
    """Share only this run's verified Qdrant payloads with its expansion node."""
    cache: dict[tuple[int, str], Chunk] = {}
    token = _verified.set(cache)
    try:
        yield
    finally:
        cache.clear()
        _verified.reset(token)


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
        self.index_count = None
        self.compact = False
        self.collection_count = 0
        self._encoding = asyncio.Lock()
        self._search_slots = asyncio.Semaphore(4)

    @classmethod
    @asynccontextmanager
    async def open(cls, *, local_context=True):
        """Open the configured collection and release the client on shutdown."""
        load_dotenv()
        store = Store()
        try:
            count = await store.validate_collection()
            from ..embed.local import Embedder

            service = cls(store.client, await asyncio.to_thread(Embedder))
            service.collection_count = count
            service.compact = lexical.DEFAULT.is_file()
            if local_context and index.DEFAULT_INDEX.is_file():
                service.index_count = count
            yield service
        finally:
            await store.client.close()

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        filters: Filters | None = None,
        context_size: int = 2,
        exact: bool = False,
    ) -> list[Chunk]:
        """Return up to k chunks, highest cosine first. Database errors propagate."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if type(k) is not int or not 1 <= k <= 100:
            raise ValueError("k must be an integer from 1 to 100")

        if type(context_size) is not int or not 0 <= context_size <= 5:
            raise ValueError("context_size must be an integer from 0 to 5")
        if type(exact) is not bool:
            raise ValueError("exact must be a boolean")
        vector, anchors = await self.dense(
            query, k, filters=filters, exact=exact, workflow=False
        )
        return await self.expand(
            anchors, vector, context_size, filters=filters, exact=exact
        )

    async def dense(
        self,
        query: str,
        k: int,
        *,
        filters: Filters | None = None,
        exact: bool = False,
        workflow: bool = True,
    ) -> tuple[list[float], list[Chunk]]:
        compact = self.compact and workflow
        conditions = (filters or Filters()).conditions()
        from ...corpus import corpus

        if workflow and corpus.structured:
            conditions.append(match("search_role", "body"))
        async with self._encoding:
            vector = await asyncio.to_thread(self.embedder.encode_query, query.strip())
        params = models.SearchParams(exact=exact, hnsw_ef=128)
        # Retry only if aliases or unusable payloads actually cost us results.
        limits = (max(48, 3 * k),) if compact else (k + min(4, k), 3 * k, 8 * k)
        for limit in limits:
            response = await self.client.query_points(
                collection_name=COLLECTION,
                query=vector,
                limit=limit,
                query_filter=models.Filter(must=conditions) if conditions else None,
                search_params=params,
                with_payload=lexical.VERIFY if compact else True,
                with_vectors=False,
            )
            if compact:
                await asyncio.to_thread(
                    lexical.hydrate, response.points, self.collection_count
                )
            cache = _verified.get()
            if compact and cache is not None:
                # The overfetch often already contains the selected support.
                for point in response.points:
                    part = to_chunk(point)
                    if part and len(cache) < 512:
                        cache[id(self), part.id] = part
            anchors, seen = [], set()
            for point in sorted(response.points, key=lambda p: (-p.score, str(p.id))):
                chunk = to_chunk(point)
                if chunk is None or (
                    compact and chunk.metadata["search_role"] != "body"
                ):
                    continue
                key = identity(chunk)
                if key not in seen:
                    anchors.append(chunk)
                    seen.add(key)
                if len(anchors) == k:
                    break
            if len(anchors) == k or len(response.points) < limit:
                break
        return vector, anchors

    async def sparse(self, query: str, k: int) -> list[Chunk]:
        rows = await asyncio.to_thread(lexical.search, query, k, self.collection_count)
        if not rows:
            return []
        ids = [int(pid) if pid.isdecimal() else pid for pid, _, _ in rows]
        points = await self.client.retrieve(
            COLLECTION,
            ids=ids,
            with_payload=lexical.VERIFY if self.compact else True,
            with_vectors=False,
        )
        if self.compact:
            await asyncio.to_thread(lexical.hydrate, points, self.collection_count)
        payloads = {str(p.id): dict(p.payload or {}) for p in points}
        results = []
        for pid, digest, complete in rows:
            payload = payloads.get(pid, {})
            text = payload.pop("text", None)
            if isinstance(text, str) and fingerprint(text) == digest:
                payload.pop("id", None)
                results.append(Chunk(pid, text, 0.0, payload, lexical_match=complete))
        if len(results) != len(rows):
            raise lexical.IndexUnavailable(
                "Published documents and lexical index differ"
            )
        cache = _verified.get()
        if self.compact and cache is not None:
            for part in results:
                if len(cache) < 512:
                    cache[id(self), part.id] = part
        return results

    async def expand(
        self,
        anchors: list[Chunk],
        vector: list[float],
        context_size: int,
        *,
        relations: tuple[str, ...] = (),
        forward: bool = False,
        filters: Filters | None = None,
        exact: bool = False,
    ) -> list[Chunk]:
        conditions = (filters or Filters()).conditions()
        seen = {identity(a) for a in anchors}
        params = models.SearchParams(exact=exact, hnsw_ef=128)
        if not context_size or not anchors:
            return anchors

        if self.index_count and not conditions and not exact:
            local = await self._local_context(
                anchors, seen.copy(), vector, context_size, relations, forward
            )
            if local is not None:
                return local
        return await self._expand(
            anchors, seen, vector, params, conditions, context_size, relations, forward
        )

    async def prefetch_support(self, candidates: list[Chunk], vector: list[float]):
        """Warm the per-turn verification cache, never choose evidence here."""
        cache = _verified.get()
        if not self.compact or not self.index_count or cache is None or not candidates:
            return
        if not all(a.metadata.get("projection") for a in candidates):
            return
        try:
            async with asyncio.timeout(0.55):
                options = await asyncio.to_thread(
                    index.candidates,
                    index.DEFAULT_INDEX,
                    self.index_count,
                    candidates[:8],
                    vector,
                    4,
                )
                if not options:
                    return
                options = await asyncio.to_thread(
                    lexical.usable_support, options, self.collection_count
                )
                # A single read, even if several candidates share a document.
                ids: dict[str, None] = {}
                for group in options:
                    missing = [p for p in group if (id(self), p.id) not in cache]
                    for part in sorted(missing, key=lambda p: -p.score)[:4]:
                        ids[part.id] = None
                if not ids:
                    return
                points = await self.client.retrieve(
                    COLLECTION,
                    ids=list(ids),
                    with_payload=lexical.VERIFY,
                    with_vectors=False,
                )
                await asyncio.to_thread(lexical.hydrate, points, self.collection_count)
                for point in points:
                    data = dict(point.payload or {})
                    text = data.pop("text", None)
                    data.pop("id", None)
                    if (
                        str(point.id) in ids
                        and isinstance(text, str)
                        and len(cache) < 512
                    ):
                        cache[id(self), str(point.id)] = Chunk(
                            str(point.id), text, 0.0, data
                        )
        except Exception as exc:  # noqa: BLE001 - optional cache warmup must not fail the authoritative search
            logging.getLogger(__name__).debug(
                "Skipped support prefetch (%s)", type(exc).__name__
            )

    async def _local_context(
        self, anchors, seen, vector, context_size, relations, forward
    ):
        try:
            support = await asyncio.to_thread(
                index.candidates,
                index.DEFAULT_INDEX,
                self.index_count,
                anchors,
                vector,
                context_size,
            )
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
            logging.getLogger(__name__).warning(
                "Context index unavailable, using Qdrant", exc_info=True
            )
            return None
        if support is None:
            return None
        compact = self.compact and all(a.metadata.get("projection") for a in anchors)
        if compact:
            support = await asyncio.to_thread(
                lexical.usable_support, support, self.collection_count
            )
        selected = self._choose(
            anchors, support, seen, context_size, relations, forward
        )
        parts = {c.id: c for a in selected for c in a.context}
        if not parts:
            return selected
        # Hydrate only the winning evidence, retaining full source metadata.
        payloads = {}
        cache = _verified.get()
        if compact and cache:
            for pid, part in parts.items():
                existing = cache.get((id(self), pid))
                if existing and index.matches(
                    part.metadata, existing.metadata, existing.text
                ):
                    payloads[pid] = replace(
                        part, text=existing.text, metadata=existing.metadata
                    )
        ids = [pid for pid in parts if pid not in payloads]
        for start in range(0, len(ids), 128):
            records = await self.client.retrieve(
                COLLECTION,
                ids=ids[start : start + 128],
                with_payload=lexical.VERIFY if compact else True,
                with_vectors=False,
            )
            if compact:
                await asyncio.to_thread(lexical.hydrate, records, self.collection_count)
            for record in records:
                payload = dict(record.payload or {})
                text = payload.pop("text", None)
                payload.pop("id", None)
                part = parts[str(record.id)]
                if not isinstance(text, str) or not index.matches(
                    part.metadata, payload, text
                ):
                    return None
                payloads[part.id] = replace(part, text=text, metadata=payload)
        if len(payloads) != len(parts):
            return None
        return [
            replace(a, context=tuple(payloads[c.id] for c in a.context))
            for a in selected
        ]

    async def _expand(
        self,
        anchors,
        seen,
        vector,
        params,
        conditions,
        context_size,
        relations,
        forward,
    ):
        compact = self.compact and all(a.metadata.get("projection") for a in anchors)
        support = [[] for _ in anchors]
        excluded = models.HasIdCondition(
            has_id=[int(h.id) if h.id.isdecimal() else h.id for h in anchors]
        )
        structural = {"continuation", "parent", "neighbor", "section"}
        pending = {}

        def schedule(i, relation, condition, limit):
            # Reuse identical searches across anchors, including shared attachments.
            key = (condition.model_dump_json(), limit)
            if key not in pending:
                pending[key] = (
                    models.QueryRequest(
                        query=vector,
                        filter=models.Filter(
                            must=[*conditions, condition], must_not=[excluded]
                        ),
                        params=params,
                        limit=limit,
                        with_payload=lexical.VERIFY if compact else True,
                        with_vector=False,
                    ),
                    [],
                )
            pending[key][1].append((i, relation))

        def targeted(i):
            for relation, condition in relationships(anchors[i].metadata):
                if relation in structural:
                    schedule(i, relation, condition, context_size + 3)

        manifests = {}
        for i, anchor in enumerate(anchors):
            meta = anchor.metadata
            for relation, condition in relationships(meta):
                if relation not in structural:
                    schedule(i, relation, condition, context_size + 3)
            doc, section = meta.get("document_id"), meta.get("section_id")
            if not doc or not section:
                continue
            ids = meta.get("section_ids")
            size = meta.get("section_size")
            if (
                isinstance(ids, list)
                and len(ids) == size
                and 0 < size <= SECTION_LIMIT
                and anchor.id in ids
            ):
                for pid in ids:
                    if isinstance(pid, str) and pid.isdecimal():
                        pid = int(pid)
                    if pid not in excluded.has_id:
                        manifests.setdefault(pid, []).append(i)
            elif type(size) is int and size > SECTION_LIMIT:
                targeted(i)
            else:
                # Legacy payloads have no manifest. Probe each distinct section once.
                condition = models.Filter(
                    must=[match("document_id", doc), match("section_id", section)]
                )
                schedule(i, "probe", condition, SECTION_LIMIT + 1)

        # Restrict scoring to the explicit ID set. Qdrant applies caller filters
        # and returns cosine scores without transferring full vectors.
        manifest_ids = list(manifests)
        for start in range(0, len(manifest_ids), 128):
            ids = manifest_ids[start : start + 128]
            schedule(None, "ids", models.HasIdCondition(has_id=ids), len(ids))

        async def batch(requests):
            async with self._search_slots:
                return await self.client.query_batch_points(
                    COLLECTION, requests=requests
                )

        while pending:
            jobs = list(pending.values())
            pending.clear()
            results = await asyncio.gather(
                *(
                    batch([req for req, _ in jobs[start : start + 16]])
                    for start in range(0, len(jobs), 16)
                )
            )
            if compact:
                points = [
                    p
                    for batch_result in results
                    for r in batch_result
                    for p in r.points
                ]
                await asyncio.to_thread(lexical.hydrate, points, self.collection_count)
            for (_, owners), result in zip(
                jobs, chain.from_iterable(results), strict=True
            ):
                if owners[0][1] == "probe" and len(result.points) > SECTION_LIMIT:
                    # Broad section search could miss a weakly scoring split row.
                    for i, _ in owners:
                        targeted(i)
                    continue
                for point in result.points:
                    chunk = to_chunk(point)
                    if (
                        chunk is None
                        or identity(chunk) in seen
                        or (
                            compact
                            and chunk.metadata.get("search_role")
                            not in ("body", "reference")
                        )
                    ):
                        continue
                    targets = owners
                    if owners[0][1] == "ids":
                        targets = [(i, "ids") for i in manifests.get(point.id, ())]
                    for i, relation in targets:
                        if relation in ("probe", "ids"):
                            relation = structural_relation(
                                anchors[i].metadata, chunk.metadata
                            )
                        if relation and compatible(anchors[i], chunk):
                            support[i].append(replace(chunk, relation=relation))
        return self._choose(anchors, support, seen, context_size, relations, forward)

    @staticmethod
    def _choose(anchors, support, seen, context_size, relations=(), forward=False):
        enriched = []
        for anchor, options in zip(anchors, support):
            chosen = []

            def priority(chunk, anchor=anchor):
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
                if relations:
                    rank = {name: i for i, name in enumerate(relations)}
                    a = anchor.metadata.get("position")
                    b = chunk.metadata.get("position")
                    if (
                        type(a) is int
                        and type(b) is int
                        and chunk.relation
                        in ("parent", "neighbor", "continuation", "section")
                    ):
                        distance = abs(b - a) + (1000 if forward and b < a else 0)
                return (
                    rank.get(chunk.relation, len(rank)),
                    distance,
                    -chunk.score,
                    chunk.id,
                )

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
