import asyncio
import math
import os
import socket
from contextlib import suppress
from time import monotonic

import httpx
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ...corpus import corpus

COLLECTION = corpus.collection


async def report_wait(started):
    while True:
        await asyncio.sleep(10)
        print(
            f"Waiting for Qdrant acknowledgment ({monotonic() - started:.0f}s elapsed)...",
            flush=True,
        )


KEYWORD_FIELDS = (
    "search_role",
    "source_scope",
    "document_id",
    "section_id",
    "parent_id",
    "group_id",
    "kind",
    "mime",
    "heading_path",
    "source_url",
    "source_aliases",
    "related_assets",
    "span_ids",
    "locators[].scope",
    "locators[].links",
    "references[].parent",
)
INTEGER_FIELDS = ("position", "locators[].pages")


def dns_failure(error):
    # HTTPX can wrap the original socket error in multiple transport layers.
    cause = error.source
    while cause is not None:
        if isinstance(cause, socket.gaierror) or getattr(cause, "errno", None) == 11001:
            return True
        cause = cause.__cause__ or cause.__context__
    return "[Errno 11001] getaddrinfo failed" in str(error.source)


class Store:
    def __init__(self):
        self._first_write = True
        self.client = AsyncQdrantClient(
            url=os.environ["QDRANT_CLUSTER_ENDPOINT"],
            api_key=os.environ["QDRANT_API_KEY"],
            timeout=30,
            limits=httpx.Limits(
                max_connections=32, max_keepalive_connections=12, keepalive_expiry=45
            ),
        )

    async def prepare(self):
        if not await self.client.collection_exists(COLLECTION):
            await self.client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(
                    size=384, distance=models.Distance.COSINE
                ),
            )
        await self.validate_collection()
        await self.ensure_indexes()

    async def ensure_indexes(self):
        existing = (await self.client.get_collection(COLLECTION)).payload_schema or {}
        for key in (*KEYWORD_FIELDS, *INTEGER_FIELDS):
            if key in existing:
                continue
            schema = (
                models.PayloadSchemaType.INTEGER
                if key in INTEGER_FIELDS
                else models.PayloadSchemaType.KEYWORD
            )
            await self.client.create_payload_index(
                COLLECTION, field_name=key, field_schema=schema, wait=True
            )

    async def validate_collection(self):
        for attempt in range(3):
            try:
                info = await self.client.get_collection(COLLECTION)
                break
            except ResponseHandlingException as exc:
                if attempt == 2 or not dns_failure(exc):
                    raise
                await asyncio.sleep(2**attempt)
        schema = info.config.params.vectors
        if (
            getattr(schema, "size", None) != 384
            or schema.distance != models.Distance.COSINE
        ):
            raise ValueError("Incompatible Setu Qdrant collection")

        return info.points_count

    async def _confirmed(self, points):
        """A lost response can hide a successful write. IDs alone may be stale."""
        try:
            records = await self.client.retrieve(
                COLLECTION,
                ids=[p.id for p in points],
                with_payload=True,
                with_vectors=True,
            )
        except (ResponseHandlingException, UnexpectedResponse, httpx.TransportError):
            return False

        found = {r.id: r for r in records}
        for point in points:
            record = found.get(point.id)
            if record is None or record.payload != point.payload:
                return False
            # Qdrant normalizes cosine vectors and stores float32 components.
            vector = record.vector
            if not isinstance(vector, list) or len(vector) != len(point.vector):
                return False
            norm = math.hypot(*point.vector)
            if not norm or not all(
                math.isclose(a / norm, b, abs_tol=1e-6)
                for a, b in zip(point.vector, vector, strict=True)
            ):
                return False
        print(
            f"Verified {len(points)} existing Qdrant payloads and vectors.", flush=True
        )
        return True

    async def write(self, batch, vectors):
        points = [
            models.PointStruct(id=p["id"], payload=p, vector=v)
            for p, v in zip(batch, vectors, strict=True)
        ]
        # Only the first pending batch can straddle a previous process failure.
        if self._first_write:
            self._first_write = False
            if await self._confirmed(points):
                return
        # Large metadata can turn even a 32-point request into several MB.
        # Keep the original checkpoint boundary and never split a single point.
        group = []
        size = 0
        for point in points:
            length = len(point.model_dump_json().encode()) + 1
            if group and size + length > 1024 * 1024:
                await self._upload(group)
                group = []
                size = 0
            group.append(point)
            size += length
        if group:
            await self._upload(group)

    async def _upload(self, points, *, split=True):
        for attempt in range(4):
            print(
                f"Uploading {len(points)} chunks to Qdrant (attempt {attempt + 1}/4)...",
                flush=True,
            )
            heartbeat = asyncio.create_task(report_wait(monotonic()))
            try:
                await self.client.upsert(COLLECTION, points, wait=True)
                print(f"Qdrant acknowledged {len(points)} chunks.", flush=True)
                return
            except (
                ResponseHandlingException,
                UnexpectedResponse,
                httpx.TransportError,
            ) as exc:
                heartbeat.cancel()
                status = getattr(exc, "status_code", None)
                cause = getattr(exc, "source", exc)
                if isinstance(
                    cause,
                    (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError),
                ) or status in (502, 503, 504):
                    if await self._confirmed(points):
                        return
                    if (
                        split
                        and attempt == 1
                        and len(points) > 8
                        and isinstance(cause, httpx.ReadTimeout)
                    ):
                        print(
                            "Repeated read timeout. Retrying in groups of 8.",
                            flush=True,
                        )
                        for offset in range(0, len(points), 8):
                            await self._upload(points[offset : offset + 8], split=False)
                        return
                if attempt == 3 or (
                    status is not None and status != 429 and status < 500
                ):
                    raise
                print(
                    f"Upload interrupted ({type(cause).__name__}). Retrying in {2**attempt}s.",
                    flush=True,
                )
            finally:
                heartbeat.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat
            await asyncio.sleep(2**attempt)

    async def retire_alias(self, ids):
        """Remove previously indexed alias chunks after canonical upserts succeed."""
        for start in range(0, len(ids), 128):
            await self.client.delete(
                COLLECTION,
                models.PointIdsList(points=ids[start : start + 128]),
                wait=True,
            )
