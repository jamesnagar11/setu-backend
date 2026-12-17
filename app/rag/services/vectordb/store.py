import asyncio
import os
import socket
from contextlib import suppress
from time import monotonic

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

COLLECTION = "setu_campus_v1"


async def report_wait(started):
    while True:
        await asyncio.sleep(10)
        print(
            f"Waiting for Qdrant acknowledgment ({monotonic() - started:.0f}s elapsed)...",
            flush=True,
        )


KEYWORD_FIELDS = (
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
        self.client = AsyncQdrantClient(
            url=os.environ["QDRANT_CLUSTER_ENDPOINT"],
            api_key=os.environ["QDRANT_API_KEY"],
            timeout=30,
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

    async def write(self, batch, vectors):
        points = [
            models.PointStruct(id=p["id"], payload=p, vector=v)
            for p, v in zip(batch, vectors, strict=True)
        ]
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
            except (ResponseHandlingException, UnexpectedResponse) as exc:
                status = getattr(exc, "status_code", None)
                if attempt == 3 or (
                    status is not None and status != 429 and status < 500
                ):
                    raise
                print(
                    f"Upload interrupted ({type(exc).__name__}). Retrying in {2**attempt}s.",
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
