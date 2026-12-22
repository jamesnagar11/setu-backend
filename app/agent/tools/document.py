"""Read a bounded, public campus source already in this turn's evidence."""

import asyncio
import ipaddress
import json
import socket
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from app.agent.providers import Tool
from app.core.config import settings
from app.rag.services.retrieval import index

from . import REF

READ = Tool(
    name="read_document",
    parameters=REF,
    description="Read the full text of one official campus evidence source by number. Use only if missing evidence is likely in that document. Cite its existing number.",
)
MAX_BYTES = 4 * 1024**2
HOSTS = {"iiitbh.ac.in", "www.iiitbh.ac.in"}


async def download(url: str) -> bytes:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() not in HOSTS
        or parsed.query
        or parsed.fragment
        or "\\" in url
    ):
        raise ValueError("Unsupported source")
    host = parsed.netloc.lower()
    addresses = await asyncio.get_running_loop().getaddrinfo(
        host, 443, type=socket.SOCK_STREAM
    )
    ips = [ipaddress.ip_address(a[4][0]) for a in addresses]
    if not ips or not all(a.is_global and not a.is_multicast for a in ips):
        raise ValueError("Unsupported address")
    # Pin the verified IP and keep TLS verification and Host on the original name.
    ip = min(ips, key=lambda a: a.version)
    target = httpx.URL(url).copy_with(host=str(ip))
    async with (
        httpx.AsyncClient(trust_env=False, follow_redirects=False) as client,
        client.stream(
            "GET",
            target,
            headers={"Host": host, "Accept-Encoding": "identity"},
            extensions={"sni_hostname": host},
        ) as response,
    ):
        response.raise_for_status()
        if response.headers.get("content-encoding", "identity") != "identity":
            raise ValueError("Unsupported encoding")
        body = bytearray()
        async for block in response.aiter_raw(32768):
            if len(body) + len(block) > MAX_BYTES:
                raise ValueError("Document too large")
            body.extend(block)
        return bytes(body)


async def extract(data: bytes) -> str:
    # Isolate CPU-heavy parsing from the event loop. Kill on timeout/cancellation.
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(Path(__file__).with_name("extract_text.py")),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        out, _ = await proc.communicate(data)
        if proc.returncode or not out.strip():
            raise ValueError("No complete readable text")
        return out.decode("utf-8")
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()


async def read_document(url: str) -> dict:
    try:
        async with asyncio.timeout(settings.DOCUMENT_TIMEOUT_SECONDS):
            data = await download(url)
            return {"text": await extract(data)}
    except (OSError, ValueError, httpx.HTTPError, TimeoutError):
        return {
            "error": "Full source unavailable, unsupported or too large. Use existing excerpts only."
        }


def indexed_document(chunk) -> str | None:
    """Use only this source's matching, published snapshot. Never scan a catalog."""
    try:
        with closing(index.readonly(index.DEFAULT_INDEX)) as db:
            path, _, count = db.execute("SELECT * FROM info").fetchone()
            if not index.current(db, count):
                return None
            with closing(index.readonly(Path(path))) as catalog:
                row = catalog.execute(
                    "SELECT data FROM evidence WHERE url=? AND length(CAST(data AS BLOB))<=?",
                    (chunk.metadata["source_url"], 2 * 1024**2),
                ).fetchone()
                if not row:
                    return None
                records = json.loads(row[0])
            # V7 keeps non-searchable spans in the local archive only.
            # Never expose them as verified document text.
            records = [
                r
                for r in records
                if r.get("chunker_version") != 7 or r.get("search_role") == "body"
            ]
            if (
                not records
                or len(records) > 256
                or not any(x["id"] == chunk.id for x in records)
            ):
                return None
            parts = []
            for entry in records:
                if any(
                    entry.get(k) != chunk.metadata.get(k)
                    for k in ("source_url", "document_id", "content_hash")
                ):
                    return None
                stored = db.execute(
                    "SELECT meta FROM points WHERE id=?", (entry["id"],)
                ).fetchone()
                if not stored or not index.matches(
                    json.loads(stored[0]), entry, entry["text"]
                ):
                    return None
                parts.append(entry.get("original_text") or entry["text"])
            text = "\n".join(parts)
            return text if len(text) <= 60000 else None
    except (sqlite3.Error, ValueError, TypeError, OSError, KeyError):
        return None
