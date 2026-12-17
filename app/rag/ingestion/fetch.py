import asyncio
import hashlib
import ipaddress
import socket
import tempfile
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote, urldefrag, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

AGENT = "SetuCampusIndexer"


def canonical(url):
    url = urldefrag(url.strip())[0]
    p = urlsplit(url)
    if p.scheme not in ("https", "http") or not p.hostname or p.username or p.password:
        raise ValueError("unsupported destination")
    return p._replace(
        netloc=p.netloc.lower(), path=quote(p.path or "/", safe="/%:@!$&'()*+,;=-._~")
    ).geturl()


class Fetcher:
    def __init__(self, client, root):
        self.client, self.root = client, root
        self.hosts = defaultdict(lambda: asyncio.Semaphore(2))
        self.rules = {}
        self.unavailable = {}
        self.locks = defaultdict(asyncio.Lock)

    async def allowed(self, url):
        p = urlsplit(url)
        addresses = await asyncio.get_running_loop().getaddrinfo(
            p.hostname,
            p.port or (443 if p.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
        if any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
            raise ValueError("non-public destination")
        origin = f"{p.scheme}://{p.netloc}"
        async with self.locks[origin]:
            if origin in self.unavailable:
                raise ConnectionError(self.unavailable[origin])
            if origin not in self.rules:
                for attempt in range(3):
                    try:
                        r = await self.client.get(origin + "/robots.txt", timeout=8)
                        if r.status_code >= 500 or r.status_code == 429:
                            r.raise_for_status()
                        break
                    except httpx.HTTPError as exc:
                        if attempt == 2:
                            self.unavailable[origin] = (
                                f"robots unavailable: {type(exc).__name__}"
                            )
                            raise ConnectionError(self.unavailable[origin]) from exc
                        await asyncio.sleep(2**attempt)
                rules = RobotFileParser()
                if r.status_code >= 500 or r.status_code == 429:
                    r.raise_for_status()
                rules.parse(
                    ["User-agent: *", "Disallow: /"]
                    if r.status_code in (401, 403)
                    else r.text.splitlines()
                    if r.is_success
                    else []
                )
                self.rules[origin] = rules
        if not self.rules[origin].can_fetch(AGENT, url):
            raise PermissionError("robots exclusion")

    async def fetch(self, url):
        for attempt in range(3):
            try:
                return await self.once(url)
            except (
                socket.gaierror,
                httpx.TransportError,
                httpx.HTTPStatusError,
            ) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", 0)
                if attempt == 2 or (status and status != 429 and status < 500):
                    raise
                delay = getattr(getattr(exc, "response", None), "headers", {}).get(
                    "retry-after", ""
                )
                await asyncio.sleep(
                    min(60, int(delay)) if delay.isdigit() else 2**attempt
                )

    async def once(self, url):
        for _ in range(8):
            async with self.hosts[urlsplit(url).hostname]:
                await self.allowed(url)
                async with self.client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = canonical(urljoin(url, response.headers["location"]))
                        continue
                    response.raise_for_status()
                    mime = (
                        response.headers.get("content-type", "")
                        .partition(";")[0]
                        .lower()
                    )
                    path = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            delete=False, dir=self.root
                        ) as f:
                            path = Path(f.name)
                            h = hashlib.sha256()
                            async for data in response.aiter_bytes(65536):
                                if f.tell() + len(data) > 64 * 1024**2:
                                    raise ValueError("64 MiB limit exceeded")
                                h.update(data)
                                f.write(data)
                        digest = h.hexdigest()
                        target = self.root / digest
                        path.replace(target)
                        return str(target), url, mime, digest
                    finally:
                        if path:
                            path.unlink(missing_ok=True)
        raise ValueError("redirect limit")
