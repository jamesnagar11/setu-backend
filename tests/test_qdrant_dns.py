import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException

from app.rag.services.vectordb.store import Store


@pytest.mark.asyncio
async def test_dns_retry_then_success(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr("asyncio.sleep", sleep)
    store = Store.__new__(Store)
    store.client = AsyncMock()
    vectors = models.VectorParams(size=384, distance=models.Distance.COSINE)
    info = SimpleNamespace(
        points_count=5, config=SimpleNamespace(params=SimpleNamespace(vectors=vectors))
    )
    store.client.get_collection.side_effect = [
        ResponseHandlingException(socket.gaierror(11001, "getaddrinfo failed")),
        info,
    ]
    assert await store.validate_collection() == 5
    sleep.assert_awaited_once_with(1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,attempts",
    [
        (OSError("[Errno 11001] getaddrinfo failed"), 3),
        (ValueError("invalid response"), 1),
    ],
)
async def test_collection_retry_limit(monkeypatch, error, attempts):
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    store = Store.__new__(Store)
    store.client = AsyncMock()
    store.client.get_collection.side_effect = ResponseHandlingException(error)
    with pytest.raises(ResponseHandlingException):
        await store.validate_collection()
    assert store.client.get_collection.await_count == attempts
