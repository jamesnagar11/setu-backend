import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.rag.services.vectordb.store import Store, models


def uploader():
    store = Store.__new__(Store)
    store._first_write = True
    store.client = AsyncMock()
    store.client.retrieve.return_value = []
    return store


def test_restart_and_timeout_reconcile():
    for restart in (True, False):
        store = uploader()
        payload = {"id": 1, "text": "body"}
        saved = models.Record(id=1, vector=[1.0, 0.0], payload=payload)
        store.client.retrieve.side_effect = [[saved]] if restart else [[], [saved]]
        store.client.upsert.side_effect = ResponseHandlingException(
            httpx.ReadTimeout("lost")
        )
        asyncio.run(store.write([payload], [[2.0, 0.0]]))
        assert store.client.upsert.await_count == int(not restart)


def test_stale_data_and_large_groups():
    store = uploader()
    batch = [{"id": i, "text": "x" * 600000} for i in range(2)]
    store.client.retrieve.return_value = [
        models.Record(id=i, payload=p, vector=[0.0, 1.0]) for i, p in enumerate(batch)
    ]
    asyncio.run(store.write(batch, [[1.0, 0.0]] * 2))
    assert [call.args[1][0].id for call in store.client.upsert.await_args_list] == [
        0,
        1,
    ]


def test_unconfirmed_timeout_fails_closed(monkeypatch):
    store = uploader()
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    store.client.upsert.side_effect = ResponseHandlingException(
        httpx.ReadTimeout("lost")
    )
    with pytest.raises(ResponseHandlingException):
        asyncio.run(store.write([{"id": 1}], [[1.0]]))
    assert store.client.upsert.await_count == 4


def test_permanent_error_not_retried():
    store = uploader()
    store.client.upsert.side_effect = UnexpectedResponse(
        403, "Denied", b"", httpx.Headers()
    )
    with pytest.raises(UnexpectedResponse):
        asyncio.run(store.write([{"id": 1}], [[1.0]]))
    assert store.client.upsert.await_count == 1
