import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.rag.corpus import Corpus, corpus
from app.rag.ingestion.chunkings.rules import chunks
from app.rag.ingestion.loaders.html import extract_html
from app.rag.ingestion.loaders.layout import assemble_rows
from app.rag.services.retrieval.retriever import Retriever
from app.rag.services.retrieval.terms import abbreviations, initialism


class Words:
    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


def parse(html, host="dept.iiitbh.ac.in"):
    url = f"https://{host}/inventory"
    title, blocks, _ = extract_html(html, url)
    return list(chunks(url, title, blocks, Words(), structured=True))


def test_inventory_is_not_navigation_and_ids_are_stable():
    src = """<title>Campus</title><main><h1>Workshop</h1>
    <nav><h2>Links</h2><ul><li>Contact us</li></ul></nav>
    <h2 class="visually-hidden">Breadcrumb</h2>
    <p>Machines available: -</p><ul><li>Magnetic drill</li><li>Planer</li></ul>
    <aside><p>Safety glasses required</p></aside></main>
    <footer><ul><li><a href="/">Home</a></li></ul></footer>"""
    passages = parse(src)
    assert [p["id"] for p in passages] == [p["id"] for p in parse(src)]
    body = [p for p in passages if p["search_role"] == "body"]
    inventory = next(p for p in body if "Planer" in p["original_text"])
    assert "Magnetic drill" in inventory["original_text"]
    assert inventory["heading_path"] == ["Workshop", "Machines available: -"]
    assert inventory["source_scope"] == "institute"
    assert any("Safety glasses" in p["text"] for p in body)
    assert not any("Home" in p["text"] or "Contact us" in p["text"] for p in body)


def test_nested_links_and_images_inherit_the_owner_heading():
    _, blocks, links = extract_html(
        "<h1>Workshops</h1><nav><h2>Site map</h2></nav>"
        '<ul><li><a href="/map">Map</a></li></ul><img src="/room" alt="Room">',
        "https://example.org/",
    )
    assert [link["heading"] for link in links] == ["Workshops", "Workshops"]
    assert next(b["path"] for b in blocks if b["kind"] == "asset") == ["Workshops"]


def test_short_fact_remains_available_without_masthead():
    item = next(
        p
        for p in parse(
            "<title>Full very long institution heading</title><p>Room 907</p>",
            "iiitbh.ac.in.example.org",
        )
        if p["kind"] == "prose"
    )
    assert item["text"] == "Room 907"
    assert item["source_scope"] == "external"


def test_pdf_column_order_and_unassigned_content():
    def cell(row, col, text):
        return {
            "kind": "table",
            "group": "t",
            "row": row,
            "column": col,
            "text": text,
            "path": [],
            "pages": [4],
            "bbox": [col, row, col + 1, row + 1],
        }

    unassigned = cell(1, 1, "boundary")
    unassigned["column"] = None
    blocks = [
        cell(1, 1, "4.1"),
        cell(2, 1, "4.2"),
        cell(1, 2, "Allowed"),
        cell(2, 2, "Denied"),
        unassigned,
    ]
    rows = assemble_rows(blocks)
    assert [r["text"] for r in rows] == ["4.1 | Allowed", "4.2 | Denied", "boundary"]
    assert rows[0]["cells"] == [blocks[0], blocks[2]]
    assert rows[0]["uncertain"] and assemble_rows(rows) == rows


def test_acronyms():
    assert initialism("सीपीयू") == "cpu"
    assert "FFT" in abbreviations("Fast Fourier Transform")


def test_profiles_never_share_acknowledgements():
    old = Corpus(SETU_CORPUS="compact-v5")
    new = Corpus(SETU_CORPUS="structured-v6")
    assert old.collection != new.collection and old.directory != new.directory
    with sqlite3.connect(":memory:") as db:
        db.execute("create table corpus_profile(name text)")
        db.execute("insert into corpus_profile values('compact-v5')")
        with pytest.raises(ValueError):
            new.check_catalog(db, initialize=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["default", "compact-v5", "structured-v6"])
async def test_only_v6_requires_body_payload(monkeypatch, profile):
    monkeypatch.setattr(corpus, "SETU_CORPUS", profile)
    client = SimpleNamespace(
        query_points=AsyncMock(return_value=SimpleNamespace(points=[]))
    )
    await Retriever(client, SimpleNamespace(encode_query=lambda _: [1.0])).dense(
        "test", 1
    )
    condition = client.query_points.call_args.kwargs["query_filter"]
    if profile == "structured-v6":
        assert [(f.key, f.match.value) for f in condition.must] == [
            ("search_role", "body")
        ]
    else:
        assert condition is None


def test_technical_terms_and_compound_identifiers():
    from app.rag.services.retrieval.lexical import rank_bodies
    from app.rag.services.retrieval.terms import phonetic_index, phonetic_terms

    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED,hash UNINDEXED,body,heading)"
        )
        db.executemany(
            "INSERT INTO docs VALUES(?,'',?,'')",
            [
                ("one", "7.4 | filter calibration"),
                ("two", "4.7 | simulation mechanism"),
                ("three", "7.42 | calibration"),
            ],
        )
        phonetic_index(db)
        assert "simulation" in phonetic_terms(db, "सिमुलेशन")["सिमुलेशन"]
        assert rank_bodies(db, "धारा 7.4 का नियम", 2)[0][0] == "one"
        assert not phonetic_terms(db, "पर")


def test_merged_cell_not_repeated_and_columns_preserved():
    row = next(
        r
        for r in parse(
            '<table><tr><td colspan="12">Office closed for renovation</td><td></td></tr></table>'
        )
        if r["kind"] == "table"
    )
    assert row["original_text"].count("renovation") == 1
    assert len(row["locators"][0]["columns"]) == 13


@pytest.mark.asyncio
async def test_robots_failure_is_temporary_and_rechecks_policy(tmp_path, monkeypatch):
    import httpx

    from app.rag.ingestion import fetch

    ticks = [1]
    monkeypatch.setattr(fetch, "monotonic", lambda: ticks[0])

    async def public(url):
        return "https://example.org"

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, text="User-agent: *\nDisallow: /closed")
        )
    ) as client:
        f = fetch.Fetcher(client, tmp_path)
        monkeypatch.setattr(f, "public_origin", public)
        f.unavailable["https://example.org"] = (60, "robots unavailable")
        with pytest.raises(ConnectionError):
            await f.allowed("https://example.org/closed")
        ticks[0] = 61
        with pytest.raises(PermissionError):
            await f.allowed("https://example.org/closed")


def test_ambiguous_phonetic_keys_need_another_term():
    from app.rag.services.retrieval.lexical import rank_bodies
    from app.rag.services.retrieval.terms import phonetic_index, phonetic_terms

    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED,hash UNINDEXED,body,heading)"
        )
        db.executemany(
            "INSERT INTO docs VALUES(?,'',?,'')",
            [
                ("x", "agent multi"),
                ("y", "joint jntu jayant"),
                ("z", "malta omlett melt"),
            ],
        )
        phonetic_index(db)
        assert phonetic_terms(db, "एजेंट", with_ambiguous=True) == ({}, {})
        assert rank_bodies(db, "मल्टी एजेंट", 5)[0][0] == "x"


def test_hot_checkout_checks_driver_and_idle_checkout_pings(monkeypatch):
    from unittest.mock import Mock

    from sqlalchemy.exc import DisconnectionError

    from app.db import session

    monkeypatch.setattr(session, "monotonic", lambda: 100)
    conn = Mock()
    conn.driver_connection.is_closed.return_value = False
    record = SimpleNamespace(info={"checked_in": 99})
    session.ping_postgres(conn, record, None)
    conn.run_async.assert_not_called()
    record.info["checked_in"] = 85
    session.ping_postgres(conn, record, None)
    conn.run_async.assert_called_once()
    conn.driver_connection.is_closed.return_value = True
    with pytest.raises(DisconnectionError):
        session.ping_postgres(conn, record, None)


@pytest.mark.asyncio
async def test_prefetch_is_bounded_verified_and_request_scoped(monkeypatch):
    from app.rag.services.retrieval import retriever as r

    point = SimpleNamespace(id="0", payload={"text": "verified"})
    client = SimpleNamespace(retrieve=AsyncMock(return_value=[point]))
    search = r.Retriever(client, None)
    search.index_count = search.collection_count = 100
    search.compact = True
    anchors = [
        r.Chunk(str(i + 100), "topic", 1, {"projection": True}) for i in range(20)
    ]

    def options(_path, _count, seeds, *_):
        assert len(seeds) == 8
        return [
            [r.Chunk(str(i * 10 + j), "", 1, {}) for j in range(10)]
            for i in range(len(seeds))
        ]

    monkeypatch.setattr(r.index, "candidates", options)
    monkeypatch.setattr(r.lexical, "usable_support", lambda options, count: options)
    monkeypatch.setattr(r.lexical, "hydrate", lambda points, count: None)
    with r.verified_points():
        await search.prefetch_support(anchors, [0.1])
        assert len(client.retrieve.call_args.kwargs["ids"]) == 32
        assert r._verified.get()[id(search), "0"].text == "verified"
    with r.verified_points():

        def reject(*args):
            raise ValueError("catalog changed")

        monkeypatch.setattr(r.lexical, "hydrate", reject)
        await search.prefetch_support(anchors, [0.1])
        assert not r._verified.get()
    assert r._verified.get() is None


@pytest.mark.asyncio
async def test_rerank_does_not_wait_for_prefetch(monkeypatch):
    import asyncio

    from app.workflow.nodes import retrieval

    monkeypatch.setattr(retrieval.settings, "SEARCH_PREFETCH_SUPPORT", True)
    started = asyncio.Event()
    finished = asyncio.Event()

    async def fetch(*args):
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            finished.set()

    async def rank(*args):
        await started.wait()
        return ["winner"]

    run = SimpleNamespace(
        search=SimpleNamespace(prefetch_support=fetch),
        ranker=SimpleNamespace(rank=rank),
    )
    state = {"candidates": ["a"], "vector": [1], "query": "test"}
    result = await asyncio.wait_for(
        retrieval.rerank(state, SimpleNamespace(context=run)), 1
    )
    assert result == {"ranked": ["winner"]} and finished.is_set()
