import asyncio
import json
from types import SimpleNamespace

import pytest

from app.rag.corpus import Corpus
from app.rag.ingestion import processor
from app.rag.ingestion.catalog import Catalog
from app.rag.ingestion.chunkings.rules import chunks
from app.rag.ingestion.loaders.html import extract_html
from app.rag.ingestion.publication import prepare, publish_curated


class Fake:
    def encode(self, text, **kwargs):
        if isinstance(text, list):
            return [[0.1] * 384 for _ in text]
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)

    @property
    def tokenizer(self):
        return self


class Store:
    def __init__(self, root):
        self.root = root
        self.writes = []
        self.calls = 0

    async def prepare(self):
        self.calls += 1
        assert json.loads((self.root / "quality.json").read_text(encoding="utf8"))[
            "passed"
        ]

    async def write(self, points, vectors):
        assert len(points) == len(vectors)
        self.writes.extend(points)


def add(c, n, html):
    url = f"https://example.org/{n}"
    title, blocks, _ = extract_html(html, url)
    c.db.execute("insert into assets values(?,?,?,?)", (url, url, "text/html", str(n)))
    c.db.execute(
        "insert into extracted values(?,?,?)", (url, title, json.dumps(blocks))
    )
    c.mark(url, "ready")


def test_curated_publisher(tmp_path, monkeypatch):
    profile = Corpus(SETU_CORPUS="structured-v7")
    assert profile.collection != Corpus(SETU_CORPUS="structured-v6").collection
    monkeypatch.setattr(processor, "corpus", profile)
    c = Catalog(tmp_path / "catalog.sqlite")
    profile.check_catalog(c.db, initialize=True)
    store = Store(tmp_path)
    for n in (2, 1):
        add(
            c,
            n,
            f'<title>Site {n}</title><nav>Menu</nav><img alt="Home" src="logo.png"><h2>Hours</h2><p>Week {n} closes at noon.</p><footer id="info"><h3>Contact</h3><p>Postal desk, Western district</p></footer>',
        )
    for _ in range(2):
        asyncio.run(
            processor.index(c, None, SimpleNamespace(resume=True), embed=Fake())
        )
        asyncio.run(publish_curated(c, store, Fake(), tmp_path))
    assert len(store.writes) == 3
    assert all(p["search_role"] == "body" for p in store.writes)
    assert all(not p["related_assets"] for p in store.writes)
    assert (
        len(next(p for p in store.writes if "Postal" in p["text"])["source_aliases"])
        == 2
    )
    assert c.db.execute("select count(*) from uploaded").fetchone() == (3,)
    report = json.loads((tmp_path / "quality.json").read_text(encoding="utf8"))
    assert report["roles"]["duplicate"] == 1
    assert report["roles"]["navigation"] >= 2
    assert report["stored"] > 3
    c.db.close()


def test_no_remote_call_if_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(processor, "corpus", Corpus(SETU_CORPUS="structured-v7"))
    c = Catalog(tmp_path / "catalog.sqlite")
    add(
        c,
        1,
        "<title>404 Not Found</title><p>Unfortunately this resource does not exist</p>",
    )
    asyncio.run(processor.index(c, None, SimpleNamespace(resume=False), embed=Fake()))
    store = Store(tmp_path)
    with pytest.raises(ValueError, match="Publication blocked"):
        asyncio.run(publish_curated(c, store, Fake(), tmp_path))
    assert store.calls == 0
    c.db.close()


def test_label_attaches_to_sibling_list_without_crossing_sections():
    _, blocks, _ = extract_html(
        "<h2>Workshop</h2><p>Requirements:</p><ul><li>Bring two original identity documents</li></ul><h2>Capacity</h2><p>12</p>",
        "https://example.org",
    )
    rows = list(chunks("source", "Guide", blocks, Fake(), structured=True))
    prepare(rows, Fake())
    facts = [p for p in rows if p["search_role"] == "body"]
    assert len(facts) == 2
    assert "Requirements:" in facts[0]["heading_path"]
    assert facts[1]["original_text"] == "12"


def test_adjacent_fragments_and_isolation():
    blocks = [
        {"kind": "prose", "path": ["Rules"], "text": t}
        for t in ("Exceptions", "Applies only to registered participants", "Different")
    ]
    blocks[-1]["path"] = ["Other"]
    rows = [
        next(chunks("source", "Guide", [b], Fake(), structured=True)) for b in blocks
    ]
    for i, r in enumerate(rows):
        r["locators"][0]["source_order"] = i
    prepare(rows, Fake())
    assert len(rows) == 2 and len(rows[0]["locators"]) == 2
    assert rows[1]["original_text"] == "Different"


def test_missing_required_evidence_blocks_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(processor, "corpus", Corpus(SETU_CORPUS="structured-v7"))
    c = Catalog(tmp_path / "catalog.sqlite")
    add(c, 1, "<title>Hours</title><p>Monday opening is at 9am.</p>")
    asyncio.run(processor.index(c, None, SimpleNamespace(resume=True), embed=Fake()))
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"https://example.org/1": ["Monday", "noon"]}))
    store = Store(tmp_path)
    with pytest.raises(ValueError, match="blocked"):
        asyncio.run(publish_curated(c, store, Fake(), tmp_path, path))
    assert store.calls == 0
    assert (
        json.loads((tmp_path / "quality.json").read_text(encoding="utf8"))["checks"][
            "missing_answers"
        ]
        == 1
    )
    c.db.close()


def test_different_scopes_keep_same_value(tmp_path, monkeypatch):
    monkeypatch.setattr(processor, "corpus", Corpus(SETU_CORPUS="structured-v7"))
    c = Catalog(tmp_path / "catalog.sqlite")
    for i, dept in enumerate(("North", "South")):
        add(c, i, f"<title>Branches</title><h2>{dept}</h2><p>12 seats</p>")
    asyncio.run(processor.index(c, None, SimpleNamespace(resume=True), embed=Fake()))
    store = Store(tmp_path)
    asyncio.run(publish_curated(c, store, Fake(), tmp_path))
    assert len(store.writes) == 2
    c.db.close()


def test_inline_data_cannot_become_searchable_text(tmp_path, monkeypatch):
    monkeypatch.setattr(processor, "corpus", Corpus(SETU_CORPUS="structured-v7"))
    catalog = Catalog(tmp_path / "catalog.sqlite")
    uri = "data:image/png;base64," + "xabz" * 3000
    add(
        catalog,
        1,
        f'<section><h2>Hall</h2><p>Open Monday to Friday</p><img src="{uri}"><img src="plan.svg" alt="Floor plan"></section>',
    )
    asyncio.run(
        processor.index(catalog, None, SimpleNamespace(resume=False), embed=Fake())
    )
    store = Store(tmp_path)
    asyncio.run(publish_curated(catalog, store, Fake(), tmp_path))
    assert len(store.writes) == 1
    assert "Open Monday" in store.writes[0]["original_text"]
    assert "data:image" not in json.dumps(store.writes)
    assert store.writes[0]["related_assets"] == ["https://example.org/plan.svg"]
    assert uri in catalog.db.execute("select blocks from extracted").fetchone()[0]
    catalog.db.close()


def test_table_lead_and_adjacent_text_stay_in_reading_order():
    from app.rag.ingestion.publication import separate_assets

    url = "https://example.org/workshop"
    title, blocks, _ = extract_html(
        "<title>Workshop</title><section><h2>Sessions</h2><p>First group</p><table><tr><td>Room 27</td><td>14:00</td></tr></table><p>Second group meets elsewhere.</p></section>",
        url,
    )
    records = list(
        chunks(url, title, list(separate_assets(blocks, url)), Fake(), structured=True)
    )
    prepare(records, Fake())
    body = [r for r in records if r["search_role"] == "body"]
    assert len(body) == 2
    assert (
        "First group" in body[0]["original_text"]
        and "Room 27" in body[0]["original_text"]
    )
    assert "Second group" in body[1]["original_text"]
    assert [loc["source_order"] for r in body for loc in r["locators"]] == [1, 2, 3]
