import itertools
import json
import sqlite3
from types import SimpleNamespace

import pytest

from app.rag.ingestion.chunkings.rules import chunks
from app.rag.ingestion.loaders.html import extract_html
from app.rag.services.passages import role
from app.rag.services.retrieval import Chunk, index, lexical
from app.rag.services.retrieval.hybrid import scoring_view
from app.rag.services.retrieval.terms import groups
from app.rag.services.structure import fingerprint
from app.workflow.intent import Intent
from app.workflow.nodes.retrieval import select_anchors
from app.workflow.support import assess


class Words:
    def encode(self, s, **kwargs):
        return s.split()

    def decode(self, tokens):
        return " ".join(tokens)


def test_template_is_preserved_separately_from_answer():
    title, blocks, _ = extract_html(
        '<title>Library | University masthead</title><nav><ul><li><a href="/1">News</a></li><li><a href="/2">Jobs</a></li></ul></nav><h2>Reading Room</h2><p>Open 9 am.</p>',
        "https://example.org/",
    )
    records = list(chunks("source", title, blocks, Words()))
    nav = next(p for p in records if p["search_role"] == "navigation")
    assert "Jobs" in nav["original_text"]
    assert nav["locators"][0]["links"] == ["https://example.org/1"]
    assert nav["locators"][1]["links"] == ["https://example.org/2"]
    fact = next(p for p in records if "Open" in p["text"])
    assert fact["search_role"] == "body" and "Reading Room" in fact["text"]
    assert "masthead" not in fact["text"] and "masthead" in fact["title"]


def test_repeated_headers_and_short_facts():
    assert role("table", "Fee: 20", [], []) == "body"
    assert (
        role("table", " | ".join(f"Column {i}: Branch" for i in range(20)), [], [])
        == "repeated"
    )
    assert role("heading", "Fees for 2026", [], []) == "body"
    assert role("asset", "cover.pdf", [], [{"reference_only": True}]) == "reference"
    assert role("prose", "Total Visitors: 1000", [], []) == "navigation"


def test_long_ocr_and_paragraphs_reconstruct():
    body = " ".join(["Registration procedure."] * 3500)
    items = [
        {"kind": "prose", "path": ["FAQ"], "text": t}
        for t in [body, "A" * 6000, "Open today"]
    ]
    rows = list(chunks("source", "Guide", items, Words()))
    assert all(len(item["text"].split()) <= 208 for item in rows)
    for seq, block in enumerate(items):
        locs = [
            loc for p in rows for loc in p["locators"] if loc["source_order"] == seq
        ]
        assert locs[0]["start"] == 0 and locs[-1]["end"] == len(block["text"])
        assert all(a["end"] == b["start"] for a, b in itertools.pairwise(locs))


def test_tail_match_preserved_in_scoring_view():
    from tokenizers import Tokenizer, models, pre_tokenizers

    t = Tokenizer(models.WordLevel({"unknown": 0}, unk_token="unknown"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    text = "background " * 300 + "The hostel fee is payable at registration."
    assert "hostel fee" in scoring_view(t, groups("hostel fees"), text)


def test_low_support_not_reintroduced_by_lexical_or_date_policy():
    good = Chunk("a", "Application deadline", 0.81, {}, relevance=0.85)
    bad = Chunk(
        "b", "Unrelated 2026 record", 0.94, {}, lexical_match=True, relevance=0.03
    )
    assert [
        c.id for c in select_anchors([good, bad], Intent.TIME, "deadline 2026")
    ] == ["a"]
    assert select_anchors([bad], Intent.FACT, "deadline") == []


def test_list_selects_joint_evidence_and_declines_topic_only():
    topic = Chunk("a", "Placement statistics report", 0.92, {}, relevance=0.72)
    joint = Chunk(
        "b", "Employers for placements include A, B and C.", 0.84, {}, relevance=0.65
    )
    query = "Which companies recruit here?"
    assert [c.id for c in select_anchors([topic, joint], Intent.LIST, query)] == ["b"]
    assert select_anchors([topic], Intent.LIST, query) == []
    assert [c.id for c in select_anchors([topic, joint], Intent.COMPARE, query)] == [
        "a",
        "b",
    ]


def test_commas_in_generic_prose_are_not_attached_list_items():
    from app.workflow.support import enumeration

    text = "Culture, music, art, and decades of collaboration support our students in reaching their goal of joining festivals as sculptors."
    assert not enumeration(text, "prose", groups("festivals sculptors"))
    assert enumeration(
        "Sculptors attend festivals in Delhi, Mumbai, and Pune.",
        "prose",
        groups("festivals sculptors"),
    )


def test_identifier_mismatch_keeps_raw_scores_and_a_weak_diagnostic():
    wrong = Chunk("a", "Course QX5432 registration", 0.94, {}, relevance=0.95)
    right = Chunk("b", "Course QX5431 registration", 0.65, {}, relevance=0.66)
    query = "What about registration for QX5431?"
    (weak,) = assess([wrong], Intent.FACT, query)
    assert weak.score == wrong.score and weak.relevance == wrong.relevance
    assert weak.support_score < 0.1
    assert not select_anchors([wrong], Intent.FACT, query)
    assert [h.id for h in select_anchors([wrong, right], Intent.FACT, query)] == ["b"]


def test_weak_match_returns_no_citable_context_but_new_source_qualifies():
    query = "Which festivals host sculptors?"
    nearby = Chunk("a", "The festivals were well attended.", 0.96, {}, relevance=0.65)
    actual = Chunk(
        "b", "Festivals that host sculptors include A, B, C.", 0.80, {}, relevance=0.58
    )
    assert not select_anchors([nearby], Intent.LIST, query)
    selected = select_anchors([nearby, actual], Intent.LIST, query)
    assert [h.id for h in selected] == ["b"]


@pytest.mark.asyncio
async def test_redirected_robots_and_reported_gaps(tmp_path, monkeypatch):
    import httpx

    from app.rag.ingestion.catalog import Catalog
    from app.rag.ingestion.fetch import Fetcher

    seen = []

    async def public(url):
        seen.append(url)
        return "http://campus.test"

    def handle(req):
        if req.url.scheme == "http":
            return httpx.Response(
                301, headers={"Location": "https://campus.test/robots.txt"}
            )
        return httpx.Response(200, text="User-agent: *\nDisallow: /private")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        fetcher = Fetcher(client, tmp_path)
        monkeypatch.setattr(fetcher, "public_origin", public)
        with pytest.raises(PermissionError):
            await fetcher.allowed("http://campus.test/private")
        assert seen[-1] == "https://campus.test/robots.txt"

    db = Catalog(tmp_path / "audit.sqlite")
    try:
        db.mark("page", "failed", detail="robots unavailable")
        db.edge("one", "page")
        db.edge("two", "page")
        report = db.report({"page"}, tmp_path)
        assert report["linked_gaps"][0]["referring_pages"] == 2
    finally:
        db.db.close()


def test_projection_keeps_full_inventory_fails_closed_on_mismatch(tmp_path):
    catalog = tmp_path / "catalog"
    context = tmp_path / "context"
    output = tmp_path / "lexical"
    rows = [
        {
            "id": str(i),
            "source_url": f"https://example.org/{i}",
            "mime": "text/html",
            "kind": "prose",
            "text": "Portal footer",
        }
        for i in range(24)
    ]
    rows.append(
        {
            "id": "fact",
            "text": "Undergraduate programmes include physics.",
            "heading_path": ["Degrees"],
            "locators": [
                {"pages": [4], "scope": "A", "links": ["https://example.org/file"]}
            ],
            "related_assets": [
                "data:image/png;base64,fake",
                "https://example.org/logo",
            ],
        }
    )
    with sqlite3.connect(catalog) as db:
        db.execute("create table evidence(data)")
        db.execute("insert into evidence values (?)", (json.dumps(rows),))
    with sqlite3.connect(context) as db:
        db.execute("create table info(source,stamp,count)")
        db.execute(
            "insert into info values (?,?,?)",
            (str(catalog), json.dumps(index.stamp(catalog)), len(rows)),
        )
        db.execute("create table points(id,meta)")
        db.executemany(
            "insert into points values (?,?)",
            [
                (p["id"], json.dumps({"text_hash": fingerprint(p["text"])}))
                for p in rows
            ],
        )
    assert lexical.build(context, output) == len(rows)
    assert lexical.search("footer", 5, len(rows), output) == []
    options = [[Chunk("2", "", 0.91, {}), Chunk("fact", "", 0.23, {})]]
    assert lexical.usable_support(options, len(rows), output) == [[options[0][1]]]
    assert lexical.search("branches", 5, len(rows), output)[0][0] == "fact"
    pt = SimpleNamespace(id="fact", payload={"text": rows[-1]["text"]})
    lexical.hydrate([pt], len(rows), output)
    assert pt.payload["related_assets"] == ["https://example.org/logo"]
    assert pt.payload["locators"][-1]["pages"] == [4]
    for altered in ({"text": "changed"}, {"text": rows[-1]["text"], "position": 45}):
        with pytest.raises(lexical.IndexUnavailable):
            lexical.hydrate(
                [SimpleNamespace(id="fact", payload=altered)], len(rows), output
            )
