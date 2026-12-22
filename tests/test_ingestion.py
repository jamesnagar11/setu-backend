import pytest

from app.rag.ingestion.chunkings.rules import chunks
from app.rag.ingestion.loaders.html import extract_html


class Words:
    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


def read(html):
    _, blocks, links = extract_html(html, "https://example.org/")
    return list(chunks("https://example.org/", "College", blocks, Words())), links


def test_table_groups_and_note():
    result, _ = read(
        "<table><tr><th>Semester</th><th>Fee</th></tr><tr><td>1</td><td>50*</td></tr><tr><td>2</td><td></td></tr></table><p>* Refundable.</p>"
    )
    rows = [r for r in result if r["kind"] == "table"]
    assert len(rows) == 2
    assert "Refundable" in rows[0]["text"]
    assert "Refundable" not in rows[1]["text"]
    assert "Semester: 2" in rows[1]["text"]


def test_context_and_nested_items():
    result, edges = read(
        "<main><h2>Admission</h2><p>Bring the following:</p><ul><li>Choose one<ul><li>Aadhaar</li><li>Passport</li></ul></li></ul><p>Download form <a href='/form.pdf'>here</a></p></main>"
    )
    record = next(p for p in result if p["kind"] == "list")
    assert record["heading_path"] == ["Admission"]
    assert "Choose one → Passport" in record["text"]
    assert "Bring the following:" in record["text"]
    assert edges[0]["context"] == "Download form here"


def test_heading_paths_and_size():
    result, _ = read(
        "<h2>BTech</h2><h3>Fees</h3><p>"
        + ("fee " * 750)
        + "</p><h2>MTech</h2><h3>Fees</h3><p>Registration</p>"
    )
    assert result[0]["section_id"] != result[-1]["section_id"]
    assert len({p["id"] for p in result}) == len(result)
    assert all(len(p["text"].split()) <= 495 for p in result)


def test_docx_sections_and_table(tmp_path):
    from docx import Document

    from app.rag.ingestion.loaders.files import parse

    doc = Document()
    doc.add_heading("Admission", 1)
    doc.add_paragraph("Bring your original marksheet.")
    table = doc.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, [("Semester", "Fee"), ("1", "100")]):
        for cell, text in zip(row.cells, values):
            cell.text = text
    target = tmp_path / "brochure.docx"
    doc.save(target)
    _, blocks, _ = parse(
        target,
        "https://college.example/brochure.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert any("marksheet" in b["text"] and "Admission" in b["path"] for b in blocks)
    assert any(b["kind"] == "table" and "100" in b["text"] for b in blocks)


def test_portal_and_error_quality():
    from app.rag.ingestion.quality import disposition

    assert disposition("Google Drive", [{"text": "Loading…"}])[0] == "reference-only"
    assert (
        disposition("A PDF", [{"text": "Verify that you're not a robot"}])[0]
        == "blocked"
    )


def test_canonical_keeps_identity():
    from app.rag.ingestion.fetch import canonical

    assert (
        canonical("https://example.org/fee schedule.pdf?batch=2025#fees")
        == "https://example.org/fee%20schedule.pdf?batch=2025"
    )


def test_redirect_and_original(tmp_path):
    import asyncio

    import httpx

    from app.rag.ingestion.fetch import Fetcher

    async def scenario():
        def respond(request):
            if request.url.path == "/robots.txt":
                return httpx.Response(200, text="User-agent: *\nAllow: /")
            if request.url.path == "/start":
                return httpx.Response(302, headers={"Location": "/data"})
            return httpx.Response(200, content=b"campus")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            fetcher = Fetcher(client, tmp_path)
            _path, url, _, digest = await fetcher.fetch("https://1.1.1.1/start")
            assert url.endswith("/data")
            assert (tmp_path / digest).read_bytes() == b"campus"

    asyncio.run(scenario())


def test_only_acknowledged_points_are_skipped_on_resume(tmp_path):
    from app.rag.ingestion.catalog import Catalog

    catalog = Catalog(tmp_path / "index.sqlite")
    original = {"id": "point", "text": "Semester 1"}
    pending = catalog.pending([original])
    assert len(pending) == 1
    assert catalog.pending([original]) == pending
    catalog.acknowledge(pending)
    assert catalog.pending([original]) == []
    assert len(catalog.pending([dict(original, text="Semester 2")])) == 1
    catalog.db.close()


@pytest.mark.parametrize(
    ("profile", "version"), [("compact-v5", 5), ("structured-v6", 6)]
)
def test_pipeline_preview_resume_with_mixed_outcomes(
    tmp_path, monkeypatch, profile, version
):
    import asyncio
    import hashlib
    import json
    from types import SimpleNamespace

    from app.rag.corpus import Corpus
    from app.rag.ingestion import processor
    from app.rag.services.embed import local

    monkeypatch.setattr(processor, "corpus", Corpus(SETU_CORPUS=profile))

    class FakeEmbedder:
        tokenizer = Words()

    visits = []

    async def fetch(self, url):
        visits.append(url)
        if url.endswith("/restricted"):
            raise PermissionError("fixture robots rule")
        body = b"<main><h2>Admission</h2><p>Bring your ID.</p></main>"
        digest = hashlib.sha256(body).hexdigest()
        path = self.root / digest
        path.write_bytes(body)
        return str(path), url, "text/html", digest

    monkeypatch.setattr(local, "Embedder", FakeEmbedder)
    monkeypatch.setattr(processor.Fetcher, "fetch", fetch)
    path = tmp_path / "fixture.csv"
    path.write_text(
        "url,category,status,content_type,found_on\nhttps://example.org/restricted,internal,200,text/html,https://example.org/admission\n"
    )
    args = SimpleNamespace(
        manifest=path,
        output=tmp_path / "result",
        limit=None,
        dry_run=True,
        resume=True,
        publish_only=False,
    )
    assert asyncio.run(processor.run(args)) == 1
    report = json.loads((args.output / "preview" / "report.json").read_text())
    assert report["summary"] == {"indexed": 1, "blocked": 1}
    assert asyncio.run(processor.run(args)) == 1
    assert visits.count("https://example.org/admission") == 1
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(args.output / "preview/catalog.sqlite")) as db:
        rows = json.loads(db.execute("SELECT data FROM evidence").fetchone()[0])
        assert rows and all(r["chunker_version"] == version for r in rows)
        if version == 6:
            assert all(
                r["source_scope"] == "external" and r["parser_version"] == 6
                for r in rows
            )
            assert any(r["search_role"] == "body" for r in rows)
        processor.corpus.check_catalog(db)


def test_unsupported_binary_keeps_its_source_identity(tmp_path):
    from app.rag.ingestion.loaders.files import parse

    raw = tmp_path / "drawing"
    raw.write_bytes(b"AC1032")
    _, blocks, _ = parse(raw, "https://college.example/lab-layout.dwg", "image/vnd.dwg")
    assert blocks[0]["reference_only"]
    assert blocks[0]["filename"] == "lab-layout.dwg"


def test_pdf_cells_survive_absent_table_grid(tmp_path, monkeypatch):
    import pdfplumber

    from app.rag.ingestion.loaders.files import parse

    stream = b"10 10 m 50 10 l S BT /F1 12 Tf 40 700 Td (Library hours) Tj 0 -16 Td (Weekends 10 am) Tj ET"
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
        b"<</Length "
        + str(len(stream)).encode()
        + b">>\nstream\n"
        + stream
        + b"\nendstream",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(data))
        data.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(data)
    data.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for pos in offsets:
        data.extend(f"{pos:010} 00000 n \n".encode())
    data.extend(f"trailer\n<</Size 6/Root 1 0 R>>\nstartxref\n{start}\n%%EOF".encode())
    path = tmp_path / "sample.pdf"
    path.write_bytes(data)
    monkeypatch.setattr(pdfplumber.page.Page, "extract_tables", lambda self: [])
    _, blocks, _ = parse(path, "https://college.example/sample.pdf", "application/pdf")
    records = list(chunks("sample", "Library", blocks, Words()))
    assert any(
        "Library hours" in p["text"] and "Weekends 10 am" in p["text"] for p in records
    )
    assert all(
        info["pages"] == [1] and info["bbox"] for p in records for info in p["locators"]
    )


def test_unlabeled_table_is_scheduled_for_publication(tmp_path, monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace

    from app.rag.ingestion.catalog import Catalog
    from app.rag.ingestion.processor import index
    from app.rag.services.embed import local

    url = "https://college.example/times"
    _, blocks, _ = extract_html(
        "<table><tr><td>Weekend</td><td>10 am</td></tr></table>", url
    )
    catalog = Catalog(tmp_path / "catalog")
    catalog.db.execute(
        "insert into assets values(?,?,?,?)", (url, url, "text/html", "digest")
    )
    catalog.db.execute(
        "insert into extracted values(?,?,?)", (url, "Times", json.dumps(blocks))
    )
    catalog.mark(url, "ready")

    class FakeEmbed:
        tokenizer = Words()

        def encode(self, texts):
            return [[1] for _ in texts]

    wrote = []

    class Sink:
        async def write(self, batch, vectors):
            wrote.extend(batch)

    monkeypatch.setattr(local, "Embedder", FakeEmbed)
    asyncio.run(index(catalog, Sink(), SimpleNamespace(resume=True)))
    assert len(wrote) == 1 and "missing_headers" in wrote[0]["quality_flags"]
    assert "Weekend" in wrote[0]["text"] and "10 am" in wrote[0]["text"]
    catalog.db.close()


def test_inventory_reconciles_omitted_region(monkeypatch):
    from app.rag.ingestion.chunkings import rules

    original = rules._groups
    monkeypatch.setattr(rules, "_groups", lambda spans: original(spans[:-1]))
    blocks = [
        {"kind": "prose", "text": t, "path": ["Policy"]}
        for t in ("Eligibility", "Exception")
    ]
    records = list(rules.chunks("url", "Title", blocks, Words()))
    assert len({s for p in records for s in p["span_ids"]}) == 2
    assert "coverage_recovery" in records[-1]["rules_applied"]
    assert "Exception" in records[-1]["text"]


def test_sibling_panels_and_figure_keep_source_context():
    records, _ = read(
        '<main><article><h2>Science</h2><figure><img src="lab.png"><figcaption>DSP lab</figcaption></figure></article></main><aside>Office hours</aside><footer>Campus contact</footer>'
    )
    assert all(
        any(t in r["text"] for r in records)
        for t in ("Office hours", "Campus contact", "DSP lab")
    )
    assert any(r["related_assets"] and "DSP lab" in r["text"] for r in records)


def test_mixed_scan_and_native_text_remain_searchable(monkeypatch):
    from types import SimpleNamespace

    from PIL import Image

    from app.rag.ingestion.loaders import layout

    box = SimpleNamespace(x0=0, y0=80, x1=20, y1=95, get_text=lambda: "Native")
    monkeypatch.setattr(layout, "text_regions", lambda _: [box])
    crop = SimpleNamespace(
        width=50,
        height=50,
        to_image=lambda **kw: SimpleNamespace(original=Image.new("RGB", (50, 50))),
    )
    page = SimpleNamespace(
        layout=None,
        height=100,
        width=100,
        images=[{"x0": 40, "top": 40, "x1": 90, "bottom": 90}],
        crop=lambda *a, **kw: crop,
        extract_words=list,
        find_tables=list,
    )
    result = SimpleNamespace(
        txts=["Scanned insert"], boxes=[[(0, 0), (45, 0), (45, 10), (0, 10)]]
    )
    records = list(
        chunks(
            "url",
            "PDF",
            layout.page_blocks(page, 1, lambda: lambda im: result),
            Words(),
        )
    )
    assert any("Native" in r["text"] for r in records)
    scanned = next(r for r in records if "Scanned insert" in r["text"])
    assert scanned["related_assets"] and scanned["locators"][-1]["bbox"] == [
        40,
        40,
        85,
        50,
    ]


def test_continuations_reconstruct_exact_input():
    body = ("Eligibility and conditions.  " * 1300) + "End."
    records = list(
        chunks("url", "Notice", [{"kind": "prose", "text": body, "path": []}], Words())
    )
    ranges = [(l["start"], l["end"]) for r in records for l in r["locators"]]
    assert "".join(body[a:b] for a, b in ranges) == body
    assert len({r["parent_id"] for r in records}) == 1


def test_interrupted_upload_reuses_vectors_and_point_ids(tmp_path, monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace

    from app.rag.ingestion.catalog import Catalog
    from app.rag.ingestion.processor import index
    from app.rag.services.embed import local

    url = "https://example.org/notice"
    catalog = Catalog(tmp_path / "catalog")
    blocks = [
        {"kind": "prose", "text": f"Contact office {i}", "path": [f"Section {i}"]}
        for i in range(35)
    ]
    catalog.db.execute(
        "insert into assets values(?,?,?,?)", (url, url, "text/html", "digest")
    )
    catalog.db.execute(
        "insert into extracted values(?,?,?)", (url, "Notice", json.dumps(blocks))
    )
    catalog.mark(url, "ready")
    encoded = []

    class Encoder:
        tokenizer = Words()

        def encode(self, texts):
            encoded.extend(texts)
            return [[1] for _ in texts]

    monkeypatch.setattr(local, "Embedder", Encoder)
    batches = []

    class Sink:
        async def write(self, points, vectors):
            batches.append([p["id"] for p in points])
            if len(batches) == 2:
                raise ConnectionError("interrupted")

    args = SimpleNamespace(resume=True)
    asyncio.run(index(catalog, Sink(), args))
    assert catalog.db.execute("select status from jobs").fetchone()[0] == "failed"
    asyncio.run(index(catalog, Sink(), args))
    assert batches[1] == batches[2] and len(encoded) == 35
    assert catalog.db.execute("select status,count from jobs").fetchone() == (
        "indexed",
        35,
    )
    catalog.db.close()


def test_distinct_pdf_columns_use_different_parents(monkeypatch):
    from types import SimpleNamespace

    from app.rag.ingestion.loaders import layout

    def box(x, text):
        return SimpleNamespace(x0=x, x1=x + 50, y0=70, y1=85, get_text=lambda: text)

    monkeypatch.setattr(
        layout,
        "text_regions",
        lambda _: [box(10, "Hostel hours"), box(200, "Exam date")],
    )
    page = SimpleNamespace(
        layout=None,
        height=100,
        width=300,
        images=[],
        extract_words=list,
        find_tables=list,
    )
    records = list(chunks("url", "News", layout.page_blocks(page, 1, None), Words()))
    assert len({r["parent_id"] for r in records}) == 2


def test_partial_pdf_parser_failure_preserves_other_page(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from app.rag.ingestion.loaders import layout

    pages = [
        SimpleNamespace(
            extract_text=lambda: "Recovered raw paragraph", close=lambda: None
        )
        for _ in range(2)
    ]
    monkeypatch.setattr(
        layout.pdfplumber,
        "open",
        lambda *a, **k: nullcontext(SimpleNamespace(pages=pages)),
    )

    def parse(page, number, reader):
        if number == 2:
            raise ValueError("bad layout")
        return [{"kind": "prose", "path": [], "text": "First page"}]

    monkeypatch.setattr(layout, "page_blocks", parse)
    blocks = layout.layout_pdf(tmp_path / "sample.pdf", None)
    assert [b["text"] for b in blocks] == ["First page", "Recovered raw paragraph"]
    assert blocks[1]["fallback_reason"].startswith("page extraction")


def test_compact_corpus_isolates_upload_receipts_and_indexes(tmp_path):
    from contextlib import closing

    import pytest

    from app.rag.corpus import Corpus
    from app.rag.ingestion.catalog import Catalog

    old = Corpus(SETU_CORPUS="default")
    new = Corpus(SETU_CORPUS="compact-v5")
    assert old.directory != new.directory and old.collection != new.collection
    with closing(Catalog(tmp_path / "legacy.sqlite").db) as db:
        db.execute("INSERT INTO uploaded VALUES('one','digest')")
        old.check_catalog(db)
        with pytest.raises(ValueError):
            new.check_catalog(db, initialize=True)
        assert db.execute("SELECT * FROM uploaded").fetchone() == ("one", "digest")
    with closing(Catalog(tmp_path / "compact.sqlite").db) as db:
        new.check_catalog(db, initialize=True)
        new.check_catalog(db)
        with pytest.raises(ValueError):
            old.check_catalog(db, initialize=True)


def test_compact_targets_keep_long_rows_and_exact_prose():
    row = "charge " * 188
    text = "Term details. " * 180
    blocks = [
        {"path": ["Schedule"], "kind": "table", "text": row, "group": "fees"},
        {"path": ["Schedule"], "kind": "prose", "text": text},
    ]
    result = list(chunks("test", "Example", blocks, Words(), target_tokens=144))
    assert result[0]["original_text"] == row
    assert len(result) > 3
    assert "".join(p["original_text"] for p in result[1:]) == text
    assert all(len(p["text"].split()) <= 144 for p in result[1:])
    assert len({p["section_id"] for p in result}) == 1
    assert len({p["parent_id"] for p in result}) == 2
