import mimetypes
from functools import lru_cache
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .html import extract_html


@lru_cache(maxsize=1)
def converter():
    from docling.document_converter import DocumentConverter

    return DocumentConverter()


@lru_cache(maxsize=1)
def image_reader():
    from rapidocr import RapidOCR

    return RapidOCR(
        params={
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )


def asset_reference(url, mime, reason):
    name = unquote(Path(urlsplit(url).path).name) or url
    block = dict(
        kind="asset",
        path=[],
        text=name,
        filename=name,
        mime=mime,
        reference_only=True,
        fallback_reason=reason,
    )
    return name, [block], []


def parse(path, url, mime):
    raw = Path(path)
    with raw.open("rb") as f:
        head = f.read(1024).lstrip().lower()
    name = unquote(Path(urlsplit(url).path).name) or "Resource"
    ext = Path(name).suffix.lower()
    if mime == "image/vnd.dwg" or ext in (".dwg", ".dxf"):
        return asset_reference(url, mime, "CAD attachment")
    if head.startswith(b"pk") and zipfile.is_zipfile(raw):
        with zipfile.ZipFile(raw) as archive:
            if "word/document.xml" in archive.namelist():
                ext = ".docx"
                mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if mime == "application/msword" and ext != ".docx":
        ext = ".doc"
    if (
        b"<html" in head
        or head.startswith(b"<!doctype html")
        or mime == "text/html"
        and not head.startswith(b"%pdf")
    ):
        return extract_html(raw.read_bytes(), url)
    if head.startswith(b"%pdf"):
        ext = ".pdf"
        from .layout import layout_pdf

        try:
            regions = layout_pdf(raw, image_reader)
        except Exception:
            regions = []
        if regions:
            return name, regions, []
    if ext in (".pdf", ".docx", ".doc") or "wordprocessingml" in mime:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / (
                "source" + (ext if ext in (".pdf", ".doc", ".docx") else ".docx")
            )
            shutil.copyfile(raw, src)
            if (
                src.suffix == ".doc"
                and not shutil.which("soffice")
                and shutil.which("antiword")
            ):
                from bs4 import BeautifulSoup

                result = subprocess.run(
                    ["antiword", "-x", "db", str(src)],
                    capture_output=True,
                    check=True,
                    timeout=60,
                )
                xml = BeautifulSoup(result.stdout, "xml")
                tags = {
                    "para": "p",
                    "title": "h2",
                    "itemizedlist": "ul",
                    "orderedlist": "ol",
                    "listitem": "li",
                    "row": "tr",
                    "entry": "td",
                }
                for node in xml.find_all(list(tags)):
                    node.name = (
                        "th"
                        if node.name == "entry" and node.find_parent("thead")
                        else tags[node.name]
                    )
                _, blocks, links = extract_html(str(xml), url)
                return name, blocks, links
            if src.suffix == ".doc":
                subprocess.run(
                    [
                        "soffice",
                        "--headless",
                        "--convert-to",
                        "docx",
                        "--outdir",
                        tmp,
                        str(src),
                    ],
                    check=True,
                    timeout=90,
                    capture_output=True,
                )
                src = src.with_suffix(".docx")
            if src.suffix == ".docx":
                from .word import read_word

                _, blocks, links = read_word(src, url)
                return name, blocks, links
            doc = converter().convert(src).document
            from .document import document_blocks

            blocks = document_blocks(doc)
            _, _, links = extract_html(doc.export_to_html(), url)
            return name, blocks, links
    text = ""
    if mime == "image/svg+xml" or ext == ".svg":
        from bs4 import BeautifulSoup

        svg = BeautifulSoup(raw.read_bytes(), "xml")
        text = " ".join(
            node.get_text(" ", strip=True)
            for node in svg.find_all(["title", "desc", "text"])
        )
    elif mime.startswith("image/"):
        import pytesseract
        from PIL import Image

        try:
            with Image.open(raw) as im:
                text = pytesseract.image_to_string(
                    im.convert("RGB"), lang="eng+hin", timeout=40
                ).strip()
        except (OSError, RuntimeError, TypeError):
            with Image.open(raw) as im:
                im.thumbnail((1600, 1600))
                result = image_reader()(im.convert("RGB"))
                text = " ".join(result.txts or ())
    elif mime.startswith("text/plain"):
        text = raw.read_text(encoding="utf8", errors="replace")
    if not text:
        return asset_reference(url, mime, "no readable text")
    return (
        name,
        [
            dict(
                kind="asset",
                path=[],
                text=text or name,
                filename=name,
                mime=mime or mimetypes.guess_type(name)[0],
            )
        ],
        [],
    )


def parse_worker(path, url, mime):
    """Return serializable errors from native parser workers on Windows."""
    try:
        return parse(path, url, mime)
    except Exception as exc:
        raise ValueError(f"{type(exc).__name__}: {exc}") from None
