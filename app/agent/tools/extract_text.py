"""Bounded subprocess entry point. Never fetch links or execute document content."""

import io
import sys
import zipfile


def extract(data: bytes) -> str:
    if data.startswith(b"%PDF-"):
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            if len(pdf.pages) > 50:
                raise ValueError
            pages = []
            for page in pdf.pages:
                text = page.extract_text()
                if not text.strip():
                    raise ValueError
                pages.append(text)
            return "\n".join(pages)
    if data.startswith(b"PK"):
        from lxml import etree

        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > 8 * 1024**2:
                raise ValueError
            parser = etree.XMLParser(
                resolve_entities=False, load_dtd=False, no_network=True
            )
            root = etree.fromstring(archive.read(info), parser)
            return "\n".join("".join(p.itertext()) for p in root.iter("{*}p"))
    if b"<html" in data[:2048].lower():
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(data, "html.parser")
        for tag in soup.select("script,style,nav,footer,template,noscript"):
            tag.decompose()
        return (soup.main or soup.body or soup).get_text(" ", strip=True)
    raise ValueError


if __name__ == "__main__":
    content = extract(sys.stdin.buffer.read())
    if len(content) > 60000:
        raise ValueError
    sys.stdout.buffer.write(content.encode("utf-8"))
