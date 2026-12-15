"""Fast path for born-digital single-column PDFs; defer complex layouts to Docling."""

import re
from statistics import median


def simple_pdf(source):
    import pdfplumber

    blocks = []
    with pdfplumber.open(source) as pdf:
        headings = []
        for number, page in enumerate(pdf.pages, 1):
            lines = page.extract_text_lines(return_chars=True)
            if not lines or not page.chars or page.lines or page.rects:
                return None
            # A large interior gap suggests a table or two columns.
            sizes = [c["size"] for c in page.chars if c.get("text", "").strip()]
            if not sizes:
                return None
            typical = median(sizes)
            for line in lines:
                chars = line["chars"]
                if any(
                    b["x0"] - a["x1"] > typical * 2 for a, b in zip(chars, chars[1:])
                ):
                    return None
                text = line["text"].strip()
                if not text:
                    continue
                size = median(c["size"] for c in chars)
                if size > typical * 1.18 and len(text) < 160:
                    headings = [text]
                blocks.append(
                    dict(
                        kind="prose",
                        text=text,
                        path=list(headings),
                        pages=[number],
                        bbox=[line["x0"], line["top"], line["x1"], line["bottom"]],
                    )
                )
            page.close()
    return blocks
