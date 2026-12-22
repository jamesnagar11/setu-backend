"""Inventory page text and graphics independently of optional table annotations."""

import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import pdfplumber
from pdfminer.layout import LTContainer, LTTextBox, LTTextLine


def text_regions(element):
    if isinstance(element, (LTTextBox, LTTextLine)):
        yield element
    elif isinstance(element, LTContainer):
        for child in element:
            yield from text_regions(child)


def inside(box, container):
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    return container[0] <= x <= container[2] and container[1] <= y <= container[3]


def page_blocks(page, number, reader):
    blocks = []
    regions = []
    try:
        tables = page.find_tables()
    except Exception:  # noqa: BLE001 - optional geometry must not discard native text
        tables = []

    def boxes():
        # PDFMiner often gives a single tall textbox spanning a column.
        # Prefer its original line boxes where table geometry is available.
        for box in text_regions(page.layout):
            bounds = (box.x0, page.height - box.y1, box.x1, page.height - box.y0)
            if isinstance(box, LTTextBox) and any(
                inside(bounds, t.bbox) for t in tables
            ):
                lines = [line for line in box if isinstance(line, LTTextLine)]
                if (
                    lines
                    and "".join(line.get_text() for line in lines).strip()
                    == box.get_text().strip()
                ):
                    yield from lines
                    continue
            yield box

    for box in boxes():
        value = box.get_text().strip()
        if value:
            regions.append(
                (
                    value,
                    [box.x0, page.height - box.y1, box.x1, page.height - box.y0],
                    "native",
                    [],
                )
            )
    for word in page.extract_words():
        value = word["text"]
        bounds = [word[k] for k in ("x0", "top", "x1", "bottom")]
        if not any(
            inside(bounds, box) and value in text for text, box, _, _ in regions
        ):
            regions.append((value, bounds, "word_fallback", []))
    images = [tuple(im[k] for k in ("x0", "top", "x1", "bottom")) for im in page.images]
    if not images and not regions:
        images = [page.bbox]
    for index, box in enumerate(images):
        asset = f"page-{number}-figure-{index}"
        ref = {
            "kind": "asset",
            "text": f"Figure {index + 1}, page {number}",
            "pages": [number],
            "path": [],
            "group": asset,
            "bbox": list(box),
            "reference_only": True,
            "asset_ids": [asset],
        }
        blocks.append(ref)
        try:
            crop = page.crop(box, strict=False)
            im = crop.to_image(resolution=150).original.convert("RGB")
            result = reader()(im)
            for value, quad in zip(
                result.txts or (), result.boxes if result.boxes is not None else ()
            ):
                xs, ys = zip(*quad)
                bounds = [
                    box[0] + min(xs) * crop.width / im.width,
                    box[1] + min(ys) * crop.height / im.height,
                    box[0] + max(xs) * crop.width / im.width,
                    box[1] + max(ys) * crop.height / im.height,
                ]
                if value.strip() and not any(
                    inside(bounds, b) and value.strip() in t for t, b, _, _ in regions
                ):
                    regions.append((value, bounds, "ocr", [asset]))
        except Exception as exc:  # noqa: BLE001 - preserve the image on OCR failure
            ref["fallback_reason"] = f"OCR: {type(exc).__name__}"
    geometry = [table.rows for table in tables]
    headers = {}
    previous = None
    group = 0
    for value, bounds, method, assets in regions:
        left, top, right, _bottom = bounds
        if previous:
            x0, _y0, x1, y1 = previous
            adjacent = min(right, x1) > max(left, x0) and -3 <= top - y1 <= 18
            if not adjacent:
                group += 1
        record = {
            "kind": "layout",
            "text": value,
            "path": [],
            "group": f"page-{number}-region-{group}",
            "pages": [number],
            "bbox": bounds,
            "method": method,
            "asset_ids": assets,
        }
        # Keep the native text once. Table membership only enriches its locator.
        for ti, table in enumerate(tables):
            if inside(bounds, table.bbox):
                rows = [
                    i for i, row in enumerate(geometry[ti]) if inside(bounds, row.bbox)
                ]
                if rows:
                    ri = rows[0]
                    cells = geometry[ti][ri].cells
                    col = next(
                        (
                            j
                            for j, cell in enumerate(cells)
                            if cell and inside(bounds, cell)
                        ),
                        None,
                    )
                    record.update(
                        kind="table",
                        group=f"page-{number}-table-{ti}",
                        row=ri + 1,
                        column=col + 1 if col is not None else None,
                        uncertain=True,
                    )
                    if col is not None and ri:
                        header = geometry[ti][0].cells[col]
                        if header:
                            if (ti, col) not in headers:
                                headers[ti, col] = " ".join(
                                    t for t, b, _, _ in regions if inside(b, header)
                                )
                            label = headers[ti, col]
                            if re.fullmatch(
                                r"date|day|semester|amount|description|fees?|programme|category|name|batch|particulars",
                                label.strip(),
                                re.IGNORECASE,
                            ):
                                record.update(caption=label, uncertain=False)
                break
        for i, box in enumerate(images):
            if min(right, box[2]) > max(left, box[0]) and 0 <= top - box[3] <= 18:
                asset = f"page-{number}-figure-{i}"
                record.update(group=asset, asset_ids=[asset])
                break
        blocks.append(record)
        previous = bounds
    return assemble_rows(blocks)


def assemble_rows(blocks):
    """One logical row per table. Preserve all original cells and positions."""
    grouped = {}
    members = set()
    for b in blocks:
        if (
            b["kind"] == "table"
            and b.get("row")
            and b.get("column")
            and b.get("bbox")
            and not b.get("asset_ids")
        ):
            members.add(id(b))
            grouped.setdefault((tuple(b["pages"]), b["group"]), {}).setdefault(
                b["row"], []
            ).append(b)
    output = []
    emitted = set()
    for b in blocks:
        key = (tuple(b.get("pages", [])), b.get("group"))
        if id(b) not in members:
            output.append(b)
            continue
        if key in emitted:
            continue
        emitted.add(key)
        rows = grouped[key]
        labels = {}
        for number, cells in sorted(rows.items()):
            fields = {}
            for cell in sorted(
                cells, key=lambda c: (c["column"], c["bbox"][1], c["bbox"][0])
            ):
                fields.setdefault(cell["column"], []).append(cell["text"])
            values = {n: " ".join(parts) for n, parts in fields.items()}
            if (
                number == 1
                and len(values) > 1
                and all(
                    len(v.split()) <= 8 and any(c.isalpha() for c in v)
                    for v in values.values()
                )
                and any(
                    cell.get("caption") for group in rows.values() for cell in group
                )
            ):
                labels = values
            text = " | ".join(
                (labels.get(n, "") + ": " if number > 1 and n in labels else "") + v
                for n, v in values.items()
            )
            boxes = [c["bbox"] for c in cells]
            row = {
                **cells[0],
                "text": text,
                "cells": [dict(c) for c in cells],
                "bbox": [
                    fn(box[i] for box in boxes)
                    for i, fn in enumerate((min, min, max, max))
                ],
                "uncertain": not labels,
            }
            row.pop("column", None)
            row.pop("caption", None)
            output.append(row)
    return output


def page_cache(source):
    source = Path(source)
    if source.parent.name == "originals" and re.fullmatch("[a-f0-9]{64}", source.name):
        return source.parent.parent / "pdf-pages-v6" / source.name


def recovered_pages(source):
    cache = page_cache(source)
    if cache is None or not cache.is_dir():
        return []
    blocks = []
    for saved in sorted(cache.glob("page-*.json")):
        blocks.extend(json.loads(saved.read_text(encoding="utf8")))
    return blocks


def layout_pdf(source, reader):
    blocks = []
    cache = page_cache(source)
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    with pdfplumber.open(
        source, laparams={"all_texts": True, "detect_vertical": True}
    ) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            saved = cache / f"page-{number:08d}.json" if cache else None
            try:
                if saved and saved.exists():
                    blocks.extend(json.loads(saved.read_text(encoding="utf8")))
                    continue
                result = page_blocks(page, number, reader)
                if saved:
                    with NamedTemporaryFile(
                        mode="w", encoding="utf8", dir=cache, delete=False
                    ) as tmp:
                        json.dump(result, tmp, ensure_ascii=False)
                    Path(tmp.name).replace(saved)
                blocks.extend(result)
            except Exception as exc:  # noqa: BLE001 - isolate malformed PDF pages
                try:
                    text = page.extract_text() or ""
                except Exception:  # noqa: BLE001 - preserve a page reference
                    text = ""
                blocks.append(
                    {
                        "kind": "layout" if text else "asset",
                        "path": [],
                        "group": f"page-{number}",
                        "pages": [number],
                        "text": text or f"PDF page {number}",
                        "reference_only": not bool(text),
                        "fallback_reason": f"page extraction: {type(exc).__name__}",
                    }
                )
            finally:
                page.close()
    return blocks
