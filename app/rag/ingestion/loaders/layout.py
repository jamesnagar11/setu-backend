"""Inventory page text and graphics independently of optional table annotations."""

import re
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from pdfminer.layout import LTContainer, LTTextBox, LTTextLine
import pdfplumber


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
    for box in text_regions(page.layout):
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
        ref = dict(
            kind="asset",
            text=f"Figure {index + 1}, page {number}",
            pages=[number],
            path=[],
            group=asset,
            bbox=list(box),
            reference_only=True,
            asset_ids=[asset],
        )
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
        except Exception as exc:
            ref["fallback_reason"] = f"OCR: {type(exc).__name__}"
    try:
        tables = page.find_tables()
    except Exception:
        tables = []
    previous = None
    group = 0
    for value, bounds, method, assets in regions:
        left, top, right, bottom = bounds
        if previous:
            x0, y0, x1, y1 = previous
            adjacent = min(right, x1) > max(left, x0) and -3 <= top - y1 <= 18
            if not adjacent:
                group += 1
        record = dict(
            kind="layout",
            text=value,
            path=[],
            group=f"page-{number}-region-{group}",
            pages=[number],
            bbox=bounds,
            method=method,
            asset_ids=assets,
        )
        # Keep the native text once. Table membership only enriches its locator.
        for ti, table in enumerate(tables):
            if inside(bounds, table.bbox):
                rows = [
                    i for i, row in enumerate(table.rows) if inside(bounds, row.bbox)
                ]
                if rows:
                    ri = rows[0]
                    cells = table.rows[ri].cells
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
                        header = table.rows[0].cells[col]
                        if header:
                            label = " ".join(
                                t for t, b, _, _ in regions if inside(b, header)
                            )
                            if re.fullmatch(
                                r"date|day|semester|amount|description|fees?|programme|category|name|batch|particulars",
                                label.strip(),
                                re.I,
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
    return blocks


def page_cache(source):
    source = Path(source)
    if source.parent.name == "originals" and re.fullmatch("[a-f0-9]{64}", source.name):
        return source.parent.parent / "pdf-pages-v3" / source.name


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
            except Exception as exc:
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""
                blocks.append(
                    dict(
                        kind="layout" if text else "asset",
                        path=[],
                        group=f"page-{number}",
                        pages=[number],
                        text=text or f"PDF page {number}",
                        reference_only=not bool(text),
                        fallback_reason=f"page extraction: {type(exc).__name__}",
                    )
                )
            finally:
                page.close()
    return blocks
