import re


def document_blocks(doc):
    blocks = []
    path = []
    previous = None
    for item, depth in doc.iterate_items():
        kind = item.label.value
        pages = sorted({p.page_no for p in getattr(item, "prov", [])})
        locator = dict(pages=pages, source_ref=item.self_ref)
        value = getattr(item, "text", "").strip()
        if kind in ("page_header", "page_footer"):
            continue
        if kind in ("title", "section_header"):
            level = 0 if kind == "title" else getattr(item, "level", depth)
            path = [p for p in path if p[0] < level] + [(level, value)]
            previous = None
            continue
        headings = [p[1] for p in path]
        if kind == "table":
            grid = item.data.grid
            header_rows = 0
            for row in grid:
                if row and all(c.column_header for c in row):
                    header_rows += 1
                else:
                    break
            headers = [
                " / ".join(
                    dict.fromkeys(
                        grid[i][j].text for i in range(header_rows) if grid[i][j].text
                    )
                )
                for j in range(item.data.num_cols)
            ]
            caption = item.caption_text(doc=doc)
            group = item.self_ref
            if (
                previous
                and pages
                and previous["last_page"] == pages[0] - 1
                and previous["headers"] == headers
                and any(headers)
                and previous["path"] == headings
                and (not caption or "continued" in caption.lower())
            ):
                group = previous["group"]
                caption = previous["caption"]
            notes = [
                ref.resolve(doc).text
                for ref in getattr(item, "footnotes", [])
                if hasattr(ref.resolve(doc), "text")
            ]
            for i, row in enumerate(grid[header_rows:], header_rows + 1):
                fields = [
                    f"{h or 'Column ' + str(j + 1)}: {cell.text}"
                    for j, (h, cell) in enumerate(zip(headers, row))
                ]
                scope = " / ".join(
                    c.text
                    for h, c in zip(headers, row)
                    if re.search("batch|cohort|semester|category", h, re.IGNORECASE)
                )
                body = " | ".join(fields)
                for note in notes:
                    marker = re.match(r"^\s*([*†‡]+)", note)
                    if not marker or marker[1] in body:
                        body += " " + note
                blocks.append(
                    dict(
                        kind="table",
                        text=body,
                        path=headings,
                        group=group,
                        caption=caption,
                        scope=scope,
                        row=i,
                        uncertain=not all(headers),
                        **locator,
                    )
                )
            previous = dict(
                headers=headers,
                last_page=pages[-1] if pages else None,
                path=headings,
                group=group,
                caption=caption,
            )
        elif value:
            previous = None
            b = dict(
                kind="list" if kind == "list_item" else "prose",
                path=headings,
                text=value,
                **locator,
            )
            if kind == "list_item" and item.parent:
                b["group"] = item.parent.cref
                ancestor = item.parent.resolve(doc)
                instructions = []
                while getattr(ancestor, "parent", None):
                    if getattr(ancestor, "text", None):
                        instructions.append(ancestor.text)
                    ancestor = ancestor.parent.resolve(doc)
                if instructions:
                    b["caption"] = " → ".join(reversed(instructions))
            blocks.append(b)
    return blocks
