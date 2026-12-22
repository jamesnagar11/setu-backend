import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag


def extract_html(data, url):
    soup = BeautifulSoup(data, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else url
    from bs4 import Comment

    root = soup.body or soup
    for tag in root.select(
        "head,title,script,style,template,[hidden],[aria-hidden=true]"
    ):
        tag.decompose()
    for comment in root.find_all(string=lambda t: isinstance(t, Comment)):
        comment.extract()
    elements = {id(tag): i for i, tag in enumerate(root.find_all(True))}
    seen = set()

    def region(node):
        owner = next(
            (
                el
                for el in (node, *node.parents)
                if el.name in ("figure", "aside", "article", "section", "nav", "footer")
                or el.get("role") == "tabpanel"
                or "card" in el.get("class", [])
            ),
            None,
        )
        return elements.get(id(owner)) if owner is not None else None

    # Scope chrome by DOM ownership. Never propagate headings out of navigation.
    chrome = set()
    for wrapper in root.select(
        "nav, [role=navigation], .breadcrumb, [role=menu], .navbar, .menu, [role=menubar]"
    ):
        chrome.add(id(wrapper))
        chrome.update(map(id, wrapper.find_all(True)))
    blocks, links, headings = [], [], []
    panels = {
        a.get("aria-controls") or str(a.get("href", "")).removeprefix("#"): a.get_text(
            " ", strip=True
        )
        for a in root.select("[role=tab], a[data-toggle=tab]")
    }

    paths = {}

    def path_for(node):
        # Tables and lists are handled as units. Descendants inherit their
        # owner's heading instead of searching backwards across DOM branches.
        while node is not None:
            if id(node) in paths:
                return paths[id(node)]
            node = node.parent
        return []

    def visit(node, path):
        if not isinstance(node, Tag):
            return
        name = node.name
        if (
            name in ("nav", "footer", "aside", "article", "section", "header", "main")
            or id(node) in chrome
        ):
            path = list(path)
        if "card" in node.get("class", []) and node.select_one("h1,h2,h3,h4,h5,h6"):
            path = list(path)
        label = panels.get(node.get("id"))
        if label:
            path = [*path, (0, label)]
        value = node.get_text(" ", strip=True)
        if name in ("h1", "h2", "h3", "h4", "h5", "h6") and (
            id(node) in chrome
            or {"visually-hidden", "sr-only"}.intersection(node.get("class", []))
        ):
            path = list(path)
        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(name[1])
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, value))
            paths[id(node)] = [s for _, s in path]
            blocks.append(
                {
                    "kind": "heading",
                    "navigation": id(node) in chrome,
                    "text": value,
                    "path": [s for _, s in path],
                    "dom": elements.get(id(node)),
                }
            )
            seen.update(id(t) for t in node.find_all(string=True))
            return
        section = [s for _, s in path]
        paths[id(node)] = section
        if name == "select" or (node.get("role") == "tabpanel" and not value):
            blocks.append(
                {
                    "kind": "asset",
                    "text": value or "Interactive panel",
                    "path": section,
                    "dom": elements.get(id(node)),
                    "reference_only": True,
                    "needs_render": True,
                }
            )
        if name in ("select", "button", "input"):
            return

        def add(kind, body, **meta):
            if body:
                anchor = node.get("id") or next(
                    (p.get("id") for p in node.parents if p.get("id")), None
                )
                source = row if kind == "table" else meta.pop("item_node", node)
                if id(source) in chrome or (
                    source.find_parent("footer") and source.find("a") and kind == "list"
                ):
                    meta["navigation"] = True
                meta["dom"] = elements.get(id(source))
                cluster = region(source)
                if cluster is not None and kind == "prose":
                    meta["region"] = cluster
                seen.update(
                    id(t)
                    for t in source.find_all(string=True)
                    if str(t).strip() and str(t).strip() in body
                )
                destinations = [
                    urljoin(url, a["href"]) for a in source.select("a[href]")
                ]
                blocks.append(
                    dict(
                        kind=kind,
                        text=body,
                        path=section,
                        anchor=anchor,
                        links=destinations,
                        **meta,
                    )
                )

        if name == "table":
            headers, spans = {}, {}
            notes = {}
            sibling = node.find_next_sibling()
            while sibling and sibling.name in ("p", "small", "div"):
                note = sibling.get_text(" ", strip=True)
                match = re.match(r"^(\*+|†|‡|Note\s*:)", note, re.IGNORECASE)
                if not match:
                    break
                notes[match[1]] = note
                sibling = sibling.find_next_sibling()
            for i, row in enumerate(node.select("tr")):
                if row.find_parent("table") is not node:
                    continue
                cells = row.find_all(["td", "th"], recursive=False)
                if not cells:
                    continue
                values, col = {}, 0
                for cell in cells:
                    while col in spans and spans[col][0] >= i:
                        values[col] = spans[col][1]
                        col += 1
                    v = cell.get_text(" ", strip=True)
                    for _ in range(int(cell.get("colspan", 1) or 1)):
                        values[col] = v
                        spans[col] = (i + int(cell.get("rowspan", 1) or 1) - 1, v)
                        col += 1
                values.update(
                    {
                        c: v
                        for c, (end, v) in spans.items()
                        if end >= i and c not in values
                    }
                )
                if all(c.name == "th" for c in cells) or (
                    i == 0 and all(c.find(["b", "strong"]) for c in cells)
                ):
                    for c, v in values.items():
                        headers[c] = " / ".join(filter(None, [headers.get(c), v]))
                    continue
                caption = node.find("caption")
                rowtext = " ".join(values.values())
                footnotes = [
                    v
                    for k, v in notes.items()
                    if k in rowtext or k.lower().startswith("note")
                ]
                scope = " / ".join(
                    v
                    for c, v in values.items()
                    if re.search(
                        "batch|cohort|category|semester",
                        headers.get(c, ""),
                        re.IGNORECASE,
                    )
                )
                # A colspan is one physical cell. Keep all real header/value
                # associations, but don't invent repeated blank fields for it.
                fields = []
                for c, v in sorted(values.items()):
                    if not v:
                        continue
                    if headers.get(c):
                        fields.append(f"{headers[c]}: {v}")
                    elif v not in fields:
                        fields.append(v)
                add(
                    "table",
                    " | ".join(fields) + " " + " ".join(footnotes),
                    columns={str(c): v for c, v in values.items()},
                    scope=scope,
                    group=f"dom-{elements[id(node)]}",
                    row=i + 1,
                    caption=caption.get_text(" ", strip=True) if caption else "",
                    uncertain=any(c not in headers for c in values),
                )
            return
        if name in ("ul", "ol"):
            prev = node.find_previous_sibling()
            intro = prev.get_text(" ", strip=True) if prev and prev.name == "p" else ""
            if intro and not (
                re.search(r"[:：]\s*[-–—]?\s*$", intro) or "following" in intro.lower()
            ):
                intro = ""

            if intro and len(intro) > 140:
                intro = re.split(r"[.!?।]\s+", intro)[-1]
                if len(intro) > 140:
                    intro = ""

            def items(lst, ancestors):
                for item in lst.find_all("li", recursive=False):
                    nested = item.find_all(["ul", "ol"], recursive=False)
                    direct = " ".join(
                        str(t).strip()
                        for t in item.find_all(string=True)
                        if t.find_parent(["ul", "ol"]) is lst
                    ).strip()
                    current = [*ancestors, direct]
                    if nested:
                        for child in nested:
                            items(child, current)
                    else:
                        add(
                            "list",
                            " → ".join(filter(None, current)),
                            group=f"dom-{elements[id(node)]}",
                            item_node=item,
                            caption=intro,
                            item=len(blocks) + 1,
                        )

            items(node, [])
            return
        if name in ("p", "dt", "dd", "pre", "blockquote") or (
            not node.find(True, recursive=False) and name not in ("img", "br")
        ):
            add("prose", value)
            return
        for child in node.children:
            if isinstance(child, Tag):
                visit(child, path)
            elif str(child).strip():
                add("prose", str(child).strip())

    try:
        visit(root, headings)
    except (ValueError, TypeError, IndexError):
        # Reconcile all unclaimed DOM strings after malformed markup.
        pass
    for t in root.find_all(string=True):
        value = str(t).strip()
        if value and id(t) not in seen:
            parent = t.parent
            section = path_for(parent)
            blocks.append(
                {
                    "kind": "layout",
                    "text": value,
                    "path": section,
                    "region": region(parent),
                    "dom": elements.get(id(parent)),
                    "navigation": id(parent) in chrome,
                    "fallback_reason": "unclaimed DOM text",
                }
            )

    for tag in soup.select("a[href], img[src], iframe[src], object[data]"):
        raw = tag.get("href") or tag.get("src") or tag.get("data")
        context = tag.find_parent(["p", "li", "td", "figure"]) or tag
        section = path_for(tag)
        if tag.name != "a":
            target = urljoin(url, raw)
            caption = context.get_text(" ", strip=True)
            blocks.append(
                {
                    "kind": "asset",
                    "text": tag.get("alt") or caption or target,
                    "asset_ids": [target],
                    "reference_only": True,
                    "navigation": id(tag) in chrome,
                    "region": region(tag),
                    "dom": elements.get(id(tag)),
                    "path": section,
                }
            )
        links.append(
            {
                "url": urljoin(url, raw),
                "label": tag.get("alt") or tag.get_text(" ", strip=True),
                "context": context.get_text(" ", strip=True)[:800],
                "heading": section[-1] if section else "",
                "embedded": tag.name != "a",
            }
        )
    # Replace process-specific element identities with stable document-local groups.
    groups = {}
    for b in blocks:
        if "group" in b:
            b["group"] = groups.setdefault(b["group"], len(groups) + 1)
    blocks.sort(key=lambda b: b.get("dom") if b.get("dom") is not None else -1)
    return title, blocks, links
