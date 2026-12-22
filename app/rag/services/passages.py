"""Shared search policy. Never delete a source span to clean up search results."""

import re


def heading(title, path, caption="", scope=""):
    # Keep local qualifiers before global breadcrumbs. Routing labels and
    # inherited dates matter more than a repeated institutional masthead.
    short = re.split(r"\s+[|›]\s+", title or "", maxsplit=1)[0]
    labels = [scope, caption, *reversed(path[-2:]), short]
    seen = set()
    parts = []
    for label in labels:
        label = " ".join(str(label or "").split())
        if (
            not label
            or label.casefold() in {"breadcrumb", "breadcrumbs"}
            or label.casefold() in seen
            or label.startswith(("https://", "http://"))
        ):
            continue
        seen.add(label.casefold())
        parts.append(label)
    return " › ".join(reversed(parts))


def role(kind, body, path, locators):
    """Distinguish source references and UI chrome from answer-bearing text."""
    if (
        kind == "asset"
        and locators
        and all(m.get("reference_only") for m in locators)
        and (len(body.split()) < 4 or body.startswith(("http://", "https://", "data:")))
    ):
        return "reference"
    if (
        kind == "heading"
        and all(m.get("kind", "heading") == "heading" for m in locators)
        and not re.search(r"\d", body)
        and len(body.split()) < 14
    ):
        return "heading"
    if locators and all(m.get("navigation") for m in locators):
        return "navigation"
    text = " ".join(body.split()).casefold()
    if not text or re.fullmatch(r"https?://\S+", text):
        return "reference"
    # Some legacy DOCX exports spread merged labels over dozens of numbered
    # cells. Keep the row for provenance, but don't rank copies of a header.
    columns = re.findall(r"Column \d+:\s*([^|\n]+)", body)
    if len(columns) >= 8 and len({v.strip() for v in columns}) <= len(columns) // 4:
        return "repeated"
    if kind not in {"list", "layout", "prose", "asset"}:
        return "body"
    if re.match(
        r"^(?:©\s*(?:copyright|\d{4})|total visitors\s*:|skip to main content$|(?:home )?select language\b)",
        text,
    ):
        return "navigation"
    if kind == "list" and body.count("→") >= 4 and len(body.splitlines()) >= 5:
        # Lists of hierarchical links are menus only when they share a link
        # inventory or enumerate different top-level destinations.
        roots = {
            line.partition("→")[0].strip() for line in body.splitlines() if "→" in line
        }
        if any(len(m.get("links") or ()) >= 12 for m in locators) or (
            len(roots) >= 4 and all(m.get("links") for m in locators)
        ):
            return "navigation"
    if (
        kind == "list"
        and path
        and str(path[-1]).casefold()
        in {"breadcrumb", "useful links", "visitors", "connect with us"}
        and all(m.get("links") or m.get("navigation") for m in locators)
    ):
        return "navigation"
    if kind == "asset" and len(body.split()) < 3 and "." in body:
        return "reference"
    return "body"
