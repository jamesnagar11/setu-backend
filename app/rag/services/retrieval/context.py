"""Metadata constraints and bounded context expansion for campus evidence."""

from dataclasses import dataclass, fields
from urllib.parse import urlsplit

from qdrant_client import models

from ..structure import fingerprint


def match(key, value):
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def either(*choices):
    return models.Filter(should=list(choices))


@dataclass(frozen=True, slots=True)
class Filters:
    document_id: str | None = None
    section_id: str | None = None
    parent_id: str | None = None
    kind: str | None = None
    mime: str | None = None
    source_url: str | None = None
    heading: str | None = None
    scope: str | None = None
    page: int | None = None

    def conditions(self):
        keys = {
            "heading": "heading_path",
            "scope": "locators[].scope",
            "page": "locators[].pages",
        }
        result = []
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if field.name == "page":
                if type(value) is not int or value < 1:
                    raise ValueError("page must be a positive integer")
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field.name} must be a non-empty string")
            else:
                value = value.strip()
            if field.name == "source_url":
                result.append(
                    either(match("source_url", value), match("source_aliases", value))
                )
            elif field.name == "parent_id":
                result.append(
                    either(match("parent_id", value), match("group_id", value))
                )
            else:
                result.append(match(keys.get(field.name, field.name), value))
        return result


def locations(meta, field):
    return {
        v
        for loc in meta.get("locators") or []
        for v in (loc.get(field) or [])
        if isinstance(v, str)
    }


def identity(chunk):
    meta = chunk.metadata
    url = meta.get("source_url")
    if not url:
        return chunk.id
    parsed = urlsplit(url)
    if parsed.hostname in (
        "iiitbh.ac.in",
        "www.iiitbh.ac.in",
    ) and parsed.path.startswith("/index.php/"):
        url = parsed._replace(path=parsed.path[len("/index.php") :]).geturl()
    return (
        url,
        tuple(meta.get("heading_path") or []),
        meta.get("text_hash") or fingerprint(chunk.text),
    )


def relationships(meta):
    """Order narrower relationships ahead of nearby section and linked evidence."""
    doc = meta.get("document_id")
    section = meta.get("section_id")
    position = meta.get("position")
    if doc and section:
        base = [match("document_id", doc), match("section_id", section)]
        if meta.get("span_ids"):
            yield (
                "continuation",
                models.Filter(
                    must=[
                        *base,
                        models.FieldCondition(
                            key="span_ids",
                            match=models.MatchAny(any=meta["span_ids"][:64]),
                        ),
                    ]
                ),
            )
        parent = meta.get("parent_id") or meta.get("group_id")
        if parent:
            yield (
                "parent",
                models.Filter(
                    must=[
                        *base,
                        either(match("parent_id", parent), match("group_id", parent)),
                    ]
                ),
            )
        if type(position) is int:
            yield (
                "neighbor",
                models.Filter(
                    must=[
                        *base,
                        models.FieldCondition(
                            key="position",
                            range=models.Range(
                                gte=max(0, position - 1), lte=position + 1
                            ),
                        ),
                    ]
                ),
            )
        if meta.get("heading_path"):
            yield "section", models.Filter(must=base)
    links = locations(meta, "links") | set(meta.get("related_assets") or [])
    urls = sorted(s for s in links if s.startswith(("http://", "https://")))[:32]
    if urls:
        yield (
            "attachment",
            either(
                *(
                    models.FieldCondition(key=key, match=models.MatchAny(any=urls))
                    for key in ("source_url", "source_aliases")
                )
            ),
        )
    if doc and meta.get("related_assets"):
        yield (
            "figure",
            models.Filter(
                must=[
                    match("document_id", doc),
                    models.FieldCondition(
                        key="related_assets",
                        match=models.MatchAny(any=meta["related_assets"][:32]),
                    ),
                ]
            ),
        )
    source = meta.get("source_url")
    if source and meta.get("references"):
        yield (
            "referrer",
            either(match("locators[].links", source), match("related_assets", source)),
        )


def compatible(anchor, candidate):
    left, right = anchor.metadata, candidate.metadata
    if left.get("document_id") != right.get("document_id"):
        return True
    scopes = [
        {loc["scope"] for loc in m.get("locators") or [] if loc.get("scope")}
        for m in (left, right)
    ]
    if all(scopes) and scopes[0].isdisjoint(scopes[1]):
        return False
    if not left.get("heading_path") and left.get("parent_id") != right.get("parent_id"):
        pages = [
            {p for loc in m.get("locators") or [] for p in loc.get("pages") or []}
            for m in (left, right)
        ]
        if all(pages) and pages[0].isdisjoint(pages[1]):
            return False
    return True


def structural_relation(left, right):
    """Classify an entire section locally using the same priorities as relationships."""
    if (
        not left.get("document_id")
        or not left.get("section_id")
        or any(left.get(key) != right.get(key) for key in ("document_id", "section_id"))
    ):
        return None
    if set(left.get("span_ids") or ()).intersection(right.get("span_ids") or ()):
        return "continuation"
    parent = left.get("parent_id") or left.get("group_id")
    if parent and parent in (right.get("parent_id"), right.get("group_id")):
        return "parent"
    a, b = left.get("position"), right.get("position")
    if type(a) is int and type(b) is int and abs(a - b) <= 1:
        return "neighbor"
    return "section" if left.get("heading_path") else None
