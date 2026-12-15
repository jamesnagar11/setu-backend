"""Create traceable children from ordered source spans."""

from itertools import groupby
from uuid import NAMESPACE_URL, uuid5
import re


def uid(*parts):
    return str(uuid5(NAMESPACE_URL, repr(parts)))


def inventory(url, blocks):
    for index, block in enumerate(blocks):
        if block["text"].strip():
            yield dict(block, span_id=uid(url, "span", index), source_order=index)


def _groups(spans):
    def boundary(b):
        return (
            tuple(b["path"]),
            b.get("region", b.get("group")),
            b.get("scope"),
            b.get("caption"),
        )

    # Layout engines can return a figure and its caption separated by another
    # column. Rejoin explicitly identified regions in first-appearance order.
    groups = {}
    for ordinal, (key, run) in enumerate(groupby(spans, boundary)):
        group_key = (key, ordinal if key[1] is None else None)
        groups.setdefault(group_key, []).extend(run)
    return groups.items()


def chunks(url, title, blocks, tokenizer):
    expected = list(inventory(url, blocks))
    positions = {}
    covered = set()
    maximum = min(512, getattr(tokenizer, "model_max_length", 495))

    def length(text):
        return len(tokenizer.encode("passage: " + text))

    def pack(members, recovered=False):
        first = members[0]
        path = first["path"]
        section = uid(url, path)
        parent = uid(
            section,
            first.get("region", first.get("group")),
            first.get("scope"),
            first.get("caption"),
        )
        prefix = " › ".join(
            filter(None, [title, *path, first.get("caption"), first.get("scope")])
        )
        tokens = tokenizer.encode(prefix, add_special_tokens=False)
        if len(tokens) > 128:
            prefix = tokenizer.decode(tokens[:128])
        batch = []

        def emit():
            position = positions.get(section, 0)
            positions[section] = position + 1
            original = "\n".join(t for t, _ in batch)
            locators = [m for _, m in batch]
            ids = list(dict.fromkeys(m["span_id"] for m in locators))
            covered.update(ids)
            return dict(
                id=uid(parent, ids, [(m["start"], m["end"]) for m in locators]),
                document_id=uid(url),
                source_url=url,
                title=title,
                heading_path=path,
                section_id=section,
                parent_id=parent,
                group_id=parent,
                position=position,
                span_ids=ids,
                kind=first["kind"],
                original_text=original,
                text=prefix + "\n" + original,
                locators=locators,
                related_assets=list(
                    dict.fromkeys(a for m in locators for a in m.get("asset_ids", []))
                ),
                rules_applied=[
                    first["kind"],
                    "coverage_recovery" if recovered else "structural_group",
                    "context_inheritance",
                ],
                quality_flags=["missing_headers"]
                if any(m.get("uncertain") for m in locators)
                else [],
            )

        for b in members:
            body = b["text"]
            start = 0
            while start < len(body):
                end = len(body)
                if length(prefix + "\n" + body[start:end]) > maximum:
                    lo, hi = start + 1, end
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if length(prefix + "\n" + body[start:mid]) <= maximum:
                            lo = mid
                        else:
                            hi = mid - 1
                    end = lo
                    breaks = list(re.finditer(r"(?<=[.!?।])\s+|\n+", body[start:end]))
                    if breaks:
                        end = start + breaks[-1].end()
                piece = body[start:end]
                if batch and length(
                    prefix + "\n" + "\n".join([t for t, _ in batch] + [piece])
                ) > min(400, maximum):
                    yield emit()
                    batch.clear()
                meta = {k: v for k, v in b.items() if k not in ("text", "path")}
                batch.append((piece, dict(meta, start=start, end=end)))
                start = end
        if batch:
            yield emit()

    for _, group in _groups(expected):
        yield from pack(list(group))
    for span in expected:
        if span["span_id"] not in covered:
            yield from pack([span], recovered=True)
    if len(covered) != len(expected):
        raise ValueError("Source span coverage incomplete")
