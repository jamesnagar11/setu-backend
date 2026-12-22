"""Create traceable children from ordered source spans."""

import re
from itertools import groupby
from uuid import NAMESPACE_URL, uuid5

from ...services.passages import heading, role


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
            b.get("navigation", False),
            b["kind"] == "heading",
            b["kind"] == "asset" and b.get("region") is None,
        )

    # Layout engines can return a figure and its caption separated by another
    # column. Rejoin explicitly identified regions in first-appearance order.
    groups = {}
    for ordinal, (key, run) in enumerate(groupby(spans, boundary)):
        group_key = (key, ordinal if key[1] is None else None)
        groups.setdefault(group_key, []).extend(run)
    return groups.items()


def chunks(
    url,
    title,
    blocks,
    tokenizer,
    *,
    target_tokens=208,
    adaptive=False,
    structured=False,
):
    if not 96 <= target_tokens <= 480:
        raise ValueError("target_tokens must be between 96 and 480")
    from urllib.parse import urlsplit

    host = (urlsplit(url).hostname or "").lower()
    institute = host == "iiitbh.ac.in" or host.endswith(".iiitbh.ac.in")
    expected = list(inventory(url, blocks))
    positions = {}
    covered = set()
    maximum = min(512, getattr(tokenizer, "model_max_length", 495))

    def length(text):
        return len(tokenizer.encode("passage: " + text, verbose=False))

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
        prefix = heading(title, path, first.get("caption"), first.get("scope"))
        tokens = tokenizer.encode(prefix, add_special_tokens=False)
        if len(tokens) > 40:
            prefix = tokenizer.decode(tokens[-40:])
        target = min(maximum, target_tokens)
        if adaptive:
            # Use short groups for independent records and denser passages
            # for narrative. The same layout, scope and heading remain mandatory.
            records = first["kind"] in {"table", "list", "layout", "asset"}
            target = min(maximum, 144 if records else target_tokens)
        # Preserve complete rows and short list items even above the soft target.
        limit = maximum if first["kind"] in {"table", "list"} else target
        batch = []

        def emit():
            position = positions.get(section, 0)
            positions[section] = position + 1
            original = "\n".join(t for t, _ in batch)
            locators = [m for _, m in batch]
            ids = list(dict.fromkeys(m["span_id"] for m in locators))
            covered.update(ids)
            search_role = role(first["kind"], original, path, locators)
            label = (
                prefix
                if search_role == "body"
                and prefix.casefold() not in original[: len(prefix)].casefold()
                else ""
            )
            if structured and label:
                # Keep labels useful on short facts without embedding a whole masthead.
                allowance = (
                    len(tokenizer.encode(original, add_special_tokens=False)) // 2
                )
                if len(tokens) > allowance:
                    label = next(
                        (
                            s
                            for s in reversed(label.split(" › "))
                            if len(tokenizer.encode(s, add_special_tokens=False))
                            <= allowance
                        ),
                        "",
                    )
            return {
                **(
                    {"source_scope": "institute" if institute else "external"}
                    if structured
                    else {}
                ),
                "search_role": search_role,
                "id": uid(parent, ids, [(m["start"], m["end"]) for m in locators]),
                "document_id": uid(url),
                "source_url": url,
                "title": title,
                "heading_path": [*path, first["caption"]]
                if structured
                and first.get("caption")
                and first["caption"] not in path
                and len(first["caption"]) <= 140
                else path,
                "section_id": section,
                "parent_id": parent,
                "group_id": parent,
                "position": position,
                "span_ids": ids,
                "kind": first["kind"],
                "original_text": original,
                "text": label + "\n" + original if label else original,
                "locators": locators,
                "related_assets": list(
                    dict.fromkeys(a for m in locators for a in m.get("asset_ids", []))
                ),
                "rules_applied": [
                    first["kind"],
                    "coverage_recovery" if recovered else "structural_group",
                    "context_inheritance",
                    *(["adaptive_packing"] if adaptive else []),
                ],
                "quality_flags": ["missing_headers"]
                if any(m.get("uncertain") for m in locators)
                else [],
            }

        for b in members:
            body = b["text"]
            start = 0
            while start < len(body):
                # Bound work for pathological OCR blocks instead of tokenizing
                # the entire remaining document for each output slice.
                end = min(len(body), start + max(4096, limit * 12))
                if length(prefix + "\n" + body[start:end]) > limit:
                    lo, hi = start + 1, end
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if length(prefix + "\n" + body[start:mid]) <= limit:
                            lo = mid
                        else:
                            hi = mid - 1
                    end = lo
                    breaks = list(re.finditer(r"(?<=[.!?।])\s+|\n+", body[start:end]))
                    if breaks and breaks[-1].end() >= (end - start) // 2:
                        end = start + breaks[-1].end()
                    else:
                        space = body.rfind(" ", start + (end - start) // 2, end)
                        if space > start:
                            end = space + 1
                piece = body[start:end]
                # A substantial paragraph is often an independent answer.
                # Preserve a short lead-in, and keep rows and list items intact.
                if (
                    batch
                    and first["kind"] == "prose"
                    and (
                        len(batch[-1][0].split()) >= 30
                        or (
                            len(piece.split()) >= 30
                            and sum(len(t.split()) for t, _ in batch) > 12
                        )
                    )
                ):
                    yield emit()
                    batch.clear()
                if (
                    batch
                    and length(
                        prefix + "\n" + "\n".join([t for t, _ in batch] + [piece])
                    )
                    > target
                ):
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
