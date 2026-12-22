"""V7. Archive every occurrence, publish only canonical search passages."""

import itertools
import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from urllib.parse import urlsplit

from ..services.structure import annotate, fingerprint

CONTROL = re.compile(
    r"(?:home|skip to main content|select language|next|previous|back to top|menu|log in|sign in|click here|read more|loading[.…]*)",
    re.IGNORECASE,
)
ERROR = re.compile(
    r"(?:(?:error|http(?: error)?)\s*)?(?:(?:40[134]|50[0234])\s*[-:–]?\s*)?(?:page not found|not found|access denied|forbidden|bad gateway|internal server error|service unavailable|gateway timeout)[.!]?",
    re.IGNORECASE,
)


def local_context(blocks, url):
    """Use only a self-link inside a shared navigation group for opaque page names."""
    if not url:
        return {}

    def key(value):
        parsed = urlsplit(value)
        return (
            parsed.hostname,
            parsed.path.replace("/index.php/", "/").rstrip("/"),
            parsed.query,
        )

    current = key(url)
    first = {}
    for block in blocks:
        if (
            block.get("kind") != "list"
            or not block.get("group")
            or not block.get("links")
        ):
            continue
        label = block["text"].strip()
        group = block["group"]
        intro = first.setdefault(group, block)["text"]
        if (
            intro == label
            or len(label) > 70
            or len(intro) > 60
            or len(block["links"]) != 1
            or not block["path"]
            or len(block["path"][-1]) > 80
        ):
            continue
        try:
            if (
                key(block["links"][0]) == current
                and re.search(r"\b[A-Z]{2,8}\b", intro)
                and any(
                    code.casefold() in block["path"][-1].casefold()
                    for code in re.findall(r"\b[A-Z]{2,8}\b", intro)
                )
            ):
                try:
                    slug = (
                        urlsplit(first[group]["links"][0])
                        .path.rstrip("/")
                        .split("/")[-1]
                    )
                except ValueError:
                    continue
                tokens = re.findall("[a-zA-Z]+", slug)
                initials = "".join(
                    w[0]
                    for w in tokens
                    if w.lower() not in {"of", "and", "the", "for", "in"}
                ).upper()
                if len(tokens) >= 2 and initials in intro.split() and len(slug) < 80:
                    intro += " (" + " ".join(tokens) + ")"
                return {tuple(block["path"]): [intro, label]}
        except ValueError:
            continue
    return {}


def separate_assets(blocks, url=None):
    """Separate embedded objects from text before group packing or tokenization.
    The unmodified source remains in extracted and the parent span inventory.
    """
    context = local_context(blocks, url)
    captions = {}
    segment = 0
    for i, original in enumerate(blocks):
        b = original.copy()
        # A DOM region can resume below a table. Grouping both sides by
        # region alone moves the text after the table ahead of its rows.
        if b.get("dom") is not None:
            if b["kind"] in {"table", "list", "heading"}:
                segment += 1
            elif b["kind"] == "prose" and segment and b.get("region") is not None:
                b["source_region"] = b["region"]
                b["region"] = f"dom-{b['region']}-{segment}"
        if not b.get("navigation") and b["kind"] in {"prose", "table", "layout"}:
            hint = context.get(tuple(b["path"]))
            if hint:
                b["path"] = [*b["path"], *hint]
                b["context_origin"] = "local_navigation"
        if (
            b["kind"] == "table"
            and b.get("dom") is not None
            and not b.get("caption")
            and b.get("group")
        ):
            # Tables without <caption> often have a short introductory paragraph.
            prev = blocks[i - 1] if i else {}
            if (
                prev.get("kind") == "prose"
                and not prev.get("navigation")
                and not prev.get("links")
                and prev["path"] == original["path"]
                and prev.get("anchor") == b.get("anchor")
                and 1 <= len(prev["text"].split()) <= 12
                and len(prev["text"]) <= 110
                and not re.search(r"[.!?।]$", prev["text"].strip())
            ):
                captions[b["group"]] = prev["text"].strip()
            if b["group"] in captions:
                b["caption"] = captions[b["group"]]
                b["context_origin"] = "table_lead"
        if b["kind"] == "asset" and b.get("reference_only"):
            b["region"] = f"reference-{i}"
            b["source_region"] = original.get("region")
        for field in ("asset_ids", "links"):
            if b.get(field):
                b[field] = [x for x in b[field] if not x.lower().startswith("data:")]
        if (
            b["text"].lstrip().lower().startswith("data:")
            and "," in b["text"]
            and re.match(r"^data:[^,\s]{0,200},", b["text"].lstrip(), re.IGNORECASE)
        ):
            b.update(
                kind="asset",
                reference_only=True,
                region=f"inline-{i}",
                text="Inline asset",
                inline_hash=fingerprint(original["text"]),
            )
        yield b


def isolated(p):
    return p["kind"] in {"layout", "prose"} and len(p["original_text"].split()) <= 3


def compatible(left, right):
    if left["kind"] not in {"layout", "prose"} or right["kind"] not in {
        "layout",
        "prose",
    }:
        return False
    if left["search_role"] != "body" or right["search_role"] != "body":
        return False
    a, b = left["locators"][-1], right["locators"][0]
    return (
        left["parent_id"] == right["parent_id"]
        and left["heading_path"] == right["heading_path"]
        and a["source_order"] + 1 == b["source_order"]
        and all(
            a.get(k) == b.get(k)
            for k in ("pages", "scope", "anchor", "region", "group", "caption")
        )
        and not (a.get("links") or b.get("links"))
    )


def prepare(records, tokenizer):
    """Keep original fragments in parents. Merge only adjacent sibling text."""
    out = []
    for p in records:
        body = " ".join(p["original_text"].split())
        loc = p["locators"]
        if all(x.get("navigation") for x in loc) or CONTROL.fullmatch(body):
            p["search_role"] = "navigation"
        elif ERROR.fullmatch(body) or ERROR.fullmatch(p["title"].split("|")[0].strip()):
            p["search_role"] = "error"
        elif all(x.get("reference_only") for x in loc):
            p["search_role"] = "reference"
        if p["kind"] in {"layout", "prose"} and p["search_role"] == "body":
            # A label repeating its own heading is already present in context.
            def norm(text):
                return re.sub(
                    r"[^\w\u0900-\u097f]+", " ", text.lower().replace("&", " and ")
                ).strip()

            if (
                len(body) <= 100
                and any(norm(body) == norm(label) for label in p["heading_path"])
                and not re.search(r"\d", body)
            ):
                p["search_role"] = "heading"
        # Keep short table lead-ins and their first data row together if they
        # fit. Do not cross a subsection or repeat the label in the embedding.
        if (
            out
            and p["kind"] == "table"
            and p["search_role"] == "body"
            and loc[0].get("context_origin") == "table_lead"
        ):
            lead = out[-1]
            caption = loc[0].get("caption", "")
            if (
                lead["kind"] == "prose"
                and lead["search_role"] == "body"
                and lead["original_text"].endswith(caption)
                and lead["section_id"] == p["section_id"]
                and lead["locators"][-1]["source_order"] + 1 == loc[0]["source_order"]
                and len(lead["original_text"].split()) <= 22
            ):
                combined = lead["original_text"] + "\n" + p["original_text"]
                if len(tokenizer.encode("passage: " + combined, verbose=False)) <= 192:
                    p.update(original_text=combined, text=combined)
                    for field in (
                        "span_ids",
                        "locators",
                        "related_assets",
                        "quality_flags",
                    ):
                        p[field] = lead[field] + p[field]
                    p["rules_applied"].append("table_intro")
                    out.pop()
        if out and (isolated(p) or isolated(out[-1])) and compatible(out[-1], p):
            left = out[-1]
            content = left["original_text"] + "\n" + p["original_text"]
            label = max(
                (r["text"].removesuffix(r["original_text"]) for r in (left, p)), key=len
            )
            if (
                len(tokenizer.encode("passage: " + label + content, verbose=False))
                <= 144
            ):
                left.update(original_text=content, text=label + content)
                for k in ("locators", "span_ids", "related_assets", "quality_flags"):
                    left[k].extend(p[k])
                left["rules_applied"].append("adjacent_fragment")
                continue
        out.append(p)
    # Some pages style labels as paragraphs. Preserve the source span and
    # associate its text with the next record even when a full list can't fit.
    for label, following in itertools.pairwise(out):
        text = label["original_text"].strip()
        path = label["heading_path"]
        if not (
            isolated(label)
            and label["search_role"] == "body"
            and path
            and following["search_role"] == "body"
            and following["heading_path"] in (path, [*path, text])
            and (
                text.rstrip(":").casefold() == path[-1].rstrip(":").casefold()
                or text.endswith(":")
                or (
                    following["parent_id"] == label["parent_id"]
                    and not re.search(r"[0-9.!?]", text)
                )
            )
            and len(following["original_text"].split()) > 3
        ):
            continue
        a, b = label["locators"][-1], following["locators"][0]
        if (
            a["source_order"] + 1 != b["source_order"]
            or a.get("links")
            or any(a.get(k) != b.get(k) for k in ("pages", "scope", "anchor"))
            or (
                a.get("region") != b.get("region")
                and following["kind"] not in ("list", "table")
            )
        ):
            continue
        label["search_role"] = "heading"
        following["heading_span_ids"] = label["span_ids"]
        following["rules_applied"].append("inherited_fragment")
        if text not in following["heading_path"]:
            following["heading_path"] = [*path, text]
        if text not in following["text"]:
            combined = text + "\n" + following["text"]
            if len(tokenizer.encode("passage: " + combined, verbose=False)) <= 512:
                following["text"] = combined
    records[:] = out
    # Context-only assets are retained locally and linked by section without
    # embedding the caption as an independent answer.

    sections = defaultdict(list)
    for r in records:
        if r["search_role"] == "body":
            sections[r["section_id"]].append(r)
    for r in records:
        if (
            r["search_role"] == "reference"
            and r["related_assets"]
            and sections[r["section_id"]]
        ):
            choices = sections[r["section_id"]]
            idx = bisect_left(choices, r["position"], key=lambda item: item["position"])
            nearest = min(
                choices[max(0, idx - 1) : idx + 1],
                key=lambda item: abs(item["position"] - r["position"]),
            )
            nearest["related_assets"].extend(r["related_assets"])
    annotate(records)


def identity(p):
    # Short values, scoped rows and headings can mean different things on different pages.
    body = " ".join(p["original_text"].split())
    scope = (urlsplit(p["source_url"]).hostname or "").removeprefix("www.")
    context = [p["heading_path"], sorted({str(m.get("scope")) for m in p["locators"]})]
    anchors = sorted({m["anchor"] for m in p["locators"] if m.get("anchor")})
    if len(body) < 120 or p["kind"] in {"table", "list"}:
        # The same DOM widget and local path can recur on unrelated pages.
        context.append(
            anchors
            if anchors and p["heading_path"] and p["kind"] != "table"
            else p["title"]
        )
    context.append(
        sorted({link for loc in p["locators"] for link in loc.get("links", ())})
    )
    context.append(sorted(p["related_assets"]))
    return fingerprint(json.dumps([scope, context, body], ensure_ascii=False))


def project(db):
    """Two ordered passes. Keep the occurrence map on disk, not all documents in RAM."""
    db.execute("DROP TABLE IF EXISTS temp.occurrences")
    db.execute(
        "CREATE TEMP TABLE occurrences(h TEXT,id TEXT,url TEXT,PRIMARY KEY(h,id,url)) WITHOUT ROWID"
    )
    roles = Counter()
    merged = short = dominant = 0
    db.execute("DROP TABLE IF EXISTS temp.planned")
    db.execute("CREATE TEMP TABLE planned(id TEXT PRIMARY KEY)")
    for (data,) in db.execute("SELECT data FROM evidence"):
        for p in json.loads(data):
            if p["search_role"] == "body":
                h = identity(p)
                db.executemany(
                    "INSERT OR IGNORE INTO occurrences VALUES (?,?,?)",
                    ((h, p["id"], u) for u in p["source_aliases"]),
                )
    for url, data in db.execute("SELECT url,data FROM evidence ORDER BY url"):
        records = json.loads(data)
        primary = []
        for p in records:
            if p["search_role"] == "body":
                h = identity(p)
                winner = db.execute(
                    "SELECT id FROM occurrences WHERE h=? ORDER BY id LIMIT 1", (h,)
                ).fetchone()[0]
                if p["id"] != winner:
                    p.update(search_role="duplicate", canonical_id=winner)
                else:
                    p["source_aliases"] = [
                        u
                        for (u,) in db.execute(
                            "SELECT DISTINCT url FROM occurrences WHERE h=? ORDER BY url",
                            (h,),
                        )
                    ]
                    primary.append(p)
                    short += len(p["original_text"].split()) <= 3
                    dominant += len(p["text"]) > 2 * len(p["original_text"]) + 1
            merged += bool(
                {"adjacent_fragment", "inherited_fragment", "table_intro"}.intersection(
                    p["rules_applied"]
                )
            )
            roles[p["search_role"]] += 1
        annotate(primary)
        db.executemany("INSERT INTO planned VALUES(?)", ((p["id"],) for p in primary))
        db.execute(
            "UPDATE evidence SET data=? WHERE url=?",
            (json.dumps(records, ensure_ascii=False), url),
        )
    return {
        "roles": dict(roles),
        "stored": sum(roles.values()),
        "primary": roles["body"],
        "short": short,
        "label_dominated": dominant,
        "merged": merged,
    }


def normalize(text):
    return " ".join(text.casefold().split())


def quality_cases(path):
    if path is None:
        return {}
    cases = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(cases, dict)
        or not cases
        or not all(
            isinstance(terms, list)
            and terms
            and all(isinstance(t, str) and t.strip() for t in terms)
            for terms in cases.values()
        )
    ):
        raise ValueError(
            "Quality cases must map URLs to nonempty lists of required strings"
        )
    return {url: [normalize(t) for t in terms] for url, terms in cases.items()}


async def publish_curated(catalog, store, embed, root, case_path=None):
    """Preflight the entire snapshot before the first remote write."""
    from ..services.embed.local import MODEL
    from .processor import cached_vectors

    cases = quality_cases(case_path)
    missing = set(cases)
    db = catalog.db
    with db:
        report = project(db)
        uncovered = errors = controls = encoded = 0
        examples = []
        for url, data in db.execute("SELECT url,data FROM evidence"):
            rows = json.loads(data)
            primary = [p for p in rows if p["search_role"] == "body"]
            covered = {i for p in rows for i in p["span_ids"]}
            expected = db.execute(
                "SELECT spans FROM coverage WHERE url=?", (url,)
            ).fetchone()
            if not expected or expected[0] != len(covered):
                uncovered += 1
            db.execute(
                "UPDATE coverage SET expected=? WHERE url=?", (len(primary), url)
            )
            db.execute("UPDATE jobs SET count=? WHERE url=?", (len(primary), url))
            for p in primary:
                text = " ".join(p["original_text"].split())
                if missing:
                    for source in p["source_aliases"]:
                        if source in missing and all(
                            term in normalize(text) for term in cases[source]
                        ):
                            missing.remove(source)
                encoded += bool(
                    re.search(
                        r"data:[^,\s]{0,200};base64,",
                        text,
                        re.IGNORECASE,
                    )
                )
                controls += bool(CONTROL.fullmatch(text))
                errors += bool(not text or ERROR.fullmatch(text))
                if len(examples) < 25 and len(text.split()) <= 3:
                    examples.append({"url": url, "id": p["id"], "text": text[:100]})
        failures = db.execute(
            "SELECT count(*) FROM jobs WHERE detail LIKE 'index:%' AND status='failed'"
        ).fetchone()[0]
        checks = {
            "uncovered_documents": uncovered,
            "primary_controls": controls,
            "primary_errors": errors,
            "encoded_payloads": encoded,
            "index_failures": failures,
            "empty_index": int(not report["primary"]),
            "missing_answers": len(missing),
        }
        report.update(
            checks=checks,
            labelled_sources=len(cases),
            missing_sources=sorted(missing),
            passed=not any(checks.values()),
            short_examples=examples,
            acquisition=dict(
                db.execute("SELECT status,count(*) FROM jobs GROUP BY status")
            ),
        )
    path = root / "quality.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print("Pre-publication quality report", path, report["roles"], flush=True)
    if not report["passed"]:
        raise ValueError(f"Publication blocked by quality checks. Inspect {path}")
    if not store:
        return
    with db:
        db.execute("UPDATE jobs SET status='ready' WHERE status='indexed' AND count>0")
    await store.prepare()
    batch = []

    async def flush():
        entries = catalog.pending(batch)
        if entries:
            points = [p for p, _ in entries]
            vectors = await cached_vectors(db, embed, points, MODEL)
            await store.write(points, vectors)
            catalog.acknowledge(entries)
        batch.clear()

    for (data,) in db.execute("SELECT data FROM evidence ORDER BY url"):
        for p in json.loads(data):
            if p["search_role"] == "body":
                batch.append(p)
                if len(batch) == 32:
                    await flush()
    await flush()
    with db:
        db.execute(
            "UPDATE jobs SET status='indexed' WHERE status='ready' AND url IN (SELECT url FROM evidence)"
        )
    # Retire only superseded IDs acknowledged by this isolated catalog.
    stale = [
        pid
        for (pid,) in db.execute(
            "SELECT id FROM uploaded EXCEPT SELECT id FROM planned"
        )
    ]
    if stale:
        await store.retire_alias(stale)
        with db:
            db.executemany("DELETE FROM uploaded WHERE id=?", ((pid,) for pid in stale))
