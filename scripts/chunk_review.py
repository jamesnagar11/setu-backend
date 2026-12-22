"""Compare actual saved parser output, chunk bodies and search eligibility offline."""

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.campus_cases import CASES, EXTRA

DATA = ROOT / "data"
PROFILES = {
    "v3": "ingestion-fresh",
    "v5": "compact-v5/ingestion",
    "pilot": "pilot-v6/ingestion",
    "v6": "structured-v6/ingestion",
    "v7": "structured-v7/ingestion",
}
ERROR = re.compile(
    r"^\s*(?:error\s*\d{3}|(?:HTTP\s*)?[45]\d{2}\s+(?:not found|forbidden|bad gateway|service unavailable)|access denied|internal server error|page not found|checking your browser|enable javascript|captcha|just a moment\b)",
    re.IGNORECASE,
)
UI = re.compile(
    r"^(?:home|menu|sign in|log in|previous|next|back|click here|read more|select language|skip to main content|download|search|submit|close)$",
    re.IGNORECASE,
)


def clean(s):
    return " ".join(s.split()).casefold()


def has(text, term):
    return bool(
        re.search(
            re.escape(clean(term)) + (r"(?!\d)" if term.endswith(".") else ""),
            clean(text),
        )
    )


def check(texts, terms):
    if not terms:
        return "unlabelled"
    if any(all(has(t, k) for k in terms) for t in texts):
        return "together"
    if all(any(has(t, k) for t in texts) for k in terms):
        return "split"
    return "missing"


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def passage(p, lex, blocks):
    body = p.get("original_text") or p["text"]
    role = p.get("search_role", "unset")
    search = role
    if lex:
        info = lex.execute(
            "SELECT json_extract(meta,'$.search_role') FROM passages WHERE id=?",
            (p["id"],),
        ).fetchone()
        search = info[0] if info else "unindexed"
    labels = p["text"].removesuffix(body).strip() if p["text"].endswith(body) else ""
    flags = []
    if len(body.split()) <= 3:
        flags.append("short")
    if UI.fullmatch(clean(body)):
        flags.append("control")
    if ERROR.search(body):
        flags.append("error-like")
    if len(labels) > len(body):
        flags.append("label-heavy")
    flags.extend(p.get("quality_flags", []))
    indices = list(dict.fromkeys(x.get("source_order") for x in p.get("locators", [])))
    spans = [blocks[i] for i in indices if isinstance(i, int) and 0 <= i < len(blocks)]
    return {
        "id": p["id"],
        "canonical": p.get("canonical_id"),
        "aliases": p.get("source_aliases") or [],
        "body": body,
        "label": labels,
        "kind": p["kind"],
        "path": p.get("heading_path", []),
        "section": p.get("section_id"),
        "position": p.get("position"),
        "stored": role,
        "role": search,
        "flags": flags,
        "blocks": [
            {
                "kind": x["kind"],
                "text": x["text"],
                "path": x.get("path", []),
                "caption": x.get("caption", ""),
                "pages": x.get("pages", []),
                "fallback": x.get("fallback_reason", ""),
                "assets": x.get("asset_ids") or [],
            }
            for x in spans
        ],
    }


def summarize(items):
    bodies = [p for p in items if p["role"] == "body"]
    flags = Counter(f for p in bodies for f in p["flags"])
    return {
        "Stored chunks": len(items),
        "Primary candidates": len(bodies),
        "Unique normalized bodies": len({clean(p["body"]) for p in bodies}),
        "Repeated on ≥3 pages": flags["repeated"],
        "≤3 words": flags["short"],
        "UI labels": flags["control"],
        "Error-like": flags["error-like"],
        "Label longer than body": flags["label-heavy"],
        "Median body characters": median([len(p["body"]) for p in bodies])
        if bodies
        else None,
        "Home references": sum(
            clean(p["body"]) == "home" and p["role"] == "reference" for p in items
        ),
    }


def audit(profile, old, limit, needle, preview):
    profiles = [old, profile]
    if profile == "pilot" and old != "v5":
        profiles.insert(1, "v5")
    facts = {k: (t.split("|"), qs) for k, t, *qs in CASES + EXTRA}
    pages = []
    with ExitStack() as stack:
        catalogs = {}
        for version in profiles:
            root = DATA / PROFILES[version]
            path = (
                root
                / ("preview" if preview and version == profile else "live")
                / "catalog.sqlite"
            )
            if not path.is_file():
                if version not in (old, profile):
                    continue
                raise SystemExit(f"Missing catalog {path}")
            c = stack.enter_context(closing(readonly(path)))
            index = root.parent / "bm25_v2.sqlite"
            lex = None
            if index.is_file() and path.parent.name == "live":
                candidate = stack.enter_context(closing(readonly(index)))
                info = candidate.execute(
                    "SELECT source,stamp,count FROM info"
                ).fetchone()
                wal = Path(str(path) + "-wal")
                stamp = [
                    path.stat().st_mtime_ns,
                    wal.stat().st_mtime_ns if wal.exists() else 0,
                ]
                if (
                    info
                    and Path(info[0]).resolve() == path.resolve()
                    and json.loads(info[1]) == stamp
                    and c.execute("SELECT count(*) FROM uploaded").fetchone()[0]
                    == info[2]
                ):
                    lex = candidate
            catalogs[version] = (c, lex)
        current = catalogs[profile][0]
        jobs = dict(current.execute("SELECT status,count(*) FROM jobs GROUP BY status"))
        urls = [
            u
            for (u,) in current.execute("SELECT url FROM evidence ORDER BY url")
            if needle.casefold() in u.casefold()
        ]
        for url in urls[:limit]:
            terms, qs = facts.get(url.rsplit("/", 1)[-1], ([], []))
            page = {"url": url, "terms": terms, "questions": qs, "versions": {}}
            for version, (db, lex) in catalogs.items():
                row = db.execute(
                    "SELECT data,blocks,digest FROM evidence JOIN extracted USING(url) JOIN assets USING(url) WHERE url=?",
                    (url,),
                ).fetchone()
                if not row:
                    continue
                blocks = json.loads(row[1])
                items = [passage(p, lex, blocks) for p in json.loads(row[0])]
                bodies = [p["body"] for p in items if p["role"] == "body"]
                page["versions"][version] = {
                    "digest": row[2],
                    "items": items,
                    "parsed": check([b["text"] for b in blocks], terms),
                    "all": check([p["body"] for p in items], terms),
                    "primary": check(bodies, terms),
                    "nblocks": len(blocks),
                }
            pages.append(page)
        if not pages:
            raise SystemExit("No matching evidence. Check the URL filter and profile.")
        for v in catalogs:
            sites = defaultdict(set)
            for page in pages:
                for p in page["versions"].get(v, {}).get("items", []):
                    sites[clean(p["body"])].add(page["url"])
            for page in pages:
                for p in page["versions"].get(v, {}).get("items", []):
                    p["copies"] = len(sites[clean(p["body"])])
                    if p["copies"] >= 3:
                        p["flags"].append("repeated")
        paired = [
            p
            for p in pages
            if old in p["versions"]
            and p["versions"][old]["digest"] == p["versions"][profile]["digest"]
        ]
        stats = {}
        for v in (old, profile):
            vs = [p["versions"][v] for p in paired]
            stats[v] = summarize([item for x in vs for item in x["items"]])
            stats[v]["Facts together in any stored chunk"] = (
                f"{sum(x['all'] == 'together' for x in vs)} / {sum(x['all'] != 'unlabelled' for x in vs)}"
            )
            stats[v]["Facts together in primary text"] = (
                f"{sum(x['primary'] == 'together' for x in vs)} / {sum(x['primary'] != 'unlabelled' for x in vs)}"
            )
        return {
            "pages": pages,
            "profiles": list(catalogs),
            "paired": len(paired),
            "stats": stats,
            "jobs": jobs,
            "total": len(urls),
            "indexes": [v for v, (_, lex) in catalogs.items() if lex is not None],
            "current": profile,
            "old": old,
        }


def render(data):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    return template.replace(
        "__DATA__",
        json.dumps(data, ensure_ascii=False)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--current", choices=("pilot", "v6", "v5", "v7"), default="pilot"
    )
    parser.add_argument("--previous", choices=("v3", "v5", "pilot", "v6"), default="v3")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--url", default="", help="Only include URLs containing this substring"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Review the current profile's unpublished preview",
    )
    parser.add_argument("--output", type=Path, default=DATA / "chunk-review.html")
    args = parser.parse_args()
    if (
        args.previous == args.current
        or args.limit < 1
        or args.output.suffix.lower() != ".html"
        or args.output.resolve() == Path(__file__).with_suffix(".html").resolve()
    ):
        parser.error(
            "Use distinct profiles, a positive limit and a separate HTML report path."
        )
    data = audit(args.current, args.previous, args.limit, args.url, args.preview)
    print(data["stats"], data["indexes"])
    args.output.write_text(render(data), encoding="utf8")
    print(args.output)
