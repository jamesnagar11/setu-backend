"""Estimate support independently of a candidate's rank in this particular search."""

import re
from dataclasses import replace
from urllib.parse import urlsplit

from app.rag.services.retrieval import Chunk
from app.rag.services.retrieval.terms import coverage, groups, words

from .intent import Intent

# Split at sentence boundaries, retaining decimals and initialisms.
SENTENCE = re.compile(r"(?<=[.!?।])\s+|\n{2,}")
ITEM = re.compile(r"\([A-Z]{2,8}\)|(?:^|\n)\s*(?:\d+|[IVX]+)[.)]\s|(?:^|\n)\s*[•*-]\s")
CODE = re.compile(r"(?i)\b[a-z]{1,10}\d{2,}[a-z]?\b")


def campus_source(hit):
    try:
        host = urlsplit(hit.metadata.get("source_url") or "").hostname or ""
    except ValueError:
        return False
    return host == "iiitbh.ac.in" or host.endswith(".iiitbh.ac.in")


def enumeration(body, kind, concepts):
    """A sentence about several topics elsewhere in the document is insufficient."""
    if kind == "list":
        return True
    for part in SENTENCE.split(body):
        # Commas in long prose clauses or thousands separators are not a list.
        entries = re.split(r"[,،、]\s+", part)
        short_items = len(entries) >= 3 and all(
            0 < len(entry.split()) <= 8 for entry in entries[1:]
        )
        if (len(ITEM.findall(part)) >= 2 or short_items or part.count(" | ") >= 2) and (
            not concepts or coverage(concepts, part) * 2 >= len(concepts)
        ):
            return True
    return False


def assess(ranked: list[Chunk], intent: Intent, query: str) -> list[Chunk]:
    """Keep raw cosine, logit and ranking signal. Never scale a weak winner up to 1."""
    if not ranked or ranked[0].relevance is None:
        return ranked
    concepts = groups(query)
    codes = set(CODE.findall(words(query)))
    scored = []
    for hit in ranked:
        body = hit.metadata.get("original_text") or hit.text
        score = hit.relevance or 0.0
        if intent == Intent.LIST:
            # Prefer evidence of membership to a statement about the topic.
            # Multiple concepts should occur together. A strong semantic hit
            # can still qualify when no exact spelling is available.
            # Headings can qualify an item, but only its body can enumerate it.
            section = " ".join(hit.metadata.get("heading_path") or [])
            fraction = coverage(concepts, section + " " + body) / max(1, len(concepts))
            explicit = enumeration(body, hit.metadata.get("kind"), concepts)
            if not explicit:
                score *= 0.25
            if len(concepts) > 1:
                score *= 0.05 + 0.95 * fraction**2
                # A titled inventory may name the subject only in its caption.
                # Require several independent matches and actual list entries.
                label_hits = coverage(concepts, section)
                if (
                    explicit
                    and label_hits >= 2
                    and body.count("\n") >= 1
                    and campus_source(hit)
                ):
                    score = max(
                        score, (hit.relevance or 0) * min(1.0, 0.45 + 0.15 * label_hits)
                    )
        if hit.metadata.get("source_url") and not campus_source(hit):
            # A single ambiguous word in a third-party page is weak support.
            matches = coverage(concepts, body)
            if matches < 2 and score < 0.6:
                score *= 0.15
        # Apply identifier penalties after all boosts.
        if codes and codes.isdisjoint(CODE.findall(words(hit.text))):
            score *= 0.08
        scored.append(replace(hit, support_score=score))
    return sorted(scored, key=lambda h: h.support_score or 0, reverse=True)
