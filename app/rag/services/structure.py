"""Bounded section manifests shared by ingestion and retrieval."""

from collections import defaultdict
from hashlib import sha256

SECTION_LIMIT = 12


def fingerprint(text):
    return sha256(" ".join(text.split()).encode()).hexdigest()


def annotate(records):
    sections = defaultdict(list)
    for record in records:
        record["text_hash"] = fingerprint(record["text"])
        sections[record["section_id"]].append(record)
    for members in sections.values():
        ids = [r["id"] for r in members]
        for record in members:
            record["section_size"] = len(ids)
            if len(ids) <= SECTION_LIMIT:
                record["section_ids"] = ids
