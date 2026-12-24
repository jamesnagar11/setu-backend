"""Fetch citations and indexed chunk text from prior turns in the current chat."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.models import Citation, Message, Role
from app.rag.services.retrieval import index

DEFAULT_LIMIT = 3
MAX_LIMIT = 5
MAX_CHUNK_CHARS = 1200


def chunk_texts(
    chunk_ids: list[str],
    *,
    index_path: Path | None = None,
    max_chars: int = MAX_CHUNK_CHARS,
) -> dict[str, str]:
    """Read indexed passage text for specific chunk IDs from the local snapshot."""
    wanted = list(dict.fromkeys(cid for cid in chunk_ids if cid))
    if not wanted:
        return {}
    path = index_path or index.DEFAULT_INDEX
    try:
        with closing(index.readonly(path)) as db:
            info = db.execute("SELECT source, count FROM info").fetchone()
            if not info or not index.current(db, info[1]):
                return {}
            catalog_path = Path(info[0])
            placeholders = ",".join("?" for _ in wanted)
            rows = db.execute(
                f"SELECT id, meta FROM points WHERE id IN ({placeholders})",
                wanted,
            ).fetchall()
            if not rows:
                return {}
            url_to_ids: dict[str, set[str]] = {}
            for pid, raw_meta in rows:
                url = json.loads(raw_meta).get("source_url")
                if isinstance(url, str) and url:
                    url_to_ids.setdefault(url, set()).add(pid)
            texts: dict[str, str] = {}
            with closing(index.readonly(catalog_path)) as catalog:
                for url, ids in url_to_ids.items():
                    ev = catalog.execute(
                        "SELECT data FROM evidence WHERE url=? AND length(CAST(data AS BLOB))<=?",
                        (url, 2 * 1024**2),
                    ).fetchone()
                    if not ev:
                        continue
                    for record in json.loads(ev[0]):
                        rid = record.get("id")
                        if rid in ids:
                            body = record.get("original_text") or record.get("text")
                            if isinstance(body, str) and body:
                                texts[rid] = body[:max_chars]
            return texts
    except (sqlite3.Error, ValueError, TypeError, OSError, KeyError):
        return {}


async def load_past_citations(
    db: AsyncSession,
    chat_id: UUID,
    *,
    exclude_turn_id: UUID | None = None,
    limit: int = DEFAULT_LIMIT,
    query: str | None = None,
) -> list[dict]:
    """Return citation rows from prior turns in this chat only (server-scoped)."""
    capped = max(1, min(MAX_LIMIT, limit))
    stmt = (
        select(Citation, Message.turn_id, Message.sequence)
        .join(Message, Citation.message_id == Message.id)
        .where(Message.chat_id == chat_id, Message.role == Role.assistant)
    )
    if exclude_turn_id is not None:
        stmt = stmt.where(Message.turn_id != exclude_turn_id)
    # Over-fetch slightly when filtering by query so relevant older hits survive.
    fetch_cap = 50 if query else capped
    rows = (
        await db.execute(
            stmt.order_by(Message.sequence.desc(), Citation.position.asc()).limit(
                fetch_cap
            )
        )
    ).all()
    if not rows:
        return []
    turn_ids = list({turn_id for _, turn_id, _ in rows})
    questions = dict(
        (
            await db.execute(
                select(Message.turn_id, Message.content).where(
                    Message.chat_id == chat_id,
                    Message.role == Role.user,
                    Message.turn_id.in_(turn_ids),
                )
            )
        ).all()
    )
    needle = (query or "").strip().casefold()
    results = []
    for citation, turn_id, seq in rows:
        question = questions.get(turn_id, "")
        if needle and not any(
            needle in (field or "").casefold()
            for field in (question, citation.title, citation.url, citation.section)
        ):
            continue
        results.append(
            {
                "turn_seq": seq,
                "question": question[:300],
                "position": citation.position,
                "chunk_id": citation.chunk_id,
                "title": citation.title[:200],
                "url": citation.url[:500],
                "section": (citation.section or "")[:200] or None,
            }
        )
        if len(results) >= capped:
            break
    return results
