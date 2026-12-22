"""Resolve references from exchanges, never treating a failed response as history."""

import re

from app.chat.models import TurnStatus
from app.core.config import settings
from app.memory.service import Snapshot

# Language signals rather than a list of campus topics. A complete unrelated
# request wins over an open clarification. Never import previous assistant facts.
REFERENCE = re.compile(
    r"(?<!\w)(?:it|that|those|them|they|their|his|her|hers|its|these|[ui]sk[aei]|[ui]nk[aei]|[ui]sme(?:in)?|usi|wahi|[उइ]सक[ाीे]|[उइ]नक[ाीे]|उसमें|इसमें|वही)(?!\w)",
    re.IGNORECASE,
)
CONTINUE = re.compile(
    r"^(?:and\b|also\b|aur\b|और|actually\b|i meant\b|mera matlab\b)",
    re.IGNORECASE,
)
QUESTION = re.compile(
    r"^(?:who|where|what|how|why|when|which|can|could|will|is|are|do|does|show|give|tell|find|list|explain|compare|please|kya|kaise|kab|kahan|बताओ|कब|क्या|कैसे)(?!\w)",
    re.IGNORECASE,
)


def references(snapshot: Snapshot) -> list:
    # A failed generation still has a real user question. Limit a retry or
    # follow-up to that subject instead of skipping to an older conversation.
    recent = snapshot.recent[: settings.MEMORY_RECENT_TURNS]
    if recent and recent[0].status == TurnStatus.failed:
        return [recent[0]]
    return [t for t in recent if t.status == TurnStatus.completed and t.messages]


def resolve(snapshot: Snapshot) -> tuple[str, list[int], int]:
    q = snapshot.question.strip()
    raw: tuple[str, list[int], int] = (q, [], 0)
    if not settings.SEARCH_RESOLVE_HISTORY:
        return raw
    turns = references(snapshot)
    if not turns:
        return raw
    last = turns[0]
    meta = (last.workflow_context or {}) if last.status == TurnStatus.completed else {}
    open_question = meta.get("clarification", False)
    tokens = q.split()
    value = any(c.isdecimal() for c in q) and not any(c.isalpha() for c in q)
    reply = (
        open_question
        and len(tokens) <= 12
        and not QUESTION.search(q)
        and not q.endswith(("?", "？"))
    )
    refers = REFERENCE.search(q) and len(tokens) <= 18
    # A bare "what about X" may introduce an unrelated subject. Carry over
    # when X references the prior request or supplies a numeric modifier.
    remainder = CONTINUE.sub("", q).lstrip(" ,.-")
    # An introductory discourse marker alone does not make a whole new
    # question dependent. Short elliptical comparisons usually are.
    follow = bool(CONTINUE.search(q)) and len(tokens) <= 8
    if follow and QUESTION.search(remainder):
        follow = False
    if re.match(r"^(?:what|how) about\b", remainder, re.IGNORECASE):
        follow = bool(CONTINUE.search(q)) or any(c.isdecimal() for c in q)
    if re.match(r"^actually\b", q, re.IGNORECASE) and q.endswith(("?", "？")):
        follow = False
    if not (reply or refers or follow or value):
        return raw
    return continuation(q, turns)


def continuation(q: str, turns: list) -> tuple[str, list[int], int]:
    if not turns:
        return q, [], 0
    last = turns[0]
    meta = (last.workflow_context or {}) if last.status == TurnStatus.completed else {}
    open_question = meta.get("clarification", False)
    linked = set(meta.get("prior", [])) | {last.seq}
    chain = [t for t in reversed(turns) if t.seq in linked]
    parts = []
    for turn in chain:
        parts.append(turn.question[:180])
        if turn.status == TurnStatus.completed and (turn.workflow_context or {}).get(
            "clarification"
        ):
            parts.append(turn.messages[-1]["content"][:100])
    # Keep the original subject and latest correction within E5's query window.
    history = " ".join(parts)
    if len(history) > 360:
        history = history[:180] + " … " + history[-175:]
    return (
        f"{q} {history}" if len(q) < 360 else q,
        [t.seq for t in chain],
        meta.get("depth", 0) if open_question else 0,
    )


def classifier_history(snapshot: Snapshot) -> list[dict]:
    recent = []
    for t in references(snapshot):
        row = {"student": t.question[:320]}
        if t.status == TurnStatus.completed and (t.workflow_context or {}).get(
            "clarification"
        ):
            row["clarification"] = t.messages[-1]["content"][:180]
        recent.append(row)
        if len(recent) == 3:
            break
    return recent[::-1]
