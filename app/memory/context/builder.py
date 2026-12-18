import re
from dataclasses import dataclass

from .budget import DEFAULT_BUDGET, DEFAULT_COUNTER, Budget, Counter, encode
from .history import Exchange

TOPICS = {
    "residence": r"\b(hostels?|mess|accommodation|hosteller)\b|हॉस्टल|मेस",
    "placements": r"\b(placement\w*|recruit\w*|package\w*|internship\w*|ctc)\b|प्लेसमेंट",
    "admissions": r"\b(admission\w*|josaa|csab|enrol\w*)\b|प्रवेश",
    "scholarships": r"\b(scholarship\w*|stipend\w*)\b|छात्रवृत्ति",
    "academic": r"\b(exams?|syllabus|calendar|timetable)\b|परीक्षा",
}
FOLLOW = re.compile(
    r"^(and|also|aur|what about|how about|uska|uski|उसका|और)\b|\b(it|that|those|their|included|usme|isme|usmein|there|is mein)\b|इसमें|उसमें",
    re.IGNORECASE,
)


def topics(text):
    return {
        name
        for name, pattern in TOPICS.items()
        if re.search(pattern, text, re.IGNORECASE)
    }


def resolve(question: str, recent: list[Exchange]) -> tuple[str, bool]:
    current = topics(question)
    for turn in recent:
        if not turn.messages:
            continue
        previous = topics(turn.question)
        if previous and current and previous.isdisjoint(current):
            return question, True
        if FOLLOW.search(question) and previous:
            return f"{turn.question[:240]} — {question}", False
        if previous or not FOLLOW.search(turn.question):
            break
    return question, False


@dataclass
class Context:
    retrieval_query: str
    messages: list[dict]
    tokens: dict[str, int]
    omitted: dict[str, str]
    summary_version: int | None
    counter: str
    history_after: int


def build(
    *,
    system: str,
    question: str,
    recent: list[Exchange],
    summary: str = "",
    version: int | None = None,
    evidence: tuple[str, ...] = (),
    budget: Budget = DEFAULT_BUDGET,
    counter: Counter = DEFAULT_COUNTER,
    after: int = 0,
) -> Context:
    """recent is newest first. Only evict complete exchanges and evidence blocks."""
    if not question.strip():
        raise ValueError("Empty current question")
    query, switch = resolve(question, recent)
    base = [{"role": "system", "content": system}]
    user = [{"role": "user", "content": question}]
    if counter.count(base + user) > budget.available:
        raise ValueError("Instructions and current question exceed input budget")
    omitted = {}
    docs: list[dict] = []
    history: list[dict] = []
    memory = []
    for i, doc in enumerate(evidence):
        candidate = docs + [{"role": "user", "content": encode({"evidence": doc})}]
        if (
            counter.count(candidate) <= budget.evidence
            and counter.count(base + candidate + user) <= budget.available
        ):
            docs = candidate
        else:
            omitted[f"evidence:{i}"] = "budget"
    active = topics(query)
    boundary = next(
        (
            t.seq
            for t in recent
            if t.messages
            and active
            and topics(t.question)
            and active.isdisjoint(topics(t.question))
        ),
        None,
    )
    if summary:
        block = [{"role": "user", "content": encode({"conversation_summary": summary})}]
        if switch or boundary is not None:
            omitted["summary"] = "topic switch"
        elif (
            counter.count(block) > budget.summary
            or counter.count(base + block + docs + user) > budget.available
        ):
            omitted["summary"] = "budget"
        else:
            memory = block
    for t in recent:
        reason = None
        if not t.messages:
            reason = "failed or incomplete"
        elif switch or (boundary is not None and t.seq <= boundary):
            reason = "topic switch"
        else:
            candidate = list(t.messages) + history
            if (
                counter.count(candidate) > budget.history
                or counter.count(base + memory + candidate + docs + user)
                > budget.available
            ):
                reason = "budget"
            else:
                history = candidate
        if reason:
            omitted[f"turn:{t.seq}"] = f"{reason} (messages {t.sequences})"
    messages = base + memory + history + docs + user
    tokens = {
        key: counter.count(value)
        for key, value in {
            "system": base,
            "summary": memory,
            "history": history,
            "evidence": docs,
            "question": user,
            "input": messages,
        }.items()
    }
    tokens.update(output_reserve=budget.output, window=budget.window)
    return Context(query, messages, tokens, omitted, version, counter.name, after)
