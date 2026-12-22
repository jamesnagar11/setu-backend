from dataclasses import dataclass

from .budget import DEFAULT_BUDGET, DEFAULT_COUNTER, Budget, Counter, encode
from .history import Exchange


@dataclass
class Context:
    retrieval_query: str
    messages: list[dict]
    tokens: dict[str, int]
    omitted: dict[str, str]
    summary_version: int | None
    counter: str
    history_after: int
    evidence: tuple[str, ...]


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
    query = question
    base = [{"role": "system", "content": system}]
    user = [{"role": "user", "content": question}]
    if counter.count(base + user) > budget.available:
        raise ValueError("Instructions and current question exceed input budget")
    omitted = {}
    docs: list[str] = []
    evidence_cost = 0
    history: list[dict] = []
    memory = []
    for i, doc in enumerate(evidence):
        cost = counter.text(encode(doc))
        if (
            cost + evidence_cost <= budget.evidence
            and counter.count(base + user) + cost + evidence_cost <= budget.available
        ):
            docs.append(doc)
            evidence_cost += cost
        else:
            omitted[f"evidence:{i}"] = "budget"
    if summary:
        block = [{"role": "user", "content": encode({"conversation_summary": summary})}]
        if (
            counter.count(block) > budget.summary
            or counter.count(base + block + user) + evidence_cost > budget.available
        ):
            omitted["summary"] = "budget"
        else:
            memory = block
    for t in recent:
        reason = None
        if not t.messages:
            reason = "failed or incomplete"
        else:
            candidate = list(t.messages) + history
            if (
                counter.count(candidate) > budget.history
                or counter.count(base + memory + candidate + user) + evidence_cost
                > budget.available
            ):
                reason = "budget"
            else:
                history = candidate
        if reason:
            omitted[f"turn:{t.seq}"] = f"{reason} (messages {t.sequences})"
    messages = base + memory + history + user
    tokens = {
        key: counter.count(value)
        for key, value in {
            "system": base,
            "summary": memory,
            "history": history,
            "question": user,
            "input": messages,
        }.items()
    }
    tokens["evidence"] = evidence_cost
    tokens["input"] += evidence_cost
    tokens.update(output_reserve=budget.output, window=budget.window)
    return Context(
        query, messages, tokens, omitted, version, counter.name, after, tuple(docs)
    )
