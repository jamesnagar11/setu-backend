import asyncio
import re

from langgraph.runtime import Runtime

from app.core.config import settings
from app.rag.services.retrieval.hybrid import fuse

from ..intent import Decision, Intent
from ..policy import POLICIES
from ..resolution import classifier_history, continuation, references, resolve
from ..state import Run, State
from ..support import assess


async def memory(state: State, runtime: Runtime[Run]) -> State:
    run = runtime.context
    req = run.request
    if run.admitted_snapshot is not None:
        return {"snapshot": run.admitted_snapshot}
    return {
        "snapshot": await run.memory.snapshot(
            req.user_id, req.chat_id, current_turn_id=run.turn_id
        )
    }


def query(state: State) -> State:
    query, selected, depth = resolve(state["snapshot"])
    return {"query": query, "selected_turns": selected, "clarification_depth": depth}


async def classify(state: State, runtime: Runtime[Run]) -> State:
    classifier = runtime.context.classifier
    snap = state["snapshot"]
    if not classifier:
        return {"decision": Decision()}
    return {
        "decision": await classifier.classify(
            snap.question,
            classifier_history(snap) if settings.SEARCH_RESOLVE_HISTORY else [],
        )
    }


async def dense(state: State, runtime: Runtime[Run]) -> State:
    vector, hits = await runtime.context.search.dense(
        state["query"], settings.SEARCH_CANDIDATES
    )
    return {"vector": vector, "dense_hits": hits}


async def sparse(state: State, runtime: Runtime[Run]) -> State:
    hits = await runtime.context.search.sparse(
        state["query"], settings.SEARCH_CANDIDATES
    )
    return {"sparse_hits": hits}


def fusion(state: State) -> State:
    return {
        "candidates": fuse(
            state["dense_hits"],
            state["sparse_hits"],
            settings.SEARCH_CANDIDATES,
            state["query"],
        )
    }


async def rerank(state: State, runtime: Runtime[Run]) -> State:
    candidates = state["candidates"]
    n = settings.SEARCH_ANCHORS
    if not settings.SEARCH_RERANK:
        return {"ranked": candidates[:n]}
    prefetch = getattr(runtime.context.search, "prefetch_support", None)
    pending = None
    if (
        settings.SEARCH_PREFETCH_SUPPORT
        and settings.SEARCH_SUPPORT
        and prefetch
        and candidates
    ):
        pending = asyncio.create_task(prefetch(candidates, state["vector"]))
    try:
        return {
            "ranked": await runtime.context.ranker.rank(state["query"], candidates, n)
        }
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


async def plan(state: State, runtime: Runtime[Run]) -> State:
    decision = state["decision"]
    intent = decision.intent
    policy = POLICIES[intent]
    # Search runs speculatively while Jev classifies. Reconcile at the join,
    # without starting another embedding or a second provider request.
    query_text, linked, depth = (
        state["query"],
        state["selected_turns"],
        state["clarification_depth"],
    )
    snap = state["snapshot"]
    if decision.dependent is False and linked:
        query_text, linked, depth = snap.question, [], 0
    elif decision.dependent and not linked and settings.SEARCH_RESOLVE_HISTORY:
        recent = references(snap)
        query_text, linked, depth = continuation(snap.question, recent)
    ranked = state["ranked"]
    if ranked and query_text != state["query"] and settings.SEARCH_RERANK:
        # Jev overruled the speculative interpretation. Cross-score the existing
        # shortlist with the corrected words, without a new network round trip.
        from dataclasses import replace

        corrected = [replace(p, lexical_match=False, fusion_score=None) for p in ranked]
        ranked = await runtime.context.ranker.rank(
            query_text, corrected, len(corrected)
        )
    scored = assess(ranked, intent, query_text)
    selected = choose(scored, intent, query_text)
    weak = scored[:3] if not selected else []
    runtime.context.workflow_context.update(
        intent=intent.value,
        weak_matches=len(weak),
        confidence=decision.confidence,
        decision=decision.reason,
        prior=linked,
        dependent=decision.dependent,
        clarification=False,
        depth=0,
    )
    return {
        "policy": policy,
        "selected": selected,
        "weak_matches": weak,
        "query": query_text,
        "selected_turns": linked,
        "clarification_depth": depth,
    }


def select_anchors(ranked, intent, query):
    return choose(assess(ranked, intent, query), intent, query)


def choose(ranked, intent, query):
    """Only qualified hits may consume expansion slots or become citations."""
    n = POLICIES[intent].anchors
    if ranked and ranked[0].support_score is not None:
        floor = max(
            settings.SEARCH_MIN_RELEVANCE,
            ranked[0].support_score
            * (0.25 if intent in (Intent.MULTI, Intent.COMPARE) else 0.36),
        )
        ranked = [hit for hit in ranked if (hit.support_score or 0) >= floor]
    selected = ranked[:n]
    # Reserve one slot for evidence that covers all substantive query terms.
    if selected and not any(h.lexical_match for h in selected):
        strong = next((h for h in ranked[n:] if h.lexical_match), None)
        if strong:
            selected[-1] = strong
    if len(selected) > 1 and intent == Intent.FACT:
        # Keep the best cross-channel consensus candidate if it already
        # passed both absolute and relative support gates.
        consensus = max(ranked, key=lambda h: h.fusion_score or 0)
        if (consensus.fusion_score or 0) > 1 / 61 and consensus not in selected:
            selected[-1] = consensus
    if intent in (Intent.COMPARE, Intent.MULTI, Intent.LIST):
        # A single section should not monopolize a multi-source answer.
        represented = {h.metadata.get("section_id") for h in selected}
        if len(represented) == 1 and None not in represented:
            other = next(
                (
                    h
                    for h in ranked[n:]
                    if h.metadata.get("section_id")
                    and h.metadata["section_id"] not in represented
                ),
                None,
            )
            if other and other not in selected:
                selected[
                    -2 if selected[-1].lexical_match and len(selected) > 1 else -1
                ] = other
    if intent == Intent.TIME:
        # Prioritize explicit years without treating a URL or file timestamp
        # as an effective date. Stable order preserves rank within a group.
        years = set(re.findall(r"\b\d{4}\b", query))
        if years:
            selected = sorted(
                ranked,
                key=lambda h: not years.intersection(re.findall(r"\b\d{4}\b", h.text)),
            )[:n]
    return selected


async def expand(state: State, runtime: Runtime[Run]) -> State:
    policy = state["policy"]
    if not state["selected"]:
        return {"hits": []}
    count = min(policy.supports, settings.SEARCH_SUPPORT)
    return {
        "hits": await runtime.context.search.expand(
            state["selected"],
            state["vector"],
            count,
            relations=policy.relations,
            forward=state["decision"].intent == Intent.PROCEDURE,
        )
    }
