import asyncio
import re
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import cast

from langgraph.runtime import Runtime

from app.agent.providers import (
    Event,
    Finished,
    Message,
    ProviderError,
    Text,
    Tool,
    ToolCall,
    ToolRequestError,
)
from app.agent.tools import PAST_CITATIONS_TOOL, TOOLS, execute
from app.agent.tools.citations import DEFAULT_LIMIT, MAX_LIMIT, chunk_texts, load_past_citations
from app.agent.tools.document import READ, indexed_document, read_document
from app.chat.service import record_tool
from app.core.config import settings
from app.memory.context.budget import encode
from app.rag.services.retrieval.terms import coverage

from ..intent import Intent
from ..state import Run, State
from .evidence import instructions, prompt

REFERENCE = re.compile(r"\[([1-9][0-9]?)\]")
UNSAFE = re.compile(
    r"\b(?:ASK|UNKNOWN|CLOCK|CHAT):|[\[\]<>]|(?:\w+://|www\.|javascript:|data:)|\b[\w-]+\.(?:com|org|in|edu|net|io|gov)\b",
    re.IGNORECASE,
)
UNCERTAIN = "I couldn't verify that from the available campus records."


def numbers(text: str) -> set[str]:
    return {
        s.replace(",", "").removesuffix(".00")
        for s in re.findall(r"\d+(?:[.,]\d+)*", text)
    }


ADDRESS = re.compile(
    r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+(?![\w-])", re.IGNORECASE
)


def safe_claim(claim, body):
    # Never accept a model-invented contact. Normalize common source obfuscation
    # only for comparison, keeping all URL and control checks on remaining text.
    if "@" in claim:
        actual = re.sub(r"\s*(?:\[at\]|\(at\))\s*", "@", body, flags=re.IGNORECASE)
        available = {v.casefold() for v in ADDRESS.findall(actual)}
        if any(v.casefold() not in available for v in ADDRESS.findall(claim)):
            return False
        claim = ADDRESS.sub("", claim)
        if "@" in claim:
            return False
    return not UNSAFE.search(claim)


def linked_file(item):
    """One unambiguous campus download on this cited passage, never a generated URL."""
    from pydantic import HttpUrl, ValidationError

    urls = set()
    for loc in item.chunk.metadata.get("locators", []):
        for link in loc.get("links") or []:
            try:
                url = HttpUrl(link)
            except ValidationError:
                continue
            if (
                url.scheme == "https"
                and not url.username
                and not url.password
                and url.port == 443
                and (
                    url.host == "iiitbh.ac.in"
                    or (url.host or "").endswith(".iiitbh.ac.in")
                )
                and not url.query
                and (url.path or "")
                .lower()
                .endswith((".pdf", ".doc", ".docx", ".xlsx"))
            ):
                urls.add(url)
    if len(urls) == 1:
        url = urls.pop()
        if url != item.source.url:
            return item.source.model_copy(
                update={
                    "url": url,
                    "title": "Linked document · " + url.path.rsplit("/", 1)[-1],
                }
            )


async def cited(run: Run, state: State, label: int, claim: str):
    item = state["evidence"].get(label)
    if (
        not item
        or not item.source
        or not safe_claim(
            claim,
            (item.chunk.metadata.get("original_text") or item.chunk.text)
            + " "
            + state.get("documents", {}).get(label, ""),
        )
        or not numbers(claim)
        <= numbers(item.chunk.text + " " + state.get("documents", {}).get(label, ""))
    ):
        return
    if changes := state.get("changed_terms"):
        # Do not silently substitute another citation. Reject claims which
        # reuse a changed qualifier from a different evidence passage.
        passage = (
            (item.chunk.metadata.get("original_text") or item.chunk.text)
            + " "
            + state.get("documents", {}).get(label, "")
        )
        if any(
            coverage([term], claim) and not coverage([term], passage)
            for term in changes
        ):
            return
    if not claim.strip(" .,;") and not run.text:
        return
    # Adjacent repeated labels can arrive across separate stream deltas.
    if (
        not claim
        and item.source in run.sources
        and run.text.endswith(f"[{run.sources.index(item.source) + 1}]")
    ):
        return
    sources = run.sources.copy()
    if item.source not in sources:
        sources.append(item.source)
    position = sources.index(item.source) + 1
    if state.get("policy") and state["policy"].document:
        attachment = linked_file(item)
        if attachment and all(s.url != attachment.url for s in sources):
            sources.append(attachment)
    await run.publish(
        (" " if run.text else "") + (claim + " " if claim else "") + f"[{position}]",
        sources,
    )


def offered_tools(state: State) -> tuple[Tool, ...]:
    intent = state["decision"].intent
    if (
        not settings.LLM_TOOLS
        or state["calls"] >= 2
        or intent in (Intent.LIST, Intent.FACT, Intent.COMPARE)
    ):
        return ()
    if intent == Intent.TIME:
        return tuple(t for t in TOOLS if t.name == "get_current_datetime")
    if state["policy"].document and settings.DOCUMENT_TOOL_ENABLED:
        return (*TOOLS, READ)
    return TOOLS


def validate_batch(
    state: State, messages: list[Message], calls: list[ToolCall]
) -> None:
    # Reject a bad batch before any document reads or database writes.
    seen = set(state["seen_calls"])
    ids = {m.tool_call.id for m in messages if m.tool_call}
    for call in calls:
        signature = encode([call.name, call.arguments])
        if call.id in ids or signature in seen:
            raise ToolRequestError("Duplicate tool request")
        if len(signature) > 1024:
            raise ToolRequestError("Tool arguments too large")
        if not call.id.strip():
            raise ToolRequestError("Malformed tool request")
        if call.name == "get_current_datetime":
            if call.arguments:
                raise ToolRequestError("Malformed tool request")
        elif call.name == PAST_CITATIONS_TOOL.name:
            if not set(call.arguments) <= {"limit", "query"}:
                raise ToolRequestError("Malformed tool request")
            if "limit" in call.arguments and (
                type(call.arguments["limit"]) is not int
                or not 1 <= call.arguments["limit"] <= MAX_LIMIT
            ):
                raise ToolRequestError("Malformed tool request")
            if "query" in call.arguments and (
                type(call.arguments["query"]) is not str
                or len(call.arguments["query"]) > 200
            ):
                raise ToolRequestError("Malformed tool request")
        else:
            source = call.arguments.get("source")
            if (
                set(call.arguments) != {"source"}
                or type(source) is not int
                or source not in state["evidence"]
            ):
                raise ToolRequestError("Malformed tool request")
        ids.add(call.id)
        seen.add(signature)


async def answer(state: State, runtime: Runtime[Run]) -> State:
    run = runtime.context
    tools = offered_tools(state)
    messages = state.get("messages") or prompt(state, run, allow_tools=bool(tools))
    if tools:
        try:
            return await generate(state, run, messages, tools)
        except ToolRequestError as exc:
            if run.text:
                raise
            # One final answer-only attempt. Reuse the same evidence and any
            # previously completed tool pairs. Never replay a visible answer.
            run.workflow_context["tool_fallback"] = exc.public_code
    if tools or state.get("messages"):
        system = instructions(state, allow_tools=False)
        messages = [Message(role="system", content=system), *messages[1:]]
    return await generate(state, run, messages, ())


async def generate(
    state: State, run: Run, messages: list[Message], tools: tuple[Tool, ...]
) -> State:
    pending = ""
    calls: list[ToolCall] = []
    done = None
    async with aclosing(
        cast(AsyncGenerator[Event], run.provider.stream(messages, tools=tools))
    ) as stream:
        async for event in stream:
            if isinstance(event, Finished):
                done = event.reason
                break
            if isinstance(event, ToolCall):
                if run.text:
                    raise ToolRequestError("Late tool call")
                if len(calls) + state["calls"] >= 2:
                    raise ToolRequestError("Tool budget exceeded")
                if event.name not in {tool.name for tool in tools}:
                    raise ToolRequestError("Unsupported tool")
                calls.append(event)
                continue
            if not isinstance(event, Text):
                raise ProviderError("Unexpected provider event")
            pending += event.delta
            if len(pending) > 8192:
                raise ProviderError("Unbounded output")
            if pending.lstrip().startswith(("ASK:", "UNKNOWN:", "CHAT:")):
                continue
            while match := REFERENCE.search(pending):
                claim = pending[: match.start()].strip()
                pending = pending[match.end() :]
                await cited(run, state, int(match[1]), claim)
    if done == "tool_calls" and calls and not run.text:
        validate_batch(state, messages, calls)
        return {"messages": messages, "requests": calls, "repeat": True}
    if done == "length":
        raise ProviderError("Output token limit reached")
    if done != "stop" or calls:
        raise ProviderError("Incomplete response")
    if not run.text:
        if pending.strip() == "CLOCK:":
            for m in reversed(messages):
                if m.role == "user":
                    break
                if m.role == "tool" and m.result and "india_time" in m.result:
                    await run.publish(
                        m.result["india_time"].replace("T", " ").removesuffix("+05:30")
                        + " IST",
                        [],
                    )
                    return {"repeat": False}
        prefix, _, reply = pending.strip().partition(":")
        reply = reply.strip()
        if prefix == "CHAT":
            # Small models may reflexively append a trailing [1] marker on CHAT: replies.
            reply = REFERENCE.sub("", reply).strip()
        if (
            prefix not in ("ASK", "UNKNOWN", "CHAT")
            or not reply
            or len(reply) > 380
            or not safe_claim(reply, "")
            or (prefix == "ASK" and not reply.endswith("?"))
        ):
            reply = UNCERTAIN
        elif prefix == "ASK" or (prefix != "CHAT" and reply.endswith("?")):
            prior = {
                t.messages[-1]["content"].strip().casefold()
                for t in state["snapshot"].recent
                if t.messages and t.seq in state["selected_turns"]
            }
            if (
                state["clarification_depth"] >= settings.MAX_CLARIFICATIONS
                or reply.casefold() in prior
            ):
                reply = UNCERTAIN
            else:
                run.workflow_context.update(
                    clarification=True, depth=state["clarification_depth"] + 1
                )
        await run.publish(reply, [])
    return {"repeat": False}


async def tools(state: State, runtime: Runtime[Run]) -> State:
    run = runtime.context
    req = run.request
    messages = state["messages"].copy()
    seen = state["seen_calls"].copy()
    documents = state.get("documents", {}).copy()
    for call in state["requests"]:
        seen.append(encode([call.name, call.arguments]))
        stored_result = None
        if call.name == PAST_CITATIONS_TOOL.name:
            async with run.memory.sessions() as db:
                items = await load_past_citations(
                    db,
                    req.chat_id,
                    exclude_turn_id=run.turn_id,
                    limit=call.arguments.get("limit", DEFAULT_LIMIT),
                    query=call.arguments.get("query"),
                )
            if not items:
                result = {"error": "No matching past citations found in this chat."}
            else:
                texts = await asyncio.to_thread(
                    chunk_texts, [item["chunk_id"] for item in items]
                )
                for item in items:
                    if item["chunk_id"] in texts:
                        item["text"] = texts[item["chunk_id"]]
                result = {"citations": items}
                # Persist metadata only (omit passage text) to keep tool history compact.
                stored_result = {
                    "citations": [
                        {k: v for k, v in item.items() if k != "text"} for item in items
                    ]
                }
        else:
            result = execute(call, state["evidence"])
        if call.name == READ.name:
            label = call.arguments.get("source")
            item = state["evidence"].get(label) if type(label) is int else None
            if (
                type(label) is int
                and settings.DOCUMENT_TOOL_ENABLED
                and state["policy"].document
                and set(call.arguments) == {"source"}
                and item
                and item.source
            ):
                result = await read_document(str(item.source.url))
                if "error" in result:
                    cached = await asyncio.to_thread(indexed_document, item.chunk)
                    if cached:
                        result = {
                            "text": cached,
                            "origin": "indexed excerpts, may be incomplete or contain OCR errors or stale text",
                        }
                if "text" in result:
                    result["source"] = label
                    trial = [
                        *messages,
                        Message(role="assistant", tool_call=call),
                        Message(
                            role="tool",
                            tool_call_id=call.id,
                            status="completed",
                            result=result,
                        ),
                    ]
                    if (
                        run.memory.counter.count([m.model_dump() for m in trial]) + 1024
                        > run.memory.budget.available
                    ):
                        result = {
                            "error": "Document exceeds remaining budget. Use the cited excerpts only."
                        }
                    else:
                        documents[label] = result["text"]
        failed = "error" in result
        async with run.memory.sessions() as db:
            await record_tool(
                db,
                req.user_id,
                req.chat_id,
                run.turn_id,
                call_id=call.id,
                name=call.name,
                arguments=call.arguments,
                # Do not persist downloaded documents into future memory.
                result={"source": result["source"], "characters": len(result["text"])}
                if call.name == READ.name and not failed
                else (stored_result if stored_result is not None else result),
                failed=failed,
            )
        messages.extend(
            [
                Message(role="assistant", tool_call=call),
                Message(
                    role="tool",
                    tool_call_id=call.id,
                    status="failed" if failed else "completed",
                    result=result,
                ),
            ]
        )
    return {
        "messages": messages,
        "documents": documents,
        "calls": len(seen),
        "seen_calls": seen,
        "requests": [],
    }
