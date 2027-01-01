import asyncio
import re
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import cast

from langgraph.runtime import Runtime
from langsmith import trace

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
from app.agent.tools.citations import (
    DEFAULT_LIMIT,
    MAX_LIMIT,
    chunk_texts,
    load_past_citations,
)
from app.agent.tools.document import READ, indexed_document, read_document
from app.chat.service import record_tool
from app.core.config import settings
from app.memory.context.budget import encode

from ..intent import Intent
from ..state import Event as PublicEvent
from ..state import Run, State
from .evidence import instructions, prompt

REFERENCE = re.compile(r"\[([1-9][0-9]?)\]")
UNSAFE = re.compile(
    r"\b(?:ASK|UNKNOWN|CLOCK|CHAT):|[\[\]<>]|(?:\w+://|www\.|javascript:|data:)|\b[\w-]+\.(?:com|org|in|edu|net|io|gov)\b",
    re.IGNORECASE,
)
CONTROL_PREFIX = re.compile(r"\b(?:ASK|UNKNOWN|CLOCK|CHAT):\s*", re.IGNORECASE)
THINK_TAG = re.compile(
    r"<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>|</?(?:think|thinking|reasoning)>",
    re.IGNORECASE | re.DOTALL,
)
UNSAFE_SCHEME = re.compile(r"\b(?:javascript|data):[^\s<>\"'\])]*", re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s<>\"'\])]+", re.IGNORECASE)
DOMAIN_RE = re.compile(
    r"(?<![\w@/.:-])(?:www\.)?(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:com|org|in|edu|net|io|gov|ac\.in|gov\.in|co\.in)(?![\w-])",
    re.IGNORECASE,
)
UNCERTAIN = "I couldn't verify that from the available campus records."


def numbers(text: str) -> set[str]:
    result: set[str] = set()
    for raw in re.findall(r"\d+(?:[.,]\d+)*", text):
        cleaned = raw.replace(",", "").removesuffix(".00")
        result.add(cleaned)
        stripped = cleaned.lstrip("0")
        if stripped:
            result.add(stripped)
    for start, end in re.findall(r"\b((?:19|20)\d{2})\s*[-–]\s*(\d{2})\b", text):
        result.add(start[:2] + end)
    return result


ADDRESS = re.compile(
    r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+(?![\w-])", re.IGNORECASE
)


def _normalize_url(url: str) -> str:
    return url.rstrip(".,;:!?)]>").casefold()


def verified_evidence(state: State) -> dict[str, set[str]]:
    """Build turn-wide sets of verified emails, URLs, domains, and numbers."""
    from urllib.parse import urlsplit

    chunks: list[str] = []
    urls: set[str] = set()
    domains: set[str] = set()
    for label, item in (state.get("evidence") or {}).items():
        if item and item.chunk:
            meta = item.chunk.metadata or {}
            chunks.append(str(meta.get("original_text") or item.chunk.text or ""))
            src_url = meta.get("source_url")
            if isinstance(src_url, str) and src_url:
                urls.add(_normalize_url(src_url))
                chunks.append(src_url)
            for asset in meta.get("related_assets") or ():
                if isinstance(asset, str) and asset:
                    urls.add(_normalize_url(asset))
                    chunks.append(asset)
            for loc in meta.get("locators") or ():
                if isinstance(loc, dict):
                    for link in loc.get("links") or ():
                        if isinstance(link, str) and link:
                            urls.add(_normalize_url(link))
                            chunks.append(link)
        doc_text = (state.get("documents") or {}).get(label)
        if isinstance(doc_text, str) and doc_text:
            chunks.append(doc_text)
    snapshot = state.get("snapshot")
    if snapshot is not None:
        for turn in getattr(snapshot, "recent", ()) or ():
            for msg in getattr(turn, "messages", ()) or ():
                if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                    chunks.append(msg["content"])
    combined = "\n".join(chunks)
    normalized_body = re.sub(
        r"\s*(?:\[at\]|\(at\))\s*", "@", combined, flags=re.IGNORECASE
    )
    emails = {v.casefold() for v in ADDRESS.findall(normalized_body)}
    for found_url in URL_RE.findall(combined):
        urls.add(_normalize_url(found_url))
    for email in emails:
        domains.add(email.rsplit("@", 1)[-1].casefold())
    for u in urls:
        try:
            host = urlsplit(u).hostname
            if host:
                domains.add(host.casefold().removeprefix("www."))
                domains.add(host.casefold())
        except ValueError:
            pass
    for dom in DOMAIN_RE.findall(combined):
        low = dom.casefold()
        domains.add(low)
        domains.add(low.removeprefix("www."))
    return {
        "emails": emails,
        "urls": urls,
        "domains": domains,
        "numbers": numbers(combined),
    }


def sanitize_output(text: str, verified: dict[str, set[str]]) -> tuple[str, dict]:
    """Keep natural text intact; mask only unverified emails, URLs, domains, and control artifacts."""
    stats = {"masked_emails": 0, "masked_urls": 0, "masked_domains": 0}
    cleaned = THINK_TAG.sub("", text)
    cleaned = "".join(ch for ch in cleaned if ord(ch) >= 32 or ch in "\n\r\t")
    cleaned = CONTROL_PREFIX.sub("", cleaned)
    cleaned = UNSAFE_SCHEME.sub("[removed]", cleaned)

    saved: list[str] = []

    def stash(value: str) -> str:
        idx = len(saved)
        saved.append(value)
        return f"\x00V{idx}\x00"

    def check_email(match: re.Match[str]) -> str:
        value = match.group(0)
        if value.casefold() in verified["emails"]:
            return stash(value)
        stats["masked_emails"] += 1
        return "[removed]"

    def check_url(match: re.Match[str]) -> str:
        raw = match.group(0)
        trimmed = raw.rstrip(".,;:!?)]>")
        suffix = raw[len(trimmed) :]
        if _normalize_url(trimmed) in verified["urls"]:
            return stash(trimmed) + suffix
        stats["masked_urls"] += 1
        return "[removed]" + suffix

    def check_domain(match: re.Match[str]) -> str:
        value = match.group(0)
        low = value.casefold()
        if (
            low in verified["domains"]
            or low.removeprefix("www.") in verified["domains"]
        ):
            return value
        stats["masked_domains"] += 1
        return "[removed]"

    cleaned = ADDRESS.sub(check_email, cleaned)
    cleaned = URL_RE.sub(check_url, cleaned)
    cleaned = DOMAIN_RE.sub(check_domain, cleaned)
    for idx, value in enumerate(saved):
        cleaned = cleaned.replace(f"\x00V{idx}\x00", value)
    return cleaned.strip(), stats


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
    verified = verified_evidence(state)
    cleaned, stats = sanitize_output(claim, verified)
    if any(stats.values()):
        existing = run.workflow_context.setdefault(
            "masking", {"masked_emails": 0, "masked_urls": 0, "masked_domains": 0}
        )
        for key, count in stats.items():
            existing[key] += count
    item = state["evidence"].get(label)
    if cleaned:
        unmatched = sorted(numbers(cleaned) - verified["numbers"])
        if unmatched:
            # Warn in workflow_context/LangSmith only; never silently drop the sentence.
            warned = run.workflow_context.setdefault("unverified_numbers", [])
            for num in unmatched:
                if num not in warned:
                    warned.append(num)
    if not item or not item.source:
        if cleaned.strip(" .,;"):
            await run.publish((" " if run.text else "") + cleaned, run.sources.copy())
        return
    if not cleaned.strip(" .,;") and not run.text:
        return
    # Adjacent repeated labels can arrive across separate stream deltas.
    if (
        not cleaned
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
        (" " if run.text else "")
        + (cleaned + " " if cleaned else "")
        + f"[{position}]",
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
    raw_chunks: list[str] = []
    calls: list[ToolCall] = []
    done = None
    usage = None
    with trace(
        name=f"llm.{settings.LLM_PROVIDER}",
        run_type="llm",
        inputs={
            "messages": [m.model_dump(exclude_none=True) for m in messages],
            "tools": [t.model_dump() for t in tools],
        },
        metadata={
            "ls_provider": settings.LLM_PROVIDER,
            "ls_model_name": settings.LLM_MODEL,
            "intent": state["decision"].intent.value,
            "tool_round": state.get("calls", 0),
        },
    ) as llm_run:
        async with aclosing(
            cast(AsyncGenerator[Event], run.provider.stream(messages, tools=tools))
        ) as stream:
            async for event in stream:
                if isinstance(event, Finished):
                    done = event.reason
                    usage = event.usage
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
                raw_chunks.append(event.delta)
                pending += event.delta
                if len(pending) > 8192:
                    raise ProviderError("Unbounded output")
                if pending.lstrip().startswith(("ASK:", "UNKNOWN:", "CHAT:")):
                    continue
                while match := REFERENCE.search(pending):
                    claim = pending[: match.start()].strip()
                    pending = pending[match.end() :]
                    await cited(run, state, int(match[1]), claim)
        if llm_run is not None:
            outputs = {
                "raw_text": "".join(raw_chunks),
                "tool_calls": [c.model_dump() for c in calls],
                "finish_reason": done,
                "published_text": run.text,
                "published_sources": len(run.sources),
            }
            if usage is not None:
                outputs["usage_metadata"] = {
                    "input_tokens": usage.input_tokens or 0,
                    "output_tokens": usage.output_tokens or 0,
                    "total_tokens": (usage.input_tokens or 0)
                    + (usage.output_tokens or 0),
                }
            llm_run.end(outputs=outputs)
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
        raw_pending = pending.strip()
        prefix = ""
        reply = raw_pending
        cand_prefix, sep, rest = raw_pending.partition(":")
        if sep and cand_prefix.strip().upper() in ("ASK", "UNKNOWN", "CHAT"):
            prefix = cand_prefix.strip().upper()
            reply = rest.strip()
        if prefix == "CHAT":
            reply = REFERENCE.sub("", reply).strip()
        verified = verified_evidence(state)
        reply, stats = sanitize_output(reply, verified)
        if any(stats.values()):
            existing = run.workflow_context.setdefault(
                "masking", {"masked_emails": 0, "masked_urls": 0, "masked_domains": 0}
            )
            for key, count in stats.items():
                existing[key] += count
        if reply:
            unmatched = sorted(numbers(reply) - verified["numbers"])
            if unmatched:
                warned = run.workflow_context.setdefault("unverified_numbers", [])
                for num in unmatched:
                    if num not in warned:
                        warned.append(num)
        if not reply:
            reply = UNCERTAIN
        elif prefix == "ASK":
            prior = {
                t.messages[-1]["content"].strip().casefold()
                for t in state["snapshot"].recent
                if t.messages and t.seq in state["selected_turns"]
            }
            if (
                state["clarification_depth"] < settings.MAX_CLARIFICATIONS
                and reply.casefold() not in prior
            ):
                run.workflow_context.update(
                    clarification=True, depth=state["clarification_depth"] + 1
                )
        await run.publish(reply, [])
    elif pending.strip():
        verified = verified_evidence(state)
        tail, stats = sanitize_output(pending.strip(), verified)
        if tail:
            await run.publish(" " + tail, run.sources.copy())
    return {"repeat": False}


async def tools(state: State, runtime: Runtime[Run]) -> State:
    run = runtime.context
    req = run.request
    messages = state["messages"].copy()
    seen = state["seen_calls"].copy()
    documents = state.get("documents", {}).copy()
    for call in state["requests"]:
        await run.emit(
            PublicEvent("tool_start", run.turn_id, call.id, tool_name=call.name)
        )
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
        await run.emit(
            PublicEvent(
                "tool_end",
                run.turn_id,
                call.id,
                tool_name="failed" if failed else "completed",
            )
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
