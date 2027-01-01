"""AG-UI events over the authenticated Setu socket. One writer per socket."""

import asyncio
from uuid import UUID, uuid4

from app.chat.service import end_session, start_session
from app.db.session import AsyncSessionLocal
from app.workflow.state import Request

workflow = None


async def serve(sid, session, chat, key, question, send):
    run = str(uuid4())
    message = str(uuid4())
    seq = 0
    turn = None
    opened = False
    terminal = False
    interaction = None
    active_tools = set()

    lock = asyncio.Lock()

    async def push(kind, **data):
        async with lock:
            await write(kind, **data)

    async def write(kind, **data):
        nonlocal seq
        seq += 1
        await send(
            "ag-ui",
            {
                "v": 1,
                "chatId": chat,
                "requestId": key,
                "turnId": turn,
                "runId": run,
                "messageId": message,
                "seq": seq,
                "event": {"type": kind, **data},
            },
            to=sid,
        )

    async def close_text():
        nonlocal opened
        for call in tuple(active_tools):
            active_tools.remove(call)
            await push("TOOL_CALL_END", toolCallId=call)
        if opened:
            opened = False
            await push("TEXT_MESSAGE_END", messageId=message)

    async def emit(event):
        nonlocal turn, opened, terminal
        if terminal:
            return
        turn = str(event.turn_id)
        if event.kind == "started":
            await push("RUN_STARTED", threadId=chat, runId=run)
        elif event.kind == "text":
            if not opened:
                opened = True
                await push("TEXT_MESSAGE_START", messageId=message, role="assistant")
            if event.text:
                await push("TEXT_MESSAGE_CONTENT", messageId=message, delta=event.text)
        elif event.kind == "tool_start":
            active_tools.add(event.text)
            await push(
                "TOOL_CALL_START", toolCallId=event.text, toolCallName=event.tool_name
            )
            await push("TOOL_CALL_ARGS", toolCallId=event.text, delta="{}")
        elif event.kind == "tool_end":
            active_tools.discard(event.text)
            await push("TOOL_CALL_END", toolCallId=event.text)
            await push(
                "TOOL_CALL_RESULT",
                toolCallId=event.text,
                messageId=str(uuid4()),
                role="tool",
                content=event.tool_name,
            )
        elif event.kind == "finished":
            await close_text()
            await push(
                "CUSTOM",
                name="sources",
                value=[s.model_dump(mode="json") for s in event.sources],
            )
            await push("RUN_FINISHED", threadId=chat, runId=run)
            terminal = True
        else:
            await close_text()
            await push(
                "RUN_ERROR",
                code=event.text or event.kind,
                message="Could not complete this turn. Check chat history.",
            )
            terminal = True

    async def progress():
        await asyncio.sleep(0.9)
        if not opened and not terminal and turn:
            await push(
                "CUSTOM",
                name="progress",
                value="Checking campus information…"
                if not any("ऀ" <= c <= "ॿ" for c in question)
                else "जानकारी देख रहा हूँ…",
            )

    timer = None
    try:
        cid = UUID(chat)
        async with AsyncSessionLocal() as db:
            interaction = await start_session(db, session["user_id"], cid)
        timer = asyncio.create_task(progress())
        await workflow.run(
            Request(session["user_id"], cid, interaction.id, key, question), emit
        )
    except asyncio.CancelledError:
        if not terminal:
            await close_text()
            await push("CUSTOM", name="cancelled", value=True)
            await push("RUN_FINISHED", threadId=chat, runId=run)
        raise
    except Exception:  # noqa: BLE001 - emit only public error data
        if not terminal:
            await close_text()
            await push(
                "RUN_ERROR",
                code="turn_failed",
                message="Unable to complete this request.",
            )
    finally:
        if timer:
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)
        if interaction:
            async with AsyncSessionLocal() as db:
                await end_session(db, session["user_id"], cid, interaction.id)


async def stop(session):
    task = session.pop("answer", None)
    if task:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def submit(sid, session, chat, key, question, send):
    if (
        not isinstance(chat, str)
        or len(chat) > 36
        or not isinstance(key, str)
        or not key.strip()
        or len(key) > 80
    ):
        await send(
            "assistant",
            {
                "v": 1,
                "type": "error",
                "code": "bad_request",
                "message": "Select a valid chat first.",
            },
            to=sid,
        )
        return
    if session.get("last_key") == key:
        return
    if (
        not isinstance(question, str)
        or not question.strip()
        or len(question) > 16000
        or workflow is None
    ):
        await send(
            "assistant",
            {
                "v": 1,
                "type": "error",
                "id": key,
                "code": "invalid",
                "message": "Unable to submit question.",
            },
            to=sid,
        )
        return
    await stop(session)
    session["last_key"] = key
    session["answer"] = asyncio.create_task(
        serve(sid, session, chat, key, question.strip(), send)
    )
