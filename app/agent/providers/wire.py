"""Translate Setu's stored roles without elevating any user content."""

from app.memory.context.budget import encode

from .base import Message, ProviderError, Tool


def messages_for(messages: list[Message], native: bool) -> list[dict]:
    result: list[dict] = []
    pending = None
    for m in messages:
        row: dict = {"role": m.role, "content": m.content or ""}
        if pending:
            if m.role != "tool" or m.tool_call_id != pending.id:
                raise ProviderError("Missing matching tool result")
            row["content"] = encode({"status": m.status, "result": m.result})
            if native:
                row["tool_name"] = pending.name
            else:
                row["tool_call_id"] = pending.id
            pending = None
        elif m.role == "tool":
            raise ProviderError("Orphan tool result")
        elif m.tool_call:
            pending = m.tool_call
            call: dict = {
                "function": {
                    "name": pending.name,
                    "arguments": pending.arguments
                    if native
                    else encode(pending.arguments),
                }
            }
            if not native:
                call.update(type="function", id=pending.id)
            row["tool_calls"] = [call]
        result.append(row)
    if pending or not result:
        raise ProviderError("Incomplete message history")
    return result


def tools_for(tools: tuple[Tool, ...]) -> list[dict]:
    if len({t.name for t in tools}) != len(tools):
        raise ProviderError("Duplicate tool definitions")
    return [{"type": "function", "function": t.model_dump()} for t in tools]
