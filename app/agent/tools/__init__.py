"""Evidence-scoped, read-only tools for the conversation workflow."""

from datetime import datetime, timedelta, timezone

from app.agent.providers import Tool, ToolCall

IST = timezone(timedelta(hours=5, minutes=30))

EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}
REF = {
    "type": "object",
    "properties": {"source": {"type": "integer", "minimum": 1}},
    "required": ["source"],
    "additionalProperties": False,
}
PAST_CITATIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "limit": {"type": "integer", "minimum": 1, "maximum": 5},
        "query": {"type": "string", "maxLength": 200},
    },
    "additionalProperties": False,
}
PAST_CITATIONS_TOOL = Tool(
    name="get_past_citations",
    description="Look up citations and indexed passage text used in earlier answers of this chat.",
    parameters=PAST_CITATIONS_SCHEMA,
)
TOOLS = (
    Tool(
        name="get_current_datetime",
        description="Current campus date and time in India",
        parameters=EMPTY,
    ),
    Tool(
        name="get_source_section",
        description="Look up heading and section metadata for a numbered evidence source",
        parameters=REF,
    ),
    Tool(
        name="get_attachment",
        description="List attachment references already associated with a numbered source",
        parameters=REF,
    ),
    PAST_CITATIONS_TOOL,
)


def execute(call: ToolCall, evidence: dict) -> dict:
    args = call.arguments
    if call.name == "get_current_datetime" and not args:
        return {"india_time": datetime.now(IST).isoformat(timespec="seconds")}
    if (
        set(args) != {"source"}
        or type(args["source"]) is not int
        or args["source"] not in evidence
    ):
        return {"error": "Invalid source"}
    item = evidence[args["source"]]
    meta = item.chunk.metadata
    if call.name == "get_source_section":
        return {
            "heading": str(meta.get("heading_path") or "")[:500],
            "section": str(meta.get("section_id") or "")[:128],
        }
    if call.name == "get_attachment":
        links = meta.get("related_assets") or []
        return {
            "references": [
                s
                for s in links[:5]
                if isinstance(s, str)
                and s.startswith(("https://", "http://"))
                and len(s) < 300
            ]
        }
    return {"error": "Unsupported tool"}
