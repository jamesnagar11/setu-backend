def disposition(title, blocks):
    body = " ".join(b["text"] for b in blocks)[:1100].strip().lower()
    if any(
        s in body
        for s in (
            "verify that you're not a robot",
            "incapsula incident id",
            "checking your browser",
        )
    ):
        return "blocked", "Verification page"
    if not body or all(
        "need to enable javascript" in b["text"].lower() for b in blocks
    ):
        return "partial", "No readable page content"
    if body in ("loading\u2026", "loading...", "sign in", "log in"):
        return "reference-only", "Document viewer or portal"
    return None
