"""Expansion order and soft evidence budgets. A hard window still applies."""

from dataclasses import dataclass

from .intent import Intent


@dataclass(frozen=True)
class Policy:
    anchors: int
    supports: int
    target: int
    relations: tuple[str, ...]
    guidance: str
    document: bool = False


POLICIES = {
    Intent.FACT: Policy(
        3,
        2,
        1250,
        ("continuation", "neighbor", "parent", "section"),
        "Answer the exact fact with its units, effective period and scope. Ask for a missing qualifier when different answers apply.",
    ),
    Intent.LIST: Policy(
        5,
        2,
        3500,
        ("continuation", "parent", "section", "neighbor"),
        "Merge distinct supported items. Say when the list may be incomplete. Never infer membership from a general statement.",
    ),
    Intent.DOCUMENT: Policy(
        5,
        2,
        2600,
        ("attachment", "figure", "parent", "continuation", "section"),
        "Identify the correct document and version. If excerpts are insufficient, read the relevant source when available. Cite the document.",
        True,
    ),
    Intent.PROCEDURE: Policy(
        5,
        4,
        5300,
        ("continuation", "neighbor", "parent", "section", "attachment"),
        "Start with the first supported action the student can take. Give the next steps in order, including the responsible office, required documents, form names, fees and deadlines only where applicable and evidenced. Cite the relevant form or source. Distinguish a general contact from a confirmed procedure. Never invent an application route. Ask one clarifying question only when it changes the next step.",
        True,
    ),
    Intent.COMPARE: Policy(
        7,
        2,
        5000,
        ("continuation", "parent", "section", "neighbor"),
        "Compare like units and periods for every option. Disclose missing sides and avoid inferring equivalence.",
    ),
    Intent.MULTI: Policy(
        4,
        3,
        4300,
        ("continuation", "parent", "attachment", "referrer", "section", "neighbor"),
        "Verify each dependency. If one user-specific detail would unblock the answer, ask only for that detail. Do not repeat prior questions or ask the student to supply missing records.",
        True,
    ),
    Intent.TIME: Policy(
        5,
        2,
        3300,
        ("continuation", "neighbor", "parent", "section"),
        "Resolve relative dates against today's campus date. Verify applicable period and superseding notices. A publication date alone does not prove continued validity.",
    ),
    Intent.OTHER: Policy(
        3,
        3,
        2600,
        ("continuation", "parent", "neighbor", "section", "attachment"),
        "Use only evidence that answers the current request. Ask one useful clarification when needed.",
    ),
}
