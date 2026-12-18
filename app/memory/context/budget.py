"""Count the complete serialized prompt, including tool structures."""

import json
from collections.abc import Callable
from dataclasses import dataclass

from app.core.config import settings


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True)
class Counter:
    name: str = "utf8-upper-estimate"
    text: Callable[[str], int] = lambda s: len(s.encode("utf8"))
    chat_template: Callable[[list[dict]], int] | None = None

    def count(self, messages: list[dict]) -> int:
        if not messages:
            return 0
        if self.chat_template:
            return self.chat_template(messages)
        return self.text(encode(messages)) + 8 * len(messages) + 8


@dataclass(frozen=True)
class Budget:
    window: int = settings.MEMORY_WINDOW
    output: int = settings.MEMORY_OUTPUT_RESERVE
    history: int = settings.MEMORY_HISTORY_BUDGET
    summary: int = settings.MEMORY_SUMMARY_BUDGET
    evidence: int = settings.MEMORY_EVIDENCE_BUDGET
    recent: int = settings.MEMORY_RECENT_TURNS

    def __post_init__(self):
        if (
            not 0 < self.output < self.window
            or min(self.history, self.evidence, self.summary) < 0
            or not 1 <= self.recent <= 64
        ):
            raise ValueError("Invalid memory budget")

    @property
    def available(self) -> int:
        return self.window - self.output


DEFAULT_BUDGET = Budget()
DEFAULT_COUNTER = Counter()
