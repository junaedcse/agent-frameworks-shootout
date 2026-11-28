"""The shared task, tools and scripted model plan.

Task: an expense-policy assistant must look up the hotel cap, apply it, convert the
reimbursable amount to USD and answer. Every framework gets identical tools and an
identical scripted model, so measured differences are pure framework overhead.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

QUESTION = (
    "I paid 420 CAD for 2 nights at a hotel in Toronto. How much is reimbursable "
    "in USD under policy?"
)
EXPECTED = "292.00 USD"
SYSTEM = "You are an expense-policy assistant. Use the tools; answer concisely."

POLICY = {("hotel", "toronto"): {"nightly_cap": 200.0, "currency": "CAD"}}
FX = {("CAD", "USD"): 0.73}


def get_policy_limit(category: str, city: str) -> str:
    """Return the nightly reimbursement cap for a category in a city."""
    return json.dumps(POLICY[(category.lower(), city.lower())])


def convert_currency(amount: float, source: str, target: str) -> str:
    """Convert an amount between currencies at the corporate rate."""
    return f"{amount * FX[(source, target)]:.2f} {target}"


TOOLS: dict[str, Callable[..., str]] = {
    "get_policy_limit": get_policy_limit,
    "convert_currency": convert_currency,
}

# The scripted "model": two tool-calling turns, then a final answer.
PLAN: list[list[tuple[str, dict[str, Any]]] | str] = [
    [("get_policy_limit", {"category": "hotel", "city": "Toronto"})],
    [("convert_currency", {"amount": 400.0, "source": "CAD", "target": "USD"})],
    f"Reimbursable: {EXPECTED} (cap 200 CAD/night x 2 nights; 20 CAD over policy).",
]

_PIECE = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    """Same approximate BPE counter for every framework (relative comparison only)."""
    return sum(1 if len(p) <= 7 else -(-len(p) // 5) for p in _PIECE.findall(text))


@dataclass
class Recorder:
    """Captures exactly what each framework would send to the model API."""

    calls: int = 0
    message_tokens: int = 0
    tool_schema_tokens: int = 0
    system_prompts: list[str] = field(default_factory=list)

    def record(
        self, messages: list[str], tool_schemas: list[dict[str, Any]], system: str | None = None
    ) -> None:
        self.calls += 1
        self.message_tokens += sum(count_tokens(m) for m in messages)
        self.tool_schema_tokens += count_tokens(json.dumps(tool_schemas))
        if system and system not in self.system_prompts:
            self.system_prompts.append(system)

    @property
    def prompt_tokens(self) -> int:
        return self.message_tokens + self.tool_schema_tokens


@dataclass
class RunResult:
    answer: str
    recorder: Recorder
    tool_calls: list[str]

    @property
    def correct(self) -> bool:
        return EXPECTED in self.answer and self.tool_calls == [
            "get_policy_limit",
            "convert_currency",
        ]
