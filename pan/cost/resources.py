"""Per-resource token accounting (§7, §11.1).

Hard constraint §11.1: costs are accounted **per resource**, and collapsing them
into a single scalar is forbidden. ``TokenUsage`` therefore refuses ``float()``
and ``int()`` and offers no total ordering — the constraint is executable rather
than aspirational.

The four categories are kept apart because they are billed differently — cached
input is a fraction of fresh input, and reasoning output is a distinct class of
output. A run that reports 11457 input tokens when 11454 of them were cache
writes has misdescribed what it cost.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

__all__ = ["TokenUsage"]


@dataclass(frozen=True)
class TokenUsage:
    """LLM tokens, itemised. Never summed into one number (§11.1)."""

    llm_tokens_in: int = 0
    llm_tokens_cached_in: int = 0
    llm_tokens_out: int = 0
    llm_tokens_reasoning_out: int = 0

    @classmethod
    def resource_names(cls) -> tuple[str, ...]:
        return tuple(f.name for f in fields(cls))

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            **{n: getattr(self, n) + getattr(other, n) for n in self.resource_names()}
        )

    def as_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in self.resource_names()}

    def __float__(self):
        raise TypeError("§11.1: token usage is per-resource; it has no scalar total")

    def __int__(self):
        raise TypeError("§11.1: token usage is per-resource; it has no scalar total")
