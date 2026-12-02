from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Decode:
    mode: str = "greedy"            # greedy | sample | choice_logprob
    n: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    max_new_tokens: int | None = None   # None = chosen from the reasoning mode
    aggregate: str = "majority"
    seed: int = 0
    choice_score: str = "mean"      # choice_logprob only: pick by "sum" or "mean" (per-token) log-probability

    def budget(self, reasoning: str, fmt: str, n_events: int = 0, n_items: int = 0) -> int:
        """Token budget for one reply. An explicit max_new_tokens always wins.
        Step-by-step replies grow with the story (a ledger line lists every item), so their budget does too;
        a fixed 512 silently cut off long ledgers before the final answer."""
        if self.max_new_tokens:
            return self.max_new_tokens
        if reasoning == "direct":
            return 48 if fmt in ("json", "sentence") else 24
        if reasoning == "brief":
            return 128
        per_event = (14 + 6 * n_items) if reasoning == "ledger" else 30
        return max(512, 64 + per_event * n_events)


@dataclass
class Gen:
    texts: list[str]                          # one reply per sample
    n_in: int = 0
    n_out: int = 0
    latency: float = 0.0
    scores: dict[str, float] | None = None    # choice_logprob: candidate -> summed log-probability
    scores_norm: dict[str, float] | None = None   # ... divided by candidate token count
    error: str | None = None
    truncated: list[bool] | None = None       # per reply: stopped because the token budget ran out
    rendered_sha: str | None = None           # sha1 of the exact text the model was given (after any chat template)


class Backend:
    supports_logprob = False
    supports_chat = True

    def generate(self, requests: list, decode: Decode, budgets: list[int]) -> list[Gen]:
        raise NotImplementedError

    def score_choices(self, requests: list) -> list[Gen]:
        raise NotImplementedError("this backend cannot score choices")

    def close(self) -> None:
        pass
