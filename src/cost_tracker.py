"""Session-level token and cost accounting.

Google returns token counts with every generation response. We turn those into
an approximate rupee cost using configurable list prices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src import config


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0

    @property
    def billable_output_tokens(self) -> int:
        return self.output_tokens + self.thoughts_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.billable_output_tokens


@dataclass
class CostTracker:
    usd_to_inr: float = config.DEFAULT_USD_TO_INR
    chat_prompt_tokens: int = 0
    chat_output_tokens: int = 0
    embedding_tokens: int = 0
    chat_requests: int = 0
    llm_cost_usd: float = 0.0
    embedding_cost_usd: float = 0.0
    history: list[dict[str, float]] = field(default_factory=list)

    # -- chat ---------------------------------------------------------------
    def add_chat(
        self,
        usage: TokenUsage,
        input_usd_per_mtok: float,
        output_usd_per_mtok: float,
        model: str = "",
    ) -> float:
        """Record one LLM call and return its cost in USD."""
        cost = (
            usage.prompt_tokens / 1_000_000 * input_usd_per_mtok
            + usage.billable_output_tokens / 1_000_000 * output_usd_per_mtok
        )
        self.chat_prompt_tokens += usage.prompt_tokens
        self.chat_output_tokens += usage.billable_output_tokens
        self.chat_requests += 1
        self.llm_cost_usd += cost
        self.history.append(
            {
                "kind": "chat",
                "model": model,
                "prompt_tokens": usage.prompt_tokens,
                "output_tokens": usage.billable_output_tokens,
                "cost_usd": cost,
            }
        )
        return cost

    # -- embeddings ---------------------------------------------------------
    def add_embedding(self, tokens: int, usd_per_mtok: float) -> float:
        """Record embedding usage (tokens are estimated from characters)."""
        tokens = max(0, int(tokens))
        cost = tokens / 1_000_000 * usd_per_mtok
        self.embedding_tokens += tokens
        self.embedding_cost_usd += cost
        self.history.append(
            {
                "kind": "embedding",
                "tokens": tokens,
                "cost_usd": cost,
            }
        )
        return cost

    # -- totals -------------------------------------------------------------
    @property
    def total_tokens(self) -> int:
        return self.chat_prompt_tokens + self.chat_output_tokens + self.embedding_tokens

    @property
    def total_cost_usd(self) -> float:
        return self.llm_cost_usd + self.embedding_cost_usd

    @property
    def total_cost_inr(self) -> float:
        return self.total_cost_usd * self.usd_to_inr

    def reset(self) -> None:
        self.chat_prompt_tokens = 0
        self.chat_output_tokens = 0
        self.embedding_tokens = 0
        self.chat_requests = 0
        self.llm_cost_usd = 0.0
        self.embedding_cost_usd = 0.0
        self.history.clear()
