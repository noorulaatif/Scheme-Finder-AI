"""Tests for token accounting and rupee cost estimation."""

from __future__ import annotations

from src import config
from src.cost_tracker import CostTracker, TokenUsage
from src.utils import estimate_tokens, format_inr, normalize_for_match


def test_token_usage_counts_thought_tokens_as_output() -> None:
    usage = TokenUsage(prompt_tokens=100, output_tokens=40, thoughts_tokens=10)
    assert usage.billable_output_tokens == 50
    assert usage.total_tokens == 150


def test_chat_cost_math() -> None:
    tracker = CostTracker(usd_to_inr=88.0)
    usage = TokenUsage(prompt_tokens=1000, output_tokens=400, thoughts_tokens=100)
    cost = tracker.add_chat(usage, input_usd_per_mtok=0.30, output_usd_per_mtok=2.50, model="nvidia/nemotron-3-ultra")

    # 1000 * 0.30/1M + 500 * 2.50/1M = 0.0003 + 0.00125 = 0.00155
    assert cost == 0.00155
    assert tracker.chat_prompt_tokens == 1000
    assert tracker.chat_output_tokens == 500
    assert tracker.chat_requests == 1
    assert tracker.total_tokens == 1500
    assert tracker.total_cost_inr == 0.00155 * 88.0


def test_embedding_cost_and_totals() -> None:
    tracker = CostTracker(usd_to_inr=88.0)
    tracker.add_embedding(1_000_000, 0.15)
    assert tracker.embedding_tokens == 1_000_000
    assert tracker.embedding_cost_usd == 0.15
    assert tracker.total_tokens == 1_000_000
    assert tracker.total_cost_inr == 0.15 * 88.0


def test_reset_clears_everything() -> None:
    tracker = CostTracker()
    tracker.add_chat(TokenUsage(prompt_tokens=10, output_tokens=5), 1.0, 2.0)
    tracker.add_embedding(100, 0.15)
    tracker.reset()
    assert tracker.total_tokens == 0
    assert tracker.total_cost_inr == 0.0
    assert tracker.chat_requests == 0
    assert tracker.history == []


def test_chat_model_catalog_is_consistent() -> None:
    assert config.DEFAULT_CHAT_MODEL in config.CHAT_MODELS
    for key, info in config.CHAT_MODELS.items():
        input_rate, output_rate = config.get_chat_pricing(key)
        assert input_rate >= 0 and output_rate >= 0  # NVIDIA NIM offers free tier
        assert str(info["label"])
    # NVIDIA models are free on NVIDIA NIM API
    assert config.get_chat_pricing(config.DEFAULT_CHAT_MODEL) == (0.00, 0.00)


def test_helpers() -> None:
    assert estimate_tokens("abcd" * 100) == 100
    assert format_inr(0.00155).startswith("₹0.00")
    assert format_inr(123.456) == "₹123.46"
    assert normalize_for_match("CM's Solar-Powered Scheme!") == "cm s solar powered scheme"
