"""Token pricing used to estimate the cost of each answer.

Prices are USD per one million tokens and are examples, not live list prices: providers change
them often. Override or extend them with ``EVALWATCH_PRICING_FILE`` (a JSON file with the same
shape) or by calling ``set_price``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# model name prefix -> (input $/1M tokens, output $/1M tokens)
_PRICES: dict[str, tuple[float, float]] = {
    "small-chat": (0.15, 0.60),
    "medium-chat": (1.00, 4.00),
    "large-chat": (5.00, 20.00),
    "local": (0.0, 0.0),
}


def _load_overrides() -> None:
    path = os.getenv("EVALWATCH_PRICING_FILE")
    if path and Path(path).is_file():
        data = json.loads(Path(path).read_text())
        for model, (inp, out) in data.items():
            set_price(model, float(inp), float(out))


def set_price(model_prefix: str, input_per_m: float, output_per_m: float) -> None:
    if input_per_m < 0 or output_per_m < 0:
        raise ValueError("prices must be non-negative")
    _PRICES[model_prefix] = (input_per_m, output_per_m)


def price_for(model: str) -> tuple[float, float] | None:
    """Longest matching prefix wins, so 'large-chat-2026-01' uses 'large-chat'."""
    matches = [p for p in _PRICES if model.startswith(p)]
    return _PRICES[max(matches, key=len)] if matches else None


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = price_for(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


_load_overrides()
