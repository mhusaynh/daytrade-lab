"""Simulated execution: bid/ask spread, slippage, market impact and fees."""
from __future__ import annotations

import math

from .config import CostModel
from .core import Fill


def simulate_fill(ts, symbol: str, qty: int, ref_price: float, ref_volume: float,
                  costs: CostModel, reason: str = "") -> Fill:
    """Fill `qty` (signed) at `ref_price` (the next bar's open = mid proxy).

    Buys pay up, sells receive less: half-spread + fixed slippage + sqrt impact.
    `ref_volume` is the volume of the *decision* bar (known at decision time).
    """
    side = 1 if qty > 0 else -1
    impact = costs.impact_coef_bps * math.sqrt(abs(qty) / ref_volume) if ref_volume > 0 else costs.impact_coef_bps
    bps = costs.half_spread(symbol) + costs.slippage_bps + impact
    price = ref_price * (1 + side * bps / 1e4)
    shares = abs(qty)
    fees = max(costs.min_commission, costs.commission_per_share * shares) if costs.commission_per_share else 0.0
    if side < 0:
        fees += costs.sec_fee_rate * shares * price
        fees += min(costs.taf_max, costs.taf_per_share * shares)
    return Fill(ts, symbol, qty, price, ref_price, fees, reason)
