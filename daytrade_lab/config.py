"""Central configuration: cost model and risk limits.

All costs are deliberately explicit so results are reported *net of costs*.
Defaults approximate a US retail account on a zero-commission broker (Alpaca),
plus regulatory fees, a bid/ask half-spread and slippage. Use `CostModel.stressed()`
to check how fragile a result is to worse execution.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

# Typical quoted half-spreads (bps of price) for liquid names. SPY's spread is ~1 cent
# (<0.2 bps) but retail market orders rarely get the touch at the bar open, so we
# use conservative values. Unknown symbols fall back to DEFAULT_HALF_SPREAD_BPS.
HALF_SPREAD_BPS = {
    "SPY": 0.5, "QQQ": 0.5, "IWM": 1.0,
    "AAPL": 1.0, "MSFT": 1.0, "NVDA": 1.0, "AMZN": 1.0, "TSLA": 1.5,
}
DEFAULT_HALF_SPREAD_BPS = 2.0


@dataclass(frozen=True)
class CostModel:
    commission_per_share: float = 0.0        # Alpaca: $0. IBKR Pro tiered ~ $0.0035
    min_commission: float = 0.0
    sec_fee_rate: float = 27.80e-6           # SEC Section 31 fee on SELL notional (rate changes yearly)
    taf_per_share: float = 0.000166          # FINRA TAF on SELL shares
    taf_max: float = 8.30
    slippage_bps: float = 1.0                # fixed slippage beyond the spread
    impact_coef_bps: float = 10.0            # extra bps * sqrt(order_qty / bar_volume)
    spread_multiplier: float = 1.0
    half_spread_bps: dict = field(default_factory=lambda: dict(HALF_SPREAD_BPS))

    def half_spread(self, symbol: str) -> float:
        return self.half_spread_bps.get(symbol, DEFAULT_HALF_SPREAD_BPS) * self.spread_multiplier

    def stressed(self) -> "CostModel":
        """2x spread, 3x slippage, plus a $0.005/share commission."""
        return replace(self, spread_multiplier=2.0, slippage_bps=3.0,
                       commission_per_share=0.005, min_commission=1.0)

    @staticmethod
    def zero() -> "CostModel":
        return CostModel(sec_fee_rate=0, taf_per_share=0, slippage_bps=0,
                         impact_coef_bps=0, spread_multiplier=0)


@dataclass(frozen=True)
class RiskConfig:
    starting_equity: float = 100_000.0
    max_gross_leverage: float = 1.0          # notional / equity cap (no margin by default)
    risk_per_trade: float = 0.005            # fraction of equity risked when a stop is given
    daily_loss_limit: float = 0.02           # flatten + stop for the day after -2% intraday
    kill_switch_drawdown: float = 0.10       # flatten + halt permanently after -10% from peak
    max_trades_per_day: int = 6
    allow_short: bool = True
    no_new_entries_last_bars: int = 2        # no fresh entries this close to the session end
