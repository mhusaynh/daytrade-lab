"""Event-driven backtest loop.

Timeline for every bar t (no look-ahead):
  1. Orders decided at the close of bar t-1 fill at the OPEN of bar t (+ spread/slippage/fees).
  2. Bar t closes -> portfolio is marked to market at its close.
  3. The Trader (strategy + risk) sees bar t and decides a new desired position.
  4. That order is queued for the open of bar t+1.
The strategy never sees bar t+1 before deciding, and fills never use a price the
strategy could not have traded at.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from .config import CostModel, RiskConfig
from .core import Strategy, iter_bars
from .execution import simulate_fill
from .portfolio import Portfolio
from .risk import Trader


@dataclass
class BacktestResult:
    strategy: str
    symbol: str
    equity: pd.Series                       # equity at each bar close
    fills: list
    trades: list
    risk_events: list
    total_fees: float
    total_spread_cost: float
    traded_notional: float
    exposure: float                         # fraction of bars with a position
    start_equity: float
    extra: dict = field(default_factory=dict)


def run_backtest(df: pd.DataFrame, symbol: str, strategy: Strategy, bar_minutes: int,
                 costs: Optional[CostModel] = None, risk: Optional[RiskConfig] = None,
                 trade_start: Optional[pd.Timestamp] = None, start_equity: Optional[float] = None) -> BacktestResult:
    """Run `strategy` over `df`. Bars before `trade_start` are fed to the strategy for
    warm-up only (no orders); equity is recorded from `trade_start` onwards."""
    costs = costs or CostModel()
    risk = risk or RiskConfig()
    if start_equity is not None:
        from dataclasses import replace
        risk = replace(risk, starting_equity=start_equity)
    strategy.bar_minutes = bar_minutes
    strategy.reset()
    strategy.prepare(df)
    trader = Trader(strategy, risk)
    pf = Portfolio(risk.starting_equity)

    pending: Optional[tuple[int, float, str]] = None   # (delta qty, decision-bar volume, reason)
    eq_ts, eq_val = [], []
    in_mkt = 0
    n = 0
    for bar in iter_bars(df, symbol, bar_minutes):
        # 1) fill yesterday's/last bar's decision at this bar's open
        if pending is not None:
            dq, vol, reason = pending
            pf.apply(simulate_fill(bar.ts, symbol, dq, bar.open, vol, costs, reason))
            pending = None
        trading = trade_start is None or bar.ts >= trade_start
        # 2) mark to market at the close
        equity = pf.equity(bar.close)
        # 3) decide
        desired = trader.on_bar(bar, pf.qty, equity, trading_enabled=trading)
        if desired is not None and desired != pf.qty:
            reason = "risk" if trader.risk.blocked else ("eod" if bar.bars_left <= 1 and desired == 0 else "signal")
            if bar.bars_left == 0 and strategy.intraday:
                # Session is ending and the next open is tomorrow: assume a market-on-close
                # order (decision depends only on the clock, not on this bar's close).
                pf.apply(simulate_fill(bar.ts, symbol, desired - pf.qty, bar.close, bar.volume, costs, "moc"))
                equity = pf.equity(bar.close)
            else:
                pending = (desired - pf.qty, bar.volume, reason)
        if trading:
            eq_ts.append(bar.ts)
            eq_val.append(equity)
            n += 1
            in_mkt += pf.qty != 0
    # close any open position at the last close so results are fully realised
    if pf.qty != 0 and eq_ts:
        last = df.iloc[-1]
        pf.apply(simulate_fill(df.index[-1], symbol, -pf.qty, float(last["close"]), float(last["volume"]), costs, "end"))
        eq_val[-1] = pf.equity(float(last["close"]))
    return BacktestResult(strategy.label(), symbol, pd.Series(eq_val, index=pd.DatetimeIndex(eq_ts), dtype=float),
                          pf.fills, pf.trades, trader.risk.events, pf.total_fees, pf.total_spread_cost,
                          pf.traded_notional, in_mkt / max(n, 1), risk.starting_equity)
