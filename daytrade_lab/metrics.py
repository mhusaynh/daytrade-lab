"""Performance metrics computed from an equity curve and the trade list."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def daily_returns(equity: pd.Series) -> pd.Series:
    eod = equity.groupby(equity.index.date).last()
    eod.index = pd.to_datetime(eod.index)
    return eod.pct_change().dropna()


def summarize(res, start_equity: float | None = None) -> dict:
    eq = res.equity
    start = start_equity or res.start_equity
    if eq.empty:
        return {}
    dr = daily_returns(pd.concat([pd.Series([start], index=[eq.index[0] - pd.Timedelta(days=1)]), eq]))
    n_days = len(dr)
    total = eq.iloc[-1] / start - 1
    ann = (1 + total) ** (252 / max(n_days, 1)) - 1 if total > -1 else -1.0
    sd = dr.std(ddof=1)
    sharpe = math.sqrt(252) * dr.mean() / sd if sd and sd > 0 else 0.0
    tstat = dr.mean() / (sd / math.sqrt(n_days)) if sd and sd > 0 else 0.0
    dd = (eq / eq.cummax().clip(lower=start) - 1).min()
    dd = min(dd, eq.iloc[0] / start - 1, 0.0)
    pnls = np.array([t.pnl for t in res.trades])
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    avg_eq = eq.mean()
    gross_pnl = eq.iloc[-1] - start + res.total_fees + res.total_spread_cost
    return {
        "strategy": res.strategy,
        "symbol": res.symbol,
        "days": n_days,
        "net_return": total,
        "gross_return": gross_pnl / start,
        "ann_return": ann,
        "sharpe": sharpe,
        "t_stat": tstat,
        "max_drawdown": dd,
        "trades": len(pnls),
        "win_rate": len(wins) / len(pnls) if len(pnls) else float("nan"),
        "avg_trade_bps": float(np.mean([t.pnl / (t.qty * t.entry_price) for t in res.trades]) * 1e4) if len(pnls) else float("nan"),
        "profit_factor": wins.sum() / -losses.sum() if len(losses) and losses.sum() < 0 else float("nan"),
        "turnover_per_day": res.traded_notional / avg_eq / max(n_days, 1),
        "exposure": res.exposure,
        "costs_paid": res.total_fees + res.total_spread_cost,
        "costs_pct": (res.total_fees + res.total_spread_cost) / start,
        "risk_events": len(res.risk_events),
    }
