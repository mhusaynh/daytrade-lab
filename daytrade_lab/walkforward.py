"""Walk-forward evaluation.

For each fold: pick parameters (and fit any model) on the TRAIN days only, then trade the
following TEST days with those frozen parameters. Test windows never overlap and are
stitched together into one out-of-sample (OOS) equity curve, starting each fold with
the previous fold's ending equity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CostModel, RiskConfig
from .engine import BacktestResult, run_backtest
from .metrics import summarize
from .strategies import BuyAndHold


@dataclass
class Fold:
    train_days: list
    test_days: list


def make_folds(df: pd.DataFrame, train: int, test: int, gap: int = 0) -> list[Fold]:
    """Rolling folds. `gap` trading days are left out between the end of training and the start
    of testing (purge/embargo), so no training label or feature window overlaps the test window."""
    days = sorted(set(df.index.date))
    folds, i = [], train + gap
    while i + test <= len(days) or (i < len(days) and len(days) - i >= max(5, test // 2)):
        folds.append(Fold(days[i - gap - train:i - gap], days[i:i + test]))
        i += test
    return folds


def _slice(df, days):
    return df[pd.Index(df.index.date).isin(set(days))]


def _score(res: BacktestResult) -> float:
    s = summarize(res)
    if not s or s["trades"] < 10:
        return -np.inf
    return s["sharpe"]


def walk_forward(df: pd.DataFrame, symbol: str, strat_cls, bar_minutes: int, train: int, test: int,
                 costs: CostModel | None = None, risk: RiskConfig | None = None, warmup_days: int = 10,
                 gap: int = 0):
    costs = costs or CostModel()
    risk = risk or RiskConfig()
    folds = make_folds(df, train, test, gap)
    equity = risk.starting_equity
    parts, fills, trades, events = [], [], [], []
    fees = spread = notional = 0.0
    exp_num = exp_den = 0
    chosen, is_scores = [], []
    for f in folds:
        tr = _slice(df, f.train_days)
        best, best_s = None, -np.inf
        for params in strat_cls.grid(bar_minutes):
            s = strat_cls(**params)
            s.fit(tr, bar_minutes)
            sc = _score(run_backtest(tr, symbol, s, bar_minutes, costs, risk))
            if sc > best_s or best is None:
                best, best_s = params, sc
        chosen.append(best)
        is_scores.append(best_s)
        s = strat_cls(**best)
        s.fit(tr, bar_minutes)
        all_days = sorted(set(df.index.date))
        k = all_days.index(f.test_days[0])
        te = _slice(df, all_days[max(0, k - warmup_days):k] + f.test_days)   # warm-up = days just before the test
        start_ts = _slice(df, f.test_days[:1]).index[0]
        r = run_backtest(te, symbol, s, bar_minutes, costs, risk, trade_start=start_ts, start_equity=equity)
        equity = r.equity.iloc[-1]
        parts.append(r.equity)
        fills += r.fills
        trades += r.trades
        events += r.risk_events
        fees += r.total_fees
        spread += r.total_spread_cost
        notional += r.traded_notional
        exp_num += r.exposure * len(r.equity)
        exp_den += len(r.equity)
    eq = pd.concat(parts)
    out = BacktestResult(strat_cls.name, symbol, eq, fills, trades, events, fees, spread, notional,
                         exp_num / max(exp_den, 1), risk.starting_equity,
                         extra={"chosen_params": chosen, "train_sharpe": is_scores,
                                "folds": [(str(f.test_days[0]), str(f.test_days[-1])) for f in folds]})
    return out


def oos_buy_hold(df: pd.DataFrame, symbol: str, bar_minutes: int, train: int, test: int,
                 costs: CostModel | None = None, risk: RiskConfig | None = None) -> BacktestResult:
    """Buy-and-hold over exactly the same OOS span the strategies traded."""
    folds = make_folds(df, train, test)
    days = [d for f in folds for d in f.test_days]
    from dataclasses import replace
    risk = replace(risk or RiskConfig(), daily_loss_limit=1.0, kill_switch_drawdown=1.0)  # pure baseline
    return run_backtest(_slice(df, days), symbol, BuyAndHold(), bar_minutes, costs, risk)


def in_sample_best(df, symbol, strat_cls, bar_minutes, costs=None, risk=None):
    """The (misleading) number most retail backtests report: best parameters chosen on ALL data."""
    best = None
    for params in strat_cls.grid(bar_minutes):
        s = strat_cls(**params)
        s.fit(df, bar_minutes)
        r = run_backtest(df, symbol, s, bar_minutes, costs, risk)
        sm = summarize(r)
        if sm and (best is None or sm["sharpe"] > best[1]["sharpe"]):
            best = (params, sm)
    return best
