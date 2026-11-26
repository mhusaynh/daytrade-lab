"""Simulate trades through the paper-trading pipeline (LocalSimBroker, same code the live bot uses).

For each symbol x strategy: pick parameters on the TRAIN days only, then replay the following
TEST days bar by bar. Every run is logged to state/paper.db, so it appears in the dashboard.

    python scripts/simulate.py                      # SPY QQQ NVDA, last 30 days of 5m bars
    python scripts/simulate.py --symbols SPY TSLA --test-days 20
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from daytrade_lab.config import CostModel, RiskConfig  # noqa: E402
from daytrade_lab.data import drop_incomplete_days, load  # noqa: E402
from daytrade_lab.engine import run_backtest  # noqa: E402
from daytrade_lab.live.brokers import LocalSimBroker  # noqa: E402
from daytrade_lab.live.runner import PaperRunner  # noqa: E402
from daytrade_lab.strategies import ALL  # noqa: E402
from daytrade_lab.walkforward import _score  # noqa: E402


def days_slice(df, days):
    return df[pd.Index(df.index.date).isin(set(days))]


def round_trips(orders: pd.DataFrame):
    """Pair fills into round-trip trades -> list of net P&L ($, incl. spread/slippage/fees)."""
    pos, cash, pnls = 0, 0.0, []
    for o in orders.itertuples():
        cash -= o.qty * o.price + o.fees
        pos += o.qty
        if pos == 0:
            pnls.append(cash)
            cash = 0.0
    return pnls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=["SPY", "QQQ", "NVDA"])
    ap.add_argument("--strategies", nargs="*", default=["orb", "vwap_mr", "momentum", "ml_gbm"])
    ap.add_argument("--test-days", type=int, default=30)
    a = ap.parse_args()

    rows = []
    for sym in a.symbols:
        df = drop_incomplete_days(load(sym, "5m"), "5m")
        days = sorted(set(df.index.date))
        train, test = days[:-a.test_days], days[-a.test_days:]
        tr, te = days_slice(df, train), days_slice(df, test)
        bh = (te["close"].iloc[-1] / te["open"].iloc[0]) - 1
        for name in a.strategies:
            cls = ALL[name]
            best, best_s = None, -np.inf
            for params in cls.grid(5):                     # choose settings on TRAIN days only
                s = cls(**params)
                s.fit(tr, 5)
                sc = _score(run_backtest(tr, sym, s, 5))
                if best is None or sc > best_s:
                    best, best_s = params, sc
            strat = cls(**best)
            strat.fit(tr, 5)
            broker = LocalSimBroker(costs=CostModel())
            r = PaperRunner(sym, strat, "5m", broker, mode="simulation", risk=RiskConfig())
            # Fast path for the ML model: precomputed causal predictions (tests prove identical decisions)
            strat.prepare(pd.concat([tr.iloc[-200:], te]))
            r.warmup(tr.iloc[-200:])
            r.replay(te)
            con = r.log.c
            orders = pd.read_sql("select * from orders where run_id=? and status='filled'", con, params=(r.rid,))
            eq = pd.read_sql("select ts, equity from bars where run_id=?", con, params=(r.rid,))
            eq["ts"] = pd.to_datetime(eq.ts, utc=True)
            eod = eq.groupby(eq.ts.dt.tz_convert("America/New_York").dt.date).equity.last()
            dr = eod.pct_change().dropna()
            pnls = round_trips(orders)
            final = broker.equity()
            rows.append(dict(
                symbol=sym, strategy=name, run=r.rid, trades=len(pnls),
                win_rate=np.mean([p > 0 for p in pnls]) if pnls else np.nan,
                avg_win=np.mean([p for p in pnls if p > 0]) if any(p > 0 for p in pnls) else 0.0,
                avg_loss=np.mean([p for p in pnls if p <= 0]) if any(p <= 0 for p in pnls) else 0.0,
                best=max(pnls) if pnls else 0.0, worst=min(pnls) if pnls else 0.0,
                net_pnl=final - 100_000, net_return=final / 100_000 - 1,
                fees=float(orders.fees.sum()),
                sharpe=np.sqrt(252) * dr.mean() / dr.std() if dr.std() > 0 else 0.0,
                max_dd=float((eq.equity / eq.equity.cummax() - 1).min()),
                buy_hold=bh, params=best))
            print(f"{sym:5s} {name:9s} run #{r.rid}: {len(pnls):3d} trades, net {final - 100_000:+9,.0f} "
                  f"({final / 1e5 - 1:+.2%})  vs buy&hold {bh:+.2%}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports" / "simulation.csv", index=False)
    print(f"\nTest window: {test[0]} -> {test[-1]} ({len(test)} trading days); settings chosen on {train[0]} -> {train[-1]}")


if __name__ == "__main__":
    main()
