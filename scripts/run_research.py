"""Full research run: walk-forward OOS evaluation of every strategy on every symbol,
under base and stressed costs, vs buy-and-hold over the same days.

    python scripts/run_research.py            # writes reports/*.csv, reports/results.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid thread oversubscription (sklearn/BLAS)

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from daytrade_lab.config import CostModel, RiskConfig  # noqa: E402
from daytrade_lab.data import BAR_MINUTES, drop_incomplete_days, load  # noqa: E402
from daytrade_lab.metrics import daily_returns, summarize  # noqa: E402
from daytrade_lab.strategies import ALL  # noqa: E402
from daytrade_lab.walkforward import in_sample_best, oos_buy_hold, walk_forward  # noqa: E402

UNIVERSE = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]
SETUPS = {"1h": dict(train=252, test=63), "5m": dict(train=30, test=10)}
REPORTS = ROOT / "reports"


def run_one(args):
    symbol, interval, cost_name = args
    costs = CostModel() if cost_name == "base" else CostModel().stressed()
    bm = BAR_MINUTES[interval]
    df = drop_incomplete_days(load(symbol, interval), interval)
    tt = SETUPS[interval]
    rows, curves, trades, insample = [], {}, [], []
    bh = oos_buy_hold(df, symbol, bm, **tt, costs=costs)
    rows.append(summarize(bh) | {"interval": interval, "costs": cost_name, "params": "-"})
    curves["buy_hold"] = bh.equity
    for name, cls in ALL.items():
        r = walk_forward(df, symbol, cls, bm, **tt, costs=costs)
        s = summarize(r)
        from collections import Counter
        common = Counter(json.dumps(p, sort_keys=True) for p in r.extra["chosen_params"]).most_common(1)[0][0]
        rows.append(s | {"interval": interval, "costs": cost_name, "params": common,
                         "mean_train_sharpe": float(np.mean([x for x in r.extra["train_sharpe"] if np.isfinite(x)] or [np.nan]))})
        curves[name] = r.equity
        if cost_name == "base":
            trades += [dict(symbol=symbol, interval=interval, strategy=name, side=t.side, qty=t.qty,
                            entry_ts=str(t.entry_ts), exit_ts=str(t.exit_ts), entry_price=t.entry_price,
                            exit_price=t.exit_price, pnl=t.pnl, costs=t.costs, reason=t.reason) for t in r.trades]
            best = in_sample_best(df, symbol, cls, bm, costs=costs)
            if best:
                insample.append(dict(symbol=symbol, interval=interval, strategy=name, params=json.dumps(best[0]),
                                     is_sharpe=best[1]["sharpe"], is_net_return=best[1]["net_return"], is_days=best[1]["days"]))
    return symbol, interval, cost_name, rows, curves, trades, insample


def main():
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "equity").mkdir(exist_ok=True)
    jobs = [(s, iv, c) for iv in SETUPS for c in ["base", "stressed"] for s in UNIVERSE]
    all_rows, all_trades, all_is = [], [], []
    curves_base = {}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        for symbol, iv, c, rows, curves, trades, insample in ex.map(run_one, jobs):
            print(f"done {symbol} {iv} {c}  ({time.time() - t0:.0f}s)", flush=True)
            all_rows += rows
            all_trades += trades
            all_is += insample
            if c == "base":
                for k, eq in curves.items():
                    curves_base[(iv, symbol, k)] = eq
                    eq.rename("equity").to_csv(REPORTS / "equity" / f"{iv}_{symbol}_{k}.csv")

    summary = pd.DataFrame(all_rows)
    summary.to_csv(REPORTS / "summary.csv", index=False)
    pd.DataFrame(all_trades).to_csv(REPORTS / "trades.csv", index=False)
    pd.DataFrame(all_is).to_csv(REPORTS / "in_sample_best.csv", index=False)

    # Equal-weight portfolio across symbols (average of daily returns), base costs.
    port = []
    for iv in SETUPS:
        for k in ["buy_hold"] + list(ALL):
            dr = pd.concat([daily_returns(curves_base[(iv, s, k)]) for s in UNIVERSE], axis=1).fillna(0).mean(axis=1)
            eq = (1 + dr).cumprod()
            dd = (eq / eq.cummax() - 1).min()
            sd = dr.std()
            port.append(dict(interval=iv, strategy=k, days=len(dr), net_return=eq.iloc[-1] - 1,
                             sharpe=np.sqrt(252) * dr.mean() / sd if sd > 0 else 0.0,
                             t_stat=dr.mean() / (sd / np.sqrt(len(dr))) if sd > 0 else 0.0, max_drawdown=dd))
            eq.rename("growth_of_1").to_csv(REPORTS / "equity" / f"portfolio_{iv}_{k}.csv")
    pd.DataFrame(port).to_csv(REPORTS / "portfolio.csv", index=False)
    meta = dict(run_at=pd.Timestamp.now(tz="America/New_York").isoformat(), universe=UNIVERSE, setups=SETUPS,
                seconds=round(time.time() - t0), risk=RiskConfig().__dict__,
                costs_base=CostModel().__dict__, costs_stressed=CostModel().stressed().__dict__)
    (REPORTS / "results.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
