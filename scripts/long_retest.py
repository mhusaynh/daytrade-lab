"""Long-history re-test of the intraday strategies on ~5 years of Alpaca IEX 5-minute bars.

Walk-forward: choose settings on 252 trading days (base costs), trade the next 63 days frozen,
roll forward. The SAME chosen settings are also evaluated under stressed costs.

    python scripts/long_retest.py          # ~40 min with 3 workers
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from daytrade_lab.config import CostModel, RiskConfig  # noqa: E402
from daytrade_lab.data import load_iex  # noqa: E402
from daytrade_lab.engine import run_backtest  # noqa: E402
from daytrade_lab.metrics import daily_returns, summarize  # noqa: E402
from daytrade_lab.strategies import ALL, IDEAS, BuyAndHold  # noqa: E402
from daytrade_lab.walkforward import _score, _slice, make_folds  # noqa: E402

UNIVERSE = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]
STRATS = {"orb": ALL["orb"], "orb_filtered": IDEAS["orb_filtered"], "momentum": ALL["momentum"]}
TRAIN, TEST, WARM = 252, 63, 10
OUT = ROOT / "reports" / "long"


def job(args):
    sym, name = args
    cls = STRATS[name]
    df = load_iex(sym)
    folds = make_folds(df, TRAIN, TEST)
    costs = {"base": CostModel(), "stressed": CostModel().stressed()}
    eq = {k: RiskConfig().starting_equity for k in costs}
    parts = {k: [] for k in costs}
    trades, chosen = [], []
    agg = {k: dict(fees=0.0, spread=0.0, notional=0.0, trades=0, wins=0) for k in costs}
    for f in folds:
        tr = _slice(df, f.train_days)
        best, best_s = None, -np.inf
        for p in cls.grid(5):
            s = cls(**p)
            sc = _score(run_backtest(tr, sym, s, 5, costs["base"]))
            if best is None or sc > best_s:
                best, best_s = p, sc
        chosen.append(dict(test_start=str(f.test_days[0]), params=best, train_sharpe=best_s))
        te = _slice(df, f.train_days[-WARM:] + f.test_days)
        start = _slice(df, f.test_days[:1]).index[0]
        for k, c in costs.items():
            r = run_backtest(te, sym, cls(**best), 5, c, trade_start=start, start_equity=eq[k])
            eq[k] = r.equity.iloc[-1]
            parts[k].append(r.equity)
            a = agg[k]
            a["fees"] += r.total_fees
            a["spread"] += r.total_spread_cost
            a["notional"] += r.traded_notional
            a["trades"] += len(r.trades)
            a["wins"] += sum(t.pnl > 0 for t in r.trades)
            if k == "base":
                trades += [dict(symbol=sym, strategy=name, side=t.side, entry_ts=str(t.entry_ts), exit_ts=str(t.exit_ts),
                                qty=t.qty, entry=t.entry_price, exit=t.exit_price, pnl=t.pnl, costs=t.costs) for t in r.trades]
    curves = {k: pd.concat(v) for k, v in parts.items()}
    return sym, name, curves, agg, trades, chosen


def bh_job(sym):
    df = load_iex(sym)
    days = [d for f in make_folds(df, TRAIN, TEST) for d in f.test_days]
    risk = replace(RiskConfig(), daily_loss_limit=1.0, kill_switch_drawdown=1.0)
    r = run_backtest(_slice(df, days), sym, BuyAndHold(), 5, CostModel(), risk)
    return sym, r.equity


def stats_from_daily(dr: pd.Series) -> dict:
    eq = (1 + dr).cumprod()
    yrs = len(dr) / 252
    sd = dr.std()
    return dict(days=len(dr), cagr=eq.iloc[-1] ** (1 / yrs) - 1, total=eq.iloc[-1] - 1,
                sharpe=np.sqrt(252) * dr.mean() / sd if sd > 0 else 0.0,
                t_stat=dr.mean() / (sd / np.sqrt(len(dr))) if sd > 0 else 0.0,
                max_dd=(eq / eq.cummax() - 1).min())


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, n) for n in STRATS for s in UNIVERSE]
    res, all_trades, all_chosen = {}, [], []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        bh = dict(ex.map(bh_job, UNIVERSE))
        for sym, name, curves, agg, trades, chosen in ex.map(job, jobs):
            print(f"done {sym} {name} ({time.time() - t0:.0f}s)", flush=True)
            res[(sym, name)] = (curves, agg)
            all_trades += trades
            all_chosen += [dict(symbol=sym, strategy=name, **c) for c in chosen]
    pd.DataFrame(all_trades).to_csv(OUT / "trades.csv", index=False)
    pd.DataFrame(all_chosen).assign(params=lambda d: d.params.map(json.dumps)).to_csv(OUT / "chosen_params.csv", index=False)

    rows, port, yearly = [], [], []
    bh_dr = {s: daily_returns(bh[s]) for s in UNIVERSE}
    for s in UNIVERSE:
        rows.append(dict(symbol=s, strategy="buy_hold", costs="base", **stats_from_daily(bh_dr[s])))
    for (sym, name), (curves, agg) in res.items():
        for k, eq in curves.items():
            a = agg[k]
            dr = daily_returns(pd.concat([pd.Series([RiskConfig().starting_equity], index=[eq.index[0] - pd.Timedelta(days=1)]), eq]))
            rows.append(dict(symbol=sym, strategy=name, costs=k, **stats_from_daily(dr), trades=a["trades"],
                             win_rate=a["wins"] / max(a["trades"], 1),
                             costs_pct=(a["fees"] + a["spread"]) / RiskConfig().starting_equity,
                             gross_total=(eq.iloc[-1] + a["fees"] + a["spread"]) / RiskConfig().starting_equity - 1))
            eq.rename("equity").to_csv(OUT / f"{sym}_{name}_{k}.csv")
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary.csv", index=False)

    for name in ["buy_hold"] + list(STRATS):
        for k in (["base"] if name == "buy_hold" else ["base", "stressed"]):
            if name == "buy_hold":
                drs = [bh_dr[s] for s in UNIVERSE]
            else:
                drs = []
                for s in UNIVERSE:
                    eq = res[(s, name)][0][k]
                    drs.append(daily_returns(pd.concat([pd.Series([RiskConfig().starting_equity],
                                                                   index=[eq.index[0] - pd.Timedelta(days=1)]), eq])))
            dr = pd.concat(drs, axis=1).fillna(0).mean(axis=1)
            port.append(dict(strategy=name, costs=k, **stats_from_daily(dr)))
            (1 + dr).cumprod().rename("growth_of_1").to_csv(OUT / f"portfolio_{name}_{k}.csv")
            for y, g in dr.groupby(dr.index.year):
                yearly.append(dict(strategy=name, costs=k, year=y, ret=(1 + g).prod() - 1))
    pd.DataFrame(port).to_csv(OUT / "portfolio.csv", index=False)
    pd.DataFrame(yearly).pivot_table(index=["strategy", "costs"], columns="year", values="ret").to_csv(OUT / "yearly.csv")
    pd.set_option("display.width", 200)
    print(pd.DataFrame(port).round(4).to_string(index=False))
    print(pd.DataFrame(yearly).pivot_table(index=["strategy", "costs"], columns="year", values="ret").round(4).to_string())
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
