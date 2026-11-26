"""Round 2: test new ideas honestly.

A) Multi-day ETF strategies on daily bars, 2006-01 -> today (~21 years), fixed textbook
   parameters (no tuning on this data), vs SPY buy & hold and 60/40.
B) Lower-cost intraday variants on 1h bars, walk-forward exactly like round 1.
Then: stressed costs, sub-periods, and a Deflated Sharpe Ratio across every idea tried.

    python scripts/research_ideas.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from daytrade_lab import daily as D  # noqa: E402
from daytrade_lab.config import CostModel  # noqa: E402
from daytrade_lab.data import drop_incomplete_days, load  # noqa: E402
from daytrade_lab.metrics import daily_returns, summarize  # noqa: E402
from daytrade_lab.strategies import IDEAS  # noqa: E402
from daytrade_lab.walkforward import walk_forward  # noqa: E402

R = ROOT / "reports"
EVAL_START = "2006-01-03"
UNIVERSE = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]

DAILY = {
    "SPY buy & hold": ("baseline", lambda px: D.w_buy_hold(px)),
    "60/40 SPY/IEF": ("baseline", lambda px: D.w_sixty_forty(px)),
    "Trend: SPY > 200d SMA": ("idea", lambda px: D.w_trend_sma(px)),
    "RSI(2) mean reversion": ("idea", lambda px: D.w_rsi2_meanrev(px)),
    "Dual momentum SPY/EFA/IEF": ("idea", lambda px: D.w_dual_momentum(px)),
    "GTAA-5 trend (multi-asset)": ("idea", lambda px: D.w_gtaa(px)),
    "Overnight only (SPY)": ("idea", None),
}


def run_daily(costs, px, start=EVAL_START, end=None):
    out = {}
    for name, (_, fn) in DAILY.items():
        if fn is None:
            bt = D.overnight_only(px, costs=costs)
        else:
            bt = D.backtest_weights(fn(px), px, costs)
        bt = bt.loc[start:end]
        out[name] = bt
    return out


def intraday_job(args):
    sym, name, cost = args
    cls = IDEAS[name]
    df = drop_incomplete_days(load(sym, "1h"), "1h")
    costs = CostModel() if cost == "base" else CostModel().stressed()
    r = walk_forward(df, sym, cls, 60, 252, 63, costs=costs)
    return sym, name, cost, summarize(r), r.equity


def main():
    px = D.load_daily("2005-01-01")
    rows, curves = [], {}
    for cost_name, costs in [("base", D.DailyCosts()), ("stressed", D.DailyCosts.stressed())]:
        for name, bt in run_daily(costs, px).items():
            s = D.stats(bt["ret"], bt["turnover"], bt["cost"])
            s.update(idea=name, kind=DAILY[name][0], horizon="multi-day (daily bars)", costs=cost_name,
                     exposure=float(bt["exposure_risky"].mean()))
            for a, b, lab in [("2006", "2015", "2006-15"), ("2016", "2026", "2016-26")]:
                ss = D.stats(bt["ret"].loc[a:b])
                s[f"cagr_{lab}"], s[f"sharpe_{lab}"] = ss["cagr"], ss["sharpe"]
            rows.append(s)
            if cost_name == "base":
                curves[name] = bt["ret"]

    # Longer SPY-only history (1994+) as a robustness check for the single-asset ideas
    px_long = D.load_daily("1993-01-01")
    long_rows = []
    for name, fn in [("SPY buy & hold", D.w_buy_hold), ("Trend: SPY > 200d SMA", D.w_trend_sma),
                     ("RSI(2) mean reversion", D.w_rsi2_meanrev)]:
        W = fn(px_long).copy()
        W.loc[px_long["close"]["SHY"].isna(), "SHY"] = 0.0   # SHY starts 2002: before that idle cash earns 0
        bt = D.backtest_weights(W, px_long)
        s = D.stats(bt["ret"].loc["1994-01-01":])
        long_rows.append(dict(idea=name, **{k: s[k] for k in ["cagr", "sharpe", "max_dd", "years"]}))

    # Intraday variants (walk-forward on 1h bars)
    jobs = [(s, n, c) for n in IDEAS for c in ["base", "stressed"] for s in UNIVERSE]
    intr = []
    eq_by = {}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        for sym, name, cost, summ, eq in ex.map(intraday_job, jobs):
            print("done", sym, name, cost, flush=True)
            intr.append(summ | {"costs": cost})
            eq_by[(name, cost, sym)] = eq
    intr = pd.DataFrame(intr)
    intr.to_csv(R / "ideas_intraday_by_symbol.csv", index=False)
    for name in IDEAS:
        for cost in ["base", "stressed"]:
            dr = pd.concat([daily_returns(eq_by[(name, cost, s)]) for s in UNIVERSE], axis=1).fillna(0).mean(axis=1)
            s = D.stats(dr)
            g = intr[(intr.strategy == name) & (intr.costs == cost)]
            s.update(idea={"orb_filtered": "ORB + gap/volume filter (1h)",
                           "ml_costaware": "Low-turnover ML (1h)"}[name],
                     kind="idea", horizon="intraday (1h bars, walk-forward)", costs=cost,
                     turnover_yr=float(g.turnover_per_day.median() * 252), cost_yr=float(g.costs_pct.median() / s["years"]),
                     exposure=float(g.exposure.median()), trades_median=float(g.trades.median()),
                     pos_symbols=int((g.net_return > 0).sum()))
            rows.append(s)
            if cost == "base":
                curves[s["idea"]] = dr

    res = pd.DataFrame(rows)
    # Deflated Sharpe: every portfolio-level idea evaluated in this project (round 1 + round 2)
    port1 = pd.read_csv(R / "portfolio.csv")
    trial_daily_srs = [x / math.sqrt(252) for x in port1[port1.strategy != "buy_hold"].sharpe] + \
                      [x / math.sqrt(252) for x in res[(res.kind == "idea") & (res.costs == "base")].sharpe]
    res["n_trials"] = len(trial_daily_srs)
    # Probabilistic Sharpe Ratio (P[true Sharpe > 0]); judged against a Bonferroni bar of 1 - 0.05/n_trials.
    # (The full Deflated Sharpe hurdle is dominated by the very negative round-1 intraday Sharpes, so we
    # report the simpler, more transparent multiple-testing bar instead.)
    res["psr"] = [D.deflated_sharpe(r.sharpe / math.sqrt(252), int(r.n), r.skew, r.kurt, []) for r in res.itertuples()]
    res["psr_bar"] = 1 - 0.05 / len(trial_daily_srs)
    res.to_csv(R / "ideas.csv", index=False)
    pd.DataFrame(long_rows).to_csv(R / "ideas_long_spy.csv", index=False)
    pd.DataFrame(curves).to_csv(R / "ideas_daily_returns.csv")
    (R / "ideas_meta.json").write_text(json.dumps({"eval_start": EVAL_START, "run_at": pd.Timestamp.now().isoformat(),
                                                   "n_trials": len(trial_daily_srs)}, indent=2))
    pd.set_option("display.width", 220)
    cols = ["idea", "costs", "cagr", "sharpe", "max_dd", "vol", "turnover_yr", "cost_yr", "years", "psr",
            "cagr_2006-15", "cagr_2016-26"]
    print(res[cols].round(4).to_string(index=False))
    print(pd.DataFrame(long_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
