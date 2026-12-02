"""Round 4: turnover as a design constraint, purged ML, and an edge-survival audit.

A) Multi-day strategies with a minimum holding period (daily bars, 7 ETFs):
   Donchian breakout (min hold 5d) and a pooled ML model (5-day horizon, min hold 1/5/20d),
   the ML trained walk-forward WITH a purge/embargo gap (12d) and WITHOUT (0d) for comparison.
B) Intraday ML (1h bars, 8 symbols): walk-forward with and without a 5-day gap.
C) Edge survival for every strategy tested in rounds 1-4: gross edge, costs, net at 1x and 2x
   costs, and the break-even cost multiple (gross P&L / cost P&L, same trades, costs scaled).

    python scripts/round4.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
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
from daytrade_lab.strategies import ALL  # noqa: E402
from daytrade_lab.walkforward import walk_forward  # noqa: E402

R = ROOT / "reports"
OUT = R / "round4"
UNIVERSE = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]


def ew_buy_hold(px, assets=D.ASSETS7):
    W = pd.DataFrame(0.0, index=px["close"].index, columns=list(assets) + [D.CASH])
    for a in assets:
        W[a] = px["close"][a].notna().astype(float) / len(assets)
    W[D.CASH] = 1 - W[list(assets)].sum(axis=1)
    return W


def edge_row(name, group, years, gross_total, cost_total, net_total=None):
    """Simple (non-compounded) per-year figures; costs scale linearly with the same trades."""
    g, c = gross_total / years, cost_total / years
    row = dict(strategy=name, group=group, years=round(years, 1), gross_yr=g, cost_yr=c,
               net_1x_yr=g - c, net_2x_yr=g - 2 * c,
               breakeven_cost_x=(g / c if c > 1e-9 and g > 0 else (np.inf if c <= 1e-9 and g > 0 else 0.0)),
               survives_2x=bool(g - 2 * c > 0))
    row["edge_kept_at_2x"] = (g - 2 * c) / g if g > 0 else np.nan
    return row


def intraday_ml_job(args):
    sym, gap = args
    df = drop_incomplete_days(load(sym, "1h"), "1h")
    r = walk_forward(df, sym, ALL["ml_gbm"], 60, 252, 63, gap=gap)
    s = summarize(r)
    return sym, gap, s, r.equity


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    px = D.load_daily("2005-01-01")
    base, x2 = D.DailyCosts(), D.DailyCosts(spread_mult=2.0, slippage_bps=2.0, sec_fee_bps=0.56)  # exactly 2x costs

    # ---------- A) multi-day strategies with a minimum hold ----------
    strategies = {"EW buy & hold (7 ETFs)": ew_buy_hold(px), "SPY buy & hold": D.w_buy_hold(px),
                  "Donchian 20/10, min hold 5d": D.w_donchian(px)}
    ml_info = {}
    for label, kw in {"ML daily, purged (gap 12d), min hold 5d": dict(gap=12, min_hold=5),
                      "ML daily, NO gap (leaky), min hold 5d": dict(gap=0, min_hold=5),
                      "ML daily, purged, min hold 1d": dict(gap=12, min_hold=1),
                      "ML daily, purged, min hold 20d": dict(gap=12, min_hold=20)}.items():
        W, P, first = D.w_ml_daily(px, return_info=True, **kw)
        strategies[label] = W
        ml_info[label] = first
        print(f"built {label} ({time.time() - t0:.0f}s)", flush=True)
    start = max(ml_info.values())          # compare everything on the same out-of-sample span
    rows, curves, edges = [], {}, []
    for name, W in strategies.items():
        for cname, c in [("base", base), ("2x", x2)]:
            bt = D.backtest_weights(W, px, c).loc[start:]
            s = D.stats(bt["ret"], bt["turnover"], bt["cost"])
            s.update(strategy=name, costs=cname, exposure=float(bt["exposure_risky"].mean()),
                     trades_yr=float((bt["turnover"] > 0).sum() / s["years"]))
            rows.append(s)
            if cname == "base":
                curves[name] = bt["ret"]
                gross = (bt["ret"] + bt["cost"]).sum()          # simple sums -> linear cost scaling
                edges.append(edge_row(name, "R4 multi-day (daily, 7 ETFs)", s["years"], gross, bt["cost"].sum()))
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "multiday.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "multiday_returns.csv")
    print(f"A done ({time.time() - t0:.0f}s); OOS from {start.date()}", flush=True)

    # ---------- B) intraday ML: gap vs no gap ----------
    jobs = [(s, g) for g in (0, 5) for s in UNIVERSE]
    b_rows, b_eq = [], {}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        for sym, gap, s, eq in ex.map(intraday_ml_job, jobs):
            b_rows.append(s | {"gap_days": gap})
            b_eq[(gap, sym)] = eq
            print(f"ml 1h {sym} gap={gap}: net {s['net_return']:+.1%} ({time.time() - t0:.0f}s)", flush=True)
    b = pd.DataFrame(b_rows)
    b.to_csv(OUT / "intraday_ml_gap.csv", index=False)
    b_port = []
    for gap in (0, 5):
        dr = pd.concat([daily_returns(b_eq[(gap, s)]) for s in UNIVERSE], axis=1).fillna(0).mean(axis=1)
        st = D.stats(dr)
        b_port.append(dict(gap_days=gap, cagr=st["cagr"], sharpe=st["sharpe"], max_dd=st["max_dd"], days=len(dr),
                           median_trades=b[b.gap_days == gap].trades.median()))
    pd.DataFrame(b_port).to_csv(OUT / "intraday_ml_gap_portfolio.csv", index=False)

    # ---------- C) edge survival across rounds ----------
    # Round 1, 1h bars (471 OOS days): equal-weight average across symbols
    s1 = pd.read_csv(R / "summary.csv")
    s1 = s1[(s1.interval == "1h") & (s1.costs == "base") & (s1.strategy != "buy_hold")]
    for k, g in s1.groupby("strategy"):
        yrs = g.days.median() / 252
        edges.append(edge_row(f"{k} (1h)", "R1 intraday (1h, 8 symbols)", yrs, g.gross_return.mean(), g.costs_pct.mean()))
    # Round 2 intraday variants (1h)
    s2 = pd.read_csv(R / "ideas_intraday_by_symbol.csv")
    s2 = s2[s2.costs == "base"]
    for k, g in s2.groupby("strategy"):
        yrs = g.days.median() / 252
        edges.append(edge_row(f"{k} (1h)", "R2 intraday (1h, 8 symbols)", yrs, g.gross_return.mean(), g.costs_pct.mean()))
    # Round 2 multi-day ideas (daily, 2006-2026)
    sys.path.insert(0, str(ROOT / "scripts"))
    import research_ideas as RI
    for name, bt in RI.run_daily(base, px).items():
        if "buy & hold" in name or "60/40" in name:
            continue
        yrs = len(bt) / 252
        edges.append(edge_row(name, "R2 multi-day (daily)", yrs, (bt["ret"] + bt["cost"]).sum(), bt["cost"].sum()))
    # Round 3 (5m bars, ~4.8 years)
    s3 = pd.read_csv(R / "long" / "summary.csv")
    s3 = s3[(s3.costs == "base") & (s3.strategy != "buy_hold")]
    for k, g in s3.groupby("strategy"):
        yrs = g.days.median() / 252
        edges.append(edge_row(f"{k} (5m)", "R3 intraday (5m, 8 symbols)", yrs, g.gross_total.mean(), g.costs_pct.mean()))
    # Round 4 intraday ML with gap
    for gap in (0, 5):
        g = b[b.gap_days == gap]
        yrs = g.days.median() / 252
        edges.append(edge_row(f"ml_gbm (1h), gap {gap}d", "R4 intraday ML (1h)", yrs, g.gross_return.mean(), g.costs_pct.mean()))
    e = pd.DataFrame(edges)
    e.to_csv(OUT / "edge_survival.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({"oos_start_multiday": str(start.date()), "run_at": pd.Timestamp.now().isoformat(),
                                               "seconds": round(time.time() - t0)}, indent=2))
    pd.set_option("display.width", 240)
    print(a[["strategy", "costs", "cagr", "sharpe", "max_dd", "turnover_yr", "cost_yr", "trades_yr", "exposure"]].round(4).to_string(index=False))
    print(pd.DataFrame(b_port).round(4).to_string(index=False))
    print(e.round(4).to_string(index=False))
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__" and "--alpha" not in sys.argv:
    main()
    sys.path.insert(0, str(ROOT / "scripts"))


def add_alpha():
    """Market-adjusted edge: regress each multi-day strategy's daily excess returns on its benchmark's
    (EW 7-ETF buy & hold for round-4 strategies, SPY for round-2 SPY ideas, EW for multi-asset ones)
    and report the annualised intercept (alpha) gross and net, with its t-stat."""
    import research_ideas as RI
    px = D.load_daily("2005-01-01")
    meta = json.loads((OUT / "meta.json").read_text())
    start = meta["oos_start_multiday"]
    bench = {"EW": D.backtest_weights(ew_buy_hold(px), px, D.DailyCosts())["ret"],
             "SPY": D.backtest_weights(D.w_buy_hold(px), px, D.DailyCosts())["ret"]}
    rows = []
    cands = {}
    for name, W in {"Donchian 20/10, min hold 5d": D.w_donchian(px),
                    "ML daily, purged (gap 12d), min hold 5d": D.w_ml_daily(px, gap=12, min_hold=5),
                    "ML daily, NO gap (leaky), min hold 5d": D.w_ml_daily(px, gap=0, min_hold=5),
                    "ML daily, purged, min hold 1d": D.w_ml_daily(px, gap=12, min_hold=1),
                    "ML daily, purged, min hold 20d": D.w_ml_daily(px, gap=12, min_hold=20)}.items():
        cands[name] = (D.backtest_weights(W, px, D.DailyCosts()).loc[start:], "EW", start)
    for name, bt in RI.run_daily(D.DailyCosts(), px).items():
        if "buy & hold" in name or "60/40" in name:
            continue
        b = "EW" if ("GTAA" in name or "Dual" in name) else "SPY"
        cands[name] = (bt, b, RI.EVAL_START)
    # Excess returns over cash (SHY), so the yield on idle money doesn't show up as "alpha".
    rf = (px["close"][D.CASH] / px["close"][D.CASH].shift(1) - 1).fillna(0.0)
    for name, (bt, b, st) in cands.items():
        r_f = rf.reindex(bt.index).fillna(0.0)
        y_net = bt["ret"] - r_f
        y_gross = bt["ret"] + bt["cost"] - r_f
        x = bench[b].reindex(y_net.index).fillna(0.0) - r_f
        out = dict(strategy=name, benchmark="EW 7 ETFs" if b == "EW" else "SPY", start=str(st))
        for lab, y in [("gross", y_gross), ("net", y_net)]:
            X = np.column_stack([np.ones(len(x)), x.values])
            coef, *_ = np.linalg.lstsq(X, y.values, rcond=None)
            resid = y.values - X @ coef
            se = np.sqrt(resid.var(ddof=2) * np.linalg.inv(X.T @ X)[0, 0])
            out[f"alpha_{lab}_yr"] = coef[0] * 252
            out[f"alpha_{lab}_t"] = coef[0] / se
            out["beta"] = coef[1]
        out["cost_yr"] = bt["cost"].mean() * 252
        rows.append(out)
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "alpha.csv", index=False)
    pd.set_option("display.width", 240)
    print(a.round(4).to_string(index=False))


if __name__ == "__main__" and "--alpha" in sys.argv:
    sys.path.insert(0, str(ROOT / "scripts"))
    add_alpha()
