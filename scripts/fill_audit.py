"""Compare real Alpaca paper fills with the backtest's cost model.

For every order the paper bot sent, it logged the IEX bid/ask at submission and the actual fill.
  * quoted half-spread (bps)       = (ask - bid) / 2 / mid
  * execution cost vs mid (bps)    = side * (fill - mid) / mid        <- compare with model_cost_bps
  * drift vs decision close (bps)  = side * (fill - close) / close    (includes price moves while waiting)
  * latency (s)                    = fill time - end of the decision bar

    python scripts/fill_audit.py
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "state" / "paper.db"


def main():
    con = sqlite3.connect(DB)
    try:
        a = pd.read_sql("select f.*, r.strategy, r.interval from fill_audit f join runs r on r.id = f.run_id "
                        "where r.broker = 'alpaca_paper'", con)     # real paper fills only, not rehearsals
    except Exception:
        print("No fill_audit table yet - run the paper bot against Alpaca first.")
        return
    a = a[a.fill_price.notna()]
    if a.empty:
        print("No real Alpaca paper fills recorded yet (rehearsals and simulations are not counted).")
        return
    side = np.sign(a.qty)
    mid = (a.quote_bid + a.quote_ask) / 2
    valid_q = (a.quote_bid > 0) & (a.quote_ask >= a.quote_bid)
    a["quoted_half_spread_bps"] = np.where(valid_q, (a.quote_ask - a.quote_bid) / 2 / mid * 1e4, np.nan)
    a["cost_vs_mid_bps"] = np.where(valid_q, side * (a.fill_price - mid) / mid * 1e4, np.nan)
    a["drift_vs_close_bps"] = side * (a.fill_price - a.decision_close) / a.decision_close * 1e4
    bar_end = pd.to_datetime(a.decision_ts, utc=True) + pd.to_timedelta(a.interval.str.rstrip("m").astype(int), unit="m")
    a["latency_s"] = (pd.to_datetime(a.filled_at, utc=True, format="mixed") - bar_end).dt.total_seconds()
    a.to_csv(ROOT / "reports" / "fill_audit.csv", index=False)
    cols = ["quoted_half_spread_bps", "cost_vs_mid_bps", "model_cost_bps", "drift_vs_close_bps", "latency_s"]
    print(f"{len(a)} fills from {a.submitted_at.min()[:10]} to {a.submitted_at.max()[:10]}\n")
    print(a[cols].describe(percentiles=[0.5]).loc[["count", "mean", "50%", "min", "max"]].round(2).to_string())
    real, model = a.cost_vs_mid_bps.mean(), a.model_cost_bps.mean()
    if pd.isna(real) or pd.isna(model):
        print("\nNo usable bid/ask quotes recorded with these fills, so real cost can't be compared with the model.")
        return
    print(f"\nAverage real execution cost vs mid: {real:.2f} bps   model assumes: {model:.2f} bps   "
          f"-> model is {'OPTIMISTIC' if real > model else 'conservative'} by {abs(real - model):.2f} bps per fill")
    if len(a) < 30:
        print("Fewer than 30 fills: treat this as anecdotal, keep the bot running for a few weeks.")


if __name__ == "__main__":
    sys.exit(main())
