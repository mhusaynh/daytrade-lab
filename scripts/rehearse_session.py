"""Dress rehearsal: replay a real past session through the EXACT live loop (PaperRunner.run_live with
--until-close), using real Alpaca bars but a local simulated broker. Nothing is sent to Alpaca.

    python scripts/rehearse_session.py                 # most recent completed session, SPY ORB
    python scripts/rehearse_session.py --date 2026-11-30 --symbol QQQ

The run is logged to state/paper.db as mode 'rehearsal', so it shows up in the dashboard.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from daytrade_lab.config import RiskConfig  # noqa: E402
from daytrade_lab.live.brokers import LocalSimBroker  # noqa: E402
from daytrade_lab.live.runner import PaperRunner, alpaca_feed  # noqa: E402
from daytrade_lab.strategies import ALL  # noqa: E402


class RehearsalBroker(LocalSimBroker):
    """Alpaca-shaped broker: has a market clock and a fill audit, but fills locally at the next
    bar's open with the backtest cost model (exactly what the backtest assumes)."""
    name = "rehearsal"

    def __init__(self):
        super().__init__()
        self.is_open = False
        self.last_audit = []

    def clock_open(self):
        return self.is_open

    def on_bar(self, bar):
        filled = super().on_bar(bar)
        for o in filled:   # complete the audit rows for orders that just filled
            for a in self.audit_log:
                if a["status"] == "pending" and a["qty"] == o.qty:
                    a.update(fill_price=o.price, filled_at=str(bar.ts), status="filled (simulated)")
                    break
        return filled

    audit_log: list = []

    def submit(self, ts, symbol, qty, ref_volume, reason, stop=None):
        assert self.is_open, "order while market closed"
        a = dict(symbol=symbol, qty=qty, submitted_at=str(ts), quote_bid=None, quote_ask=None,
                 filled_at=None, fill_price=None, status="pending", broker_id="rehearsal")
        self.audit_log.append(a)
        self.last_audit = [a]
        return super().submit(ts, symbol, qty, ref_volume, reason)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--symbol", default="SPY")
    ap.add_argument("--strategy", default="orb")
    ap.add_argument("--params", default='{"or_minutes": 30, "stop": "range", "side": "both"}')
    a = ap.parse_args()

    df = alpaca_feed(a.symbol, days=14)()
    days = sorted(set(df.index.date))
    day = pd.Timestamp(a.date).date() if a.date else days[-1]
    hist = df[df.index.date < day]
    sess = df[df.index.date == day]
    if sess.empty:
        raise SystemExit(f"no bars for {day}")
    strat = ALL[a.strategy](**json.loads(a.params))
    strat.fit(hist, 5)
    br = RehearsalBroker()
    r = PaperRunner(a.symbol, strat, "5m", br, mode="rehearsal", risk=RiskConfig())
    r.warmup(hist)

    state = {"n": 0, "polls_closed": 0}

    def feed():
        # each poll reveals one more completed bar; after the last bar the market "closes"
        state["n"] += 1
        if state["n"] > len(sess):
            br.is_open = False
        return pd.concat([hist, sess.iloc[:state["n"]]])

    real_sleep = time.sleep

    def fake_sleep(s):          # only the pre-open wait opens the market (once)
        if state["n"] == 0:
            br.is_open = True
    time.sleep = fake_sleep
    t0 = time.perf_counter()
    try:
        r.run_live(poll_seconds=0, feed=feed, until_close=True)
    finally:
        time.sleep = real_sleep
    con = r.log.c
    # the runner logged audit rows at submission; refresh them with the simulated fills
    con.execute("delete from fill_audit where run_id=?", (r.rid,))
    for x in br.audit_log:
        r.log.audit(r.rid, x["submitted_at"], None, None, x)
    con.commit()
    orders = pd.read_sql("select ts, qty, status, round(price, 2) price, round(fees, 2) fees, reason from orders "
                         "where run_id=? order by rowid", con, params=(r.rid,))
    events = pd.read_sql("select ts, kind, detail from events where run_id=?", con, params=(r.rid,))
    bars = pd.read_sql("select count(*) n from bars where run_id=?", con, params=(r.rid,)).n.iloc[0]
    print(f"\nRehearsal run #{r.rid}: {a.symbol} {day}, {a.strategy} {a.params}")
    print(f"bars processed: {bars}/{len(sess)}   final position: {br.position(a.symbol)}   "
          f"P&L: ${br.equity() - 100_000:+,.2f}   ({time.perf_counter() - t0:.1f}s)")
    print("\norders:\n" + (orders.to_string(index=False) if len(orders) else "  none (no breakout signal)"))
    print("\nevents:\n" + events.to_string(index=False))
    print(f"\nfill-audit rows: {len(br.audit_log)}  (simulated fills - real quotes are only captured live)")


if __name__ == "__main__":
    main()
