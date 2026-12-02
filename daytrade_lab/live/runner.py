"""Paper-trading runner: feeds completed bars through the *same* Trader (strategy + risk)
used in backtests, sends the resulting orders to a paper broker, and logs everything to
SQLite (state/paper.db) for the dashboard.

Modes
  replay : replay recent cached bars through LocalSimBroker (offline pipeline check / demo)
  live   : poll for newly completed bars during market hours; broker = localsim or alpaca_paper
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pandas as pd

from ..config import RiskConfig
from ..core import Bar, bars_left_in_session
from ..data import BAR_MINUTES, TZ, download_yf, drop_incomplete_days
from ..risk import KILL_FILE, Trader

DB = Path(__file__).resolve().parents[2] / "state" / "paper.db"

SCHEMA = """
create table if not exists runs(id integer primary key, started text, mode text, broker text,
    symbol text, strategy text, interval text, params text);
create table if not exists bars(run_id int, ts text, close real, position int, equity real);
create table if not exists orders(run_id int, ts text, symbol text, qty int, status text,
    price real, fees real, reason text, broker_id text);
create table if not exists events(run_id int, ts text, kind text, detail text);
create table if not exists fill_audit(run_id int, decision_ts text, symbol text, qty int, decision_close real,
    submitted_at text, quote_bid real, quote_ask real, filled_at text, fill_price real, status text,
    model_cost_bps real, broker_id text);
"""


class Log:
    def __init__(self, path: Path = DB):
        path.parent.mkdir(exist_ok=True)
        self.c = sqlite3.connect(path)
        self.c.executescript(SCHEMA)

    def start(self, **kw) -> int:
        cur = self.c.execute("insert into runs(started, mode, broker, symbol, strategy, interval, params) "
                             "values (?,?,?,?,?,?,?)",
                             (pd.Timestamp.now(tz=TZ).isoformat(), kw["mode"], kw["broker"], kw["symbol"],
                              kw["strategy"], kw["interval"], json.dumps(kw["params"])))
        self.c.commit()
        return cur.lastrowid

    def bar(self, rid, ts, close, pos, eq):
        self.c.execute("insert into bars values (?,?,?,?,?)", (rid, str(ts), close, pos, eq))

    def order(self, rid, o):
        self.c.execute("insert into orders values (?,?,?,?,?,?,?,?,?)",
                       (rid, str(o.ts), o.symbol, o.qty, o.status, o.price, o.fees, o.reason, o.broker_id))

    def event(self, rid, ts, kind, detail):
        self.c.execute("insert into events values (?,?,?,?)", (rid, str(ts), kind, detail))

    def audit(self, rid, decision_ts, decision_close, model_bps, a: dict):
        self.c.execute("insert into fill_audit values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (rid, str(decision_ts), a["symbol"], a["qty"], decision_close, a["submitted_at"], a["quote_bid"],
                        a["quote_ask"], a["filled_at"], a["fill_price"], a["status"], model_bps, a["broker_id"]))

    def commit(self):
        self.c.commit()


def to_bars(df: pd.DataFrame, symbol: str, bar_minutes: int):
    prev, k = None, 0
    for ts, r in df.iterrows():
        d = ts.date()
        new = d != prev
        k = 0 if new else k + 1
        prev = d
        yield Bar(symbol, ts, r.open, r.high, r.low, r.close, r.volume, k,
                  bars_left_in_session(ts, bar_minutes), new)


class PaperRunner:
    def __init__(self, symbol, strategy, interval, broker, mode, risk: RiskConfig | None = None, log: Log | None = None):
        self.symbol, self.strategy, self.interval = symbol, strategy, interval
        self.bm = BAR_MINUTES[interval]
        self.broker, self.mode = broker, mode
        self.cfg = risk or RiskConfig(starting_equity=broker.equity())
        self.log = log or Log()
        self.strategy.bar_minutes = self.bm
        self.strategy.reset()
        self.trader = Trader(strategy, self.cfg, use_kill_file=True)
        self.last_ts = None
        self.rid = self.log.start(mode=mode, broker=broker.name, symbol=symbol, strategy=strategy.name,
                                  interval=interval, params=strategy.params)
        self._logged_events = 0

    def warmup(self, hist: pd.DataFrame):
        """Feed history so indicators/state are warm; no orders are sent."""
        for bar in to_bars(hist, self.symbol, self.bm):
            self.trader.on_bar(bar, 0, self.broker.equity(), trading_enabled=False)
            self.last_ts = bar.ts

    def step(self, bar: Bar):
        for o in self.broker.on_bar(bar):
            self.log.order(self.rid, o)
        pos, eq = self.broker.position(self.symbol), self.broker.equity()
        market_open = True
        if hasattr(self.broker, "clock_open"):     # real broker: never send orders while the market is closed
            try:
                market_open = self.broker.clock_open()
            except Exception:
                market_open = False
        desired = self.trader.on_bar(bar, pos, eq, trading_enabled=market_open)
        if desired is not None and desired != pos:
            o = self.broker.submit(bar.ts, self.symbol, desired - pos, bar.volume,
                                   "risk" if self.trader.risk.blocked else "signal")
            self.log.order(self.rid, o)
            for a in getattr(self.broker, "last_audit", []) or []:
                import math
                from ..config import CostModel
                cm = CostModel()
                bps = cm.half_spread(self.symbol) + cm.slippage_bps + cm.impact_coef_bps * math.sqrt(abs(a["qty"]) / max(bar.volume, 1))
                self.log.audit(self.rid, bar.ts, bar.close, bps, a)
        for ts, kind, detail in self.trader.risk.events[self._logged_events:]:
            self.log.event(self.rid, ts, kind, detail)
        self._logged_events = len(self.trader.risk.events)
        self.log.bar(self.rid, bar.ts, bar.close, pos, eq)
        self.log.commit()
        self.last_ts = bar.ts

    def replay(self, df: pd.DataFrame):
        for bar in to_bars(df, self.symbol, self.bm):
            self.step(bar)

    def run_live(self, poll_seconds: int = 20, feed=None, until_close: bool = False):
        """Poll for newly *completed* bars and process them in order. Ctrl+C to stop.
        until_close: wait for the market to open, trade the session, exit after the close."""
        feed = feed or (lambda: download_yf(self.symbol, self.interval))
        self.log.event(self.rid, pd.Timestamp.now(tz=TZ), "start", f"{self.broker.name} {self.symbol}")
        self.log.commit()
        print(f"[run {self.rid}] {self.strategy.label()} on {self.symbol} {self.interval} via {self.broker.name}. "
              f"Create {KILL_FILE} (or use the dashboard button) to trigger the kill switch.")
        seen_open = False
        started = time.time()
        while True:
            if until_close and hasattr(self.broker, "clock_open"):
                try:
                    is_open = self.broker.clock_open()
                except Exception:
                    is_open = seen_open
                if is_open:
                    seen_open = True
                elif seen_open:
                    # one last poll to log the final bars, then stop for the day
                    try:
                        df = feed()
                        new = df[df.index > self.last_ts]
                        sessions = df[pd.Index(df.index.date).isin(set(new.index.date))]
                        for bar in to_bars(sessions, self.symbol, self.bm):
                            if bar.ts > self.last_ts:
                                self.step(bar)
                    except Exception:
                        pass
                    self.log.event(self.rid, pd.Timestamp.now(tz=TZ), "stop", "market closed")
                    self.log.commit()
                    print("market closed - exiting")
                    return
                else:
                    if time.time() - started > 9 * 3600:      # holiday / never opened today
                        self.log.event(self.rid, pd.Timestamp.now(tz=TZ), "stop", "market did not open")
                        self.log.commit()
                        print("market did not open today - exiting")
                        return
                    time.sleep(60)
                    continue
            try:
                df = feed()
                new = df[df.index > self.last_ts] if self.last_ts is not None else df.iloc[-1:]
                # iterate the full sessions of every day with new bars so bar_in_day/new_day are right
                sessions = df[pd.Index(df.index.date).isin(set(new.index.date))]
                for bar in to_bars(sessions, self.symbol, self.bm):
                    if self.last_ts is None or bar.ts > self.last_ts:
                        print(f"{bar.ts}  close={bar.close:.2f}")
                        self.step(bar)
                if self.trader.risk.killed and self.broker.position(self.symbol) != 0 and hasattr(self.broker, "flatten"):
                    self.broker.flatten(self.symbol)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # keep running through transient data/network errors
                self.log.event(self.rid, pd.Timestamp.now(tz=TZ), "error", repr(e)[:500])
                self.log.commit()
                print("error:", e)
            time.sleep(poll_seconds)


def history_for(symbol, interval, days: int) -> pd.DataFrame:
    from ..data import load
    try:
        df = load(symbol, interval)
    except FileNotFoundError:
        df = download_yf(symbol, interval)
    df = drop_incomplete_days(df, interval)
    keep = sorted(set(df.index.date))[-days:]
    return df[pd.Index(df.index.date).isin(keep)]


def alpaca_feed(symbol: str, interval: str = "5m", days: int = 10):
    """Recent completed bars from Alpaca's real-time IEX feed, volume rescaled to the full tape."""
    from ..data import IEX_VOLUME_SHARE, download_alpaca

    def feed():
        now = pd.Timestamp.now(tz=TZ)
        df = download_alpaca(symbol, interval, start=str((now - pd.Timedelta(days=days)).date()))
        df = df[df.index + pd.Timedelta(minutes=BAR_MINUTES[interval]) <= now]      # completed bars only
        df = df.copy()
        df["volume"] = df["volume"] / IEX_VOLUME_SHARE.get(symbol, 0.03)
        return df
    return feed
