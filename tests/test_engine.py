"""Correctness tests: look-ahead bias, cost accounting and risk controls."""
import numpy as np
import pandas as pd
import pytest

from daytrade_lab.config import CostModel, RiskConfig
from daytrade_lab.core import Signal, Strategy, iter_bars
from daytrade_lab.engine import run_backtest
from daytrade_lab.strategies import ALL, BuyAndHold
from daytrade_lab.strategies.ml_signal import make_features


def synthetic(days=40, bar_minutes=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2025-01-06", periods=days):
        start = pd.Timestamp(d.date()).tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)
        idx += list(pd.date_range(start, periods=390 // bar_minutes, freq=f"{bar_minutes}min"))
    idx = pd.DatetimeIndex(idx)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(idx))))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.0005, len(idx)))
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.001, len(idx))))
    l = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.001, len(idx))))
    v = rng.integers(50_000, 200_000, len(idx)).astype(float)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)


class Recorder(Strategy):
    """Wraps a strategy and records every signal it emits, keyed by bar time."""
    def __init__(self, inner):
        super().__init__()
        self.inner, self.log, self.name, self.intraday = inner, {}, inner.name, inner.intraday

    def reset(self):
        self.inner.bar_minutes = self.bar_minutes
        self.inner.reset()

    def prepare(self, df):
        self.inner.prepare(df)

    def on_bar(self, bar, position):
        s = self.inner.on_bar(bar, position)
        self.log[bar.ts] = (s, position)
        return s


@pytest.mark.parametrize("name", ["orb", "vwap_mr", "momentum", "ml_gbm", "orb_filtered", "ml_costaware"])
def test_no_lookahead_truncation(name):
    """Decisions up to time T must be identical whether or not data after T exists."""
    df = synthetic()
    from daytrade_lab.strategies import IDEAS
    cls = {**ALL, **IDEAS}[name]
    params = cls.grid(5)[0]
    cut = df.index[len(df) * 3 // 4]
    runs = []
    for data in (df, df[df.index <= cut]):
        inner = cls(**params)
        inner.fit(df[df.index < df.index[len(df) // 2]], 5)   # same training data in both runs
        rec = Recorder(inner)
        res = run_backtest(data, "TEST", rec, 5)
        runs.append((rec.log, res))
    full, trunc = runs[0][0], runs[1][0]
    for ts in trunc:
        assert full[ts] == trunc[ts], f"decision differs at {ts}"
    full_fills = [f for f in runs[0][1].fills if f.ts <= cut and f.reason != "end"]
    trunc_fills = [f for f in runs[1][1].fills if f.reason != "end"]
    assert [(f.ts, f.qty, round(f.price, 8)) for f in full_fills] == [(f.ts, f.qty, round(f.price, 8)) for f in trunc_fills]


def test_ml_features_causal():
    df = synthetic(days=10)
    full = make_features(df)
    for k in [100, 300, 555]:
        part = make_features(df.iloc[: k + 1])
        pd.testing.assert_series_equal(full.iloc[k], part.iloc[-1], check_names=False)


def test_fills_at_next_open_with_costs():
    df = synthetic(days=3)

    class BuyFirst(Strategy):
        name = "bf"
        intraday = False
        def reset(self): self.done = False
        def on_bar(self, bar, position):
            if not self.done:
                self.done = True
                return Signal(1.0)

    costs = CostModel()
    res = run_backtest(df, "SPY", BuyFirst(), 5, costs)
    f = res.fills[0]
    assert f.ts == df.index[1]                       # decided at bar 0 close, filled at bar 1 open
    assert f.ref_price == df["open"].iloc[1]
    assert f.price > f.ref_price                     # paid the spread + slippage


def test_zero_cost_buy_hold_matches_price_return():
    df = synthetic(days=5)
    res = run_backtest(df, "X", BuyAndHold(), 5, CostModel.zero(),
                       risk=RiskConfig(daily_loss_limit=1.0, kill_switch_drawdown=1.0))
    qty = res.fills[0].qty
    expected = 100_000 + qty * (df["close"].iloc[-1] - df["open"].iloc[1])
    assert res.equity.iloc[-1] == pytest.approx(expected)


def test_costs_reduce_returns():
    df = synthetic()
    s = ALL["vwap_mr"](**ALL["vwap_mr"].grid(5)[0])
    a = run_backtest(df, "X", s, 5, CostModel.zero())
    b = run_backtest(df, "X", ALL["vwap_mr"](**ALL["vwap_mr"].grid(5)[0]), 5, CostModel())
    assert len(a.trades) > 0
    assert b.equity.iloc[-1] < a.equity.iloc[-1]


def test_intraday_flat_at_close():
    df = synthetic()
    res = run_backtest(df, "X", ALL["momentum"](check_minutes=30, threshold=0.0, side="both"), 5)
    pos = 0
    by_day = {}
    for f in res.fills:
        pos += f.qty
        by_day[f.ts.date()] = pos
    assert all(v == 0 for v in by_day.values())


def test_daily_loss_limit_and_kill_switch():
    df = synthetic(days=30)

    class AlwaysLong(Strategy):
        name = "al"
        def on_bar(self, bar, position):
            return Signal(1.0)

    # make prices crash 1% per bar for a while to trigger limits
    crash = df.copy()
    f = np.cumprod(np.r_[np.ones(100), np.full(len(df) - 100, 0.999)])
    for col in ["open", "high", "low", "close"]:
        crash[col] = crash[col] * f
    res = run_backtest(crash, "X", AlwaysLong(), 5, risk=RiskConfig(daily_loss_limit=0.01, kill_switch_drawdown=0.05))
    kinds = {e[1] for e in res.risk_events}
    assert "daily_loss_limit" in kinds and "kill_switch" in kinds
    kill_ts = next(e[0] for e in res.risk_events if e[1] == "kill_switch")
    assert all(f.qty < 0 for f in res.fills if f.ts > kill_ts)   # only flattening after the kill
    assert res.fills[-1].ts > kill_ts and sum(f.qty for f in res.fills) == 0


def test_ml_fast_path_matches_live_path():
    """Precomputed (backtest) predictions == bar-by-bar recomputation (live runner path)."""
    df = synthetic(days=30)
    cls = ALL["ml_gbm"]
    logs = []
    for fast in (True, False):
        s = cls(**cls.grid(5)[0])
        s.fit(df[df.index < df.index[len(df) // 2]], 5)
        if not fast:
            s.prepare = lambda d: None
        rec = Recorder(s)
        run_backtest(df, "X", rec, 5)
        logs.append(rec.log)
    assert logs[0] == logs[1]
    assert any(v[0] is not None for v in logs[0].values())


def test_live_runner_matches_backtest(tmp_path):
    """The paper-trading loop (polling a growing feed, LocalSimBroker) must make exactly
    the same fills as the backtester on the same bars."""
    from daytrade_lab.live.brokers import LocalSimBroker
    from daytrade_lab.live.runner import Log, PaperRunner

    df = synthetic(days=12)
    days = sorted(set(df.index.date))
    warm = df[pd.Index(df.index.date).isin(days[:2])]
    live = df[pd.Index(df.index.date).isin(days[2:])]
    params = dict(or_minutes=30, stop="range", side="both")

    bt = run_backtest(pd.concat([warm, live]), "X", ALL["orb"](**params), 5,
                      trade_start=live.index[0])
    broker = LocalSimBroker()
    r = PaperRunner("X", ALL["orb"](**params), "5m", broker, "live", risk=RiskConfig(), log=Log(tmp_path / "p.db"))
    r.warmup(warm)
    calls = {"n": 0}

    def feed():   # each poll reveals 7 more completed bars
        calls["n"] += 1
        n = 7 * calls["n"]
        if n > len(live) + 7:
            raise KeyboardInterrupt
        return pd.concat([warm, live.iloc[:n]])

    with pytest.raises(KeyboardInterrupt):
        r.run_live(poll_seconds=0, feed=feed)
    con = r.log.c
    live_fills = con.execute("select ts, qty, round(price, 6) from orders where status='filled' order by rowid").fetchall()
    bt_fills = [(str(f.ts), f.qty, round(f.price, 6)) for f in bt.fills if f.reason != "end"]
    assert len(bt_fills) > 5
    assert live_fills == bt_fills


def test_purged_folds_leave_gap():
    from daytrade_lab.walkforward import make_folds
    df = synthetic(days=60)
    days = sorted(set(df.index.date))
    for f in make_folds(df, 20, 10, gap=5):
        assert days.index(f.test_days[0]) - days.index(f.train_days[-1]) == 6   # 5 skipped days in between
    assert [f.test_days for f in make_folds(df, 20, 10)] == [f.test_days for f in make_folds(df, 20, 10, gap=0)]


def test_alpaca_style_session_loop(tmp_path):
    """Waits for the open, trades only while open, records a fill audit per order, exits after
    the close, and sends nothing while the market is closed."""
    from daytrade_lab.live.brokers import LocalSimBroker, OrderRecord
    from daytrade_lab.live.runner import Log, PaperRunner

    df = synthetic(days=6)
    days = sorted(set(df.index.date))
    warm = df[pd.Index(df.index.date).isin(days[:2])]
    live = df[pd.Index(df.index.date).isin(days[2:3])]

    class FakeAlpaca(LocalSimBroker):
        name = "fake_alpaca"
        def __init__(self):
            super().__init__()
            self.clock = iter([False, True] + [True] * 200)   # closed at first, then open
            self.is_open, self.sent, self.last_audit = False, [], []
        def clock_open(self):
            return self.is_open
        def tick(self):
            self.is_open = next(self.clock)
        def submit(self, ts, symbol, qty, ref_volume, reason, stop=None):
            assert self.is_open, "order sent while market closed"
            self.sent.append(qty)
            self.last_audit = [dict(symbol=symbol, qty=qty, submitted_at=str(ts), quote_bid=1.0, quote_ask=1.01,
                                    filled_at=str(ts), fill_price=100.0, status="filled", broker_id="x")]
            return super().submit(ts, symbol, qty, ref_volume, reason)

    br = FakeAlpaca()
    r = PaperRunner("X", ALL["orb"](or_minutes=30, stop="range", side="both"), "5m", br, "live",
                    risk=RiskConfig(), log=Log(tmp_path / "p.db"))
    r.warmup(warm)
    state = {"n": 0}

    def feed():
        br.tick()
        state["n"] += 1
        n = 6 * state["n"]
        if n >= len(live):
            br.is_open = False          # session over -> loop should exit by itself
            br.clock = iter([False] * 10)
        return pd.concat([warm, live.iloc[:n]])

    import time as _t
    sleep = _t.sleep
    _t.sleep = lambda s: br.tick()      # waiting-for-open polls advance the fake clock
    try:
        r.run_live(poll_seconds=0, feed=feed, until_close=True)
    finally:
        _t.sleep = sleep
    con = r.log.c
    assert con.execute("select count(*) from events where kind='stop'").fetchone()[0] == 1
    n_audit = con.execute("select count(*) from fill_audit").fetchone()[0]
    assert n_audit == len(br.sent) and n_audit > 0


def test_alpaca_position_never_assumes_flat_on_error():
    from types import SimpleNamespace
    from alpaca.common.exceptions import APIError
    from daytrade_lab.live.brokers import AlpacaPaperBroker

    def broker(status):
        def get(symbol):
            raise APIError('{"code": 1, "message": "x"}', SimpleNamespace(response=SimpleNamespace(status_code=status)))
        b = AlpacaPaperBroker.__new__(AlpacaPaperBroker)      # no keys, no network
        b.client = SimpleNamespace(get_open_position=get)
        return b

    assert broker(404).position("SPY") == 0
    with pytest.raises(APIError):
        broker(500).position("SPY")


def test_alpaca_waits_through_partial_fill(monkeypatch):
    from types import SimpleNamespace
    import time
    from alpaca.trading.enums import OrderStatus
    from daytrade_lab.live.brokers import AlpacaPaperBroker

    def order(status, price):
        return SimpleNamespace(id="1", status=status, filled_avg_price=price, filled_at=None)
    seq = iter([order(OrderStatus.PARTIALLY_FILLED, 100.0), order(OrderStatus.FILLED, 101.0)])
    b = AlpacaPaperBroker.__new__(AlpacaPaperBroker)
    b.client = SimpleNamespace(submit_order=lambda r: order(OrderStatus.NEW, None), get_order_by_id=lambda i: next(seq))
    monkeypatch.setattr(b, "_quote", lambda s: (None, None), raising=False)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    _, audit = b._send("SPY", 1)
    assert audit["fill_price"] == 101.0


def test_warmup_reads_equity_once(tmp_path):
    from daytrade_lab.live.brokers import LocalSimBroker
    from daytrade_lab.live.runner import Log, PaperRunner
    calls = []

    class B(LocalSimBroker):
        def equity(self):
            calls.append(1)
            return super().equity()
    r = PaperRunner("X", ALL["orb"](or_minutes=30), "5m", B(), "live", risk=RiskConfig(), log=Log(tmp_path / "p.db"))
    calls.clear()
    r.warmup(synthetic(days=2))
    assert len(calls) == 1



# ---------------------------------------------------------------- live safety (Alpaca, no network)
class FakeAlpacaClient:
    """Minimal stand-in for alpaca TradingClient: market orders fill at 100, stop orders rest open."""
    def __init__(self, pos=0):
        from types import SimpleNamespace as NS
        self.NS, self.pos, self.calls, self.open, self.closed = NS, pos, [], {}, {}
        self.n = 0

    def _order(self, oid, status, price=None):
        return self.NS(id=oid, status=status, filled_avg_price=price, filled_at=None)

    def submit_order(self, req):
        from alpaca.trading.enums import OrderSide, OrderStatus
        from alpaca.trading.requests import StopOrderRequest
        self.n += 1
        oid = str(self.n)
        side = 1 if req.side == OrderSide.BUY else -1
        if isinstance(req, StopOrderRequest):
            self.calls.append(("stop", side * req.qty, req.stop_price))
            self.open[oid] = self._order(oid, OrderStatus.NEW)
            return self.open[oid]
        self.calls.append(("market", side * req.qty))
        self.pos += side * req.qty
        self.last = self._order(oid, OrderStatus.FILLED, 100.0)
        return self.last

    def get_order_by_id(self, oid):
        if oid in self.closed:
            return self.closed[oid]
        return self.open.get(oid, self.last)

    def get_orders(self, req):
        return list(self.open.values())

    def cancel_order_by_id(self, oid):
        from alpaca.trading.enums import OrderStatus
        self.calls.append(("cancel", oid))
        o = self.open.pop(oid)
        self.closed[oid] = self._order(oid, OrderStatus.CANCELED)

    def get_open_position(self, symbol):
        from types import SimpleNamespace
        from alpaca.common.exceptions import APIError
        if self.pos == 0:
            raise APIError('{"code": 40410000, "message": "position does not exist"}',
                           SimpleNamespace(response=SimpleNamespace(status_code=404)))
        return self.NS(qty=str(self.pos))

    def close_position(self, symbol):
        self.calls.append(("close", -self.pos))
        self.pos = 0

    def get_clock(self):           # open, early close at 13:00 ET
        return self.NS(is_open=True, next_close=pd.Timestamp("2026-11-27 13:00", tz="America/New_York"))


def fake_alpaca(pos=0):
    from daytrade_lab.live.brokers import AlpacaPaperBroker
    b = AlpacaPaperBroker.__new__(AlpacaPaperBroker)
    b.client, b.last_audit, b.notes = FakeAlpacaClient(pos), [], []
    b._quote = lambda s: (99.99, 100.01)
    return b


def test_entry_places_broker_side_stop_and_exit_cancels_it_first(monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)
    b = fake_alpaca()
    b.submit(None, "SPY", 50, 1e6, "signal", stop=98.5)
    assert b.client.calls == [("market", 50), ("stop", -50, 98.5)]
    b.client.calls.clear()
    b.submit(None, "SPY", -50, 1e6, "signal")                 # the bot's own exit
    assert b.client.calls[0] == ("cancel", "2") and b.client.calls[1] == ("market", -50)
    assert b.client.pos == 0 and not b.client.open           # no stop left behind to open a short later


def test_flatten_cancels_stop_before_closing(monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)
    b = fake_alpaca()
    b.submit(None, "SPY", -30, 1e6, "signal", stop=101.0)
    assert b.client.calls[-1] == ("stop", 30, 101.0)        # buy stop protects a short
    b.client.calls.clear()
    b.flatten("SPY")
    assert [c[0] for c in b.client.calls] == ["cancel", "close"] and b.client.pos == 0


def test_session_start_closes_leftover_position(tmp_path, monkeypatch):
    import time
    from daytrade_lab.live.runner import Log, PaperRunner
    monkeypatch.setattr(time, "sleep", lambda s: None)
    b = fake_alpaca(pos=40)
    b.client.open["9"] = b.client._order("9", "new")          # yesterday's protective stop
    b.equity = lambda: 100_000.0
    r = PaperRunner("SPY", ALL["orb"](or_minutes=30), "5m", b, "live", risk=RiskConfig(), log=Log(tmp_path / "p.db"))
    r.session_start()
    assert b.client.pos == 0 and b.client.calls == [("cancel", "9"), ("close", -40)]
    assert r.log.c.execute("select count(*) from events where kind='reconcile'").fetchone()[0] == 1
    assert r.closes == {pd.Timestamp("2026-11-27").date(): pd.Timestamp("2026-11-27 13:00", tz="America/New_York")}
    assert r.log.c.execute("select count(*) from events where kind='early_close'").fetchone()[0] == 1


def test_stale_bar_blocks_entry_but_allows_exit(tmp_path):
    from daytrade_lab.live.brokers import LocalSimBroker
    from daytrade_lab.live.runner import Log, PaperRunner, to_bars
    df = synthetic(days=3)
    late = df.index[-1] + pd.Timedelta(hours=2)
    for pos, want_order in [(0, False), (100, True)]:
        class B(LocalSimBroker):
            def position(self, s):
                return pos
        br = B()
        sent = []
        br.submit = lambda ts, s, q, v, why, stop=None: sent.append(q) or __import__(
            "daytrade_lab.live.brokers", fromlist=["x"]).OrderRecord(ts, s, q, "sent")
        r = PaperRunner("X", ALL["orb"](or_minutes=30), "5m", br, "live", risk=RiskConfig(),
                        log=Log(tmp_path / f"p{pos}.db"), max_bar_age_s=480, now=lambda: late)
        r.trader.on_bar = lambda bar, p, eq, trading_enabled=True: 0 if p else 50   # exit if in, else enter
        r.step(next(to_bars(df.iloc[:1], "X", 5)))
        assert bool(sent) == want_order
        if not want_order:
            assert r.log.c.execute("select count(*) from events where kind='stale_bar'").fetchone()[0] == 1


def test_early_close_moves_the_end_of_day_exit():
    from daytrade_lab.core import bars_left_in_session
    ts = pd.Timestamp("2026-11-27 12:50", tz="America/New_York")
    close = pd.Timestamp("2026-11-27 13:00", tz="America/New_York")
    assert bars_left_in_session(ts, 5, close) == 1          # flatten decision on this bar
    assert bars_left_in_session(ts, 5) == 37                # old assumption: 16:00


def test_fill_audit_ignores_simulated_fills(tmp_path, monkeypatch, capsys):
    import importlib.util, sqlite3
    from daytrade_lab.live.runner import SCHEMA
    spec = importlib.util.spec_from_file_location("fa", "scripts/fill_audit.py")
    fa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fa)
    db = tmp_path / "p.db"
    c = sqlite3.connect(db)
    c.executescript(SCHEMA)
    c.execute("insert into runs values (1,'t','rehearsal','rehearsal','SPY','orb','5m','{}')")
    c.execute("insert into fill_audit values (1,'2026-12-01 10:10:00-05:00','SPY',5,1,'t',null,null,'t',100,'filled',2,'x')")
    c.commit()
    monkeypatch.setattr(fa, "DB", db)
    monkeypatch.setattr(fa, "ROOT", tmp_path)
    fa.main()
    assert "No real Alpaca paper fills" in capsys.readouterr().out


def test_cancel_tolerates_lagging_order_list(monkeypatch):
    """Alpaca's open-orders list can still show a just-filled order as open (seen live 3 Dec 2026)."""
    import time
    from types import SimpleNamespace
    from alpaca.common.exceptions import APIError
    from alpaca.trading.enums import OrderStatus
    monkeypatch.setattr(time, "sleep", lambda s: None)
    b = fake_alpaca(pos=1)
    filled = b.client._order("7", OrderStatus.FILLED, 100.0)
    stop = b.client._order("8", OrderStatus.NEW)
    b.client.open = {"8": stop}
    b.client.get_orders = lambda req: [b.client._order("7", OrderStatus.NEW), stop]   # stale: 7 already filled
    orig = b.client.cancel_order_by_id

    def cancel(oid):
        if oid == "7":
            b.client.calls.append(("cancel", oid))
            raise APIError('{"code": 42210000, "message": "order is already in filled state"}',
                           SimpleNamespace(response=SimpleNamespace(status_code=422)))
        orig(oid)
    b.client.cancel_order_by_id = cancel
    b.client.closed["7"] = filled
    b.flatten("SPY")
    assert b.client.pos == 0 and ("close", -1) in b.client.calls
