"""Core event types shared by the backtester and the paper-trading runner."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, Optional

import pandas as pd

SESSION_CLOSE = pd.Timestamp("16:00").time()


@dataclass(frozen=True)
class Bar:
    """A *completed* bar. Strategies only ever see bars that have fully closed."""
    symbol: str
    ts: pd.Timestamp          # bar start time (America/New_York)
    open: float
    high: float
    low: float
    close: float
    volume: float
    bar_in_day: int           # 0 = first bar of the session
    bars_left: int            # scheduled bars remaining after this one (from the clock, not the data)
    new_day: bool


@dataclass(frozen=True)
class Signal:
    """Desired exposure in [-1, 1] (fraction of the max allowed notional) and optional stop price."""
    target: float
    stop: Optional[float] = None
    reason: str = ""


@dataclass
class Fill:
    ts: pd.Timestamp
    symbol: str
    qty: int                  # signed
    price: float              # execution price incl. spread/slippage
    ref_price: float          # bar open used as the mid reference
    fees: float               # commissions + regulatory fees ($)
    reason: str = ""


def bars_left_in_session(ts: pd.Timestamp, bar_minutes: int, close: pd.Timestamp | None = None) -> int:
    """Number of scheduled bar starts after `ts` before the close - a pure clock calculation.
    `close` defaults to 16:00; live trading passes the exchange's real close (early-close days)."""
    close = ts.normalize() + pd.Timedelta(hours=16) if close is None else close
    return max(0, math.ceil((close - ts) / pd.Timedelta(minutes=bar_minutes)) - 1)


def iter_bars(df: pd.DataFrame, symbol: str, bar_minutes: int) -> Iterator[Bar]:
    prev_day = None
    k = 0
    for ts, o, h, l, c, v in zip(df.index, df["open"].values, df["high"].values,
                                 df["low"].values, df["close"].values, df["volume"].values):
        d = ts.date()
        new_day = d != prev_day
        k = 0 if new_day else k + 1
        prev_day = d
        yield Bar(symbol, ts, float(o), float(h), float(l), float(c), float(v), k,
                  bars_left_in_session(ts, bar_minutes), new_day)


class Strategy:
    """Base class. Override `on_bar`. Return a Signal to change the target, or None to keep it."""
    name = "base"
    intraday = True           # intraday strategies are force-flattened before the close
    bar_minutes = 5           # set by the engine / runner before the first bar

    def __init__(self, **params):
        self.params = params

    @classmethod
    def grid(cls, bar_minutes: int) -> list[dict]:
        """Parameter sets to search in walk-forward training windows."""
        return [{}]

    def reset(self) -> None:
        pass

    def fit(self, train_df: pd.DataFrame, bar_minutes: int) -> None:
        """Optional training step - only ever called with the train window of a fold."""

    def prepare(self, df: pd.DataFrame) -> None:
        """Optional: precompute *causal* per-bar values (e.g. features) for the data about
        to be replayed. Anything computed here must only use data up to each bar - this is
        enforced by tests/test_engine.py (truncation + feature-causality tests)."""

    def on_bar(self, bar: Bar, position: int) -> Optional[Signal]:
        raise NotImplementedError

    def label(self) -> str:
        return self.name + ("(" + ",".join(f"{k}={v}" for k, v in self.params.items()) + ")" if self.params else "")
