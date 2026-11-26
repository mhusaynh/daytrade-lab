"""VWAP mean reversion: fade large deviations of price from the session VWAP.

z = (close/VWAP - 1) / rolling std of that deviation (previous `lookback` bars).
Enter against the move when |z| > entry_z; exit when z reverts through `exit_z`.
"""
from collections import deque
from itertools import product
import math

from ..core import Signal, Strategy


class VWAPMeanReversion(Strategy):
    name = "vwap_mr"

    @classmethod
    def grid(cls, bar_minutes):
        lbs = [20, 60] if bar_minutes < 60 else [14, 35]
        return [dict(entry_z=e, exit_z=x, lookback=l) for e, x, l in product([1.5, 2.0, 2.5], [0.0, 0.5], lbs)]

    def reset(self):
        self.pv = self.v = 0.0
        self.devs = deque(maxlen=self.params.get("lookback", 20))

    def on_bar(self, bar, position):
        p = self.params
        if bar.new_day:
            self.pv = self.v = 0.0
        tp = (bar.high + bar.low + bar.close) / 3
        self.pv += tp * bar.volume
        self.v += bar.volume
        if self.v <= 0:
            return None
        dev = bar.close / (self.pv / self.v) - 1
        hist = list(self.devs)       # std from *previous* bars only
        self.devs.append(dev)
        if len(hist) < max(5, self.devs.maxlen // 2) or bar.bar_in_day < 1:
            return None
        m = sum(hist) / len(hist)
        sd = math.sqrt(sum((x - m) ** 2 for x in hist) / (len(hist) - 1))
        if sd <= 0:
            return None
        z = dev / sd
        ez, xz = p.get("entry_z", 2.0), p.get("exit_z", 0.0)
        if position > 0 and z >= -xz:
            return Signal(0.0, reason="vwap revert")
        if position < 0 and z <= xz:
            return Signal(0.0, reason="vwap revert")
        if position == 0:
            if z <= -ez:
                return Signal(1.0, reason=f"z={z:.2f}")
            if z >= ez:
                return Signal(-1.0, reason=f"z={z:.2f}")
        return None
