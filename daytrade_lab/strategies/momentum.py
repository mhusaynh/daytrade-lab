"""Intraday time-series momentum (in the spirit of Gao, Han, Li & Zhou 2018,
"Market Intraday Momentum"): the return from yesterday's close to a check time
predicts the direction for the rest of the day. Enter at the check time, hold to the close.
"""
from itertools import product

from ..core import Signal, Strategy


class IntradayMomentum(Strategy):
    name = "momentum"

    @classmethod
    def grid(cls, bar_minutes):
        checks = [60, 120, 240] if bar_minutes >= 60 else [30, 60, 120, 240]
        return [dict(check_minutes=c, threshold=t, side=s)
                for c, t, s in product(checks, [0.0, 0.0025, 0.005], ["both", "long"])]

    def reset(self):
        self.prev_close = None
        self.last_close = None

    def on_bar(self, bar, position):
        p = self.params
        if bar.new_day:
            self.prev_close = self.last_close
        self.last_close = bar.close
        if self.prev_close is None:
            return None
        k = max(1, p.get("check_minutes", 60) // self.bar_minutes) - 1   # bar whose close is the check time
        if bar.bar_in_day != k:
            return None
        r = bar.close / self.prev_close - 1
        th = p.get("threshold", 0.0)
        if r > th:
            return Signal(1.0, reason=f"mom {r:+.2%}")
        if r < -th and p.get("side", "both") == "both":
            return Signal(-1.0, reason=f"mom {r:+.2%}")
        return Signal(0.0, reason="mom flat")
