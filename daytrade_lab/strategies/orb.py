"""Opening-range breakout: trade a close outside the first N minutes' high/low.

Long when a bar closes above the opening-range high (short below the low), stop at the
other side of the range (or its midpoint), one entry per day, flat by the close.
"""
from itertools import product

from ..core import Signal, Strategy


class OpeningRangeBreakout(Strategy):
    name = "orb"

    @classmethod
    def grid(cls, bar_minutes):
        mins = [60] if bar_minutes >= 60 else [15, 30, 60]
        return [dict(or_minutes=m, stop=s, side=d) for m, s, d in product(mins, ["range", "mid"], ["both", "long"])]

    def reset(self):
        self.hi = self.lo = None
        self.traded = False
        self.stop = None

    def on_bar(self, bar, position):
        p = self.params
        n_or = max(1, p.get("or_minutes", 30) // self.bar_minutes)
        if bar.new_day:
            self.hi, self.lo, self.traded, self.stop = bar.high, bar.low, False, None
        if bar.bar_in_day < n_or:
            self.hi, self.lo = max(self.hi, bar.high), min(self.lo, bar.low)
            return None
        # manage an open position: stop is checked on the bar close, executed next open
        if position != 0 and self.stop is not None:
            if (position > 0 and bar.close < self.stop) or (position < 0 and bar.close > self.stop):
                return Signal(0.0, reason="orb stop")
            return None
        if self.traded:
            return None
        mid = (self.hi + self.lo) / 2
        if bar.close > self.hi:
            self.traded = True
            self.stop = self.lo if p.get("stop", "range") == "range" else mid
            return Signal(1.0, self.stop, "orb long")
        if bar.close < self.lo and p.get("side", "both") == "both":
            self.traded = True
            self.stop = self.hi if p.get("stop", "range") == "range" else mid
            return Signal(-1.0, self.stop, "orb short")
        return None
