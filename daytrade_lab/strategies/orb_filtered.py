"""Opening-range breakout with filters: only trade on 'in play' days.

* gap filter    : |today's open / yesterday's close - 1| >= gap_min
* volume filter : opening-range volume >= vol_mult x its average over the previous 20 days
Fewer, more selective trades -> lower costs. Otherwise identical to OpeningRangeBreakout.
"""
from collections import deque
from itertools import product

from ..core import Signal
from .orb import OpeningRangeBreakout


class FilteredORB(OpeningRangeBreakout):
    name = "orb_filtered"

    @classmethod
    def grid(cls, bar_minutes):
        mins = [60] if bar_minutes >= 60 else [15, 30]
        return [dict(or_minutes=m, stop="range", side=s, gap_min=g, vol_mult=v)
                for m, s, g, v in product(mins, ["both", "long"], [0.0, 0.005, 0.01], [0.0, 1.5])
                if g > 0 or v > 0]

    def reset(self):
        super().reset()
        self.prev_close = self.last_close = None
        self.day_open = None
        self.or_vol = 0.0
        self.or_hist = deque(maxlen=20)
        self.in_play = None

    def on_bar(self, bar, position):
        p = self.params
        n_or = max(1, p.get("or_minutes", 30) // self.bar_minutes)
        if bar.new_day:
            self.prev_close = self.last_close
            self.day_open, self.or_vol, self.in_play = bar.open, 0.0, None
        self.last_close = bar.close
        if bar.bar_in_day < n_or:
            self.or_vol += bar.volume
        if bar.bar_in_day == n_or - 1:          # opening range complete: decide if the day is in play
            gap_ok = self.prev_close is not None and abs(self.day_open / self.prev_close - 1) >= p.get("gap_min", 0.0)
            avg = sum(self.or_hist) / len(self.or_hist) if self.or_hist else None
            vol_ok = p.get("vol_mult", 0.0) == 0 or (avg is not None and len(self.or_hist) >= 10
                                                     and self.or_vol >= p["vol_mult"] * avg)
            self.in_play = bool(gap_ok and vol_ok)
            self.or_hist.append(self.or_vol)
        sig = super().on_bar(bar, position)
        if sig is not None and position == 0 and sig.target != 0 and not self.in_play:
            self.traded = True                    # skip this day's breakout
            return None
        return sig
