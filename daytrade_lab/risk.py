"""Risk controls and the decision layer shared by backtest and paper trading.

`Trader.on_bar` turns a strategy signal into a desired share quantity, applying:
  * position sizing (risk-per-trade when a stop is given, else fixed fraction)
  * gross leverage cap, optional short ban
  * max trades per day, no new entries near the close
  * forced flatten before the session ends (intraday strategies)
  * daily loss limit  -> flatten, no more trading today
  * kill switch       -> flatten, halt until a human resets it (drawdown or KILL file)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from .config import RiskConfig
from .core import Bar, Signal, Strategy

KILL_FILE = Path(__file__).resolve().parent.parent / "state" / "KILL"


class RiskManager:
    def __init__(self, cfg: RiskConfig, use_kill_file: bool = False):
        self.cfg = cfg
        self.use_kill_file = use_kill_file
        self.peak = cfg.starting_equity
        self.day_start = cfg.starting_equity
        self.halted_today = False
        self.killed = False
        self.kill_reason = ""
        self.trades_today = 0
        self.events: list[tuple] = []

    def new_day(self, ts, equity: float) -> None:
        self.day_start = equity
        self.halted_today = False
        self.trades_today = 0

    def check(self, ts, equity: float) -> None:
        self.peak = max(self.peak, equity)
        if not self.killed:
            dd = 1 - equity / self.peak
            if dd >= self.cfg.kill_switch_drawdown:
                self.kill(ts, f"drawdown {dd:.1%} >= {self.cfg.kill_switch_drawdown:.0%}")
            elif self.use_kill_file and KILL_FILE.exists():
                self.kill(ts, "manual KILL file present")
        if not self.halted_today and equity / self.day_start - 1 <= -self.cfg.daily_loss_limit:
            self.halted_today = True
            self.events.append((ts, "daily_loss_limit", f"day P&L {equity / self.day_start - 1:.2%}"))

    def kill(self, ts, reason: str) -> None:
        self.killed, self.kill_reason = True, reason
        self.events.append((ts, "kill_switch", reason))

    @property
    def blocked(self) -> bool:
        return self.killed or self.halted_today

    def size(self, sig: Signal, price: float, equity: float) -> int:
        if sig.target == 0 or price <= 0:
            return 0
        cap = self.cfg.max_gross_leverage * equity * min(1.0, abs(sig.target)) / price
        if sig.stop is not None and abs(price - sig.stop) > 1e-9:
            qty = min(cap, self.cfg.risk_per_trade * equity / abs(price - sig.stop))
        else:
            qty = cap
        return int(math.copysign(math.floor(qty), sig.target))


class Trader:
    """Strategy + risk manager. Call `on_bar` once per completed bar; returns the desired
    position (signed shares) or None if no change is wanted."""

    def __init__(self, strategy: Strategy, cfg: RiskConfig, use_kill_file: bool = False):
        self.strategy = strategy
        self.cfg = cfg
        self.risk = RiskManager(cfg, use_kill_file)
        self.target: Optional[Signal] = None
        self.last_stop: Optional[float] = None    # stop price of the latest entry (for a broker-side stop)

    def on_bar(self, bar: Bar, position: int, equity: float, trading_enabled: bool = True) -> Optional[int]:
        if bar.new_day:
            self.risk.new_day(bar.ts, equity)  # equity at the first bar's close of the day
        self.risk.check(bar.ts, equity)
        sig = self.strategy.on_bar(bar, position)   # strategy always sees every bar (state warm-up)
        if not trading_enabled:
            return None

        if self.risk.blocked:
            return 0 if position != 0 else None
        if self.strategy.intraday and bar.bars_left <= 1:
            return 0 if position != 0 else None      # flatten: fills at the open of the last bar
        if sig is None:
            return None

        if sig.target < 0 and not self.cfg.allow_short:
            sig = Signal(0.0, None, sig.reason)
        if sig.target == 0:
            return 0 if position != 0 else None
        same_side = position != 0 and (position > 0) == (sig.target > 0)
        if same_side:
            return None                                # hold; don't churn by resizing
        if self.strategy.intraday and bar.bars_left <= self.cfg.no_new_entries_last_bars:
            return 0 if position != 0 else None
        if self.risk.trades_today >= self.cfg.max_trades_per_day:
            return 0 if position != 0 else None
        qty = self.risk.size(sig, bar.close, equity)
        if qty == 0:
            return 0 if position != 0 else None
        self.risk.trades_today += 1
        self.last_stop = sig.stop
        return qty
