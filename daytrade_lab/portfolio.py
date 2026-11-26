"""Single-symbol portfolio accounting with round-trip trade tracking."""
from __future__ import annotations

from dataclasses import dataclass, field

from .core import Fill


@dataclass
class Trade:
    symbol: str
    side: int
    entry_ts: object
    exit_ts: object = None
    qty: int = 0
    entry_price: float = 0.0
    exit_price: float = 0.0
    pnl: float = 0.0          # net of all costs
    costs: float = 0.0        # fees + spread/slippage paid ($)
    reason: str = ""


class Portfolio:
    def __init__(self, cash: float):
        self.cash = cash
        self.qty = 0
        self.fills: list[Fill] = []
        self.trades: list[Trade] = []
        self._open: Trade | None = None
        self.total_fees = 0.0
        self.total_spread_cost = 0.0
        self.traded_notional = 0.0

    def equity(self, price: float) -> float:
        return self.cash + self.qty * price

    def apply(self, f: Fill) -> None:
        self.fills.append(f)
        self.cash -= f.qty * f.price + f.fees
        exec_cost = abs(f.qty) * abs(f.price - f.ref_price)
        self.total_fees += f.fees
        self.total_spread_cost += exec_cost
        self.traded_notional += abs(f.qty) * f.price
        before, after = self.qty, self.qty + f.qty
        self.qty = after
        self._track(f, before, after, exec_cost)

    def _track(self, f: Fill, before: int, after: int, exec_cost: float) -> None:
        cash_flow = -(f.qty * f.price) - f.fees
        if before == 0:
            self._open = Trade(f.symbol, 1 if after > 0 else -1, f.ts, qty=abs(after), entry_price=f.price,
                               pnl=cash_flow, costs=f.fees + exec_cost, reason=f.reason)
            return
        t = self._open
        if (before > 0) == (after > 0) and after != 0:      # scale in/out, same direction
            t.pnl += cash_flow
            t.costs += f.fees + exec_cost
            t.qty = max(t.qty, abs(after))
            return
        # closes (and maybe flips) the position; split the fill pro rata
        close_frac = abs(before) / abs(f.qty)
        t.pnl += cash_flow * close_frac
        t.costs += (f.fees + exec_cost) * close_frac
        t.exit_ts, t.exit_price = f.ts, f.price
        self.trades.append(t)
        self._open = None
        if after != 0:
            self._open = Trade(f.symbol, 1 if after > 0 else -1, f.ts, qty=abs(after), entry_price=f.price,
                               pnl=cash_flow * (1 - close_frac), costs=(f.fees + exec_cost) * (1 - close_frac),
                               reason=f.reason)
