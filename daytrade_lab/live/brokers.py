"""Brokers for paper trading. There is intentionally NO live-money broker in this project.

* LocalSimBroker  - in-process simulator using the same cost model as the backtester
                    (orders fill at the next bar's open). No account or keys needed.
* AlpacaPaperBroker - Alpaca's *paper* endpoint only. Keys are read from your local .env;
                    the code hard-codes paper=True and refuses to run against anything else.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd


def pd_now():
    return pd.Timestamp.now(tz="America/New_York")

from ..config import CostModel
from ..execution import simulate_fill


@dataclass
class OrderRecord:
    ts: object
    symbol: str
    qty: int
    status: str
    price: float | None = None
    fees: float = 0.0
    reason: str = ""
    broker_id: str = ""


class LocalSimBroker:
    name = "localsim"

    def __init__(self, cash: float = 100_000.0, costs: CostModel | None = None):
        self.cash = cash
        self.pos: dict[str, int] = {}
        self.last: dict[str, float] = {}
        self.costs = costs or CostModel()
        self.pending: list[tuple[str, int, float, str]] = []

    def on_bar(self, bar) -> list[OrderRecord]:
        """Fill pending orders at this bar's open, then mark to its close."""
        done = []
        for sym, qty, vol, reason in [p for p in self.pending if p[0] == bar.symbol]:
            f = simulate_fill(bar.ts, sym, qty, bar.open, vol, self.costs, reason)
            self.cash -= f.qty * f.price + f.fees
            self.pos[sym] = self.pos.get(sym, 0) + f.qty
            done.append(OrderRecord(bar.ts, sym, qty, "filled", f.price, f.fees, reason))
        self.pending = [p for p in self.pending if p[0] != bar.symbol]
        self.last[bar.symbol] = bar.close
        return done

    def position(self, symbol: str) -> int:
        return self.pos.get(symbol, 0)

    def equity(self) -> float:
        return self.cash + sum(q * self.last.get(s, 0.0) for s, q in self.pos.items())

    def submit(self, ts, symbol: str, qty: int, ref_volume: float, reason: str) -> OrderRecord:
        self.pending.append((symbol, qty, ref_volume, reason))
        return OrderRecord(ts, symbol, qty, "queued", reason=reason)


class AlpacaPaperBroker:
    """Alpaca paper trading. Market orders, DAY time-in-force, integer shares."""
    name = "alpaca_paper"

    def __init__(self):
        from dotenv import load_dotenv
        from alpaca.trading.client import TradingClient

        load_dotenv()
        key, secret = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise SystemExit("Add your Alpaca PAPER keys to .env (see .env.example). Not starting.")
        # paper=True is hard-coded on purpose. Switching to live money is a decision you
        # make yourself, deliberately, outside this project.
        self.client = TradingClient(key, secret, paper=True)
        b = getattr(self.client, "_base_url", "")
        base = str(getattr(b, "value", b))
        if "paper-api.alpaca.markets" not in base:
            raise SystemExit(f"Refusing to trade: endpoint {base!r} is not Alpaca paper.")
        acct = self.client.get_account()
        if not str(acct.account_number).upper().startswith("PA"):
            raise SystemExit("Refusing to trade: account does not look like a paper account.")
        self.account_number = acct.account_number
        from alpaca.data.historical import StockHistoricalDataClient
        self.data = StockHistoricalDataClient(key, secret)
        self.last_audit: list[dict] = []

    def on_bar(self, bar) -> list[OrderRecord]:
        return []

    def position(self, symbol: str) -> int:
        try:
            return int(float(self.client.get_open_position(symbol).qty))
        except Exception:
            return 0

    def equity(self) -> float:
        return float(self.client.get_account().equity)

    def clock_open(self) -> bool:
        return bool(self.client.get_clock().is_open)

    def _quote(self, symbol: str):
        """Latest IEX bid/ask at submission time (for the fill audit). Never raises."""
        try:
            from alpaca.data.enums import DataFeed
            from alpaca.data.requests import StockLatestQuoteRequest
            q = self.data.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))[symbol]
            return float(q.bid_price), float(q.ask_price)
        except Exception:
            return None, None

    def _send(self, symbol: str, qty: int):
        import time as _t
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        bid, ask = self._quote(symbol)
        sent = pd_now()
        o = self.client.submit_order(MarketOrderRequest(
            symbol=symbol, qty=abs(qty), side=OrderSide.BUY if qty > 0 else OrderSide.SELL, time_in_force=TimeInForce.DAY))
        for _ in range(30):                        # wait up to ~15 s for the paper fill
            o = self.client.get_order_by_id(o.id)
            if str(o.status).lower().endswith(("filled", "canceled", "rejected", "expired")):
                break
            _t.sleep(0.5)
        fill = float(o.filled_avg_price) if o.filled_avg_price is not None else None
        return o, dict(symbol=symbol, qty=qty, submitted_at=str(sent), quote_bid=bid, quote_ask=ask,
                       filled_at=str(o.filled_at) if o.filled_at else None, fill_price=fill,
                       status=str(o.status), broker_id=str(o.id))

    def submit(self, ts, symbol: str, qty: int, ref_volume: float, reason: str) -> OrderRecord:
        """Market order. A position flip (long -> short or back) is sent as two orders."""
        pos = self.position(symbol)
        legs = [qty] if (pos == 0 or (pos > 0) == (pos + qty > 0) or pos + qty == 0) else [-pos, qty + pos]
        self.last_audit = []
        last = None
        for q in legs:
            last, audit = self._send(symbol, q)
            self.last_audit.append(audit)
        price = self.last_audit[-1]["fill_price"]
        return OrderRecord(ts, symbol, qty, str(last.status), price, 0.0, reason, str(last.id))

    def flatten(self, symbol: str) -> None:
        try:
            self.client.close_position(symbol)
        except Exception:
            pass
