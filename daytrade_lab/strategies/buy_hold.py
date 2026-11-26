from ..core import Signal, Strategy


class BuyAndHold(Strategy):
    """Baseline: buy on the first bar, hold through the whole period (overnight included)."""
    name = "buy_hold"
    intraday = False

    def reset(self):
        self.done = False

    def on_bar(self, bar, position):
        if not self.done:
            self.done = True
            return Signal(1.0, reason="buy and hold")
        return None
