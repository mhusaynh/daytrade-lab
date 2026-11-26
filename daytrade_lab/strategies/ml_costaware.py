"""Lower-turnover ML: same model and features as MLSignal, but it only trades when the model is
much more confident (wide margin around 50%) and holds longer, so each trade has a chance to
cover its round-trip cost. Settings are picked per fold on training data only."""
from .ml_signal import MLSignal


class CostAwareML(MLSignal):
    name = "ml_costaware"

    @classmethod
    def grid(cls, bar_minutes):
        h = 240 if bar_minutes >= 60 else 120
        return [dict(horizon_minutes=h, margin=m) for m in (0.08, 0.12)]
