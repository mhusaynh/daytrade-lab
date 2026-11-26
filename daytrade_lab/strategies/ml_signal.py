"""ML signal: gradient-boosted classifier predicting the sign of the next `horizon`
minutes' return from causal features (recent returns, distance to VWAP, volatility,
volume, time of day).

Leakage guards:
  * fit() is only ever given the training window of a walk-forward fold;
  * labels never cross a session boundary (no overnight returns in labels);
  * features are computed with backward-looking windows only, and the same function
    is used at train time and bar-by-bar at test time (see tests/test_no_lookahead.py).
"""
from collections import deque

import numpy as np
import pandas as pd

from ..core import Signal, Strategy

FEATURES = ["r1", "r3", "r6", "r_open", "vwap_dev", "vol12", "vol_ratio", "tod", "r_prev_close"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    day = pd.Series(df.index.date, index=df.index)
    c = df["close"]
    lr = np.log(c).diff()
    tp = (df["high"] + df["low"] + c) / 3
    vwap = (tp * df["volume"]).groupby(day).cumsum() / df["volume"].groupby(day).cumsum().replace(0, np.nan)
    first_open = df["open"].groupby(day).transform("first")
    last_close = c.groupby(day).last().shift(1)          # previous session's close
    prev_close = day.map(last_close)
    mins = (df.index.hour * 60 + df.index.minute - 570).astype(float)
    f = pd.DataFrame({
        "r1": lr,
        "r3": np.log(c).diff(3),
        "r6": np.log(c).diff(6),
        "r_open": np.log(c / first_open),
        "vwap_dev": c / vwap - 1,
        "vol12": lr.rolling(12, min_periods=6).std(),
        "vol_ratio": df["volume"] / df["volume"].rolling(20, min_periods=5).mean(),
        "tod": mins / 390.0,
        "r_prev_close": np.log(c / prev_close.astype(float)),
    }, index=df.index)
    return f


def make_labels(df: pd.DataFrame, h: int) -> pd.Series:
    day = pd.Series(df.index.date, index=df.index)
    fwd = df["close"].groupby(day).shift(-h) / df["close"] - 1     # NaN when it would cross the close
    return fwd


class MLSignal(Strategy):
    name = "ml_gbm"

    @classmethod
    def grid(cls, bar_minutes):
        # Deliberately a single configuration: fewer knobs = less in-sample overfitting.
        return [dict(horizon_minutes=60 if bar_minutes < 60 else 120, margin=0.04)]

    def __init__(self, **params):
        super().__init__(**params)
        self.model = None

    def fit(self, train_df, bar_minutes):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.bar_minutes = bar_minutes
        h = max(1, self.params.get("horizon_minutes", 60) // bar_minutes)
        X = make_features(train_df)
        y = make_labels(train_df, h)
        ok = X.notna().all(axis=1) & y.notna() & (y != 0)
        if ok.sum() < 200:
            self.model = None
            return
        self.model = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                                    min_samples_leaf=50, l2_regularization=1.0, random_state=0)
        self.model.fit(X[ok].values, (y[ok] > 0).astype(int).values)

    def reset(self):
        self.buf = deque(maxlen=200)
        self.held = 0
        self.p_up = None

    def prepare(self, df):
        """Backtest fast path: features are causal (tested), so compute them once."""
        if self.model is None:
            return
        X = make_features(df)
        ok = X.notna().all(axis=1)
        p = pd.Series(np.nan, index=df.index)
        if ok.any():
            p[ok] = self.model.predict_proba(X[ok].values)[:, 1]
        self.p_up = p.to_dict()

    def on_bar(self, bar, position):
        self.buf.append((bar.ts, bar.open, bar.high, bar.low, bar.close, bar.volume))
        if self.model is None or len(self.buf) < 30:
            return None
        h = max(1, self.params.get("horizon_minutes", 60) // self.bar_minutes)
        if position != 0:
            self.held += 1
            if self.held >= h:
                self.held = 0
                return Signal(0.0, reason="ml horizon")
            return None
        self.held = 0
        if self.p_up is not None:                    # backtest: precomputed causal prediction
            pu = self.p_up.get(bar.ts, np.nan)
            if not np.isfinite(pu):
                return None
            return self._decide(pu)
        win = pd.DataFrame(list(self.buf), columns=["ts", "open", "high", "low", "close", "volume"]).set_index("ts")
        x = make_features(win).iloc[[-1]]
        if x.isna().any(axis=1).iloc[0]:
            return None
        return self._decide(float(self.model.predict_proba(x.values)[0, 1]))

    def _decide(self, pu):
        m = self.params.get("margin", 0.04)
        if pu > 0.5 + m:
            return Signal(1.0, reason=f"p_up={pu:.2f}")
        if pu < 0.5 - m:
            return Signal(-1.0, reason=f"p_up={pu:.2f}")
        return None
