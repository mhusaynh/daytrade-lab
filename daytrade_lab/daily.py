"""Daily-bar portfolio backtester for multi-day ideas (holding periods of days to months).

Timing (no look-ahead):
  * A strategy returns target weights W[t] using data up to and including the CLOSE of day t.
  * Trades execute at the OPEN of day t+1, paying half-spread + slippage on the weight change.
  * The overnight gap close[t] -> open[t+1] is earned by the OLD weights (still held),
    the session open[t+1] -> close[t+1] by the NEW weights.
Prices are dividend- and split-adjusted (yfinance auto_adjust), so buy-and-hold includes dividends.
Weights are treated as rebalanced to target each day (drift is ignored); costs are only charged
on changes in target weights. With 0/1 single-asset positions this is exact.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "daily_etf.pkl"
CASH = "SHY"   # 1-3y Treasury ETF stands in for "cash" so idle money earns a realistic yield

HALF_SPREAD_BPS = {"SPY": 0.5, "QQQ": 0.5, "IWM": 1.0, "EFA": 1.0, "EEM": 1.0, "TLT": 1.0,
                   "IEF": 1.0, "GLD": 1.0, "SHY": 1.0}


@dataclass(frozen=True)
class DailyCosts:
    slippage_bps: float = 1.0
    spread_mult: float = 1.0
    extra_bps: float = 0.0            # e.g. commission proxy in the stressed case
    sec_fee_bps: float = 0.28         # SEC fee on sells, ~0.28 bp of notional

    def per_side_bps(self, sym: str) -> float:
        return HALF_SPREAD_BPS.get(sym, 2.0) * self.spread_mult + self.slippage_bps + self.extra_bps

    @staticmethod
    def stressed() -> "DailyCosts":
        return DailyCosts(slippage_bps=3.0, spread_mult=2.0, extra_bps=1.0)


def load_daily(start: str = "2005-01-01") -> dict[str, pd.DataFrame]:
    raw = pd.read_pickle(DATA)
    out = {}
    for f in ["Open", "High", "Low", "Close", "Volume"]:
        out[f.lower()] = raw[f].loc[start:].copy()
    return out


def backtest_weights(W: pd.DataFrame, px: dict, costs: DailyCosts | None = None) -> pd.DataFrame:
    """W: target weights decided at each day's close (index = dates, columns = symbols)."""
    costs = costs or DailyCosts()
    o, c = px["open"][W.columns], px["close"][W.columns]
    W = W.reindex(c.index).ffill().fillna(0.0)
    W_held = W.shift(1).fillna(0.0)           # executed at today's open (decided yesterday)
    W_prev = W.shift(2).fillna(0.0)           # held overnight into today's open
    gap = (o / c.shift(1) - 1).fillna(0.0)
    sess = (c / o - 1).fillna(0.0)
    r_gap = (W_prev * gap).sum(axis=1)
    r_sess = (W_held * sess).sum(axis=1)
    dW = (W_held - W_prev).abs()
    cost_bps = pd.Series({s: costs.per_side_bps(s) for s in W.columns})
    sells = (W_prev - W_held).clip(lower=0)
    cost = (dW * cost_bps).sum(axis=1) / 1e4 + (sells.sum(axis=1) * costs.sec_fee_bps / 1e4)
    ret = (1 + r_gap) * (1 + r_sess) - 1 - cost
    return pd.DataFrame({"ret": ret, "turnover": dW.sum(axis=1), "cost": cost,
                         "exposure_risky": W_held.drop(columns=[CASH], errors="ignore").sum(axis=1)})


def stats(ret: pd.Series, turnover: pd.Series | None = None, cost: pd.Series | None = None) -> dict:
    ret = ret.dropna()
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = ret.std() * math.sqrt(252)
    sharpe = ret.mean() / ret.std() * math.sqrt(252) if ret.std() > 0 else 0.0
    dd = (eq / eq.cummax() - 1).min()
    d = {"cagr": cagr, "total": eq.iloc[-1] - 1, "vol": vol, "sharpe": sharpe, "max_dd": dd,
         "calmar": cagr / -dd if dd < 0 else np.nan, "years": yrs,
         "skew": float(ret.skew()), "kurt": float(ret.kurt()) + 3, "n": len(ret)}
    if turnover is not None:
        d["turnover_yr"] = turnover.sum() / yrs
    if cost is not None:
        d["cost_yr"] = cost.sum() / yrs
    return d


def deflated_sharpe(sr_daily: float, n: int, skew: float, kurt: float, trial_srs: list[float]) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio: probability that the true Sharpe
    is > 0 after accounting for the number of strategies tried (trial_srs, daily units)."""
    from statistics import NormalDist
    N = Normal = NormalDist()
    k = max(len(trial_srs), 1)
    var = np.var(trial_srs, ddof=1) if k > 1 else 0.0
    emc = 0.5772156649
    sr0 = math.sqrt(var) * ((1 - emc) * N.inv_cdf(1 - 1 / k) + emc * N.inv_cdf(1 - 1 / (k * math.e))) if k > 1 else 0.0
    denom = math.sqrt(max(1e-12, 1 - skew * sr_daily + (kurt - 1) / 4 * sr_daily ** 2))
    return Normal.cdf((sr_daily - sr0) * math.sqrt(n - 1) / denom)


# ----------------------------------------------------------------------------------------
# Strategies: each returns target weights using only data up to each close.
# ----------------------------------------------------------------------------------------

def w_buy_hold(px, sym="SPY"):
    W = pd.DataFrame(0.0, index=px["close"].index, columns=[sym, CASH])
    W[sym] = 1.0
    return W


def w_sixty_forty(px):
    W = pd.DataFrame(0.0, index=px["close"].index, columns=["SPY", "IEF", CASH])
    W["SPY"], W["IEF"] = 0.6, 0.4
    return W


def w_trend_sma(px, sym="SPY", n=200):
    """Faber-style trend filter: hold `sym` while its close is above its n-day SMA, else cash."""
    c = px["close"][sym]
    on = (c > c.rolling(n).mean()).astype(float)
    W = pd.DataFrame({sym: on, CASH: 1 - on})
    W.iloc[:n] = 0.0
    return W


def rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def w_rsi2_meanrev(px, sym="SPY", entry=10.0):
    """Connors-style short-term mean reversion: buy a 2-day RSI washout in an uptrend
    (close > 200d SMA); exit when the close rises above its 5-day SMA. Idle money in cash."""
    c = px["close"][sym]
    r2, sma200, sma5 = rsi(c, 2), c.rolling(200).mean(), c.rolling(5).mean()
    pos = np.zeros(len(c))
    for i in range(200, len(c)):
        if pos[i - 1] == 0:
            pos[i] = 1.0 if (r2.iloc[i] < entry and c.iloc[i] > sma200.iloc[i]) else 0.0
        else:
            pos[i] = 0.0 if c.iloc[i] > sma5.iloc[i] else 1.0
    on = pd.Series(pos, index=c.index)
    return pd.DataFrame({sym: on, CASH: 1 - on})


def _month_end_mask(idx: pd.DatetimeIndex) -> pd.Series:
    """Last trading day of the month, from the CALENDAR (next business day is in a new month),
    not from the data - otherwise the last row of a truncated dataset would look like a month-end."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    from pandas.tseries.offsets import CustomBusinessDay
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nxt = idx + CustomBusinessDay(calendar=USFederalHolidayCalendar())
    return pd.Series(nxt.month != idx.month, index=idx)


def w_dual_momentum(px, risky=("SPY", "EFA"), safe="IEF", lookback=252):
    """Antonacci-style dual momentum, rebalanced at month-end closes: hold the risky asset with
    the best 12-month return if it beats cash (SHY) over 12 months, otherwise hold bonds."""
    c = px["close"]
    mom = c / c.shift(lookback) - 1
    cols = list(risky) + [safe, CASH]
    W = pd.DataFrame(np.nan, index=c.index, columns=cols)
    for t in c.index[_month_end_mask(c.index).values]:
        m = mom.loc[t]
        if m[list(risky)].isna().any() or pd.isna(m[CASH]):
            continue
        best = m[list(risky)].idxmax()
        row = dict.fromkeys(cols, 0.0)
        row[best if m[best] > m[CASH] else safe] = 1.0
        W.loc[t] = row
    return W.ffill().fillna(0.0)


def w_gtaa(px, assets=("SPY", "EFA", "EEM", "TLT", "GLD"), n=210):
    """Faber GTAA-5: equal weight across asset classes; each sleeve is held only while its close is
    above its ~10-month SMA at month-end, otherwise that sleeve sits in cash."""
    c = px["close"]
    cols = list(assets) + [CASH]
    W = pd.DataFrame(np.nan, index=c.index, columns=cols)
    sma = c[list(assets)].rolling(n).mean()
    for t in c.index[_month_end_mask(c.index).values]:
        if sma.loc[t].isna().any():
            continue
        on = (c.loc[t, list(assets)] > sma.loc[t]).astype(float) / len(assets)
        row = on.to_dict()
        row[CASH] = 1 - on.sum()
        W.loc[t] = row
    return W.ffill().fillna(0.0)


def overnight_only(px, sym="SPY", costs: DailyCosts | None = None) -> pd.DataFrame:
    """Buy at the close (market-on-close), sell at the next open, every day. Its own simulation
    because it trades at the close; costs: one round trip per day."""
    costs = costs or DailyCosts()
    o, c = px["open"][sym], px["close"][sym]
    gap = (o / c.shift(1) - 1).fillna(0.0)
    cost = pd.Series(2 * costs.per_side_bps(sym) / 1e4 + costs.sec_fee_bps / 1e4, index=c.index)
    cost.iloc[0] = 0.0
    return pd.DataFrame({"ret": gap - cost, "turnover": 2.0, "cost": cost, "exposure_risky": 1.0})


# ----------------------------------------------------------------------------------------
# Round 4: turnover as a design constraint (minimum holding period) + purged ML
# ----------------------------------------------------------------------------------------
ASSETS7 = ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD")


def apply_min_hold(enter: pd.Series, stay: pd.Series, min_hold: int) -> pd.Series:
    """0/1 position: enter when `enter`, then hold at least `min_hold` days; after that keep
    holding while `stay` is true. Uses only values up to each day (a simple forward loop)."""
    e, s = enter.fillna(False).values, stay.fillna(False).values
    pos = np.zeros(len(e))
    held = 0
    for i in range(len(e)):
        prev = pos[i - 1] if i else 0.0
        if prev == 0:
            pos[i] = 1.0 if e[i] else 0.0
            held = 1 if e[i] else 0
        else:
            held += 1
            pos[i] = 1.0 if (held <= min_hold or s[i]) else 0.0
            if pos[i] == 0:
                held = 0
    return pd.Series(pos, index=enter.index)


def w_donchian(px, assets=ASSETS7, entry=20, exit_=10, min_hold=5):
    """Turtle-style breakout per asset: enter on a close above the prior 20-day high, exit on a
    close below the prior 10-day low, never before `min_hold` days. Equal weight, idle in cash."""
    c, h, l = px["close"], px["high"], px["low"]
    cols = list(assets) + [CASH]
    W = pd.DataFrame(0.0, index=c.index, columns=cols)
    for a in assets:
        hi = h[a].shift(1).rolling(entry).max()
        lo = l[a].shift(1).rolling(exit_).min()
        pos = apply_min_hold(c[a] > hi, ~(c[a] < lo), min_hold)
        pos[c[a].isna()] = 0.0
        W[a] = pos / len(assets)
    W[CASH] = 1 - W[list(assets)].sum(axis=1)
    return W


def daily_features(px, a: str) -> pd.DataFrame:
    c = px["close"][a]
    lc = np.log(c)
    spy = np.log(px["close"]["SPY"])
    return pd.DataFrame({
        "r1": lc.diff(), "r5": lc.diff(5), "r20": lc.diff(20), "r60": lc.diff(60), "r120": lc.diff(120),
        "vol20": lc.diff().rolling(20).std(), "vol60": lc.diff().rolling(60).std(),
        "d_sma50": c / c.rolling(50).mean() - 1, "d_sma200": c / c.rolling(200).mean() - 1,
        "rsi14": rsi(c, 14), "spy_r20": spy.diff(20), "spy_d200": px["close"]["SPY"] / px["close"]["SPY"].rolling(200).mean() - 1,
    })


def daily_labels(px, a: str, h: int) -> pd.Series:
    """Return earned by a trade decided at close t: from open t+1 to open t+1+h (matches execution)."""
    o = px["open"][a]
    return o.shift(-(1 + h)) / o.shift(-1) - 1


def w_ml_daily(px, assets=ASSETS7, horizon=5, train_days=756, test_days=126, gap=None, margin=0.03, min_hold=None,
               seed=0, return_info=False):
    """Pooled gradient-boosting classifier predicting the sign of the next `horizon`-day return,
    trained walk-forward. `gap` (purge + embargo) drops the last training rows whose labels would
    overlap the test window; gap=0 is the naive (leaky) split, kept for comparison.
    Trading: long when P(up) > 0.5 + margin, hold at least `min_hold` days (default = horizon),
    then stay while P(up) > 0.5. Long-only, equal weight, idle money in cash (SHY)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    gap = horizon + 2 + 5 if gap is None else gap
    min_hold = horizon if min_hold is None else min_hold
    idx = px["close"].index
    X = {a: daily_features(px, a) for a in assets}
    Y = {a: daily_labels(px, a, horizon) for a in assets}
    P = pd.DataFrame(np.nan, index=idx, columns=list(assets))
    starts = range(train_days + gap + 200, len(idx), test_days)
    for s in starts:
        tr = slice(s - gap - train_days, s - gap)
        Xs, ys = [], []
        for a in assets:
            xa, ya = X[a].iloc[tr], Y[a].iloc[tr]
            ok = xa.notna().all(axis=1) & ya.notna()
            Xs.append(xa[ok]); ys.append((ya[ok] > 0).astype(int))
        Xt, yt = pd.concat(Xs), pd.concat(ys)
        if len(Xt) < 500:
            continue
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=100,
                                           l2_regularization=1.0, random_state=seed).fit(Xt.values, yt.values)
        te = slice(s, min(s + test_days, len(idx)))
        for a in assets:
            xa = X[a].iloc[te]
            ok = xa.notna().all(axis=1)
            if ok.any():
                P.loc[xa.index[ok], a] = m.predict_proba(xa[ok].values)[:, 1]
    cols = list(assets) + [CASH]
    W = pd.DataFrame(0.0, index=idx, columns=cols)
    for a in assets:
        pa = P[a]
        pos = apply_min_hold(pa > 0.5 + margin, pa > 0.5, min_hold)
        pos[pa.isna()] = 0.0
        W[a] = pos / len(assets)
    W[CASH] = 1 - W[list(assets)].sum(axis=1)
    first = idx[starts[0]] if len(starts) else idx[-1]
    return (W, P, first) if return_info else W
