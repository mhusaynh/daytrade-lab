"""Market data: download, cache and clean intraday bars.

Bars are indexed by their *start* time in America/New_York and contain
open/high/low/close/volume for the regular session only (09:30-16:00 ET).

Sources
-------
* yfinance (no key): 1m ~7 days, 5m/15m ~60 days, 1h ~730 days.
* Alpaca (needs your paper keys in .env): years of 1m/5m bars via the free IEX feed.

The cache merges new downloads with old files, so running `scripts/fetch_data.py`
regularly grows the 5-minute history beyond yfinance's 60-day window.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TZ = "America/New_York"
YF_PERIOD = {"1m": "7d", "5m": "60d", "15m": "60d", "30m": "60d", "1h": "730d"}
BAR_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].copy()
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df.index = idx.tz_convert(TZ)
    df.index.name = "ts"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    t = df.index.time
    df = df[(t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())]
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df["close"] > 0) & (df["volume"] >= 0)]
    return df.astype(float)


def download_yf(symbol: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(symbol, interval=interval, period=YF_PERIOD[interval], progress=False,
                      auto_adjust=False, prepost=False, threads=False)
    if raw.empty:
        raise RuntimeError(f"yfinance returned no data for {symbol} {interval}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    # The last bar of today may still be forming; drop bars that haven't closed yet.
    df = _clean(raw)
    now = pd.Timestamp.now(tz=TZ)
    return df[df.index + pd.Timedelta(minutes=BAR_MINUTES[interval]) <= now]


def download_alpaca(symbol: str, interval: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Historical bars from Alpaca's free IEX feed (requires keys in .env)."""
    from dotenv import load_dotenv
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from alpaca.data.enums import Adjustment, DataFeed

    load_dotenv()
    client = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    mins = BAR_MINUTES[interval]
    tf = TimeFrame(1, TimeFrameUnit.Hour) if mins == 60 else TimeFrame(mins, TimeFrameUnit.Minute)
    req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf, start=pd.Timestamp(start),
                           end=pd.Timestamp(end) if end else None, feed=DataFeed.IEX,
                           adjustment=Adjustment.SPLIT)   # split-adjusted, so no fake gaps at splits
    df = client.get_stock_bars(req).df
    if df.empty:
        raise RuntimeError(f"Alpaca returned no data for {symbol}")
    df = df.xs(symbol, level="symbol")
    return _clean(df)


def cache_path(symbol: str, interval: str) -> Path:
    return DATA_DIR / f"{symbol}_{interval}.csv"


def update_cache(symbol: str, interval: str, source: str = "yf", **kw) -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    new = download_yf(symbol, interval) if source == "yf" else download_alpaca(symbol, interval, **kw)
    p = cache_path(symbol, interval)
    if p.exists():
        old = load(symbol, interval)
        new = pd.concat([old, new])
        new = new[~new.index.duplicated(keep="last")].sort_index()
    new.to_csv(p)
    return new


def load(symbol: str, interval: str) -> pd.DataFrame:
    p = cache_path(symbol, interval)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run scripts/fetch_data.py first")
    df = pd.read_csv(p, index_col="ts")
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    return df


def drop_incomplete_days(df: pd.DataFrame, interval: str, min_frac: float = 0.8) -> pd.DataFrame:
    """Remove days with too few bars (data gaps). Half-days (e.g. day after Thanksgiving)
    have ~54% of bars and are dropped too, keeping the session model simple."""
    full = 390 / BAR_MINUTES[interval]
    counts = df.groupby(df.index.date).size()
    good = counts[counts >= min_frac * full].index
    return df[pd.Index(df.index.date).isin(good)]


# Share of consolidated volume printed on IEX, measured on the Sep-Nov 2026 overlap with yfinance
# (scripts in REPORT.md). Used to rescale IEX volume so the sqrt market-impact model isn't ~5x too high.
IEX_VOLUME_SHARE = {"SPY": 0.034, "QQQ": 0.016, "IWM": 0.051, "AAPL": 0.041, "MSFT": 0.047,
                    "NVDA": 0.038, "AMZN": 0.047, "TSLA": 0.024}


def load_iex(symbol: str) -> pd.DataFrame:
    """5m bars from Alpaca IEX (scripts/fetch_data.py --source alpaca), volume rescaled to the full tape."""
    p = DATA_DIR / f"{symbol}_5m_iex.csv"
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    df.index.name = "ts"
    df["volume"] = df["volume"] / IEX_VOLUME_SHARE.get(symbol, 0.03)
    return drop_incomplete_days(df, "5m")
