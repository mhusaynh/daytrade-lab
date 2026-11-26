"""Download / extend cached intraday bars. Run it regularly (e.g. weekly) to grow the
5-minute history past yfinance's 60-day window.

    python scripts/fetch_data.py                       # default universe, 5m + 1h, yfinance
    python scripts/fetch_data.py --source alpaca --start 2021-01-01 --intervals 5m   # needs .env keys -> data/*_5m_iex.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from daytrade_lab.data import DATA_DIR, download_alpaca, update_cache  # noqa: E402

UNIVERSE = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    ap.add_argument("--intervals", nargs="*", default=["5m", "1h"])
    ap.add_argument("--source", default="yf", choices=["yf", "alpaca"])
    ap.add_argument("--start", default="2021-01-01")
    a = ap.parse_args()
    for s in a.symbols:
        for iv in a.intervals:
            if a.source == "alpaca":   # separate file: IEX volume differs from the consolidated tape
                df = download_alpaca(s, iv, start=a.start)
                DATA_DIR.mkdir(exist_ok=True)
                df.to_csv(DATA_DIR / f"{s}_{iv}_iex.csv")
            else:
                df = update_cache(s, iv)
            print(f"{s:5s} {iv:3s} {len(df):6d} bars  {df.index[0].date()} -> {df.index[-1].date()}")
