"""Run a strategy in PAPER mode (never real money).

Offline replay through the local simulator (no account needed):
    python scripts/paper_trade.py --strategy orb --symbol SPY --replay-days 5

Live market hours, local simulator, real-time yfinance bars:
    python scripts/paper_trade.py --strategy orb --symbol SPY --broker localsim

Live market hours, Alpaca PAPER account (put your paper keys in .env first):
    python scripts/paper_trade.py --strategy orb --symbol SPY --broker alpaca_paper

Kill switch: `touch state/KILL` (or the dashboard button) -> flatten and halt. Delete the file to re-arm
(the running process stays halted; restart it deliberately).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid thread oversubscription (sklearn/BLAS)

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from daytrade_lab.config import RiskConfig  # noqa: E402
from daytrade_lab.data import update_cache  # noqa: E402
from daytrade_lab.live.brokers import AlpacaPaperBroker, LocalSimBroker  # noqa: E402
from daytrade_lab.live.runner import PaperRunner, history_for  # noqa: E402
from daytrade_lab.strategies import ALL  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="orb", choices=list(ALL))
    ap.add_argument("--symbol", default="SPY")
    ap.add_argument("--interval", default="5m", choices=["1m", "5m", "15m"])
    ap.add_argument("--params", default=None, help='JSON, e.g. \'{"or_minutes": 30, "stop": "range", "side": "both"}\'')
    ap.add_argument("--broker", default="localsim", choices=["localsim", "alpaca_paper"])
    ap.add_argument("--replay-days", type=int, default=0, help="offline replay of the last N cached days")
    ap.add_argument("--poll", type=int, default=20)
    a = ap.parse_args()

    cls = ALL[a.strategy]
    params = json.loads(a.params) if a.params else cls.grid(5)[0]
    strat = cls(**params)
    try:
        update_cache(a.symbol, a.interval)        # refresh + grow the local cache
    except Exception as e:
        print("data refresh failed, using cache:", e)

    if a.replay_days:
        hist = history_for(a.symbol, a.interval, 40 + a.replay_days)
        days = sorted(set(hist.index.date))
        warm = hist[pd.Index(hist.index.date).isin(days[:-a.replay_days])]
        test = hist[pd.Index(hist.index.date).isin(days[-a.replay_days:])]
        strat.fit(warm, 5)
        broker = LocalSimBroker()
        r = PaperRunner(a.symbol, strat, a.interval, broker, mode="replay", risk=RiskConfig())
        r.warmup(warm.iloc[-200:])
        r.replay(test)
        print(f"replay run {r.rid}: {len(test)} bars, final equity {broker.equity():,.2f}, "
              f"position {broker.position(a.symbol)}")
        sys.exit(0)

    broker = AlpacaPaperBroker() if a.broker == "alpaca_paper" else LocalSimBroker()
    hist = history_for(a.symbol, a.interval, 40)
    strat.fit(hist, 5)
    r = PaperRunner(a.symbol, strat, a.interval, broker, mode="live")
    r.warmup(hist.iloc[-200:])
    r.run_live(a.poll)
