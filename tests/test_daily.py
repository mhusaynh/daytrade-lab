"""Look-ahead and accounting tests for the daily portfolio backtester."""
import numpy as np
import pandas as pd
import pytest

from daytrade_lab import daily as D


@pytest.fixture(scope="module")
def px():
    return D.load_daily("2005-01-01")


@pytest.mark.parametrize("fn", [D.w_trend_sma, D.w_rsi2_meanrev, D.w_dual_momentum, D.w_gtaa])
def test_weights_do_not_use_future_data(px, fn):
    full = fn(px)
    for cut in ["2012-06-29", "2020-03-16"]:
        trunc_px = {k: v.loc[:cut] for k, v in px.items()}
        part = fn(trunc_px)
        pd.testing.assert_frame_equal(full.loc[:cut, part.columns], part, check_freq=False)


def test_buy_hold_matches_price_return_without_costs(px):
    W = D.w_buy_hold(px)
    zero = D.DailyCosts(slippage_bps=0, spread_mult=0, sec_fee_bps=0)
    r = D.backtest_weights(W, px, zero)["ret"]
    c, o = px["close"]["SPY"], px["open"]["SPY"]
    # bought at the 2nd day's open, held to the end
    assert (1 + r).prod() == pytest.approx(c.iloc[-1] / o.iloc[1], rel=1e-9)


def test_trade_timing_and_costs(px):
    W = pd.DataFrame(0.0, index=px["close"].index, columns=["SPY", D.CASH])
    W.iloc[10:, 0] = 1.0                       # decide to buy at the close of day 10
    out = D.backtest_weights(W, px)
    assert out["turnover"].iloc[10] == 0 and out["turnover"].iloc[11] == 1.0   # traded at day 11's open
    assert out["cost"].iloc[11] == pytest.approx(D.DailyCosts().per_side_bps("SPY") / 1e4)
    # day 11: no overnight exposure, only the session return
    c, o = px["close"]["SPY"], px["open"]["SPY"]
    assert out["ret"].iloc[11] == pytest.approx(c.iloc[11] / o.iloc[11] - 1 - out["cost"].iloc[11])
