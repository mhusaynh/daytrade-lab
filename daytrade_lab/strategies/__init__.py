from .buy_hold import BuyAndHold
from .orb import OpeningRangeBreakout
from .vwap_mr import VWAPMeanReversion
from .momentum import IntradayMomentum
from .ml_signal import MLSignal
from .orb_filtered import FilteredORB
from .ml_costaware import CostAwareML

ALL = {c.name: c for c in [OpeningRangeBreakout, VWAPMeanReversion, IntradayMomentum, MLSignal]}

IDEAS = {c.name: c for c in [FilteredORB, CostAwareML]}
