"""
Relative volatility: sell the options that are dear on one index, buy them on another.

Bank Nifty options imply more movement than Nifty options, and the ratio between the two
moves around. When it is unusually high this strategy sells Bank Nifty straddles and buys
Nifty straddles for the same money. When it is unusually low it does the reverse.

Equal money on both sides makes it a bet on the ratio alone. A rise in volatility that
hits both in proportion cancels out, and so does time decay. What is left is how the
ratio changes, and which index moves more for the price of its options.

This module holds the trading rules only, so the backtest and a daily paper trading job
can share them.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from vol_arb.data.index_pair import IndexPair
from vol_arb.data.option_history import CALL, PUT, ExpiryChain
from vol_arb.strategies.premium_selling import Leg
from vol_arb.utils.black_scholes import black76_delta

REALIZED_SESSIONS = 21  # about one month


@dataclass(frozen=True)
class VolatilityPairConfig:
    """
    Trading rules, fixed before any Bank Nifty price history was loaded.

    Entry and exit are the defaults that VolatilityMeanReversionStrategy already had. One
    year is the usual period for judging what is normal in pairs trading.
    """
    rule: str = "stretched"         # or 'always sell' or 'always buy' the first index
    hedge: bool = True              # keep each index delta-neutral with its own future
    entry: float = 1.5              # open this many standard deviations from the average
    exit: Optional[float] = 0.5     # close this near to it, None to hold until expiry
    lookback: int = 252             # sessions that define what is normal
    against_realized: bool = False  # judge the ratio after dividing by the realized one
    min_days: int = 7               # trade and measure a month at least this far away
    hold_to_expiry: bool = True     # False closes once `min_days` is no longer met
    delta: float = 0.50             # 0.50 is a straddle, 0.25 a strangle
    match: str = "premium"          # same money on both sides, or same index 'value'
    hedge_band: float = 0.0         # leave the hedge alone until it is off by this much
    min_contracts: int = 100        # each option must have traded this much that day

    def __post_init__(self):
        if self.rule not in ("stretched", "always sell", "always buy"):
            raise ValueError("rule must be 'stretched', 'always sell' or 'always buy'")
        if self.match not in ("premium", "value"):
            raise ValueError("match must be 'premium' or 'value'")
        if self.exit is not None and not self.exit < self.entry:
            raise ValueError("exit must be closer to the average than entry")
        if not 0 < self.delta <= 0.50:
            raise ValueError("delta must be above 0 and at most 0.50")

    @property
    def label(self) -> str:
        """Readable name, such as 'stretched ratio, hedged daily'."""
        rule = "stretched ratio" if self.rule == "stretched" else f"{self.rule} the first index"
        return f"{rule}, {'hedged daily' if self.hedge else 'unhedged'}"


class VolatilityPairStrategy:
    """
    Decides once a day at the close which index's options to be short.

    1. Measure the ratio of at-the-money volatilities for the same month
    2. Compare it with its own past year, in standard deviations
    3. Beyond `entry`, sell the dear side and buy the other. Back within `exit`, close
    4. Still beyond `entry` when the options expire: open the next month
    """

    MAX_DELTA_GAP = 0.10  # skip the trade if no strike comes this close to the target
    MIN_READINGS = 0.8    # share of the lookback that must have a reading

    def __init__(self, config: Optional[VolatilityPairConfig] = None):
        """
        Args:
            config: Trading rules. If None, uses defaults
        """
        self.config = config or VolatilityPairConfig()

    def stretch(self, pair: IndexPair) -> pd.Series:
        """
        Distance of each day's ratio from its average over the sessions before it, in
        standard deviations. Works on logarithms, so 1.5 to 1.2 is as far as 1.2 to 0.96.
        """
        ratio = pair.implied(self.config.min_days)["ratio"]
        if self.config.against_realized:
            ratio = ratio / pair.realized_ratio(REALIZED_SESSIONS)
        middle, width = self.usual(ratio)
        return (np.log(ratio) - middle) / width

    def usual(self, ratio: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """Average and standard deviation of the log ratio over the sessions before each day."""
        lookback = self.config.lookback
        past = np.log(ratio).shift(1).rolling(
            lookback, min_periods=int(np.ceil(self.MIN_READINGS * lookback)))
        return past.mean(), past.std()

    def opens(self, stretch: float) -> int:
        """
        Decide what to open when nothing is open.

        Args:
            stretch: One day's reading, NaN if there was none

        Returns:
            -1 to sell the first index's options and buy the second's, +1 for the
            reverse, 0 to stay out
        """
        if self.config.rule != "stretched":
            return -1 if self.config.rule == "always sell" else 1
        if abs(stretch) >= self.config.entry:
            return -1 if stretch > 0 else 1
        return 0

    def closes(self, direction: int, stretch: float) -> bool:
        """Whether the ratio behind an open pair is back to normal. No reading, no change."""
        config = self.config
        return (config.rule == "stretched" and config.exit is not None
                and direction * stretch > -config.exit)

    def select_legs(self, chain: ExpiryChain, side: int) -> Tuple[List[Leg], str]:
        """
        Choose the put and the call to open for one index.

        Args:
            chain: The expiry to trade, at today's close
            side: +1 to buy, -1 to sell

        Returns:
            (legs, reason). Legs are empty when there is no trade, and the reason says why
        """
        config, (strikes, vols) = self.config, chain.smile
        if not strikes.size:
            return [], "no live prices"
        call_delta = black76_delta(chain.forward, chain.strikes, chain.years,
                                   np.interp(chain.strikes, strikes, vols))
        live = {kind: (chain.contracts[kind] >= config.min_contracts)
                & np.isfinite(chain.price[kind]) for kind in (PUT, CALL)}
        if config.delta == 0.50:  # a straddle needs both options at one strike
            live[PUT] = live[CALL] = live[PUT] & live[CALL]
        legs = []
        for kind, delta in ((PUT, 1.0 - call_delta), (CALL, call_delta)):
            gap = np.where(live[kind], np.abs(delta - config.delta), np.inf)
            best = int(np.argmin(gap))
            if gap[best] > self.MAX_DELTA_GAP:
                return [], f"no liquid {kind} near {config.delta:.0%} delta"
            legs.append(Leg(side, float(chain.strikes[best]), kind, float(delta[best])))
        return legs, ""
