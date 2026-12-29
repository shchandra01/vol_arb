"""
Defined-risk premium selling on an index: iron condors and put spreads.

Index options usually cost more than the moves that follow justify. This strategy
sells that premium and buys further out-of-the-money options against it, so the
most it can lose on a trade is known on the day it is opened.

This module holds the trading rules only: which strikes to open and when to close.
It reads one day's closing chain at a time, so the backtest and a daily paper
trading job can share it.
"""

from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from vol_arb.data.option_history import CALL, PUT, ExpiryChain

STRUCTURES = {
    "iron_condor": (PUT, CALL),
    "put_spread": (PUT,),
}


class Leg(NamedTuple):
    """One option in a position."""
    side: int            # -1 sold, +1 bought
    strike: float
    option_type: str     # 'CE' or 'PE'
    delta: float = np.nan


@dataclass(frozen=True)
class PremiumSellingConfig:
    """
    Trading rules.

    The defaults are the usual textbook settings. They were fixed before any NSE
    price was loaded and are not the result of a search.
    """
    structure: str = "iron_condor"          # or 'put_spread'
    cycle: str = "weekly"                   # or 'monthly'
    short_delta: float = 0.20               # sell about a 1-in-5 chance of finishing ITM
    wing_delta: Optional[float] = 0.05      # buy this as crash cover, None for no cover
    profit_target: Optional[float] = 0.50   # close once this share of the credit is earned
    stop_loss: Optional[float] = 2.0        # close once this multiple of the credit is lost
    min_contracts: int = 100                # each leg must have traded this much that day

    def __post_init__(self):
        if self.structure not in STRUCTURES:
            raise ValueError(f"structure must be one of {sorted(STRUCTURES)}")
        if self.cycle not in ("weekly", "monthly"):
            raise ValueError("cycle must be 'weekly' or 'monthly'")
        if self.wing_delta is not None and not self.wing_delta < self.short_delta:
            raise ValueError("wing_delta must be smaller than short_delta")

    @property
    def label(self) -> str:
        """Readable name, such as 'weekly iron condor, managed'."""
        managed = self.profit_target is not None or self.stop_loss is not None
        kind = self.structure.replace("_", " ")
        cover = "" if self.wing_delta is not None else " without wings"
        return f"{self.cycle} {kind}{cover}, {'managed' if managed else 'held to expiry'}"


class PremiumSellingStrategy:
    """
    Picks strikes by delta and decides exits once a day at the close.

    1. On expiry day, move into the next weekly or monthly expiry
    2. Sell the put (and call) whose delta is nearest `short_delta`
    3. Buy the further option whose delta is nearest `wing_delta`
    4. At each close, take profit or stop out, otherwise hold to cash settlement
    """

    MAX_DELTA_GAP = 0.10  # skip the trade if no strike comes this close to the target

    def __init__(self, config: Optional[PremiumSellingConfig] = None):
        """
        Args:
            config: Trading rules. If None, uses defaults
        """
        self.config = config or PremiumSellingConfig()

    def select_legs(self, chain: ExpiryChain) -> Tuple[List[Leg], str]:
        """
        Choose the strikes to open from one day's closing chain.

        Args:
            chain: The expiry to trade, at today's close

        Returns:
            (legs, reason). Legs are empty when there is no trade, and the reason
            says why
        """
        legs: List[Leg] = []
        for option_type in STRUCTURES[self.config.structure]:
            side_legs, reason = self._select_side(chain, option_type)
            if not side_legs:
                return [], reason
            legs.extend(side_legs)
        return legs, ""

    def _select_side(self, chain: ExpiryChain, option_type: str) -> Tuple[List[Leg], str]:
        config, strikes = self.config, chain.strikes
        outward = 1.0 if option_type == CALL else -1.0
        delta = np.abs(chain.delta(option_type))
        tradable = (
            (chain.contracts[option_type] >= config.min_contracts)
            & np.isfinite(delta)
            & (outward * (strikes - chain.forward) > 0)
        )
        if not tradable.any():
            return [], f"no liquid out-of-the-money {option_type}"

        short = self._nearest(delta, tradable, config.short_delta)
        if abs(delta[short] - config.short_delta) > self.MAX_DELTA_GAP:
            return [], f"no {option_type} strike near {config.short_delta:.0%} delta"
        legs = [Leg(-1, float(strikes[short]), option_type, float(delta[short]))]

        if config.wing_delta is not None:
            price = chain.price[option_type]
            further = tradable & (outward * (strikes - strikes[short]) > 0) & (price < price[short])
            if not further.any():
                return [], f"no liquid {option_type} wing beyond the short strike"
            wing = self._nearest(delta, further, config.wing_delta)
            legs.append(Leg(+1, float(strikes[wing]), option_type, float(delta[wing])))
        return legs, ""

    @staticmethod
    def _nearest(delta: np.ndarray, allowed: np.ndarray, target: float) -> int:
        return int(np.argmin(np.where(allowed, np.abs(delta - target), np.inf)))

    def exit_reason(self, credit: float, profit: float) -> Optional[str]:
        """
        Decide at a close whether to get out.

        Args:
            credit: Premium received per unit when the trade was opened
            profit: Profit per unit so far, at closing prices and before costs

        Returns:
            'profit target', 'stop loss', or None to keep holding
        """
        target, stop = self.config.profit_target, self.config.stop_loss
        if target is not None and profit >= target * credit:
            return "profit target"
        if stop is not None and profit <= -stop * credit:
            return "stop loss"
        return None
