"""
Two indexes side by side: how much movement the options on each imply.

Bank Nifty and Nifty options are in the same NSE files and have monthly expiries in the
same calendar months, so on any day the two can be compared month for month.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from vol_arb.data.option_history import DataError, ExpiryChain, OptionHistory


class IndexPair:
    """
    Implied and realized volatility of one index against another's.

    `first` is the index whose volatility goes on top of the ratio.

    Example:
        >>> nse = NSEBhavcopy(symbols=("NIFTY", "BANKNIFTY"))
        >>> bank, nifty = (OptionHistory(nse.load("2011-01-01", "2026-12-29", symbol))
        ...                for symbol in ("BANKNIFTY", "NIFTY"))
        >>> IndexPair(bank, nifty).implied(min_days=7)["ratio"]
    """

    # An at-the-money reading needs live prices this close on both sides of the forward.
    MAX_STRIKE_GAP = 0.025

    def __init__(self, first: OptionHistory, second: OptionHistory):
        """
        Args:
            first: History of the index on top of the ratio
            second: History of the index below it. Either may start later than the
                other, but from then on both must have every day
        """
        begin = max(first.days[0], second.days[0])
        ours, theirs = first.days[first.days >= begin], second.days[second.days >= begin]
        if not ours.equals(theirs):
            odd = ours.symmetric_difference(theirs)
            raise DataError(f"{len(odd)} days are in only one of the two histories, "
                            f"starting with {odd[0]:%Y-%m-%d}")
        self.first, self.second, self.days = first, second, ours
        self._implied: Dict[int, pd.DataFrame] = {}

    def expiries(
        self, day: pd.Timestamp, min_days: int
    ) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
        """
        The nearest calendar month in which both indexes expire `min_days` or more from
        now, as (first's expiry, second's expiry). They can differ: through most of 2024
        Bank Nifty expired a day before Nifty.
        """
        ours, theirs = ({e.to_period("M"): e for e in history.monthly_expiries(day)}
                        for history in (self.first, self.second))
        for month in sorted(ours.keys() & theirs.keys()):
            if (min(ours[month], theirs[month]) - day).days >= min_days:
                return ours[month], theirs[month]
        return None

    def implied(self, min_days: int) -> pd.DataFrame:
        """
        At-the-money implied volatility at every close, for the month `expiries` picks.

        Args:
            min_days: Calendar days the month must still have to run

        Returns:
            Columns first, second and ratio, NaN on days without a reliable reading
        """
        if min_days not in self._implied:
            rows = []
            for day in self.days:
                expiries = self.expiries(day, min_days)
                rows.append([np.nan, np.nan] if expiries is None else [
                    self._at_the_money(history.chain(day, expiry))
                    for history, expiry in zip((self.first, self.second), expiries)])
            table = pd.DataFrame(rows, index=self.days, columns=["first", "second"])
            table["ratio"] = table["first"] / table["second"]
            self._implied[min_days] = table
        return self._implied[min_days]

    def _at_the_money(self, chain: ExpiryChain) -> float:
        strikes, _ = chain.smile
        distance = strikes / chain.forward - 1.0
        below, above = distance[distance < 0], distance[distance >= 0]
        if not below.size or not above.size:
            return np.nan
        if max(-below.max(), above.min()) > self.MAX_STRIKE_GAP:
            return np.nan
        return chain.atm_volatility

    def realized_ratio(self, sessions: int) -> pd.Series:
        """Ratio of the volatility each index's future has shown over recent sessions."""
        moves = pd.concat([np.log1p(history.futures_returns())
                           for history in (self.first, self.second)], axis=1)
        size = np.sqrt((moves ** 2).rolling(sessions).sum())
        return (size.iloc[:, 0] / size.iloc[:, 1]).reindex(self.days)
