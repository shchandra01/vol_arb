"""
Day-by-day option chains for a backtest, built from end-of-day price rows.

Takes the rows produced by vol_arb.data.nse_bhavcopy and answers the questions a
backtest asks: which expiries were listed on a day, what each strike closed at,
what the forward, implied volatility and delta were, and where an expiry settled.

Everything about a day comes from that day's rows only, so a strategy that sees
one ExpiryChain cannot see the future.
"""

from functools import cached_property
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from vol_arb.utils.black_scholes import (
    black76_delta,
    black76_implied_volatility,
    black76_price,
)

CALL, PUT = "CE", "PE"
_NAMES = {CALL: "call", PUT: "put"}


class DataError(RuntimeError):
    """The price history lacks something the backtest cannot do without."""


class Mark(NamedTuple):
    """Price used to value a leg, and where it came from."""
    price: float
    source: str  # 'traded', 'settlement' or 'model'


class ExpiryChain:
    """
    Every strike of one expiry at one day's close.

    `price` holds closing prices of contracts that traded that day and NaN for the
    rest. `settle` is the exchange's own daily value, which exists either way.
    """

    def __init__(
        self,
        day: pd.Timestamp,
        expiry: pd.Timestamp,
        strikes: np.ndarray,
        price: Dict[str, np.ndarray],
        settle: Dict[str, np.ndarray],
        contracts: Dict[str, np.ndarray],
        rate: float,
        future: float = np.nan,
    ):
        self.day = day
        self.expiry = expiry
        self.strikes = strikes
        self.price = price
        self.settle = settle
        self.contracts = contracts
        self.rate = rate
        self.future = future
        self.years = (expiry - day).days / 365.0
        self._volatility: Dict[str, np.ndarray] = {}

    @cached_property
    def forward(self) -> float:
        """
        Forward for this expiry from put-call parity, as the median over the seven
        strikes nearest the money. Weekly expiries have no future to read it from.
        """
        gap = self.price[CALL] - self.price[PUT]
        both = np.flatnonzero(np.isfinite(gap))
        if both.size == 0:
            return self.future
        nearest = both[np.argsort(np.abs(gap[both]), kind="stable")[:7]]
        implied = self.strikes[nearest] + np.exp(self.rate * self.years) * gap[nearest]
        return float(np.median(implied))

    def volatility(self, option_type: str) -> np.ndarray:
        """Implied volatility per strike, NaN where the contract did not trade."""
        if option_type not in self._volatility:
            self._volatility[option_type] = black76_implied_volatility(
                self.price[option_type], self.forward, self.strikes, self.years,
                self.rate, _NAMES[option_type])
        return self._volatility[option_type]

    def delta(self, option_type: str) -> np.ndarray:
        """Delta per strike at its own implied volatility."""
        return black76_delta(self.forward, self.strikes, self.years,
                             self.volatility(option_type), _NAMES[option_type])

    @cached_property
    def smile(self) -> Tuple[np.ndarray, np.ndarray]:
        """Strikes and implied volatilities of out-of-the-money options."""
        below = self.strikes < self.forward
        vols = np.where(below, self.volatility(PUT), self.volatility(CALL))
        known = np.isfinite(vols)
        return self.strikes[known], vols[known]

    @cached_property
    def atm_volatility(self) -> float:
        """Implied volatility at the forward."""
        strikes, vols = self.smile
        return float(np.interp(self.forward, strikes, vols)) if strikes.size else np.nan

    def mark(self, strike: float, option_type: str) -> Mark:
        """
        Value one contract: its closing price if it traded, else the exchange's
        settlement value, else a model price off the rest of the smile.
        """
        i = int(np.searchsorted(self.strikes, strike))
        if i < self.strikes.size and self.strikes[i] == strike:
            if np.isfinite(self.price[option_type][i]):
                return Mark(float(self.price[option_type][i]), "traded")
            if self.settle[option_type][i] > 0:
                return Mark(float(self.settle[option_type][i]), "settlement")
        strikes, vols = self.smile
        if not strikes.size:
            raise DataError(f"no usable prices for {self.expiry:%Y-%m-%d} on {self.day:%Y-%m-%d}")
        vol = np.interp(strike, strikes, vols)
        return Mark(float(black76_price(self.forward, strike, self.years, self.rate, vol,
                                        _NAMES[option_type])), "model")


class OptionHistory:
    """
    Random access to option chains over a whole price history of one index.

    Example:
        >>> history = OptionHistory(NSEBhavcopy().load("2019-02-01", "2024-12-31"))
        >>> chain = history.chain(history.days[0], history.expiries(history.days[0])[0])
        >>> chain.forward, chain.atm_volatility
    """

    def __init__(self, data: pd.DataFrame, rate: float = 0.065):
        """
        Args:
            data: Rows in the columns of vol_arb.data.nse_bhavcopy, one index only
            rate: Interest rate for discounting. It barely matters: over a month,
                1 point of rate moves an option's value by less than 0.1%
        """
        if data["symbol"].nunique() != 1:
            raise ValueError("OptionHistory needs exactly one symbol")
        self.rate = rate
        options = data[data["kind"] == "OPT"].sort_values(
            ["date", "expiry", "strike"], kind="stable")
        self._strike = options["strike"].to_numpy(float)
        self._is_call = (options["option_type"] == CALL).to_numpy()
        self._contracts = options["contracts"].to_numpy(float)
        self._close = options["close"].to_numpy(float)
        self._settle = options["settle"].to_numpy(float)
        self._underlying = options["underlying"].to_numpy(float)

        days = options["date"].to_numpy("datetime64[D]")
        expiries = options["expiry"].to_numpy("datetime64[D]")
        edges = np.flatnonzero((days[1:] != days[:-1]) | (expiries[1:] != expiries[:-1])) + 1
        starts, stops = np.r_[0, edges], np.r_[edges, len(options)]
        self._rows: Dict[Tuple[pd.Timestamp, pd.Timestamp], slice] = {}
        self._expiries: Dict[pd.Timestamp, List[pd.Timestamp]] = {}
        for start, stop in zip(starts, stops):
            day, expiry = pd.Timestamp(days[start]), pd.Timestamp(expiries[start])
            self._rows[day, expiry] = slice(start, stop)
            self._expiries.setdefault(day, []).append(expiry)
        self.days = pd.DatetimeIndex(sorted(self._expiries))

        futures = data[data["kind"] == "FUT"]
        self.futures = futures.sort_values(["date", "expiry"]).reset_index(drop=True)
        self._future = {
            (row.date, row.expiry): (row.close, row.settle)
            for row in self.futures.itertuples()
        }
        self._chains: Dict[Tuple[pd.Timestamp, pd.Timestamp], ExpiryChain] = {}

    # ----------------------------------------------------------------- chains
    def expiries(self, day: pd.Timestamp) -> List[pd.Timestamp]:
        """Expiries listed on a day, nearest first."""
        return self._expiries[day]

    def has_chain(self, day: pd.Timestamp, expiry: pd.Timestamp) -> bool:
        """Whether an expiry was listed on a day."""
        return (day, expiry) in self._rows

    def chain(self, day: pd.Timestamp, expiry: pd.Timestamp) -> ExpiryChain:
        """All strikes of one expiry at one day's close."""
        key = (day, expiry)
        if key not in self._chains:
            if key not in self._rows:
                raise DataError(f"expiry {expiry:%Y-%m-%d} is not listed on {day:%Y-%m-%d}")
            rows = self._rows[key]
            strikes = np.unique(self._strike[rows])
            price, settle, contracts = {}, {}, {}
            for option_type in (CALL, PUT):
                side = self._is_call[rows] == (option_type == CALL)
                at = np.searchsorted(strikes, self._strike[rows][side])
                traded = self._contracts[rows][side]
                close = self._close[rows][side]
                for target, values in (
                    (price, np.where((traded > 0) & (close > 0), close, np.nan)),
                    (settle, self._settle[rows][side]),
                    (contracts, traded),
                ):
                    column = np.full(strikes.size, 0.0 if target is contracts else np.nan)
                    column[at] = values
                    target[option_type] = column
            future = self._future.get(key, (np.nan, np.nan))[0]
            self._chains[key] = ExpiryChain(
                day, expiry, strikes, price, settle, contracts, self.rate, future)
        return self._chains[key]

    # --------------------------------------------------------------- calendar
    def schedule(self, cycle: str) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """
        Roll dates: on each expiry day, move into the next expiry.

        Expiries are read from the listed contracts, never from a weekday rule, so
        holidays and the 2025 move from Thursday to Tuesday need no special cases.

        Args:
            cycle: 'weekly' takes the next expiry if it is within 10 days (so the
                schedule starts when weekly options did). 'monthly' goes from one
                month's last expiry to the next month's

        Returns:
            (entry day, expiry) pairs whose expiry falls inside the history
        """
        pairs = []
        for day in self.days:
            listed = self._expiries[day]
            if listed[0] != day:
                continue
            later = [e for e in listed if e > day]
            if cycle == "weekly":
                target = later[0] if later and (later[0] - day).days <= 10 else None
            elif cycle == "monthly":
                month = day.to_period("M")
                if any(e.to_period("M") == month for e in later):
                    continue
                following = [e for e in later if e.to_period("M") == month + 1]
                target = following[-1] if following else None
            else:
                raise ValueError("cycle must be 'weekly' or 'monthly'")
            if target is not None and target <= self.days[-1]:
                pairs.append((day, target))
        return pairs

    def follow_expiry(
        self, expiry: pd.Timestamp, previous: pd.Timestamp, day: pd.Timestamp
    ) -> pd.Timestamp:
        """
        Current expiry date of a contract held since `previous`.

        NSE re-dates live contracts when a holiday is declared or the expiry weekday
        changes. The old date then vanishes from the file and a new one appears.
        """
        if self.has_chain(day, expiry):
            return expiry
        before = set(self._expiries[previous])
        moved = [e for e in self._expiries[day]
                 if e not in before and abs((e - expiry).days) <= 7]
        if len(moved) != 1:
            raise DataError(
                f"expiry {expiry:%Y-%m-%d} disappeared on {day:%Y-%m-%d} and "
                f"{len(moved)} new expiries could replace it")
        return moved[0]

    def settlement(self, expiry: pd.Timestamp) -> float:
        """Index level an expiry was settled at, from the expiry day's own file."""
        return self.settlement_sources(expiry)[0][1]

    def settlement_sources(self, expiry: pd.Timestamp) -> List[Tuple[str, float]]:
        """
        Every reading of the final settlement level available on expiry day, best
        first: the index close printed in the newer files, the final settlement of
        the future expiring that day, the single value the exchange prints as the
        settlement price of every expiring option, then put-call parity.
        """
        if not self.has_chain(expiry, expiry):
            raise DataError(f"no file for expiry day {expiry:%Y-%m-%d}")
        rows = self._rows[expiry, expiry]
        found = []
        underlying = self._underlying[rows]
        if np.nanmax(underlying, initial=0) > 0:
            found.append(("index close", float(np.nanmedian(underlying))))
        future = self._future.get((expiry, expiry), (np.nan, np.nan))[1]
        if future > 0:
            found.append(("future", float(future)))
        printed = self._settle[rows]
        printed = printed[printed > 0]
        if printed.size and np.ptp(printed) == 0:
            found.append(("option settlement", float(printed[0])))
        parity = self.chain(expiry, expiry).forward
        if np.isfinite(parity):
            found.append(("parity", float(parity)))
        if not found:
            raise DataError(f"no settlement level for {expiry:%Y-%m-%d}")
        return found

    # ------------------------------------------------------------- benchmarks
    def futures_returns(self) -> pd.Series:
        """
        Daily return of the nearest index future, rolling on expiry day.

        This is the index return over and above the cost of financing it, so it
        compares directly with an option strategy's profit before interest.
        """
        wide = self.futures.pivot(index="date", columns="expiry", values="settle")
        change = wide / wide.shift(1) - 1.0
        out = {}
        for day, row in change.iloc[1:].iterrows():
            usable = row[(row.index >= day) & row.notna()]
            if len(usable):
                out[day] = usable.iloc[0]
        return pd.Series(out, name="nifty_futures", dtype=float)

    def missing_sessions(self) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """
        Pairs of neighbouring days with a trading session missing between them.

        Each file states the change in open interest since the previous session, so
        today's open interest less today's change must equal yesterday's figure.
        """
        columns = ["date", "expiry", "open_interest", "change_in_oi"]
        rows = self.futures[columns].copy()
        rows["before"] = rows["open_interest"] - rows["change_in_oi"]
        gaps = []
        for earlier, later in zip(self.days[:-1], self.days[1:]):
            a = rows[rows["date"] == earlier].set_index("expiry")["open_interest"]
            b = rows[rows["date"] == later].set_index("expiry")["before"]
            both = pd.concat([a, b], axis=1, join="inner").dropna()
            if len(both) and not np.isclose(both.iloc[:, 0], both.iloc[:, 1]).any():
                gaps.append((earlier, later))
        return gaps
