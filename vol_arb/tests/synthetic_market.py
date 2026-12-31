"""
A made-up index option market with known answers, for testing the backtest.

Options are priced exactly with Black-76 at one implied volatility, and the index
follows either a given path or a random one with its own realized volatility.
"""

from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

from vol_arb.data.nse_bhavcopy import COLUMNS
from vol_arb.utils.black_scholes import black76_price


def expiry_calendar(first: pd.Timestamp, last: pd.Timestamp, weekday: int) -> tuple:
    """All weekly expiries from `first` on, and those that are the last of their month."""
    weekly = pd.date_range(first, last + pd.Timedelta(days=200))
    weekly = weekly[weekly.day_of_week == weekday]
    month = weekly.to_period("M")
    return weekly, weekly[np.r_[month[1:] != month[:-1], False]]


def make_market(
    path: Optional[Sequence[float]] = None,
    days: int = 60,
    start: str = "2020-01-02",       # a Thursday, so the first day is an expiry
    index: float = 20000.0,
    implied_vol: Union[float, Sequence[float]] = 0.16,
    realized_vol: float = 0.16,
    weekday: int = 3,
    weeks: int = 2,
    months: int = 2,
    step: float = 50.0,
    reach: float = 0.12,
    seed: int = 0,
    settlement_gap: Optional[float] = None,
    symbol: str = "NIFTY",
) -> pd.DataFrame:
    """
    Build end-of-day rows in the loader's columns.

    Args:
        path: Index closes, one per business day. If None, a driftless random path
        days: Length of the random path
        start: First business day
        index: Starting level of the random path
        implied_vol: Volatility every option is priced at, one value or one per day
        realized_vol: Volatility of the random path
        weekday: Expiry weekday, 3 for Thursday
        weeks: Weekly expiries listed at any time
        months: Monthly expiries listed at any time
        step: Distance between strikes
        reach: Strikes span this fraction either side of the starting level
        seed: Random seed
        settlement_gap: None copies the older files, which print 0 as the settlement
            price of expiring options. A number copies the 2026 files, which print the
            settlement level, here that many points away from the index close
        symbol: Name of the index

    Returns:
        One row per contract per day. Rates and dividends are zero
    """
    if path is None:
        shocks = np.random.default_rng(seed).standard_normal(days - 1)
        sd = realized_vol / np.sqrt(252)
        path = index * np.exp(np.r_[0, np.cumsum(sd * shocks - 0.5 * sd ** 2)])
    calendar = pd.bdate_range(start, periods=len(path))
    vols = np.broadcast_to(implied_vol, len(path))
    weekly, monthly = expiry_calendar(calendar[0], calendar[-1], weekday)
    columns = {name: [] for name in ("date", "kind", "expiry", "strike", "option_type",
                                     "close", "settle", "open_interest", "change_in_oi",
                                     "underlying")}

    def add(size: int, **values) -> None:
        for name, value in values.items():
            columns[name].append(np.full(size, value) if np.ndim(value) == 0 else value)

    for n, (day, level) in enumerate(zip(calendar, path)):
        strikes = np.arange(np.ceil(level * (1 - reach) / step),
                            np.floor(level * (1 + reach) / step) + 1) * step
        listed = sorted(set(weekly[weekly >= day][:weeks]) | set(monthly[monthly >= day][:months]))
        for expiry in listed:
            years = (expiry - day).days / 365.0
            key = dict(date=day.to_datetime64(), expiry=expiry.to_datetime64())
            final = level + (settlement_gap or 0.0)
            for kind, code in (("call", "CE"), ("put", "PE")):
                price = black76_price(level, strikes, years, 0.0, vols[n], kind)
                settle = price
                if expiry == day:
                    settle = 0.0 if settlement_gap is None else final
                add(strikes.size, **key, kind="OPT", strike=strikes, option_type=code,
                    close=price, settle=settle, open_interest=np.nan, change_in_oi=np.nan,
                    underlying=level if expiry == day else np.nan)
            if expiry in monthly:  # as on NSE, weekly expiries have no future
                add(1, **key, kind="FUT", strike=0.0, option_type="", close=level,
                    settle=final if expiry == day else level, underlying=np.nan,
                    open_interest=1000.0 + 10.0 * n, change_in_oi=10.0)
    rows = pd.DataFrame({name: np.concatenate(parts) for name, parts in columns.items()})
    rows["symbol"], rows["contracts"] = symbol, 1000.0
    return rows.reindex(columns=COLUMNS).astype({"lot_size": float})
