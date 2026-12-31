"""
End-of-day backtest engine for volatility pairs: options on one index against another's.

Works like the premium-selling engine: positions trade at closing prices, are valued at
every close, and profit is always the change in value of what was held overnight. In
addition, each index's options can be kept delta-neutral with that index's own future.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from vol_arb.backtest.costs import IndianFuturesCosts, IndianOptionCosts
from vol_arb.backtest.engine import (
    COST_CATEGORIES,
    BacktestResult,
    leg_payoffs,
    mark_legs,
)
from vol_arb.data.index_pair import IndexPair
from vol_arb.data.option_history import OptionHistory
from vol_arb.strategies.premium_selling import Leg
from vol_arb.strategies.volatility_pair import VolatilityPairStrategy


@dataclass
class _Side:
    """One index's half of an open pair."""
    history: OptionHistory
    legs: List[Leg]
    expiry: pd.Timestamp
    value: float                 # of all legs per unit of the index, negative when sold
    future: float                # price of the future that hedges it
    index_at_entry: float
    implied_vol: float           # at entry
    units: float = 0.0           # of the index, per leg
    lot: float = 0.0             # smallest tradable quantity, 0 for any
    premium: float = 0.0         # rupees paid or received at entry
    hedge: float = 0.0           # units of the future held
    options_profit: float = 0.0  # rupees, before costs
    futures_profit: float = 0.0
    is_open: bool = True


@dataclass
class _Position:
    """An open pair and its running totals."""
    direction: int               # -1 sold the first index's options, +1 bought them
    entry: pd.Timestamp
    equity: float                # of the account when opened
    stretch: float               # the reading it was opened on
    first: _Side
    second: _Side
    spent: Dict[str, float] = field(default_factory=lambda: dict.fromkeys(COST_CATEGORIES, 0.0))
    hedging_costs: float = 0.0   # the part of `spent` that went on futures
    billed: float = 0.0
    stale_marks: int = 0

    @property
    def sides(self) -> Tuple[_Side, _Side]:
        return self.first, self.second

    def charge(self, cost: Dict[str, float], units: float, hedging: bool = False) -> None:
        """Add a cost quoted per unit of the index."""
        for name, amount in cost.items():
            self.spent[name] += amount * units
        if hedging:
            self.hedging_costs += sum(cost.values()) * units

    def new_costs(self) -> float:
        """Rupees spent since this was last asked."""
        total = sum(self.spent.values())
        due, self.billed = total - self.billed, total
        return due


class VolatilityPairBacktest:
    """
    Runs a VolatilityPairStrategy over an IndexPair.

    The second index is sized at `notional_multiple` times account equity: at 1.0, an
    account of Rs 1 crore trades options on Rs 1 crore of Nifty. The first index is sized
    to match. Interest earned on the capital is left out, so returns are over and above
    cash.

    Example:
        >>> result = VolatilityPairBacktest(IndexPair(bank, nifty)).run(VolatilityPairStrategy())
        >>> result.trades[["entry", "exit", "sold", "stretch", "return"]]
    """

    def __init__(
        self,
        pair: IndexPair,
        option_costs: Optional[IndianOptionCosts] = None,
        futures_costs: Optional[IndianFuturesCosts] = None,
        capital: float = 10_000_000.0,
        notional_multiple: float = 1.0,
        execution_lag: int = 1,
        lot_value: Optional[float] = None,
        start: Optional[pd.Timestamp] = None,
    ):
        """
        Args:
            pair: The two option histories to trade
            option_costs: Cost model for options. If None, today's Indian rates
            futures_costs: Cost model for futures. If None, today's Indian rates
            capital: Starting capital in rupees
            notional_multiple: Index value of the second index's options per rupee of
                equity at entry
            execution_lag: Trading days between a decision and its trade. The default of
                1 trades at the next day's close. At 0 a price that is wrong for one
                day would both cause the trade and be the price it is done at, which
                makes any mean-reversion rule look better than it is
            lot_value: Rupee value of one futures or options lot, to trade whole lots
                only. None allows fractions
            start: First day of the account. If None, or before the first reading of the
                ratio's stretch, the day of that reading
        """
        self.pair = pair
        self.option_costs = option_costs or IndianOptionCosts()
        self.futures_costs = futures_costs or IndianFuturesCosts()
        self.capital = capital
        self.notional_multiple = notional_multiple
        self.execution_lag = execution_lag
        self.lot_value = lot_value
        self.start = start
        self._moves = {id(h): np.log1p(h.futures_returns()) for h in (pair.first, pair.second)}

    def run(self, strategy: VolatilityPairStrategy) -> BacktestResult:
        """
        Trade every day of the history.

        Args:
            strategy: Rules for direction, strikes and exits

        Returns:
            Trades, daily account values and days on which no position could be opened
        """
        days, config = self.pair.days, strategy.config
        stretch = strategy.stretch(self.pair)
        known = stretch.first_valid_index()
        if known is None:
            raise ValueError(f"no {config.lookback}-day history of the ratio to trade on")
        readings = stretch.shift(self.execution_lag).to_numpy()
        begin = days.searchsorted(known if self.start is None else max(known, self.start))

        equity, position = self.capital, None
        trades, ledger, skipped = [], [], []
        for i in range(begin, len(days)):
            day, is_last = days[i], i == len(days) - 1
            profit = costs = 0.0
            if position:
                profit = self._carry(position, days[i - 1], day)
                reason = self._exit_reason(strategy, position, readings[i], day, is_last)
                if reason:
                    self._close(position, day)
                    costs += position.new_costs()
                    trades.append(self._record(position, day, reason))
                    position = None
            direction = 0 if position or is_last else strategy.opens(readings[i])
            if direction:
                position, problem = self._open(
                    strategy, day, direction, readings[i], equity + profit - costs)
                if position is None:
                    skipped.append({"day": day, "direction": direction, "reason": problem})
            if position:
                if config.hedge:
                    self._hedge(position, day, config.hedge_band)
                costs += position.new_costs()
            equity += profit - costs
            ledger.append((day, profit, costs, equity, position.direction if position else 0))

        daily = pd.DataFrame(ledger, columns=["day", "gross", "costs", "equity", "position"])
        daily = daily.set_index("day")
        daily["net"] = daily["gross"] - daily["costs"]
        daily["return"] = daily["net"] / daily["equity"].shift(1, fill_value=self.capital)
        return BacktestResult(config.label, self.capital, pd.DataFrame(trades), daily,
                              pd.DataFrame(skipped, columns=["day", "direction", "reason"]))

    # -------------------------------------------------------------- one pair
    def _open(
        self, strategy: VolatilityPairStrategy, day: pd.Timestamp, direction: int,
        stretch: float, equity: float,
    ) -> Tuple[Optional[_Position], str]:
        """Open both sides at today's close, or explain why not."""
        config, pair = strategy.config, self.pair
        expiries = pair.expiries(day, config.min_days)
        if expiries is None:
            return None, "no month in which both indexes expire"
        sides, chains, prices = [], [], []
        for history, expiry, sign in zip(
                (pair.first, pair.second), expiries, (direction, -direction)):
            chain = history.chain(day, expiry)
            legs, problem = strategy.select_legs(chain, sign)
            if not legs:
                return None, f"{history.symbol}: {problem}"
            value, leg_prices, _ = mark_legs(chain, legs)
            sides.append(_Side(history, legs, expiry, value, history.future(day, expiry),
                               chain.forward, chain.atm_volatility))
            chains.append(chain)
            prices.append(leg_prices)

        first, second = sides
        second.units = equity * self.notional_multiple / second.index_at_entry
        first.units = second.units * (
            second.value / -first.value if config.match == "premium"
            else second.index_at_entry / first.index_at_entry)
        position = _Position(direction, day, equity, stretch, first, second)
        for side, chain, leg_prices in zip(sides, chains, prices):
            if self.lot_value:
                side.lot = self.lot_value / side.index_at_entry
                side.units = max(1.0, round(side.units / side.lot)) * side.lot
            side.premium = abs(side.value) * side.units
            for leg, price in zip(side.legs, leg_prices):
                position.charge(self.option_costs.trade(
                    price, side.units, leg.side < 0, chain.atm_volatility), side.units)
        return position, ""

    def _carry(self, position: _Position, yesterday: pd.Timestamp, day: pd.Timestamp) -> float:
        """Bring both sides to today's close, settling one that expires. Returns the profit."""
        profit = 0.0
        for side in position.sides:
            side.expiry = side.history.follow_expiry(side.expiry, yesterday, day)
            if day == side.expiry:
                future = side.history.settlement(day)
                payoffs = leg_payoffs(side.legs, future)
                value = sum(leg.side * payoff for leg, payoff in zip(side.legs, payoffs))
                for leg, payoff in zip(side.legs, payoffs):
                    position.charge(self.option_costs.expire(payoff, side.units, leg.side > 0),
                                    side.units)
                if side.hedge:
                    position.charge(self.futures_costs.expire(abs(side.hedge)),
                                    abs(side.hedge), hedging=True)
                side.is_open = False
            else:
                value, _, missing = mark_legs(side.history.chain(day, side.expiry), side.legs)
                future = side.history.future(day, side.expiry)
                position.stale_marks += missing
            options = (value - side.value) * side.units
            futures = (future - side.future) * side.hedge
            side.value, side.future = value, future
            side.options_profit += options
            side.futures_profit += futures
            profit += options + futures
        return profit

    @staticmethod
    def _exit_reason(strategy: VolatilityPairStrategy, position: _Position, reading: float,
                     day: pd.Timestamp, is_last: bool) -> str:
        """Why an open pair ends today, or '' if it does not."""
        if not all(side.is_open for side in position.sides):
            return "expiry"  # when only one side expires today, the other is closed with it
        if is_last:
            return "end of data"
        if strategy.closes(position.direction, reading):
            return "ratio back to normal"
        config, nearest = strategy.config, min(side.expiry for side in position.sides)
        if not config.hold_to_expiry and (nearest - day).days < config.min_days:
            return "moved to the next month"
        return ""

    def _close(self, position: _Position, day: pd.Timestamp) -> None:
        """Trade out of whatever has not expired."""
        for side in position.sides:
            if not side.is_open:
                continue
            chain = side.history.chain(day, side.expiry)
            _, prices, _ = mark_legs(chain, side.legs)
            for leg, price in zip(side.legs, prices):  # buy back what was sold
                position.charge(self.option_costs.trade(
                    price, side.units, leg.side > 0, chain.atm_volatility), side.units)
            self._trade_future(position, side, -side.hedge, chain.atm_volatility)
            side.is_open = False

    def _hedge(self, position: _Position, day: pd.Timestamp, band: float) -> None:
        """Hold futures against each side's delta."""
        for side in position.sides:
            chain = side.history.chain(day, side.expiry)
            delta = sum(leg.side * chain.hedge_ratio(leg.strike, leg.option_type)
                        for leg in side.legs)
            if not np.isfinite(delta):  # nothing traded near the close: keep the old hedge
                continue
            target = -delta * side.units
            if side.lot:
                target = round(target / side.lot) * side.lot
            if abs(target - side.hedge) > band * side.units:
                self._trade_future(position, side, target - side.hedge, chain.atm_volatility)

    def _trade_future(self, position: _Position, side: _Side, units: float,
                      atm_volatility: float) -> None:
        """Buy (or sell, when negative) futures at today's price."""
        if units:
            position.charge(self.futures_costs.trade(
                side.future, abs(units), units < 0, atm_volatility), abs(units), hedging=True)
            side.hedge += units

    # --------------------------------------------------------------- records
    def _record(self, position: _Position, day: pd.Timestamp, reason: str) -> Dict:
        """One row for the trades table. Amounts are in rupees."""
        first, second = position.sides
        short, long = (first, second) if position.direction < 0 else (second, first)
        gross = sum(side.options_profit + side.futures_profit for side in position.sides)
        net = gross - sum(position.spent.values())
        row = {
            "entry": position.entry, "exit": day, "exit_reason": reason,
            "sold": short.history.symbol, "bought": long.history.symbol,
            "stretch": position.stretch, "ratio": first.implied_vol / second.implied_vol,
            "premium": (first.premium + second.premium) / 2,
        }
        for side in position.sides:
            name = side.history.symbol.lower()
            row.update({
                f"{name}_expiry": side.expiry,
                f"{name}_legs": " ".join(f"{'+' if leg.side > 0 else '-'}{leg.strike:.0f}"
                                         f"{leg.option_type}" for leg in side.legs),
                f"{name}_units": side.units,
                f"{name}_at_entry": side.index_at_entry, f"{name}_at_exit": side.future,
                f"{name}_implied_vol": side.implied_vol,
                f"{name}_realized_vol": self._realized_vol(side.history, position.entry, day),
                f"{name}_premium": side.premium,
                f"{name}_options": side.options_profit, f"{name}_futures": side.futures_profit,
            })
        return {**row, "gross": gross, **position.spent, "hedging_costs": position.hedging_costs,
                "net": net, "equity": position.equity, "return": net / position.equity,
                "stale_marks": position.stale_marks}

    def _realized_vol(self, history: OptionHistory, start: pd.Timestamp,
                      end: pd.Timestamp) -> float:
        """Volatility the index delivered between two closes, on implied vol's basis."""
        moves = self._moves[id(history)]
        moves = moves[(moves.index > start) & (moves.index <= end)]
        return float(np.sqrt((moves ** 2).sum() * 365.0 / (end - start).days))
