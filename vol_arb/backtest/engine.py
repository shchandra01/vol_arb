"""
End-of-day backtest engine for option positions that are opened as a package.

The engine opens a position at a day's closing prices, values it at every close,
and ends it at an early exit or at the exchange's cash settlement on expiry day.
Profit is always the change in the value of what is held, so the daily figures add
up to the trade's result by construction.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from vol_arb.backtest.costs import IndianOptionCosts
from vol_arb.data.option_history import CALL, DataError, ExpiryChain, OptionHistory
from vol_arb.strategies.premium_selling import Leg, PremiumSellingStrategy

COST_CATEGORIES = ("slippage", "taxes", "fees", "brokerage")


@dataclass
class BacktestResult:
    """
    Outcome of one run.

    Attributes:
        label: Strategy name
        capital: Starting capital in rupees
        trades: One row per trade. Amounts ending in `_points` are per unit of the
            index, `return` is net profit over account equity at entry
        daily: One row per trading day: gross profit, costs, net profit, equity and
            return on the previous day's equity
        skipped: Roll dates on which no position was opened, and why
    """
    label: str
    capital: float
    trades: pd.DataFrame
    daily: pd.DataFrame
    skipped: pd.DataFrame


def mark_legs(chain: ExpiryChain, legs: Sequence[Leg]) -> Tuple[float, List[float], int]:
    """Value per unit of a position, its leg prices, and how many had no live price."""
    marks = [chain.mark(leg.strike, leg.option_type) for leg in legs]
    value = sum(leg.side * mark.price for leg, mark in zip(legs, marks))
    return value, [m.price for m in marks], sum(m.source != "live" for m in marks)


def leg_payoffs(legs: Sequence[Leg], level: float) -> List[float]:
    """What the holder of each leg receives when the index settles at `level`."""
    return [max(level - leg.strike if leg.option_type == CALL else leg.strike - level, 0.0)
            for leg in legs]


class PremiumSellingBacktest:
    """
    Runs a PremiumSellingStrategy over an OptionHistory.

    Positions are sized at `notional_multiple` times account equity: at 1.0, an
    account of Rs 1 crore sells options on Rs 1 crore of Nifty. Quantities are not
    rounded to whole lots. Interest earned on the capital is left out, so returns
    are over and above cash.

    Example:
        >>> backtest = PremiumSellingBacktest(history)
        >>> result = backtest.run(PremiumSellingStrategy())
        >>> result.trades["return"].mean()
    """

    def __init__(
        self,
        history: OptionHistory,
        costs: Optional[IndianOptionCosts] = None,
        capital: float = 10_000_000.0,
        notional_multiple: float = 1.0,
        execution_lag: int = 0,
    ):
        """
        Args:
            history: Option chains to trade
            costs: Cost model. If None, today's Indian rates
            capital: Starting capital in rupees
            notional_multiple: Index exposure per rupee of equity at entry
            execution_lag: Trading days between a decision and its trade. 0 trades
                at the close the decision was based on, 1 at the next day's close
        """
        self.history = history
        self.costs = costs or IndianOptionCosts()
        self.capital = capital
        self.notional_multiple = notional_multiple
        self.execution_lag = execution_lag
        self._index_returns = np.log1p(history.futures_returns())

    def run(self, strategy: PremiumSellingStrategy) -> BacktestResult:
        """
        Trade every roll date in the history.

        Args:
            strategy: Rules for picking strikes and exits

        Returns:
            Trades, daily account values and skipped dates
        """
        days = self.history.days
        equity = self.capital
        trades, ledger, skipped = [], [], []
        for signal_day, expiry in self.history.schedule(strategy.config.cycle):
            legs, reason = strategy.select_legs(self.history.chain(signal_day, expiry))
            opened = days.get_loc(signal_day) + self.execution_lag
            if legs and days[opened] >= expiry:
                legs, reason = [], "expired before the delayed entry"
            if legs:
                trade, flows, reason = self._trade(strategy, legs, opened, expiry, equity)
            if not legs or trade is None:
                skipped.append({"day": signal_day, "expiry": expiry, "reason": reason})
                continue
            trades.append(trade)
            ledger.extend(flows)
            equity += trade["net_rupees"]
        return BacktestResult(
            label=strategy.config.label,
            capital=self.capital,
            trades=pd.DataFrame(trades),
            daily=self._daily(ledger),
            skipped=pd.DataFrame(skipped, columns=["day", "expiry", "reason"]),
        )

    # ------------------------------------------------------------- one trade
    def _trade(
        self, strategy: PremiumSellingStrategy, legs: List[Leg], opened: int,
        expiry: pd.Timestamp, equity: float,
    ) -> Tuple[Optional[Dict], List[Tuple[pd.Timestamp, float, float]], str]:
        """Follow one position from its opening day to its end."""
        history, days = self.history, self.history.days
        if self.execution_lag:
            expiry = history.follow_expiry(expiry, days[opened - self.execution_lag], days[opened])
        chain = history.chain(days[opened], expiry)
        value, prices, stale = mark_legs(chain, legs)
        credit = -value
        if credit <= 0:
            return None, [], "no net credit"

        entry = chain
        units = equity * self.notional_multiple / entry.forward
        spent = dict.fromkeys(COST_CATEGORIES, 0.0)
        cost = self._charge(spent, [
            self.costs.trade(price, units, leg.side < 0, entry.atm_volatility)
            for leg, price in zip(legs, prices)])
        flows = [(days[opened], 0.0, cost * units)]

        reason, exit_index, level = None, None, np.nan
        for i in range(opened + 1, len(days)):
            day = days[i]
            expiry = history.follow_expiry(expiry, days[i - 1], day)
            if day == expiry:
                level = history.settlement(expiry)
                payoffs = leg_payoffs(legs, level)
                new_value = sum(leg.side * payoff for leg, payoff in zip(legs, payoffs))
                cost = self._charge(spent, [
                    self.costs.expire(payoff, units, leg.side > 0)
                    for leg, payoff in zip(legs, payoffs)])
                flows.append((day, (new_value - value) * units, cost * units))
                value, reason = new_value, "expiry"
                break

            chain = history.chain(day, expiry)
            new_value, prices, missing = mark_legs(chain, legs)
            stale += missing
            cost = 0.0
            if exit_index is None:
                reason = strategy.exit_reason(credit, credit + new_value)
                if reason:
                    exit_index = i + self.execution_lag
            closing = exit_index is not None and i >= exit_index
            if closing:  # buy back what was sold, sell what was bought
                cost = self._charge(spent, [
                    self.costs.trade(price, units, leg.side > 0, chain.atm_volatility)
                    for leg, price in zip(legs, prices)])
                level = chain.forward
            flows.append((day, (new_value - value) * units, cost * units))
            value = new_value
            if closing:
                break
        else:
            raise DataError(f"history ends before the {expiry:%Y-%m-%d} expiry")

        gross, total_cost = credit + value, sum(spent.values())
        trade = {
            "entry": entry.day, "expiry": expiry, "exit": day, "exit_reason": reason,
            "legs": " ".join(f"{'+' if leg.side > 0 else '-'}{leg.strike:.0f}{leg.option_type}"
                             for leg in legs),
            "index_at_entry": entry.forward, "index_at_exit": level,
            "implied_vol": entry.atm_volatility,
            "realized_vol": self._realized_vol(entry.day, expiry),
            "credit_points": credit, "max_loss_points": self._max_loss(legs, credit),
            "gross_points": gross,
            **{f"{name}_points": amount for name, amount in spent.items()},
            "net_points": gross - total_cost,
            "units": units, "net_rupees": (gross - total_cost) * units,
            "return": (gross - total_cost) * units / equity,
            "stale_marks": stale,
        }
        return trade, flows, ""

    @staticmethod
    def _charge(spent: Dict[str, float], costs: Sequence[Dict[str, float]]) -> float:
        """Add leg costs to the running totals and return their sum."""
        for cost in costs:
            for name, amount in cost.items():
                spent[name] += amount
        return sum(sum(cost.values()) for cost in costs)

    @staticmethod
    def _max_loss(legs: Sequence[Leg], credit: float) -> float:
        """Largest possible loss per unit before costs, NaN when a side has no wing."""
        widths = []
        for option_type in {leg.option_type for leg in legs}:
            strikes = [leg.strike for leg in legs if leg.option_type == option_type]
            if len(strikes) < 2:
                return np.nan
            widths.append(max(strikes) - min(strikes))
        return max(widths) - credit

    def _realized_vol(self, start: pd.Timestamp, end: pd.Timestamp) -> float:
        """Volatility the index delivered between two closes, on implied vol's basis."""
        moves = self._index_returns[(self._index_returns.index > start)
                                    & (self._index_returns.index <= end)]
        return float(np.sqrt((moves ** 2).sum() * 365.0 / (end - start).days))

    # --------------------------------------------------------------- account
    def _daily(self, ledger: List[Tuple[pd.Timestamp, float, float]]) -> pd.DataFrame:
        """Turn cash flows into a daily account history."""
        flows = pd.DataFrame(ledger, columns=["day", "gross", "costs"])
        if flows.empty:
            return pd.DataFrame(columns=["gross", "costs", "net", "equity", "return"])
        daily = flows.groupby("day").sum()
        days = self.history.days
        daily = daily.reindex(days[(days >= daily.index[0]) & (days <= daily.index[-1])],
                              fill_value=0.0)
        daily["net"] = daily["gross"] - daily["costs"]
        daily["equity"] = self.capital + daily["net"].cumsum()
        daily["return"] = daily["net"] / daily["equity"].shift(1, fill_value=self.capital)
        return daily
