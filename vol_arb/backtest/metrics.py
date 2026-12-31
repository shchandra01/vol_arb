"""
Performance statistics for a strategy that earns small gains and rare large losses.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def _per_year(returns: pd.Series) -> float:
    """Observations per year, measured from the dates rather than assumed."""
    years = (returns.index[-1] - returns.index[0]).days / 365.25
    return len(returns) / years


def performance(
    returns: pd.Series, benchmark: Optional[pd.Series] = None
) -> Dict[str, float]:
    """
    Summarise a series of daily returns.

    Args:
        returns: Daily returns over cash, indexed by date
        benchmark: Daily index futures returns, to split the result into market
            exposure (beta) and what is left (alpha)

    Returns:
        Annual return, volatility, Sharpe ratio, drawdown and tail measures, plus
        beta, annual alpha and alpha's t-statistic when a benchmark is given
    """
    per_year = _per_year(returns)
    wealth = (1.0 + returns).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)
    monthly = (1.0 + returns).groupby(returns.index.to_period("M")).prod() - 1.0
    stats = {
        "years": len(returns) / per_year,
        "annual_return": float(wealth.iloc[-1] ** (per_year / len(returns)) - 1.0),
        "volatility": float(returns.std() * np.sqrt(per_year)),
        "sharpe": float(returns.mean() / returns.std() * np.sqrt(per_year)),
        "max_drawdown": float((wealth / peak - 1.0).min()),
        "worst_day": float(returns.min()),
        "worst_month": float(monthly.min()),
        "monthly_skew": float(monthly.skew()),
        "positive_months": float((monthly > 0).mean()),
    }
    if benchmark is not None:
        joined = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
        alpha, beta, t_alpha = _regress(joined.iloc[:, 0], joined.iloc[:, 1])
        stats.update(beta=beta, alpha=alpha * per_year, alpha_t=t_alpha)
    return stats


def _regress(y: pd.Series, x: pd.Series, lags: int = 5) -> Tuple[float, float, float]:
    """Alpha, beta and alpha's Newey-West t-statistic, robust to autocorrelation."""
    design = np.column_stack([np.ones(len(x)), x.to_numpy()])
    coefficients, *_ = np.linalg.lstsq(design, y.to_numpy(), rcond=None)
    scores = design * (y.to_numpy() - design @ coefficients)[:, None]
    spread = scores.T @ scores
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        spread += (1.0 - lag / (lags + 1.0)) * (cross + cross.T)
    bread = np.linalg.inv(design.T @ design)
    error = np.sqrt((bread @ spread @ bread)[0, 0])
    return float(coefficients[0]), float(coefficients[1]), float(coefficients[0] / error)


def sharpe_interval(
    returns: pd.Series, confidence: float = 0.90, block: int = 21,
    draws: int = 2000, seed: int = 0,
) -> Tuple[float, float]:
    """
    Range the true Sharpe ratio plausibly lies in, by resampling blocks of days.

    A short history says little about a strategy whose losses are rare, and this
    shows how little.

    Args:
        returns: Daily returns
        confidence: Coverage of the interval
        block: Consecutive days kept together, about one month
        draws: Number of resampled histories
        seed: Random seed, so reports are reproducible

    Returns:
        (low, high)
    """
    values, n = returns.to_numpy(), len(returns)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    picks = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    sample = values[picks]
    sharpes = sample.mean(axis=1) / sample.std(axis=1, ddof=1) * np.sqrt(_per_year(returns))
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(sharpes, tail)), float(np.quantile(sharpes, 1.0 - tail))


def _outcomes(result: pd.Series) -> Dict[str, float]:
    """Count, win rate, average win and loss, and t-statistic of the mean trade."""
    wins, losses = result[result > 0], result[result <= 0]
    return {
        "trades": len(result),
        "win_rate": float((result > 0).mean()),
        "average_win": float(wins.mean()) if len(wins) else np.nan,
        "average_loss": float(losses.mean()) if len(losses) else np.nan,
        "worst_trade": float(result.min()),
        "t_stat": float(result.mean() / result.std() * np.sqrt(len(result))),
    }


def trade_statistics(trades: pd.DataFrame) -> Dict[str, float]:
    """
    Summarise individual premium-selling trades.

    Args:
        trades: The `trades` table of a BacktestResult

    Returns:
        Count, win rate, average win and loss, t-statistic of the mean trade, and
        costs as a share of the premium collected
    """
    costs = trades[["slippage_points", "taxes_points", "fees_points", "brokerage_points"]]
    return {
        **_outcomes(trades["return"]),
        "credit_points": float(trades["credit_points"].mean()),
        "gross_points": float(trades["gross_points"].mean()),
        "cost_points": float(costs.sum(axis=1).mean()),
        "net_points": float(trades["net_points"].mean()),
        "cost_share_of_credit": float(costs.sum().sum() / trades["credit_points"].sum()),
    }


def pair_trade_statistics(trades: pd.DataFrame) -> Dict[str, float]:
    """
    Summarise individual volatility-pair trades.

    Args:
        trades: The `trades` table of a VolatilityPairBacktest

    Returns:
        Count, win rate, average win and loss, t-statistic of the mean trade, and in
        rupees per Rs 100 of premium traded on each side: result before costs, costs,
        the part of the costs that went on hedging, and result after costs
    """
    totals = trades[["gross", "net", "hedging_costs"]].sum() * 100.0 / trades["premium"].sum()
    return {
        **_outcomes(trades["return"]),
        "gross_per_100": float(totals["gross"]),
        "costs_per_100": float(totals["gross"] - totals["net"]),
        "hedging_costs_per_100": float(totals["hedging_costs"]),
        "net_per_100": float(totals["net"]),
    }
