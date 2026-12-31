"""
Backtest: Bank Nifty volatility against Nifty volatility, on NSE's end-of-day prices.

Usage:
    python -m vol_arb.examples.banknifty_vs_nifty --download
    python -m vol_arb.examples.banknifty_vs_nifty            # reuse the cache

What is tested was fixed before any Bank Nifty price history was loaded:

- The main version trades the ratio of the two implied volatilities when it is
  stretched, and hedges daily. Three others show what the signal and the hedge add:
  the same unhedged, and selling Bank Nifty's all the time, hedged and not. All four are
  always reported
- Today's taxes and fees over the whole history, plus slippage on every order
- One change at a time from each version, to see what the result rests on
- Shocks that hit the banks or the whole market, including the ones that hurt
- Whether a wider gap paid more, counting every month and not only the ones traded
- The bar for paper trading: after costs the 90% range of the main version's Sharpe ratio
  is above zero, and it still makes money at double slippage and in two of three periods

Runs added later, to explain the results, are kept apart in AFTERWARDS.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from vol_arb.backtest import (
    BacktestResult,
    IndianFuturesCosts,
    IndianOptionCosts,
    VolatilityPairBacktest,
    pair_trade_statistics,
    performance,
    sharpe_interval,
)
from vol_arb.backtest.report import (
    ACCENT,
    INK,
    LINE,
    QUIET,
    Windows,
    growth_chart,
    print_progress,
    shock_table,
    tidy,
    yearly_table,
)
from vol_arb.data.index_pair import IndexPair
from vol_arb.data.nse_bhavcopy import NSEBhavcopy
from vol_arb.data.option_history import OptionHistory
from vol_arb.strategies.volatility_pair import (
    VolatilityPairConfig,
    VolatilityPairStrategy,
)

VERSIONS = {
    "stretched ratio, hedged daily": VolatilityPairConfig(),
    "stretched ratio, unhedged": VolatilityPairConfig(hedge=False),
    "always sell Bank Nifty, hedged daily": VolatilityPairConfig(rule="always sell"),
    "always sell Bank Nifty, unhedged": VolatilityPairConfig(rule="always sell", hedge=False),
}


def _slippage(multiple: float) -> dict:
    return {"option_costs": IndianOptionCosts().with_slippage(multiple),
            "futures_costs": IndianFuturesCosts().with_slippage(multiple)}


# Name -> (rule changes, account changes). Applied one at a time to every version.
CHECKS: Dict[str, Tuple[dict, dict]] = {
    "base case": ({}, {}),
    "no costs at all": ({}, {"option_costs": IndianOptionCosts.none(),
                             "futures_costs": IndianFuturesCosts.none()}),
    "taxes and fees, no slippage": ({}, _slippage(0)),
    "double slippage": ({}, _slippage(2)),
    "triple slippage": ({}, _slippage(3)),
    "trade at the signal's own close": ({}, {"execution_lag": 0}),
    "trade two days after the signal": ({}, {"execution_lag": 2}),
    "open at 1 standard deviation": ({"entry": 1.0}, {}),
    "open at 2 standard deviations": ({"entry": 2.0}, {}),
    "close only at the average": ({"exit": 0.0}, {}),
    "hold to expiry once opened": ({"exit": None}, {}),
    "compare with the past 6 months": ({"lookback": 126}, {}),
    "compare with the past 2 years": ({"lookback": 504}, {}),
    "allow for recent movement": ({"against_realized": True}, {}),
    "close a week before expiry": ({"hold_to_expiry": False}, {}),
    "25-delta strangles": ({"delta": 0.25}, {}),
    "same index value on both sides": ({"match": "value"}, {}),
    "hedge only after a 20% drift": ({"hedge_band": 0.20}, {}),
    "whole lots, Rs 2 crore account": ({}, {"capital": 2e7, "lot_value": 1.6e6}),
}
SIGNAL_ONLY = {"entry", "exit", "lookback", "against_realized", "execution_lag"}

# Added after the results were seen. Not part of the plan, so no evidence for a strategy.
MIRROR = {
    "always buy Bank Nifty, hedged daily": VolatilityPairConfig(rule="always buy"),
    "always buy Bank Nifty, unhedged": VolatilityPairConfig(rule="always buy", hedge=False),
}
AFTERWARDS = [
    *(("mirror image", label, config, {}) for label, config in MIRROR.items()),
    *(("mirror image, double slippage", label, config, _slippage(2))
      for label, config in MIRROR.items()),
    *(("from 2012, once Bank Nifty options were liquid", label, config,
       {"start": pd.Timestamp("2012-01-01")}) for label, config in {**VERSIONS, **MIRROR}.items()),
]

SHOCKS: Windows = {
    "RBI defends the rupee, 2013": ("2013-07-15", "2013-09-10"),
    "May 2014 election": ("2014-05-09", "2014-05-23"),
    "Demonetisation, 2016": ("2016-11-08", "2016-11-25"),
    "State bank recapitalisation, 2017": ("2017-10-24", "2017-10-27"),
    "IL&FS default, 2018": ("2018-09-21", "2018-10-26"),
    "Corporate tax cut, 2019": ("2019-09-19", "2019-09-24"),
    "Covid crash and Yes Bank, 2020": ("2020-02-20", "2020-03-31"),
    "Budget rally, 2021": ("2021-01-29", "2021-02-05"),
    "HDFC Bank results, Jan 2024": ("2024-01-16", "2024-01-25"),
    "June 2024 election count": ("2024-05-31", "2024-06-07"),
    "April 2025 tariff shock": ("2025-04-01", "2025-04-11"),
    "March 2026 sell-off": ("2026-03-02", "2026-03-31"),
}

# Bank Nifty's own weekly options, the most traded in the world for a time, came and went.
PERIODS: Windows = {
    "before Bank Nifty weeklies": ("2008-01-01", "2016-05-26"),
    "with Bank Nifty weeklies": ("2016-05-27", "2024-11-13"),
    "after Bank Nifty weeklies": ("2024-11-14", "2099-12-31"),
}

BUCKETS = {"below -1.5": -np.inf, "-1.5 to -0.5": -1.5, "-0.5 to 0.5": -0.5,
           "0.5 to 1.5": 0.5, "above 1.5": 1.5}  # name -> lower edge

_pair: Optional[IndexPair] = None


def _use(pair: IndexPair) -> None:
    global _pair
    _pair = pair


def _run(job: Tuple[str, VolatilityPairConfig, dict]) -> BacktestResult:
    label, config, account = job
    result = VolatilityPairBacktest(_pair, **account).run(VolatilityPairStrategy(config))
    return replace(result, label=label)


def run_all(pair: IndexPair, jobs: List[Tuple[str, VolatilityPairConfig, dict]],
            workers: int = 4) -> List[BacktestResult]:
    """Run many configurations in parallel over one shared history."""
    with ProcessPoolExecutor(workers, initializer=_use, initargs=(pair,)) as pool:
        return list(pool.map(_run, jobs))


def matters(config: VolatilityPairConfig, changes: Tuple[dict, dict]) -> bool:
    """Whether a check can affect a version. Its place in the table stays empty if not."""
    changed = set(changes[0]) | set(changes[1])
    if config.rule != "stretched" and changed and changed <= SIGNAL_ONLY:
        return False
    return config.hedge or changed != {"hedge_band"}


# --------------------------------------------------------------------- tables
def version_table(results: List[BacktestResult], index: pd.Series) -> pd.DataFrame:
    """One row of performance and trade statistics per version."""
    rows = []
    for result in results:
        returns = result.daily["return"]
        low, high = sharpe_interval(returns)
        rows.append({"version": result.label, "from": returns.index[0].date(),
                     **performance(returns, index), "sharpe_low": low, "sharpe_high": high,
                     "time_in_market": float((result.daily["position"] != 0).mean()),
                     **pair_trade_statistics(result.trades), "skipped": len(result.skipped)})
    return pd.DataFrame(rows).set_index("version")


def period_table(results: List[BacktestResult]) -> pd.DataFrame:
    """Performance in each regime. A trade belongs to the period it was opened in."""
    rows = []
    for result in results:
        for period, (first, last) in PERIODS.items():
            returns = result.daily["return"][first:last]
            trades = result.trades[result.trades["entry"].between(first, last)]
            if returns.std() > 0 and len(trades) > 1:
                rows.append({"version": result.label, "period": period,
                             **performance(returns), **pair_trade_statistics(trades)})
    return pd.DataFrame(rows).set_index(["version", "period"])


def direction_table(results: List[BacktestResult]) -> pd.DataFrame:
    """Trades split by which index's options were sold."""
    return pd.DataFrame([
        {"version": result.label, "sold": sold, **pair_trade_statistics(trades)}
        for result in results for sold, trades in result.trades.groupby("sold")
    ]).set_index(["version", "sold"])


def stretch_table(results: List[BacktestResult]) -> pd.DataFrame:
    """
    Did a wider gap pay more? Result before costs, per Rs 100 of premium, of selling Bank
    Nifty volatility every month, grouped by how stretched the ratio was on the way in.
    The last row is the gain per standard deviation of stretch, from a straight line.
    """
    columns = {}
    for result in results:
        trades = result.trades.dropna(subset=["stretch"])
        x, y = trades["stretch"], 100 * trades["gross"] / trades["premium"]
        group = pd.cut(x, [*BUCKETS.values(), np.inf], right=False, labels=list(BUCKETS))
        by = y.groupby(group, observed=False)
        table = pd.DataFrame({"trades": by.size(), "gross_per_100": by.mean(),
                              "t_stat": by.mean() / by.std() * np.sqrt(by.size())})
        slope = np.cov(x, y)[0, 1] / x.var()
        error = (y - y.mean() - slope * (x - x.mean())).std() / np.sqrt(len(x) - 2) / x.std()
        table.loc["per standard deviation"] = [len(x), slope, slope / error]
        columns[result.label] = table
    return pd.concat(columns, names=["version", "stretch"])


def monthly_correlation(results: List[BacktestResult], others: pd.DataFrame) -> pd.DataFrame:
    """Correlation of monthly returns with those of other strategies."""
    def monthly(returns: pd.Series) -> pd.Series:
        return (1 + returns.dropna()).groupby(lambda day: day.to_period("M")).prod() - 1

    return pd.DataFrame({
        result.label: {name: monthly(result.daily["return"]).corr(monthly(others[name]))
                       for name in others} for result in results})


def ratio_chart(pair: IndexPair, config: VolatilityPairConfig, trades: pd.DataFrame,
                path: Path) -> None:
    """The ratio, the band it is compared with, and where trades were opened."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ratio = pair.implied(config.min_days)["ratio"]
    past = np.log(ratio).shift(1).rolling(config.lookback, min_periods=int(0.8 * config.lookback))
    middle, width = past.mean(), config.entry * past.std()
    shown = slice(middle.first_valid_index(), None)
    figure, axis = plt.subplots(figsize=(10, 4.6))
    axis.fill_between(middle[shown].index, np.exp(middle - width)[shown],
                      np.exp(middle + width)[shown], color=LINE, lw=0,
                      label=f"Within {config.entry} standard deviations of the past year")
    axis.plot(ratio[shown].index, ratio[shown], color=ACCENT, lw=1,
              label="Bank Nifty implied volatility / Nifty implied volatility")
    for sold, marker in (("BANKNIFTY", "v"), ("NIFTY", "^")):
        days = trades.loc[trades["sold"] == sold, "entry"]
        axis.plot(days, ratio.reindex(days), marker, color=INK, ms=5, lw=0,
                  label=f"Sold {'Bank Nifty' if sold == 'BANKNIFTY' else 'Nifty'} options")
    tidy(axis)
    figure.suptitle("How dear Bank Nifty options are against Nifty options", x=0.01, ha="left",
                    fontsize=13, color=INK)
    figure.legend(loc="upper left", bbox_to_anchor=(0.0, 0.94), frameon=False, fontsize=9,
                  labelcolor=QUIET, ncols=2)
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(path, dpi=160)
    plt.close(figure)


# ------------------------------------------------------------------------ main
def load_pair(cache: str, start: str, end: str, download: bool = False) -> IndexPair:
    """Bank Nifty and Nifty histories over the days both have, downloaded first if asked."""
    nse = NSEBhavcopy(cache, symbols=("NIFTY", "BANKNIFTY"))
    if download:
        report = nse.download(start, end, progress=print_progress)
        print(f"\ndownloaded {report.downloaded}, already had {report.already_cached}, "
              f"{len(report.no_file)} days without a file, {len(report.failed)} failed")
        for day, problem in report.failed[:10]:
            print(f"  {day:%Y-%m-%d}: {problem}")
        if report.failed:
            sys.exit("Some days failed. Run the same command again to retry them.")
    return IndexPair(*(OptionHistory(nse.load(start, end, symbol))
                       for symbol in ("BANKNIFTY", "NIFTY")))


def main(arguments: Optional[List[str]] = None) -> None:
    """Download if asked, run everything, and write the tables to a folder."""
    parser = argparse.ArgumentParser(description="Backtest Bank Nifty against Nifty volatility")
    parser.add_argument("--start", default="2008-01-01")
    parser.add_argument("--end", default=str(pd.Timestamp.today().date()))
    parser.add_argument("--cache", default="data_cache/nse_fo")
    parser.add_argument("--output", default="results/banknifty_vs_nifty")
    parser.add_argument("--compare", default="results/nifty_premium_selling/daily_returns.csv",
                        help="daily returns of other strategies, to correlate with")
    parser.add_argument("--download", action="store_true", help="fetch missing days from NSE first")
    options = parser.parse_args(arguments)

    pair = load_pair(options.cache, options.start, options.end, options.download)
    index = pair.second.futures_returns()
    benchmarks = {"Nifty futures": index, "Bank Nifty futures": pair.first.futures_returns()}

    # Every run starts on the day the standard rules have a full year to look back on.
    base = VolatilityPairStrategy()
    stretch = base.stretch(pair)
    start = stretch.first_valid_index()
    print(f"{len(pair.days)} trading days, {pair.days[0]:%d %b %Y} to {pair.days[-1]:%d %b %Y}. "
          f"Trading starts {start:%d %b %Y}")

    jobs, places = [], []
    for check, (rules, account) in CHECKS.items():
        for label, config in VERSIONS.items():
            if matters(config, (rules, account)):
                jobs.append((label, replace(config, **rules), {"start": start, **account}))
                places.append((check, label))
    jobs += [(label, config, {"start": start, **account})
             for _, label, config, account in AFTERWARDS]
    finished = run_all(pair, jobs)
    results, later = dict(zip(places, finished)), finished[len(places):]
    versions = [results["base case", label] for label in VERSIONS]
    always = [r for r in versions if r.label.startswith("always")]
    stretched = [r for r in versions if r.label.startswith("stretched")]

    checked = pd.DataFrame({place: performance(result.daily["return"])
                            for place, result in results.items()}).T
    tables = {
        "versions": version_table(versions, index),
        "periods": period_table(versions),
        "shocks": shock_table(versions, benchmarks, SHOCKS),
        "years": yearly_table(versions, benchmarks),
        "by_direction": direction_table(stretched),
        "by_stretch": stretch_table(always),
        "afterwards": version_table(later, index).set_index(
            pd.Index([run for run, *_ in AFTERWARDS], name="run"), append=True),
        **{f"robustness_{name}": checked[name].unstack().reindex(CHECKS)[list(VERSIONS)]
           for name in ("sharpe", "annual_return")},
    }
    if Path(options.compare).exists():
        others = pd.read_csv(options.compare, index_col=0, parse_dates=True)
        tables["monthly_correlation"] = monthly_correlation(versions, others)

    output = Path(options.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", float_format="%.5f")
    pd.concat([r.trades.assign(version=r.label) for r in versions]).to_csv(
        output / "trades.csv", index=False, float_format="%.4f")
    pd.DataFrame({r.label: r.daily["return"] for r in versions}).to_csv(
        output / "daily_returns.csv", float_format="%.7f")
    pd.DataFrame({"ratio": pair.implied(base.config.min_days)["ratio"], "stretch": stretch}).dropna(
        how="all").to_csv(output / "ratio.csv", float_format="%.4f")
    growth_chart(versions, output / "growth.png",
                 {"hedged daily": "Hedged daily", "unhedged": "Unhedged"})
    ratio_chart(pair, base.config, stretched[0].trades, output / "ratio.png")

    with pd.option_context("display.width", 220, "display.max_columns", 40, "display.precision", 3):
        print(tables["versions"].T)
        print("\nBy period\n", tables["periods"][
            ["years", "annual_return", "sharpe", "max_drawdown", "trades", "gross_per_100",
             "costs_per_100", "net_per_100"]])
        for title, name in (("Return through each shock", "shocks"),
                            ("By index sold", "by_direction"), ("By stretch at entry", "by_stretch"),
                            ("Sharpe ratio when one thing changes", "robustness_sharpe"),
                            ("Return a year when one thing changes", "robustness_annual_return"),
                            ("Monthly correlation", "monthly_correlation")):
            if name in tables:
                print(f"\n{title}\n", tables[name])
        print("\nRuns added after seeing the results\n", tables["afterwards"][
            ["annual_return", "sharpe", "sharpe_low", "sharpe_high", "max_drawdown", "trades",
             "gross_per_100", "costs_per_100", "net_per_100"]])
    print(f"\nTables and charts written to {output}/")


if __name__ == "__main__":
    main()
