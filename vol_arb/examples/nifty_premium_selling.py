"""
Backtest: selling defined-risk Nifty options, on NSE's end-of-day prices.

Usage:
    python -m vol_arb.examples.nifty_premium_selling --download
    python -m vol_arb.examples.nifty_premium_selling            # reuse the cache

What is tested was fixed before any price was loaded:

- Eight variants: weekly or monthly, iron condor or put spread, managed at the
  daily close or held to expiry. All eight are always reported
- Today's taxes and fees over the whole history, plus slippage on every leg
- One change at a time from the managed variants, to see what the result rests on
- Every known crash and shock in the period, including the ones that hurt
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from vol_arb.backtest import (
    BacktestResult,
    IndianOptionCosts,
    PremiumSellingBacktest,
    performance,
    sharpe_interval,
    trade_statistics,
)
from vol_arb.data.nse_bhavcopy import NSEBhavcopy
from vol_arb.data.option_history import OptionHistory
from vol_arb.strategies.premium_selling import (
    PremiumSellingConfig,
    PremiumSellingStrategy,
)

HELD = dict(profit_target=None, stop_loss=None)
MANAGED = [PremiumSellingConfig(structure=structure, cycle=cycle)
           for cycle in ("weekly", "monthly") for structure in ("iron_condor", "put_spread")]
VARIANTS = [variant for managed in MANAGED for variant in (managed, replace(managed, **HELD))]

# Name -> (rule changes, account changes). Applied one at a time to MANAGED.
CHECKS: Dict[str, Tuple[dict, dict]] = {
    "base case": ({}, {}),
    "no costs at all": ({}, {"costs": IndianOptionCosts.none()}),
    "taxes and fees, no slippage": ({}, {"costs": IndianOptionCosts().with_slippage(0)}),
    "double slippage": ({}, {"costs": IndianOptionCosts().with_slippage(2)}),
    "triple slippage": ({}, {"costs": IndianOptionCosts().with_slippage(3)}),
    "trade one day after the signal": ({}, {"execution_lag": 1}),
    "one-lot account (Rs 15 lakh)": ({}, {"capital": 1_500_000.0}),
    "sell 10 delta": ({"short_delta": 0.10, "wing_delta": 0.03}, {}),
    "sell 15 delta": ({"short_delta": 0.15}, {}),
    "sell 30 delta": ({"short_delta": 0.30}, {}),
    "closer wings (10 delta)": ({"wing_delta": 0.10}, {}),
    "no wings (unlimited risk)": ({"wing_delta": None}, {}),
    "profit target only": ({"stop_loss": None}, {}),
    "stop loss only": ({"profit_target": None}, {}),
}

SHOCKS = {
    "Global financial crisis": ("2008-09-01", "2008-11-28"),
    "May 2009 election surge": ("2009-05-15", "2009-05-29"),
    "Aug 2015 China devaluation": ("2015-08-17", "2015-09-04"),
    "Covid crash": ("2020-02-20", "2020-03-31"),
    "Russia invades Ukraine": ("2022-02-14", "2022-03-08"),
    "June 2024 election count": ("2024-05-31", "2024-06-07"),
    "April 2025 tariff shock": ("2025-04-01", "2025-04-11"),
    "March 2026 sell-off": ("2026-03-02", "2026-03-31"),
}

_history: Optional[OptionHistory] = None


def _use(history: OptionHistory) -> None:
    global _history
    _history = history


def _run(job: Tuple[PremiumSellingConfig, dict]) -> BacktestResult:
    config, account = job
    return PremiumSellingBacktest(_history, **account).run(PremiumSellingStrategy(config))


def run_all(history: OptionHistory, jobs: List[Tuple[PremiumSellingConfig, dict]],
            workers: int = 4) -> List[BacktestResult]:
    """Run many configurations in parallel over one shared history."""
    with ProcessPoolExecutor(workers, initializer=_use, initargs=(history,)) as pool:
        return list(pool.map(_run, jobs))


def variant_table(results: List[BacktestResult], index: pd.Series) -> pd.DataFrame:
    """One row of performance and trade statistics per variant."""
    rows = []
    for result in results:
        returns = result.daily["return"]
        low, high = sharpe_interval(returns)
        rows.append({"variant": result.label, "from": returns.index[0].date(),
                     **performance(returns, index), "sharpe_low": low, "sharpe_high": high,
                     **trade_statistics(result.trades), "skipped": len(result.skipped)})
    return pd.DataFrame(rows).set_index("variant")


def shock_table(results: List[BacktestResult], index: pd.Series) -> pd.DataFrame:
    """Return of each variant and of Nifty futures through each shock."""
    def over(returns: pd.Series, window: Tuple[str, str]) -> float:
        inside = returns[window[0]:window[1]]
        if returns.index[0] > pd.Timestamp(window[0]) or inside.empty:
            return float("nan")  # the strategy was not trading yet
        return float((1 + inside).prod() - 1)

    columns = {"Nifty futures": index, **{r.label: r.daily["return"] for r in results}}
    return pd.DataFrame({name: {shock: over(returns, window) for shock, window in SHOCKS.items()}
                         for name, returns in columns.items()})


def yearly_table(results: List[BacktestResult], index: pd.Series) -> pd.DataFrame:
    """Calendar-year returns."""
    columns = {"Nifty futures": index, **{r.label: r.daily["return"] for r in results}}
    return pd.DataFrame({name: (1 + returns).groupby(returns.index.year).prod() - 1
                         for name, returns in columns.items()})


def main(arguments: Optional[List[str]] = None) -> None:
    """Download if asked, run everything, and write the tables to a folder."""
    parser = argparse.ArgumentParser(description="Backtest defined-risk Nifty premium selling")
    parser.add_argument("--start", default="2008-01-01")
    parser.add_argument("--end", default=str(pd.Timestamp.today().date()))
    parser.add_argument("--cache", default="data_cache/nse_fo")
    parser.add_argument("--output", default="results/nifty_premium_selling")
    parser.add_argument("--download", action="store_true", help="fetch missing days from NSE first")
    options = parser.parse_args(arguments)

    nse = NSEBhavcopy(options.cache)
    if options.download:
        report = nse.download(options.start, options.end, progress=_print_progress)
        print(f"\ndownloaded {report.downloaded}, already had {report.already_cached}, "
              f"{len(report.no_file)} days without a file, {len(report.failed)} failed")
        for day, problem in report.failed[:10]:
            print(f"  {day:%Y-%m-%d}: {problem}")
        if report.failed:
            sys.exit("Some days failed. Run the same command again to retry them.")

    history = OptionHistory(nse.load(options.start, options.end))
    index = history.futures_returns()
    print(f"{len(history.days)} trading days, {history.days[0]:%d %b %Y} to {history.days[-1]:%d %b %Y}")

    jobs = [(variant, {}) for variant in VARIANTS]
    checks = [(name, base) for name in CHECKS for base in MANAGED]
    jobs += [(replace(base, **CHECKS[name][0]), CHECKS[name][1]) for name, base in checks]
    results = run_all(history, jobs)
    variants, checked = results[:len(VARIANTS)], results[len(VARIANTS):]

    output = Path(options.output)
    output.mkdir(parents=True, exist_ok=True)
    robustness = pd.DataFrame({
        base.label.replace(", managed", ""): {
            name: performance(result.daily["return"])["sharpe"]
            for (name, tested), result in zip(checks, checked) if tested == base}
        for base in MANAGED})
    tables = {
        "variants": variant_table(variants, index),
        "shocks": shock_table(variants, index),
        "years": yearly_table(variants, index),
        "robustness_sharpe": robustness,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", float_format="%.5f")
    pd.concat([r.trades.assign(variant=r.label) for r in variants]).to_csv(
        output / "trades.csv", index=False, float_format="%.4f")
    pd.DataFrame({r.label: r.daily["return"] for r in variants}).to_csv(
        output / "daily_returns.csv", float_format="%.7f")

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 3):
        print(tables["variants"][["years", "annual_return", "volatility", "sharpe", "sharpe_low",
                                  "sharpe_high", "max_drawdown", "beta", "alpha", "alpha_t",
                                  "trades", "win_rate", "t_stat"]])
        print("\nReturn through each shock\n", tables["shocks"])
        print("\nSharpe ratio when one thing changes\n", robustness)
    print(f"\nTables written to {output}/")


def _print_progress(done: int, total: int) -> None:
    if done % 50 == 0 or done == total:
        print(f"\r{done}/{total} days", end="", flush=True)


if __name__ == "__main__":
    main()
