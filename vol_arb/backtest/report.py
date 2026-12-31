"""
Tables and the growth chart that the backtest reports have in common.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from vol_arb.backtest.engine import BacktestResult

Windows = Dict[str, Tuple[str, str]]  # name -> (first day, last day)

INK, QUIET, ACCENT, REST, LINE = "#191919", "#666666", "#257de0", "#a3a3a3", "#e4e4e4"


def _side_by_side(results: List[BacktestResult],
                  benchmarks: Dict[str, pd.Series]) -> Dict[str, pd.Series]:
    return {**benchmarks, **{r.label: r.daily["return"] for r in results}}


def shock_table(results: List[BacktestResult], benchmarks: Dict[str, pd.Series],
                shocks: Windows) -> pd.DataFrame:
    """Return of each strategy and each benchmark through each shock."""
    def over(returns: pd.Series, window: Tuple[str, str]) -> float:
        inside = returns[window[0]:window[1]]
        if returns.index[0] > pd.Timestamp(window[0]) or inside.empty:
            return float("nan")  # the strategy was not trading yet
        return float((1 + inside).prod() - 1)

    return pd.DataFrame({
        name: {shock: over(returns, window) for shock, window in shocks.items()}
        for name, returns in _side_by_side(results, benchmarks).items()})


def yearly_table(results: List[BacktestResult],
                 benchmarks: Dict[str, pd.Series]) -> pd.DataFrame:
    """Calendar-year returns."""
    return pd.DataFrame({
        name: (1 + returns).groupby(returns.index.year).prod() - 1
        for name, returns in _side_by_side(results, benchmarks).items()})


def tidy(axis) -> None:
    """Quiet axes: a light horizontal grid and no frame."""
    axis.grid(axis="y", color=LINE, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=QUIET, labelsize=9, length=0, labelleft=True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(LINE)


def growth_chart(results: List[BacktestResult], path: Path, versions: Dict[str, str]) -> None:
    """
    Growth of Rs 100: a panel per strategy, a line per version of it.

    Args:
        results: Runs whose labels read "<strategy>, <version>"
        path: Image file to write
        versions: Version -> its name in the legend. The first one is highlighted
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(r.label.split(", ")[0] for r in results))
    rows, main = (len(names) + 1) // 2, next(iter(versions))
    figure, axes = plt.subplots(rows, 2, figsize=(10, 3.1 * rows), sharey=True, squeeze=False)
    for axis, name in zip(axes.flat, names):
        for result in results:
            strategy, version = result.label.split(", ")
            if strategy != name:
                continue
            growth = 100 * (1 + result.daily["return"]).cumprod()
            axis.plot(growth.index, growth, lw=2 if version == main else 1.5,
                      zorder=3 if version == main else 2,
                      color=ACCENT if version == main else REST, label=versions[version])
        axis.axhline(100, color=QUIET, lw=0.8, zorder=1)
        axis.set_title(f"{name[0].upper()}{name[1:]}, from {growth.index[0]:%b %Y}", loc="left",
                       fontsize=11, color=INK)
        tidy(axis)
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    # A single row is too short to fit the title and the legend above the panels.
    figure.suptitle("Growth of Rs 100 over and above cash, after costs", x=0.01, ha="left",
                    fontsize=13, color=INK)
    figure.legend(handles, labels, loc="upper right", ncols=2, frameon=False, fontsize=10,
                  labelcolor=QUIET)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def print_progress(done: int, total: int) -> None:
    """Progress line for a download."""
    if done % 50 == 0 or done == total:
        print(f"\r{done}/{total} days", end="", flush=True)
