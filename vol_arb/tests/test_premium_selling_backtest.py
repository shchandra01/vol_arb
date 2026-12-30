"""The backtest engine against markets where the right answer is known."""

import re

import numpy as np
import pandas as pd
import pytest

from vol_arb.backtest import (
    IndianOptionCosts,
    PremiumSellingBacktest,
    performance,
    sharpe_interval,
    trade_statistics,
)
from vol_arb.data.option_history import CALL, PUT, DataError, OptionHistory
from vol_arb.strategies.premium_selling import (
    PremiumSellingConfig,
    PremiumSellingStrategy,
)
from vol_arb.tests.synthetic_market import make_market
from vol_arb.utils.black_scholes import black76_price

FREE = IndianOptionCosts.none()


def run(data, costs=FREE, lag=0, **rules):
    history = OptionHistory(data, rate=0.0)
    strategy = PremiumSellingStrategy(PremiumSellingConfig(**rules))
    return PremiumSellingBacktest(history, costs, execution_lag=lag).run(strategy)


def legs_of(trade):
    """[(side, strike, type)] read back from the printed position."""
    return [(1 if sign == "+" else -1, float(strike), kind)
            for sign, strike, kind in re.findall(r"([+-])(\d+)(CE|PE)", trade["legs"])]


def payoff(trade, level):
    return sum(side * max(level - k if kind == CALL else k - level, 0.0)
               for side, k, kind in legs_of(trade))


HOLD = dict(profit_target=None, stop_loss=None)


# --------------------------------------------------------------------- profit
@pytest.mark.parametrize("structure", ["iron_condor", "put_spread"])
@pytest.mark.parametrize("cycle", ["weekly", "monthly"])
def test_held_trades_earn_credit_less_payoff(structure, cycle):
    data = make_market(days=250, realized_vol=0.25)
    index = data[data["kind"] == "FUT"].groupby("date")["close"].first()
    trades = run(data, structure=structure, cycle=cycle, **HOLD).trades
    assert len(trades) >= (45 if cycle == "weekly" else 10)
    for _, trade in trades.iterrows():
        years = (trade["expiry"] - trade["entry"]).days / 365
        credit = -sum(side * float(black76_price(index[trade["entry"]], k, years, 0.0, 0.16,
                                                 "call" if kind == CALL else "put"))
                      for side, k, kind in legs_of(trade))
        assert trade["credit_points"] == pytest.approx(credit)
        assert trade["gross_points"] == pytest.approx(credit + payoff(trade, index[trade["expiry"]]))


def test_daily_profits_add_up_to_the_trades():
    result = run(make_market(days=250, realized_vol=0.25), costs=IndianOptionCosts())
    assert result.daily["net"].sum() == pytest.approx(result.trades["net_rupees"].sum())
    assert result.daily["equity"].iloc[-1] == pytest.approx(
        result.capital + result.trades["net_rupees"].sum())
    compounded = (1 + result.daily["return"]).prod()
    assert compounded == pytest.approx(result.daily["equity"].iloc[-1] / result.capital)


def test_nothing_happens_when_prices_do_not_move_and_no_time_passes():
    """Opening and marking at one price must show exactly zero profit."""
    result = run(make_market(path=[20000.0] * 6), **HOLD)
    assert result.daily["gross"].iloc[0] == 0.0


def test_loss_never_exceeds_the_width_less_the_credit():
    crash = np.r_[np.full(6, 20000.0), np.full(20, 14000.0)]
    trades = run(make_market(path=crash), structure="iron_condor", **HOLD).trades
    hit = trades.iloc[1]
    assert hit["gross_points"] == pytest.approx(-hit["max_loss_points"])
    calm = run(make_market(days=500, realized_vol=0.45, seed=3), **HOLD).trades
    assert (calm["gross_points"] >= -calm["max_loss_points"] - 1e-6).all()


def test_fairly_priced_options_earn_nothing_and_rich_ones_earn_the_gap():
    """Average profit equals price at implied less value at realized volatility."""
    for implied in (0.16, 0.20):
        data = make_market(days=2500, implied_vol=implied, realized_vol=0.16, months=1, weeks=2)
        index = data[data["kind"] == "FUT"].groupby("date")["close"].first()
        trades = run(data, **HOLD).trades
        sessions = {d: i for i, d in enumerate(index.index)}
        edge = []
        for _, trade in trades.iterrows():
            years = (sessions[trade["expiry"]] - sessions[trade["entry"]]) / 252
            fair = -sum(side * float(black76_price(index[trade["entry"]], k, years, 0.0, 0.16,
                                                   "call" if kind == CALL else "put"))
                        for side, k, kind in legs_of(trade))
            edge.append(trade["credit_points"] - fair)
        surprise = trades["gross_points"] - np.array(edge)
        assert abs(surprise.mean()) < 3 * surprise.std() / np.sqrt(len(trades))
        assert np.mean(edge) > 15 if implied == 0.20 else abs(np.mean(edge)) < 3


# ---------------------------------------------------------------------- rules
def test_strikes_match_the_delta_targets():
    history = OptionHistory(make_market(days=10), rate=0.0)
    day = history.days[0]
    chain = history.chain(day, history.expiries(day)[1])
    legs, _ = PremiumSellingStrategy().select_legs(chain)
    assert [(leg.side, leg.option_type) for leg in legs] == [(-1, PUT), (1, PUT), (-1, CALL), (1, CALL)]
    assert [leg.delta for leg in legs] == pytest.approx([0.20, 0.05, 0.20, 0.05], abs=0.03)
    short_put, long_put, short_call, long_call = [leg.strike for leg in legs]
    assert long_put < short_put < chain.forward < short_call < long_call


def test_illiquid_strikes_are_never_opened():
    data = make_market(days=10)
    chain = data[(data["kind"] == "OPT") & (data["strike"] % 500 != 0)]
    data.loc[chain.index, "contracts"] = 5.0
    for _, trade in run(data, **HOLD).trades.iterrows():
        assert all(k % 500 == 0 for _, k, _ in legs_of(trade))
    data["contracts"] = 5.0
    result = run(data, **HOLD)
    assert result.trades.empty and "no liquid" in result.skipped["reason"].iloc[0]


def test_profit_target_and_stop_close_on_the_first_close_that_qualifies():
    still = run(make_market(path=[20000.0] * 6), profit_target=0.5, stop_loss=None).trades.iloc[0]
    assert still["exit_reason"] == "profit target" and still["exit"] < still["expiry"]
    assert still["gross_points"] >= 0.5 * still["credit_points"]

    fall = [20000.0, 20000.0, 19400.0, 19400.0, 19400.0, 19400.0]
    stopped = run(make_market(path=fall), profit_target=None, stop_loss=1.0).trades.iloc[0]
    assert stopped["exit_reason"] == "stop loss"
    assert stopped["exit"] == pd.bdate_range("2020-01-02", periods=3)[-1]


def test_delay_moves_the_trade_not_the_decision():
    data = make_market(days=60, realized_vol=0.3)
    now, late = run(data, **HOLD).trades, run(data, lag=1, **HOLD).trades
    assert list(late["legs"]) == list(now["legs"])
    assert (late["entry"] > now["entry"]).all()
    assert list(late["expiry"]) == list(now["expiry"])


def test_trades_do_not_depend_on_later_prices():
    data = make_market(days=200, realized_vol=0.25)
    cut = data["date"].unique()[120]
    changed = data.copy()
    later = changed["date"] > cut
    changed.loc[later, ["close", "settle"]] *= 1.7
    a = run(data, costs=IndianOptionCosts()).trades
    b = run(changed, costs=IndianOptionCosts()).trades
    done = a["exit"] <= cut
    assert done.sum() > 15
    pd.testing.assert_frame_equal(a[done].drop(columns="realized_vol"),
                                  b[b["exit"] <= cut].drop(columns="realized_vol"))


# ------------------------------------------------------------------- calendar
def test_monthly_schedule_goes_from_one_months_last_expiry_to_the_next():
    history = OptionHistory(make_market(days=70), rate=0.0)
    monthly = history.schedule("monthly")
    assert monthly[0] == (pd.Timestamp("2020-01-30"), pd.Timestamp("2020-02-27"))
    weekly = history.schedule("weekly")
    assert weekly[0] == (pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-09"))
    assert all((expiry - day).days == 7 for day, expiry in weekly)


def test_contract_is_followed_when_the_exchange_moves_its_expiry():
    data = make_market(days=12, weeks=2, months=1)
    old, new = pd.Timestamp("2020-01-09"), pd.Timestamp("2020-01-08")
    moved = data[~((data["expiry"] == old) & (data["date"] > new))].copy()
    moved.loc[(moved["expiry"] == old) & (moved["date"] >= "2020-01-06"), "expiry"] = new
    level = data.loc[(data["kind"] == "FUT") & (data["date"] == new), "close"].iloc[0]
    moved.loc[(moved["expiry"] == new) & (moved["date"] == new), ["settle", "underlying"]] = [0, level]
    trade = run(moved, **HOLD).trades.iloc[0]
    assert trade["expiry"] == new and trade["exit_reason"] == "expiry"
    assert trade["index_at_exit"] == level


def test_contract_labelled_with_a_holiday_expires_the_session_before():
    """As on 29 April 2009, when the 30th became an election holiday."""
    data = make_market(days=12)
    label, before = pd.Timestamp("2020-01-09"), pd.Timestamp("2020-01-08")
    data = data[data["date"] != label].copy()
    level = data.loc[(data["kind"] == "FUT") & (data["date"] == before), "close"].iloc[0]
    last = (data["expiry"] == label) & (data["date"] == before) & (data["kind"] == "OPT")
    data.loc[last, ["settle", "underlying"]] = [0.0, level]
    trade = run(data, **HOLD).trades.iloc[0]
    assert (trade["exit"], trade["exit_reason"]) == (before, "expiry")
    assert trade["index_at_exit"] == level


def test_contract_labelled_with_a_closed_day_can_expire_the_session_after():
    """As on 28 November 2008, when the market was shut at short notice on the 27th."""
    data = make_market(days=12)
    label, before, after = pd.to_datetime(["2020-01-09", "2020-01-08", "2020-01-10"])
    level = data.loc[(data["kind"] == "FUT") & (data["date"] == after), "close"].iloc[0]
    late = data[(data["expiry"] == label) & (data["date"] == before) & (data["kind"] == "OPT")]
    late = late.assign(date=after, settle=0.0, underlying=level)
    trades = run(pd.concat([data[data["date"] != label], late]), **HOLD).trades
    assert (trades["exit"][0], trades["exit_reason"][0]) == (after, "expiry")
    assert trades["index_at_exit"][0] == level
    assert trades["entry"][1] == after


@pytest.mark.parametrize("cycle", ["weekly", "monthly"])
def test_settles_at_the_exchanges_level_even_when_the_index_closed_elsewhere(cycle):
    """On 29 Dec 2026 options settled at 25,177.65 and the index closed at 25,274.85."""
    data = make_market(days=70, settlement_gap=-97.2)
    index = data[data["kind"] == "FUT"].groupby("date")["close"].first()
    for _, trade in run(data, cycle=cycle, **HOLD).trades.iterrows():
        assert trade["index_at_exit"] == pytest.approx(index[trade["expiry"]] - 97.2)


def test_settlement_level_prefers_the_future_to_the_index_close():
    """Older files print 0 for expiring options, and weekly expiries have no future."""
    data = make_market(days=70)
    weekly, monthly = pd.Timestamp("2020-01-23"), pd.Timestamp("2020-01-30")
    expiring = (data["kind"] == "FUT") & (data["date"] == monthly) & (data["expiry"] == monthly)
    data.loc[expiring, "settle"] += 12.5
    history = OptionHistory(data, rate=0.0)
    index = data[data["kind"] == "FUT"].groupby("date")["close"].first()
    assert history.settlement(monthly) == pytest.approx(index[monthly] + 12.5)
    assert history.settlement(weekly) == pytest.approx(index[weekly])


def test_missing_expiry_day_is_an_error_not_a_guess():
    data = make_market(days=12)
    with pytest.raises(DataError):
        run(data[data["date"] != "2020-01-09"], **HOLD)


@pytest.mark.parametrize("cycle, lost", [("weekly", "2020-01-23"), ("monthly", "2020-02-27")])
def test_a_lost_roll_is_an_error_not_a_quiet_gap(cycle, lost):
    data = make_market(days=95)
    data = data[~((data["date"] == lost) & (data["expiry"] == lost))]
    with pytest.raises(DataError, match="no .* roll"):
        OptionHistory(data).schedule(cycle)


def test_missing_session_is_detected():
    data = make_market(days=12)
    assert OptionHistory(data).missing_sessions() == []
    gap = OptionHistory(data[data["date"] != "2020-01-07"]).missing_sessions()
    assert gap == [(pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-08"))]


@pytest.mark.parametrize("contracts", [0.0, 5000.0])
def test_stale_close_is_not_a_price(contracts):
    """Untraded, or traded only early in the day: close and settlement then differ."""
    data = make_market(days=3)
    pick = (data["strike"] == 20500) & (data["option_type"] == "CE")
    fair = data.loc[pick, "close"].copy()
    data.loc[pick, ["contracts", "close"]] = [contracts, 999.0]
    history = OptionHistory(data, rate=0.0)
    chain = history.chain(history.days[0], history.expiries(history.days[0])[1])
    assert np.isnan(chain.price[CALL][chain.strikes == 20500][0])
    assert chain.mark(20500, CALL).source == "settlement"
    assert chain.mark(20500, CALL).price in fair.to_numpy()
    assert chain.mark(20525, CALL).source == "model"


# ---------------------------------------------------------------------- costs
def test_costs_match_a_contract_note_worked_by_hand():
    """Sell 650 units at 50 points, calm market."""
    cost = IndianOptionCosts().trade(price=50, units=650, is_sale=True, atm_volatility=0.12)
    turnover = 50 * 650                                    # Rs 32,500 of premium
    assert cost["taxes"] * 650 == pytest.approx(48.75)     # 0.15%
    assert cost["brokerage"] * 650 == pytest.approx(20)
    exchange, sebi = turnover * 0.0003553, turnover * 1e-6
    assert cost["fees"] * 650 == pytest.approx(exchange + sebi + 0.18 * (20 + exchange + sebi))
    assert cost["slippage"] == pytest.approx(0.50)         # 1% of premium


def test_buyers_and_sellers_pay_different_taxes():
    costs = IndianOptionCosts()
    assert costs.trade(100, 1000, False, 0.1)["taxes"] == pytest.approx(100 * 0.00003)
    assert costs.expire(200, 1000, is_long=True)["taxes"] == pytest.approx(200 * 0.0015)
    assert costs.expire(200, 1000, is_long=False)["taxes"] == 0


def test_slippage_grows_in_a_sell_off_and_never_beats_the_price():
    costs = IndianOptionCosts()
    assert costs.trade(100, 1000, True, 0.60)["slippage"] == pytest.approx(4.0)
    assert costs.trade(0.10, 1000, True, 0.15)["slippage"] == pytest.approx(0.10)
    assert costs.with_slippage(3).trade(100, 1000, True, 0.1)["slippage"] == pytest.approx(3.0)


def test_costs_reduce_every_trade():
    data = make_market(days=120)
    free, charged = run(data, **HOLD).trades, run(data, costs=IndianOptionCosts(), **HOLD).trades
    assert (charged["net_points"] < free["net_points"]).all()
    assert charged["gross_points"].to_numpy() == pytest.approx(free["gross_points"].to_numpy())


# ----------------------------------------------------------------- statistics
def test_performance_on_a_series_with_known_answers():
    days = pd.bdate_range("2020-01-01", periods=1000)
    market = pd.Series(np.random.default_rng(1).normal(0.0002, 0.01, 1000), index=days)
    stats = performance(0.5 * market + 0.0003, market)
    assert stats["beta"] == pytest.approx(0.5)
    assert stats["alpha"] == pytest.approx(0.0003 * 261, rel=0.01)

    drop = pd.Series([0.10, -0.20, 0.05], index=days[:3])
    assert performance(drop)["max_drawdown"] == pytest.approx(-0.20)
    first_day_loss = pd.Series([-0.20, 0.05, 0.05], index=days[:3])
    assert performance(first_day_loss)["max_drawdown"] == pytest.approx(-0.20)


def test_sharpe_interval_covers_the_truth_as_often_as_it_claims():
    days = pd.bdate_range("2015-01-01", periods=1250)
    truth, hits = 0.05 * np.sqrt(1250 / ((days[-1] - days[0]).days / 365.25)), 0
    for seed in range(200):
        values = np.random.default_rng(seed).normal(0.0005, 0.01, len(days))
        low, high = sharpe_interval(pd.Series(values, index=days), confidence=0.90, draws=400)
        hits += low < truth < high
    assert 0.84 <= hits / 200 <= 0.96


def test_sharpe_interval_is_repeatable():
    days = pd.bdate_range("2020-01-01", periods=500)
    returns = pd.Series(np.random.default_rng(2).normal(0.0005, 0.01, 500), index=days)
    assert sharpe_interval(returns) == sharpe_interval(returns)


def test_trade_statistics_split_costs_from_the_edge():
    trades = run(make_market(days=250), costs=IndianOptionCosts()).trades
    stats = trade_statistics(trades)
    assert stats["gross_points"] - stats["cost_points"] == pytest.approx(stats["net_points"])
    assert 0 < stats["cost_share_of_credit"] < 1


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        PremiumSellingConfig(structure="butterfly")
    with pytest.raises(ValueError):
        PremiumSellingConfig(short_delta=0.05, wing_delta=0.20)
