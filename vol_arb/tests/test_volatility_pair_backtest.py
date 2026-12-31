"""The volatility pair engine against made-up markets where the right answer is known."""

import re

import numpy as np
import pandas as pd
import pytest

from vol_arb.backtest import (
    IndianFuturesCosts,
    IndianOptionCosts,
    VolatilityPairBacktest,
    pair_trade_statistics,
)
from vol_arb.data.index_pair import IndexPair
from vol_arb.data.option_history import DataError, OptionHistory
from vol_arb.examples import banknifty_vs_nifty as report
from vol_arb.strategies.volatility_pair import (
    VolatilityPairConfig,
    VolatilityPairStrategy,
)
from vol_arb.tests.synthetic_market import make_market
from vol_arb.utils.black_scholes import black76_delta, black76_price

FREE = dict(option_costs=IndianOptionCosts.none(), futures_costs=IndianFuturesCosts.none())
START = np.array([45000.0, 20000.0])


def random_paths(days, realized=(0.20, 0.16), correlation=0.88, seed=0):
    """Two driftless indexes that move together, one column each."""
    common, own = np.random.default_rng(seed).standard_normal((2, days - 1))
    shocks = np.c_[correlation * common + np.sqrt(1 - correlation ** 2) * own, common]
    sd = np.array(realized) / np.sqrt(252)
    return START * np.exp(np.r_[[[0, 0]], np.cumsum(sd * shocks - 0.5 * sd ** 2, axis=0)])


def make_pair(paths, bank_vol=0.20, nifty_vol=0.16, bank_weekday=3, steps=(100, 50), change=None):
    """An IndexPair on the given index levels, with monthly expiries only."""
    wiggle = 1 + 0.001 * (np.arange(len(paths)) % 3)  # so that "normal" has some width
    bank = make_market(paths[:, 0], implied_vol=bank_vol * wiggle, weekday=bank_weekday,
                       weeks=0, step=steps[0], reach=0.2, symbol="BANKNIFTY")
    nifty = make_market(paths[:, 1], implied_vol=nifty_vol, weeks=0, step=steps[1], reach=0.2)
    if change:
        bank, nifty = change(bank), change(nifty)
    return IndexPair(OptionHistory(bank, rate=0.0), OptionHistory(nifty, rate=0.0))


def run(pair, account=FREE, **rules):
    rules = {"lookback": 10, **rules}
    return VolatilityPairBacktest(pair, **account).run(
        VolatilityPairStrategy(VolatilityPairConfig(**rules)))


def straddle(level, strike, years, vol):
    return sum(float(black76_price(level, strike, years, 0.0, vol, k)) for k in ("call", "put"))


# --------------------------------------------------------------------- the bet
def test_same_money_on_both_sides():
    pair = make_pair(random_paths(60))
    trades = run(pair, rule="always sell").trades
    assert trades["banknifty_premium"].to_numpy() == pytest.approx(trades["nifty_premium"])
    assert (trades["nifty_units"] * trades["nifty_at_entry"]).to_numpy() == pytest.approx(
        trades["equity"].to_numpy())
    same_value = run(pair, rule="always sell", match="value").trades
    assert (same_value["banknifty_units"] * same_value["banknifty_at_entry"]).to_numpy() == \
        pytest.approx((same_value["nifty_units"] * same_value["nifty_at_entry"]).to_numpy())


def test_only_the_ratio_matters():
    """A rise of a quarter in both volatilities cancels out. In Bank Nifty's alone it costs a quarter."""
    still, rise = np.tile(START, (22, 1)), np.where(np.arange(22) >= 12, 1.25, 1.0)
    pair = make_pair(still, 0.20 * rise, 0.16 * rise)
    together, day = run(pair, rule="always sell"), pair.days[12]
    alone = run(make_pair(still, 0.20 * rise, 0.16), rule="always sell")
    premium = together.trades["nifty_premium"].iloc[0]
    assert together.trades["entry"].iloc[0] < day < together.trades["exit"].iloc[0]
    assert abs(together.daily["gross"][day]) < 0.01 * premium
    left = np.sqrt((22 - 12 - 2) / (22 - 8 - 2))  # premium shrinks with the root of time
    assert alone.daily["gross"][day] == pytest.approx(-0.25 * left * premium, rel=0.08)


@pytest.fixture(scope="module", params=[0.20, 0.23])
def eight_years(request):
    """Nifty moves by exactly what its options imply. Bank Nifty delivers 20%."""
    return request.param, make_pair(random_paths(2100, seed=4), request.param, steps=(400, 200))


def test_fairly_priced_pairs_earn_nothing_and_dear_ones_earn_the_gap(eight_years):
    """Average profit is what was collected less what it is worth at realized volatility."""
    implied, pair = eight_years
    for hedge in (True, False):
        trades, edge = run(pair, rule="always sell", hedge=hedge).trades, []
        for _, t in trades.iterrows():
            sessions = pair.days.get_loc(t["exit"]) - pair.days.get_loc(t["entry"])
            strike = float(t["banknifty_legs"].split("PE")[0][1:])
            fair = straddle(t["banknifty_at_entry"], strike, sessions / 252, 0.20)
            nifty_strike = float(t["nifty_legs"].split("PE")[0][1:])
            nifty_fair = straddle(t["nifty_at_entry"], nifty_strike, sessions / 252, 0.16)
            edge.append(t["banknifty_premium"] - fair * t["banknifty_units"]
                        + nifty_fair * t["nifty_units"] - t["nifty_premium"])
        edge, premium = np.array(edge), trades["nifty_premium"].mean()
        surprise = trades["gross"] - edge
        assert len(trades) > 90
        assert abs(surprise.mean()) < 3 * surprise.std() / np.sqrt(len(trades))
        if implied == 0.20:
            assert abs(edge.mean()) < 0.03 * premium
        else:
            assert edge.mean() > 0.10 * premium


@pytest.mark.parametrize("hedge", [True, False])
def test_always_buying_is_the_mirror_image_of_always_selling(hedge):
    pair = make_pair(random_paths(60, seed=3))
    sell, buy = (run(pair, rule=rule, hedge=hedge).trades.iloc[0]
                 for rule in ("always sell", "always buy"))
    assert (sell["sold"], buy["sold"]) == ("BANKNIFTY", "NIFTY")
    assert (sell["entry"], sell["exit"]) == (buy["entry"], buy["exit"])
    assert buy["gross"] == pytest.approx(-sell["gross"]) and abs(sell["gross"]) > 1000


def test_hedging_removes_most_of_the_noise(eight_years):
    _, pair = eight_years
    spread = {hedge: run(pair, rule="always sell", hedge=hedge).trades["gross"].std()
              for hedge in (True, False)}
    assert spread[True] < 0.5 * spread[False]


def test_hedged_profit_matches_a_recalculation_from_the_index_path():
    paths = random_paths(90, seed=5)
    pair = make_pair(paths, bank_vol=0.21)
    trades = run(pair, rule="always sell").trades
    assert len(trades) >= 3
    wiggle = 1 + 0.001 * (np.arange(90) % 3)
    for _, trade in trades.iterrows():
        first, last = pair.days.get_loc(trade["entry"]), pair.days.get_loc(trade["exit"])
        for name, column, vols, side in (("banknifty", 0, 0.21 * wiggle, -1),
                                         ("nifty", 1, np.full(90, 0.16), 1)):
            strike = float(trade[f"{name}_legs"].split("PE")[0][1:])
            assert strike / paths[first, column] == pytest.approx(1, abs=0.004)
            years = [(trade[f"{name}_expiry"] - day).days / 365 for day in pair.days]
            worth = [straddle(paths[i, column], strike, years[i], vols[i])
                     for i in range(first, last + 1)]
            held = [-side * (2 * float(black76_delta(paths[i, column], strike, years[i], vols[i])) - 1)
                    for i in range(first, last)]
            units = trade[f"{name}_units"]
            assert trade[f"{name}_options"] == pytest.approx(
                side * units * (worth[-1] - worth[0]), rel=1e-6)
            assert trade[f"{name}_futures"] == pytest.approx(
                units * np.dot(held, np.diff(paths[first:last + 1, column])), rel=1e-6)


# ------------------------------------------------------------------- the signal
def test_opens_and_closes_at_the_thresholds():
    strategy = VolatilityPairStrategy(VolatilityPairConfig(entry=1.5, exit=0.5))
    assert [strategy.opens(z) for z in (1.6, 1.5, 1.4, 0, -1.4, -1.5, np.nan)] == [-1, -1, 0, 0, 0, 1, 0]
    assert [strategy.closes(-1, z) for z in (3.0, 0.6, 0.4, -2.0, np.nan)] == [
        False, False, True, True, False]
    assert [strategy.closes(1, z) for z in (-3.0, -0.6, -0.4, 2.0, np.nan)] == [
        False, False, True, True, False]
    held = VolatilityPairStrategy(VolatilityPairConfig(exit=None))
    assert not held.closes(-1, -2.0)
    always = VolatilityPairStrategy(VolatilityPairConfig(rule="always sell"))
    assert always.opens(np.nan) == -1 and not always.closes(-1, -9.0)


@pytest.mark.parametrize("lag", [0, 1, 2])
@pytest.mark.parametrize("vol, sold", [(0.26, "BANKNIFTY"), (0.15, "NIFTY")])
def test_trades_the_dear_side_after_the_signal(lag, vol, sold):
    """The ratio leaves its range on day 30 and is back in it on day 34."""
    vols = np.full(50, 0.20)
    vols[30:34] = vol
    pair = make_pair(np.tile(START, (50, 1)), bank_vol=vols)
    trade, = run(pair, {**FREE, "execution_lag": lag}, lookback=20).trades.itertuples()
    assert (trade.sold, trade.exit_reason) == (sold, "ratio back to normal")
    assert [pair.days.get_loc(d) for d in (trade.entry, trade.exit)] == [30 + lag, 34 + lag]
    assert trade.stretch * (1 if sold == "BANKNIFTY" else -1) > 1.5


@pytest.mark.parametrize("jump, reopened", [(33, True), (25, False)])
def test_opens_the_next_month_only_if_still_stretched(jump, reopened):
    """After a jump that lasts, the new level slowly becomes normal and the reading decays."""
    vols = np.where(np.arange(70) >= jump, 0.26, 0.20)
    pair = make_pair(np.tile(START, (70, 1)), bank_vol=vols)
    trades = run(pair, lookback=30).trades
    assert trades["entry"].iloc[0] == pair.days[jump + 1]
    assert (trades["exit"].iloc[0], trades["exit_reason"].iloc[0]) == (pair.days[40], "expiry")
    assert (pair.days[40] in set(trades["entry"])) == reopened


def test_stretch_compares_a_day_with_the_days_before_it():
    paths = random_paths(60)
    vols = 0.20 * np.exp(0.05 * np.random.default_rng(1).standard_normal(60))
    pair = make_pair(paths, bank_vol=vols)
    config = VolatilityPairConfig(lookback=20)
    reading = VolatilityPairStrategy(config).stretch(pair)
    level = np.log(pair.implied(7)["ratio"].to_numpy())
    assert level == pytest.approx(np.log(vols * (1 + 0.001 * (np.arange(60) % 3)) / 0.16), abs=1e-6)
    for day in (16, 25, 59):
        past = level[max(0, day - 20):day]
        assert reading.iloc[day] == pytest.approx((level[day] - past.mean()) / past.std(ddof=1))
    assert reading.iloc[:16].isna().all()  # fewer than 80% of 20 sessions

    moves = np.log(paths[1:] / paths[:-1])
    against = VolatilityPairStrategy(VolatilityPairConfig(lookback=20, against_realized=True))
    realized = [np.sqrt((moves[d - 21:d] ** 2).sum(axis=0)) for d in range(21, 60)]
    gap = level[21:] - np.log([r[0] / r[1] for r in realized])
    past = gap[-21:-1]
    assert against.stretch(pair).iloc[-1] == pytest.approx(
        (gap[-1] - past.mean()) / past.std(ddof=1), rel=1e-4)


def test_a_reading_needs_live_prices_near_the_money():
    def silence(data):
        """On the tenth day nothing within 3% of the index trades."""
        day = data["date"].unique()[9]
        level = data.loc[(data["date"] == day) & (data["kind"] == "FUT"), "close"].iloc[0]
        quiet = (data["date"] == day) & ((data["strike"] / level - 1).abs() < 0.03)
        return data.assign(contracts=data["contracts"].where(~quiet, 0.0))

    ratio = make_pair(random_paths(20), change=silence).implied(7)["ratio"]
    assert np.isnan(ratio.iloc[9]) and ratio.drop(ratio.index[9]).notna().all()


@pytest.mark.parametrize("bank_weekday", [3, 2])
def test_the_month_is_at_least_min_days_away(bank_weekday):
    """The nearer of the two expiries decides, and no earlier month would have done."""
    pair = make_pair(random_paths(40), bank_weekday=bank_weekday)
    seen = set()
    for day in pair.days:
        bank, nifty = pair.expiries(day, 7)
        assert (nifty - bank).days == 3 - bank_weekday
        earlier = [e for e in pair.first.monthly_expiries(day) if e < bank]
        assert (bank - day).days >= 7 and all((e - day).days < 7 for e in earlier)
        seen.add((bank - day).days)
    assert 7 in seen and 6 not in seen


# -------------------------------------------------------------------- the engine
@pytest.mark.parametrize("rule", ["stretched", "always sell"])
def test_daily_profits_add_up_to_the_trades(rule):
    vols = 0.20 * np.exp(0.06 * np.random.default_rng(3).standard_normal(250))
    result = run(make_pair(random_paths(250), bank_vol=vols), account={}, rule=rule)
    assert len(result.trades) > 10 and result.daily["position"].iloc[-1] == 0
    assert result.daily["net"].sum() == pytest.approx(result.trades["net"].sum())
    assert (1 + result.daily["return"]).prod() == pytest.approx(
        result.daily["equity"].iloc[-1] / result.capital)
    parts = result.trades[["slippage", "taxes", "fees", "brokerage"]].sum(axis=1)
    assert parts.to_numpy() == pytest.approx((result.trades["gross"] - result.trades["net"]).to_numpy())
    assert (result.trades["hedging_costs"] < parts).all()


def test_trades_do_not_depend_on_later_prices():
    vols = 0.20 * np.exp(0.06 * np.random.default_rng(3).standard_normal(200))
    paths = random_paths(200)
    cut = pd.bdate_range("2020-01-02", periods=200)[120]

    def later_prices_differ(data):
        later = data["date"] > cut
        return data.assign(close=data["close"].where(~later, data["close"] * 1.7),
                           settle=data["settle"].where(~later, data["settle"] * 1.7))

    a = run(make_pair(paths, bank_vol=vols), account={}).trades
    b = run(make_pair(paths, bank_vol=vols, change=later_prices_differ), account={}).trades
    done = a["exit"] <= cut
    assert done.sum() > 8
    pd.testing.assert_frame_equal(a[done], b[b["exit"] <= cut])


def test_both_sides_end_when_the_first_one_expires():
    """As through most of 2024, when Bank Nifty expired on Wednesday and Nifty on Thursday."""
    paths = random_paths(90, seed=7)
    pair = make_pair(paths, bank_weekday=2)
    trades = run(pair, rule="always sell").trades
    ended = trades[trades["exit_reason"] == "expiry"]
    assert len(ended) >= 3
    assert (ended["exit"] == ended["banknifty_expiry"]).all()
    assert ((ended["nifty_expiry"] - ended["exit"]).dt.days == 1).all()
    for _, trade in ended.iterrows():
        level = paths[pair.days.get_loc(trade["exit"]), 1]
        strike = float(trade["nifty_legs"].split("PE")[0][1:])
        worth = straddle(level, strike, 1 / 365, 0.16)
        assert trade["nifty_options"] == pytest.approx(
            trade["nifty_units"] * worth - trade["nifty_premium"])


@pytest.mark.parametrize("bank_weekday", [3, 2])
def test_closes_early_when_told_not_to_hold_to_expiry(bank_weekday):
    pair = make_pair(random_paths(90), bank_weekday=bank_weekday)
    trades = run(pair, rule="always sell", hold_to_expiry=False).trades
    early = trades[trades["exit_reason"] == "moved to the next month"]
    assert len(early) >= 3 and "expiry" not in set(trades["exit_reason"])
    assert ((early["banknifty_expiry"] - early["exit"]).dt.days == 6).all()  # first day below 7
    assert set(early["exit"]) <= set(trades["entry"])  # straight into the next month


def test_taxes_and_brokerage_match_a_recalculation_of_every_order():
    """
    Bank Nifty options are sold and expire on a Wednesday. Nifty options are bought, and
    sold in the market that day. Whoever sells pays the big tax: 0.15% of an option's
    price or 0.05% of a future's. Buyers pay 0.003% or 0.002% stamp duty.
    """
    paths = random_paths(60, seed=7)
    pair = make_pair(paths, bank_weekday=2)
    trades = run(pair, account={}, rule="always sell").trades
    trade = trades[trades["exit_reason"] == "expiry"].iloc[-1]
    first, last = (pair.days.get_loc(trade[c]) for c in ("entry", "exit"))
    wiggle = 0.20 * (1 + 0.001 * (np.arange(60) % 3))
    taxes = hedging_taxes = orders = 0.0
    for name, column, vols, side in (("banknifty", 0, wiggle, -1), ("nifty", 1, np.full(60, 0.16), 1)):
        strike, units = float(trade[f"{name}_legs"].split("PE")[0][1:]), trade[f"{name}_units"]
        price = paths[:, column]

        def value(i):
            years = (trade[f"{name}_expiry"] - pair.days[i]).days / 365
            return units * straddle(price[i], strike, years, vols[i])

        def hedge(i):
            years = (trade[f"{name}_expiry"] - pair.days[i]).days / 365
            return -side * units * (2 * float(black76_delta(price[i], strike, years, vols[i])) - 1)

        held = [0.0] + [hedge(i) for i in range(first, last)]
        if name == "banknifty":     # sold, then settled: a short option pays nothing at expiry
            taxes += 0.0015 * value(first)
        else:                       # bought, then sold in the market with its hedge
            taxes += 0.00003 * value(first) + 0.0015 * value(last)
            held.append(0.0)
        moves = np.diff(held)
        hedging_taxes += sum(price[first + i] * abs(q) * (0.0005 if q < 0 else 0.00002)
                             for i, q in enumerate(moves))
        orders += 4 + len(moves) + (name == "banknifty")  # its future settles, as an order

    assert trade["taxes"] == pytest.approx(taxes + hedging_taxes, rel=1e-6)
    assert trade["brokerage"] == pytest.approx(20 * orders)
    assert hedging_taxes > 0.5 * taxes


def test_the_holder_pays_the_tax_when_options_expire():
    """With Nifty sold, the Bank Nifty straddle is held to settlement and pays 0.15% of it."""
    vols = np.where(np.arange(60) >= 33, 0.15, 0.20)
    paths = random_paths(60, seed=1)
    pair = make_pair(paths, bank_vol=vols)
    trade = run(pair, account={}, lookback=30, hedge=False).trades.iloc[0]
    assert (trade["sold"], trade["exit_reason"]) == ("NIFTY", "expiry")
    strike = float(trade["banknifty_legs"].split("PE")[0][1:])
    payoff = abs(paths[pair.days.get_loc(trade["exit"]), 0] - strike) * trade["banknifty_units"]
    premium = trade["nifty_premium"]
    assert payoff > 0.1 * premium
    assert trade["taxes"] == pytest.approx(
        0.00003 * trade["banknifty_premium"] + 0.0015 * premium + 0.0015 * payoff)


def test_unhedged_pairs_never_trade_futures():
    trades = run(make_pair(random_paths(90)), account={}, rule="always sell", hedge=False).trades
    assert (trades[["banknifty_futures", "nifty_futures", "hedging_costs"]] == 0).all(axis=None)


def test_a_hedge_band_trades_futures_less():
    pair = make_pair(random_paths(250))
    daily, band = (run(pair, account={}, rule="always sell", hedge_band=b).trades["hedging_costs"].sum()
                   for b in (0.0, 0.2))
    assert 0 < band < 0.8 * daily


def test_whole_lots_only():
    pair = make_pair(random_paths(90))
    bought = []

    class Watched(VolatilityPairBacktest):
        def _trade_future(self, position, side, units, atm_volatility):
            if units:
                bought.append(units / side.lot)
            super()._trade_future(position, side, units, atm_volatility)

    result = Watched(pair, capital=2e7, lot_value=1.6e6, **FREE).run(
        VolatilityPairStrategy(VolatilityPairConfig(rule="always sell", lookback=10)))
    for name in ("banknifty", "nifty"):
        lots = result.trades[f"{name}_units"] * result.trades[f"{name}_at_entry"] / 1.6e6
        assert lots.to_numpy() == pytest.approx(lots.round().to_numpy())
        assert lots.between(9, 14).all()
    assert len(bought) > 20 and bought == pytest.approx(np.round(bought))


def test_a_side_that_cannot_be_opened_is_skipped_and_retried():
    def thin(data):
        first = data["date"].unique()[:20]
        return data.assign(contracts=data["contracts"].where(~data["date"].isin(first), 50.0))

    pair = make_pair(random_paths(40), change=thin)
    result = run(pair, rule="always sell")
    assert result.trades["entry"].iloc[0] == pair.days[20]
    assert result.skipped["reason"].str.contains("BANKNIFTY: no liquid PE").all()
    assert result.skipped["day"].iloc[-1] == pair.days[19]


def test_strangles_sell_further_out():
    trades = run(make_pair(random_paths(60)), rule="always sell", delta=0.25).trades
    for legs, level in zip(trades["nifty_legs"], trades["nifty_at_entry"]):
        put, call = (float(k) for k in re.findall(r"(\d+)(?:PE|CE)", legs))
        assert put < 0.99 * level and call > 1.01 * level


def test_histories_must_have_the_same_days():
    paths = random_paths(20)
    nifty = make_market(paths[:, 1], weeks=0)
    bank = make_market(paths[:, 0], weeks=0, symbol="BANKNIFTY")
    late = OptionHistory(bank[bank["date"] > "2020-01-08"])
    assert IndexPair(late, OptionHistory(nifty)).days[0] == pd.Timestamp("2020-01-09")
    with pytest.raises(DataError, match="2020-01-15"):
        IndexPair(OptionHistory(bank[bank["date"] != "2020-01-15"]), OptionHistory(nifty))


def test_starts_on_the_day_asked_for_or_the_next_session():
    pair = make_pair(random_paths(40))
    first = pair.days[8]  # 80% of a 10-day lookback
    for asked, begins in ((None, first), ("2019-01-01", first), ("2020-02-01", "2020-02-03")):
        start = asked and pd.Timestamp(asked)
        assert run(pair, {**FREE, "start": start}).daily.index[0] == pd.Timestamp(begins)


def test_needs_a_history_of_the_ratio():
    with pytest.raises(ValueError, match="252-day history"):
        run(make_pair(random_paths(30)), lookback=252)


# ------------------------------------------------------------------------ costs
def test_futures_costs_match_a_contract_note_worked_by_hand():
    """Sell 650 units at 25,000 points, Rs 1.625 crore of Nifty, in a calm market."""
    cost = IndianFuturesCosts().trade(price=25000, units=650, is_sale=True, atm_volatility=0.12)
    value = 25000 * 650
    assert cost["taxes"] * 650 == pytest.approx(8125)          # 0.05%
    assert cost["slippage"] * 650 == pytest.approx(1625)       # 1 basis point
    assert cost["brokerage"] * 650 == pytest.approx(20)
    exchange, sebi = value * 183 / 1e7, value * 10 / 1e7       # Rs per crore
    assert cost["fees"] * 650 == pytest.approx(exchange + sebi + 0.18 * (20 + exchange + sebi))

    buy = IndianFuturesCosts().trade(price=25000, units=650, is_sale=False, atm_volatility=0.30)
    assert buy["taxes"] * 650 == pytest.approx(325)            # stamp duty only, 0.002%
    assert buy["slippage"] * 650 == pytest.approx(3250)        # twice as volatile, twice the cost
    settled = IndianFuturesCosts().expire(650)
    assert sum(settled.values()) * 650 == pytest.approx(20 * 1.18)


def test_bad_rules_are_refused():
    for wrong in (dict(rule="sometimes"), dict(match="delta"), dict(entry=0.5, exit=0.5),
                  dict(delta=0.6)):
        with pytest.raises(ValueError):
            VolatilityPairConfig(**wrong)


# ----------------------------------------------------------------------- report
def test_trade_statistics_are_per_hundred_rupees_of_premium():
    trades = pd.DataFrame({"return": [0.02, -0.01], "gross": [12.0, -4.0], "net": [10.0, -6.0],
                           "hedging_costs": [1.0, 1.5], "premium": [150.0, 50.0]})
    stats = pair_trade_statistics(trades)
    assert (stats["trades"], stats["win_rate"], stats["worst_trade"]) == (2, 0.5, -0.01)
    assert (stats["gross_per_100"], stats["costs_per_100"], stats["net_per_100"]) == (4.0, 2.0, 2.0)
    assert stats["hedging_costs_per_100"] == 1.25


def test_stretch_table_finds_a_planted_slope():
    """Trades that make 4 per 100 for each standard deviation of stretch, plus noise."""
    rng = np.random.default_rng(0)
    stretch = rng.normal(size=400)
    trades = pd.DataFrame({"stretch": stretch, "premium": 200.0,
                           "gross": 2 * (1 + 4 * stretch + rng.normal(0, 10, 400))})
    result = report.BacktestResult("always", 1.0, trades, pd.DataFrame(), pd.DataFrame())
    table = report.stretch_table([result]).loc["always"]
    assert list(table.index) == [*report.BUCKETS, "per standard deviation"]
    assert table["trades"].iloc[:-1].sum() == 400
    assert table.loc["above 1.5", "gross_per_100"] > 5 > -3 > table.loc["below -1.5", "gross_per_100"]
    slope = table.loc["per standard deviation"]
    assert slope["gross_per_100"] == pytest.approx(4, abs=1.5)
    assert slope["t_stat"] == pytest.approx(4 / (10 / np.sqrt(400)), rel=0.3)


def test_checks_that_cannot_matter_are_left_out():
    stretched, bare, always, bare_always = report.VERSIONS.values()
    applies = {name: [report.matters(v, change) for v in (stretched, bare, always, bare_always)]
               for name, change in report.CHECKS.items()}
    assert applies["base case"] == applies["double slippage"] == [True] * 4
    assert applies["open at 1 standard deviation"] == [True, True, False, False]
    assert applies["trade two days after the signal"] == [True, True, False, False]
    assert applies["hedge only after a 20% drift"] == [True, False, True, False]


def test_report_runs_from_cached_files_to_tables(tmp_path, monkeypatch):
    """The whole command on made-up files: every table is written and none is empty."""
    vols = 0.20 * np.exp(0.06 * np.random.default_rng(3).standard_normal(420))
    paths = random_paths(420)
    for symbol, column, vol, step in (("BANKNIFTY", 0, vols, 200), ("NIFTY", 1, 0.16, 100)):
        market = make_market(paths[:, column], implied_vol=vol, weeks=0, step=step, reach=0.2,
                             symbol=symbol)
        for day, rows in market.groupby("date"):
            path = tmp_path / "cache" / symbol / f"{day:%Y}" / f"{day:%Y-%m-%d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows.to_parquet(path)
    kept = ("base case", "no costs at all", "hedge only after a 20% drift", "hold to expiry once opened")
    monkeypatch.setattr(report, "CHECKS", {name: report.CHECKS[name] for name in kept})
    monkeypatch.setattr(report, "AFTERWARDS", report.AFTERWARDS[:2])
    monkeypatch.setattr(report, "PERIODS", {"first": ("2020-01-01", "2021-03-31"),
                                            "second": ("2021-04-01", "2099-12-31")})
    report.main(["--start", "2020-01-01", "--end", "2022-12-31", "--cache", str(tmp_path / "cache"),
                 "--output", str(tmp_path / "out"), "--compare", str(tmp_path / "none.csv")])

    out = {path.stem: pd.read_csv(path) for path in (tmp_path / "out").glob("*.csv")}
    assert set(out) == {"versions", "periods", "shocks", "years", "by_direction", "by_stretch",
                        "afterwards", "robustness_sharpe", "robustness_annual_return", "trades",
                        "daily_returns", "ratio"}
    assert list(out["versions"]["version"]) == list(report.VERSIONS)
    assert out["versions"]["from"].nunique() == 1  # every version starts on the same day
    assert len(out["trades"]) == out["versions"]["trades"].sum()
    checks = out["robustness_sharpe"].set_index(out["robustness_sharpe"].columns[0])
    assert (checks.loc["no costs at all"] > checks.loc["base case"]).all()
    assert checks.isna().sum(axis=1).to_dict() == {
        "base case": 0, "no costs at all": 0, "hedge only after a 20% drift": 2,
        "hold to expiry once opened": 2}
    assert all((tmp_path / "out" / f"{name}.png").stat().st_size > 10000 for name in ("growth", "ratio"))
