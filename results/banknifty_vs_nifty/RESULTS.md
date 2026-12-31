# Bank Nifty against Nifty volatility: backtest results

**The strategy lost money and missed all three parts of the bar set for it in advance.** It trades the gap between Bank Nifty and Nifty option prices when that gap is far from normal. After costs it lost 2.2% a year. Before costs it made Rs 3.7 for every Rs 100 of option premium sold, and costs took Rs 11.1. None of the four versions tested is good enough to paper trade.

The test uses NSE closing prices for 4,702 trading days, 1 January 2008 to 29 December 2026. Trading starts on 6 April 2010. Before that, Bank Nifty options traded too rarely to say what a normal gap was.

## The four versions

| Version | Return a year | Volatility | Sharpe ratio | 90% range | Worst fall | Trades won | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stretched ratio, hedged daily** | −2.2% | 2.8% | −0.76 | −1.11 to −0.41 | −33.1% | 32% | 150 |
| Stretched ratio, unhedged | +1.5% | 4.8% | 0.34 | −0.05 to 0.73 | −12.8% | 49% | 150 |
| Always sell Bank Nifty, hedged daily | −5.4% | 4.2% | −1.29 | −1.57 to −1.03 | −60.5% | 28% | 201 |
| Always sell Bank Nifty, unhedged | −6.7% | 8.2% | −0.80 | −1.20 to −0.39 | −69.4% | 41% | 201 |
| *Nifty futures, for comparison* | +4.4% | 16.5% | 0.35 |  | −40.5% |  |  |
| *Bank Nifty futures, for comparison* | +6.5% | 22.5% | 0.39 |  | −48.6% |  |  |

Returns are after costs and over and above cash, at Rs 1 of Nifty options for every Rs 1 of capital. A signal at one day's close is traded at the next day's close. The main version is in bold.

- **The ratio** is Bank Nifty's implied volatility divided by Nifty's, for options of the same month.
- **Stretched** waits until the ratio is 1.5 standard deviations from its average of the past year. It then sells at-the-money calls and puts on the dear index and buys the same value of them on the cheap one. It closes when the ratio is back within 0.5 standard deviations, or at expiry.
- **Always sell Bank Nifty** holds the trade every month, to show what the signal adds.
- **Hedged daily** trades futures every day to cancel the effect of index moves.

![Growth of Rs 100 in each version](growth.png)

## The bar for paper trading

The bar was fixed before the test, for the main version.

| What it needed | Result | Passed |
|---|---|---|
| A Sharpe ratio whose 90% range is above zero | −1.11 to −0.41 | No |
| A profit at double slippage | −4.5% a year | No |
| A profit in two of three periods | None of the three | No |

The periods follow Bank Nifty's weekly options. The main version returned −1.5% a year before they began in May 2016, −2.4% while they traded, and −3.2% since they ended in November 2024.

## What decided the result

- **Costs were three times what the trade made.** Slippage took Rs 8.0 of every Rs 100 of premium. Taxes, fees and brokerage took Rs 3.2. Slippage is assumed, but the answer does not rest on it: with none at all, the main version would have made 0.2% a year.
- **When Bank Nifty options looked dear, the price was right.** On the 66 trades that sold them, they priced Bank Nifty to move 1.45 times as much as Nifty, against a usual 1.26. It then moved 1.48 times as much.
- **When they looked cheap, the price was wrong, but not by enough.** On the other 84 trades they priced 1.17 times, against a usual 1.30, and Bank Nifty moved 1.31 times as much. This side made Rs 7.6 before costs of Rs 11.3.
- **A wider gap did not reliably pay more.** Selling Bank Nifty every month, each extra standard deviation added Rs 1.3 per Rs 100 of premium when hedged. That is well within chance (t-statistic 0.9).
- **The unhedged version's profit came from direction, not volatility.** It holds the same options as the main version. It did better because the daily hedges lost Rs 8.6 per Rs 100 of premium, as Bank Nifty's moves tended to run on for weeks. Chance alone would make them run on that much more than Nifty's about 6% of the time. Its Sharpe range includes zero, and it loses money at double slippage.

![The ratio, its usual range, and when trades were opened](ratio.png)

## Crashes and shocks

| Event | Dates | Nifty futures | Bank Nifty futures | Stretched, hedged | Stretched, unhedged | Always sell, hedged | Always sell, unhedged |
|---|---|---:|---:|---:|---:|---:|---:|
| RBI defends the rupee | 15 Jul – 10 Sep 2013 | −2.4% | −14.5% | −1.0% | −1.8% | −4.3% | −5.4% |
| May 2014 election | 9–23 May 2014 | +10.5% | +17.1% | +1.3% | +5.3% | −1.9% | −5.4% |
| Demonetisation | 8–25 Nov 2016 | −5.2% | −4.9% | +0.2% | +1.2% | −0.1% | +3.0% |
| State bank recapitalisation | 24–27 Oct 2017 | +1.5% | +3.3% | no trade | no trade | −0.8% | −0.7% |
| IL&FS default | 21 Sep – 26 Oct 2018 | −11.7% | −8.2% | −0.2% | +1.9% | +0.3% | +4.7% |
| Corporate tax cut | 19–24 Sep 2019 | +7.0% | +11.2% | −1.9% | −2.4% | −1.6% | −2.2% |
| Covid crash and Yes Bank | 20 Feb – 31 Mar 2020 | −29.3% | −37.2% | −10.8% | −4.9% | −1.2% | −6.0% |
| Budget rally | 29 Jan – 5 Feb 2021 | +7.8% | +17.5% | +1.9% | +5.9% | −1.6% | −5.4% |
| HDFC Bank results | 16–25 Jan 2024 | −3.5% | −7.1% | +0.8% | +3.5% | −1.1% | −4.6% |
| June 2024 election count | 31 May – 7 Jun 2024 | +3.1% | +1.8% | +0.7% | −1.0% | −1.0% | +0.1% |
| April 2025 tariff shock | 1–11 Apr 2025 | −3.0% | −1.3% | −0.5% | −0.3% | −0.5% | +1.4% |
| March 2026 sell-off | 2–31 Mar 2026 | −11.9% | −17.4% | −0.3% | +1.5% | −0.8% | −6.3% |

The main version's 10.8% loss in the Covid crash was mostly assumed slippage, which rises with volatility. Three trades lost Rs 10.2 lakh, and slippage was Rs 9.2 lakh of that. Without them it would still have lost 1.4% a year.

## One change at a time

Return a year when one thing changes. A dash means the change does not affect that version.

| Change | Stretched, hedged | Stretched, unhedged | Always sell, hedged | Always sell, unhedged |
|---|---:|---:|---:|---:|
| Base case | −2.2% | +1.5% | −5.4% | −6.7% |
| No costs at all | +1.1% | +3.7% | −1.5% | −5.2% |
| Taxes and fees, no slippage | +0.2% | +3.6% | −3.4% | −5.4% |
| Double slippage | −4.5% | −0.5% | −7.3% | −7.9% |
| Triple slippage | −6.8% | −2.5% | −9.3% | −9.1% |
| Trade at the signal's own close | −2.1% | +0.4% | – | – |
| Trade two days after the signal | −2.1% | +1.7% | – | – |
| Open at 1 standard deviation | −4.2% | −0.8% | – | – |
| Open at 2 standard deviations | −0.9% | +0.5% | – | – |
| Close only at the average | −1.8% | +2.5% | – | – |
| Hold to expiry once opened | −1.4% | +2.3% | – | – |
| Compare with the past 6 months | −2.1% | +1.5% | – | – |
| Compare with the past 2 years | −2.0% | +0.5% | – | – |
| Allow for recent movement | −1.7% | −0.5% | – | – |
| Close a week before expiry | −2.4% | +0.1% | −8.8% | −8.1% |
| 25-delta strangles | −1.1% | +1.1% | −4.6% | −7.6% |
| Same index value on both sides | −2.2% | +2.1% | −5.3% | −8.4% |
| Hedge only after a 20% drift | −2.1% | – | −4.9% | – |
| Whole lots, Rs 2 crore account | −2.2% | +1.6% | −5.4% | −6.4% |

## The opposite trade, tried afterwards

Selling Bank Nifty options every month lost money even before costs, so the reverse was run too: buy Bank Nifty options and sell Nifty's. **This was not planned, so it is an idea to test on new prices, not a result.**

| Version | Return a year | Sharpe ratio | 90% range | Worst fall | Return at double slippage |
|---|---:|---:|---:|---:|---:|
| Always buy Bank Nifty, hedged daily | −2.4% | −0.55 | −0.84 to −0.27 | −40.5% | −4.3% |
| Always buy Bank Nifty, unhedged | +3.2% | 0.43 | 0.01 to 0.84 | −15.0% | +1.9% |

The unhedged one would have just cleared the bar. Three things speak against it:

- **It was picked after the fact.** If none of the six versions made money on average, the best of them would still look this good about 21% of the time.
- **It needs the thin early years.** Started in 2012, its Sharpe range is −0.07 to 0.84.
- **It is also a bet on direction.** Hedged, it loses 2.4% a year.

## What the test leaves out

- **Real bid and offer prices.** NSE's daily files have closing prices only, so slippage is assumed. It is 1% of premium per option order, at least 0.25 points, and 0.01% of value per futures order. Both rise when volatility is above 15%.
- **A liquid market in 2010 and 2011.** Only a few hundred at-the-money Bank Nifty contracts traded on a typical day then, against tens of thousands now. On 25 days the main version wanted to open and no strike was liquid enough, 22 of them in those two years. Starting in 2012 gives the same answer: −2.4% a year.
- **Matching expiry days in 2024.** From March to December, Bank Nifty's monthly options expired on a different day from Nifty's. The trade closed on the earlier one.
- **Whole lots.** Fractions of a lot are allowed. The last row of "One change at a time" uses whole lots.
- **Interest on the capital,** which would add the same to every version.
- **Prices during the day.** Signals and hedges use closing prices only.
- **Two trading days with no file at NSE:** 9 October 2013 and 30 March 2021. Neither was a monthly expiry day.

Today's taxes and fees apply to the whole history. Securities transaction tax and exchange fees are from NSE's circulars ([tax](https://nsearchives.nseindia.com/content/circulars/FATAX73524.pdf), [fees](https://nsearchives.nseindia.com/content/circulars/FA73061.pdf)). Stamp duty, SEBI fees, GST and brokerage are from broker pages, so check them against a contract note. Futures held to expiry are assumed to settle without transaction tax. A backtest is not a track record: nobody traded these prices.

## How the rules were fixed and checked

- **Fixed first.** The rules, versions, checks, shock dates, periods and the bar were committed in `4af312c`, before any Bank Nifty price history was loaded, and have not changed since. Nifty's own prices were already known from the premium-selling test.
- **Added later.** The opposite trade and the 2012 start came after the results were seen. They are kept apart in `afterwards.csv`.
- **Worked out twice.** Separate code redid all 702 trades of the four versions from NSE's raw files. Every date, strike, profit and cost matched.

## Files

| File | Contents |
|---|---|
| `versions.csv`, `periods.csv` | Full statistics for the four versions, overall and by period |
| `trades.csv` | Every trade: strikes, dates, prices, volatilities, costs, result |
| `daily_returns.csv` | Daily return of each version |
| `ratio.csv` | The ratio and how stretched it was, every day |
| `by_direction.csv`, `by_stretch.csv` | Results by index sold, and by width of the gap |
| `shocks.csv`, `years.csv` | Return through each shock, and by calendar year |
| `robustness_annual_return.csv`, `robustness_sharpe.csv` | One change at a time |
| `afterwards.csv` | Runs added after the results were seen |
| `monthly_correlation.csv` | Correlation with the Nifty premium-selling versions |

To rebuild them, run `python -m vol_arb.examples.banknifty_vs_nifty --download --end 2026-12-29`.
