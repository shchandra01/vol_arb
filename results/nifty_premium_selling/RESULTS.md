# Selling Nifty option premium: backtest results

**Five of the eight versions tested lost money, and all five would have lost even with no trading costs.** The version that held up best sells a monthly put spread and closes it early. It made 1.2% a year above cash with a worst fall of 6.0%. That is steady, but too small to stand on its own.

The test uses NSE closing prices for 4,702 trading days, 1 January 2008 to 29 December 2026. Weekly versions start in February 2019, when weekly Nifty options began.

## The eight versions

| Version | Return a year | Volatility | Sharpe ratio | 90% range | Worst fall | Trades won | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weekly iron condor, managed | −3.1% | 4.3% | −0.71 | −1.22 to −0.21 | −24.9% | 73% | 410 |
| Weekly iron condor, held to expiry | −2.0% | 5.0% | −0.39 | −0.97 to 0.17 | −20.6% | 71% | 410 |
| Weekly put spread, managed | −1.5% | 2.8% | −0.54 | −1.08 to 0.07 | −13.2% | 80% | 410 |
| Weekly put spread, held to expiry | +0.4% | 4.0% | 0.13 | −0.43 to 0.71 | −8.3% | 85% | 410 |
| Monthly iron condor, managed | −1.3% | 3.9% | −0.32 | −0.69 to 0.08 | −28.6% | 75% | 224 |
| Monthly iron condor, held to expiry | −0.9% | 5.1% | −0.14 | −0.54 to 0.25 | −29.0% | 70% | 224 |
| **Monthly put spread, managed** | +1.2% | 2.2% | 0.54 | 0.18 to 0.93 | −6.0% | 89% | 224 |
| Monthly put spread, held to expiry | +1.1% | 3.8% | 0.31 | −0.04 to 0.70 | −12.5% | 87% | 224 |
| *Nifty futures since February 2008, for comparison* | +3.8% | 20.1% | 0.29 |  | −52.5% |  |  |

Returns are after costs and over and above cash, at Rs 1 of Nifty options for every Rs 1 of capital. "Managed" closes a trade at half its maximum profit, or at a loss of twice the premium received. "Held" waits for expiry.

![Growth of Rs 100 in each version](growth.png)

## What decided the result

- **Held to expiry, the calls lost money and the puts made some.** The Nifty finished above the monthly call strike 25% of the time, while the option's price implied 19%. It finished below the put strike 15% of the time, against an implied 22%.
- **Taxes and fees hardly mattered.** At today's rates they took less than Rs 1 of every Rs 100 of premium. Assumed slippage took Rs 3 to 6.
- **Closing early helped only the monthly put spread.** There it halved the volatility and the worst fall for about the same return. The other three earned less when managed.

## Is the monthly put spread good enough?

It is the only version whose Sharpe range stays above zero, and it stayed positive in all 13 changes tested below. Four things hold it back:

- **Size.** At four times the position it would have made 4.5% a year above cash, with a worst fall of 23%.
- **Long waits.** It took 4.6 years to pass its high of January 2011.
- **The stop loss.** Without it, the Sharpe ratio drops to 0.03.
- **Luck.** If none of the eight versions had any edge, the best of them would still look this good about 8% of the time.

## Crashes and shocks

Each cell shows managed / held to expiry.

| Event | Dates | Nifty futures | Weekly iron condor | Weekly put spread | Monthly iron condor | Monthly put spread |
|---|---|---:|---:|---:|---:|---:|
| Global financial crisis | Sep–Nov 2008 | −38.3% | – | – | +0.4% / +1.2% | −1.1% / −0.8% |
| May 2009 election surge | 15–29 May 2009 | +23.6% | – | – | −7.0% / −7.0% | +0.3% / +0.7% |
| Aug 2015 China devaluation | 17 Aug – 4 Sep 2015 | −10.8% | – | – | −0.4% / −2.5% | −0.9% / −3.1% |
| Covid crash | 20 Feb – 31 Mar 2020 | −29.3% | −2.4% / −2.2% | −3.7% / −4.3% | −2.1% / −3.3% | −0.7% / −4.0% |
| Russia invades Ukraine | 14 Feb – 8 Mar 2022 | −7.9% | −0.8% / −1.5% | −1.4% / −2.4% | +0.5% / +0.1% | +0.0% / −0.4% |
| June 2024 election count | 31 May – 7 Jun 2024 | +3.1% | +0.5% / +0.5% | +0.5% / +0.6% | +0.6% / +0.5% | +0.4% / +0.5% |
| April 2025 tariff shock | 1–11 Apr 2025 | −3.0% | −1.2% / −1.5% | −1.4% / −1.4% | −1.7% / −0.8% | −1.9% / −0.9% |
| March 2026 sell-off | 2–31 Mar 2026 | −11.9% | −2.3% / +0.8% | −1.7% / −0.1% | −1.5% / −4.7% | −1.0% / −4.8% |

## One change at a time

Sharpe ratio of the managed versions when one thing changes.

| Change | Weekly iron condor | Weekly put spread | Monthly iron condor | Monthly put spread |
|---|---:|---:|---:|---:|
| Base case | −0.71 | −0.54 | −0.32 | 0.54 |
| No costs at all | −0.43 | −0.29 | −0.14 | 0.72 |
| Taxes and fees, no slippage | −0.47 | −0.32 | −0.15 | 0.70 |
| Double slippage | −0.94 | −0.75 | −0.47 | 0.38 |
| Triple slippage | −1.16 | −0.95 | −0.61 | 0.22 |
| Trade one day after the signal | −0.24 | 0.27 | −0.27 | 0.35 |
| One-lot account (Rs 15 lakh) | −0.86 | −0.65 | −0.36 | 0.51 |
| Sell 10 delta | −0.81 | −0.87 | −0.18 | 0.60 |
| Sell 15 delta | −0.91 | −0.76 | −0.16 | 0.79 |
| Sell 30 delta | −0.42 | −0.52 | 0.10 | 0.43 |
| Closer wings (10 delta) | −0.71 | −0.48 | −0.37 | 0.39 |
| No wings (unlimited risk) | −0.44 | −0.52 | −0.06 | 0.49 |
| Profit target only | −0.61 | −0.10 | −0.34 | 0.03 |
| Stop loss only | −0.47 | −0.16 | −0.14 | 0.85 |

## What the test leaves out

- **Real bid and offer prices.** NSE's daily files have closing prices only, so slippage is assumed: 1% of premium per leg, at least 0.25 points, and more when volatility is high.
- **Four trades that could not be opened,** because no strike low enough was on sale to act as crash cover: 31 January, 26 June and 29 October 2008 (monthly) and 12 March 2020 (weekly). The last one flatters the weekly versions, because the Nifty fell 14% that week.
- **Whole lots.** One Nifty lot is 65 units, about Rs 16 lakh of index at the end of 2026. The "one-lot account" row shows the effect of its brokerage.
- **Interest on the capital,** which would add the same to every version.
- **Prices during the day.** Exits are checked once a day, at the close.
- **Two trading days with no file at NSE:** 9 October 2013 and 30 March 2021. Neither was an expiry day.

Today's taxes and fees apply to the whole history. Securities transaction tax and exchange fees match NSE's circulars ([tax](https://nsearchives.nseindia.com/content/circulars/FATAX73524.pdf), [fees](https://nsearchives.nseindia.com/content/circulars/FA73061.pdf)). Stamp duty, SEBI fees, GST and brokerage came from broker pages and should be checked against a contract note. A backtest is not a track record: nobody traded these prices.

## How the rules were fixed

The trading rules, costs, versions, checks and shock dates were committed in `e8694f1`, before any NSE price was loaded, and have not changed since. Later commits changed only how NSE's files are read: which closing prices count as tradeable, which settlement level is used, and how expiries that fall on a holiday are dated.

- Monthly results for 2008 to mid-2015 were seen before the full run, while the code was being checked.
- One data fix came after the first full run. A monthly trade due on 28 November 2008 had been dropped, because the market closed at short notice the day before. Adding it back moved no Sharpe ratio by more than 0.03.

## Files

| File | Contents |
|---|---|
| `variants.csv` | Full statistics for the eight versions |
| `trades.csv` | Every trade: strikes, dates, prices, costs, result |
| `daily_returns.csv` | Daily return of each version |
| `years.csv` | Return by calendar year |
| `shocks.csv`, `robustness_sharpe.csv` | The two tables above, unrounded |

To rebuild them, run `python -m vol_arb.examples.nifty_premium_selling --download --end 2026-12-29`.
