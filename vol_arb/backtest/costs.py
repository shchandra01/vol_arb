"""
Cost of trading index options in India.
"""

from dataclasses import dataclass, replace
from typing import Dict


@dataclass(frozen=True)
class IndianOptionCosts:
    """
    Taxes, fees, brokerage and slippage per unit of the index, in index points.

    Statutory rates are the ones in force since 1 April 2026. Applied to the whole
    history they answer "what would this earn under today's taxes?", which is the
    question for anyone about to trade it.

    Slippage is an assumption, not data: end-of-day files hold no bid or ask. Each
    leg pays 1% of its premium, at least 0.25 points, and proportionally more when
    at-the-money volatility is above 15%, because spreads widen in a sell-off.
    Replace it with measured fills once paper trading has produced some.
    """
    stt_on_sale: float = 0.0015          # of premium, paid by the seller
    stt_on_exercise: float = 0.0015      # of intrinsic value, paid by the holder
    exchange_fee: float = 0.0003553      # of premium, both sides
    sebi_fee: float = 0.000001           # of premium, both sides (Rs 10 per crore)
    stamp_duty_on_buy: float = 0.00003   # of premium, paid by the buyer
    gst: float = 0.18                    # on brokerage, exchange and SEBI fees
    brokerage_per_order: float = 20.0    # rupees, per leg

    slippage_pct: float = 0.01
    slippage_min: float = 0.25
    calm_volatility: float = 0.15

    def trade(self, price: float, units: float, is_sale: bool,
              atm_volatility: float) -> Dict[str, float]:
        """
        Cost of buying or selling one leg in the market.

        Args:
            price: Option premium
            units: Quantity (lots x lot size), which spreads the flat brokerage
            is_sale: True when selling, whether to open or to close
            atm_volatility: At-the-money implied volatility that day

        Returns:
            Cost in points per unit, by category
        """
        stress = max(1.0, atm_volatility / self.calm_volatility)
        slippage = max(self.slippage_min, self.slippage_pct * stress * price)
        if is_sale:
            slippage = min(slippage, price)  # an option never sells for less than zero
        taxes = price * (self.stt_on_sale if is_sale else self.stamp_duty_on_buy)
        return self._with_fees(slippage, taxes, price * (self.exchange_fee + self.sebi_fee), units)

    def expire(self, intrinsic: float, units: float, is_long: bool) -> Dict[str, float]:
        """
        Cost of holding one leg to cash settlement. Only the holder of an option that
        finishes in the money pays transaction tax. Brokers charge a leg that expires
        like any other order.
        """
        taxes = self.stt_on_exercise * intrinsic if is_long else 0.0
        return self._with_fees(0.0, taxes, 0.0, units)

    def _with_fees(self, slippage: float, taxes: float, fees: float,
                   units: float) -> Dict[str, float]:
        brokerage = self.brokerage_per_order / units
        return {
            "slippage": slippage,
            "taxes": taxes,
            "fees": fees + self.gst * (fees + brokerage),
            "brokerage": brokerage,
        }

    def with_slippage(self, multiple: float) -> "IndianOptionCosts":
        """Copy with slippage scaled, for sensitivity tests."""
        return replace(self, slippage_pct=self.slippage_pct * multiple,
                       slippage_min=self.slippage_min * multiple)

    @classmethod
    def none(cls) -> "IndianOptionCosts":
        """No costs at all, to measure the gross edge."""
        return cls(stt_on_sale=0, stt_on_exercise=0, exchange_fee=0, sebi_fee=0,
                   stamp_duty_on_buy=0, gst=0, brokerage_per_order=0,
                   slippage_pct=0, slippage_min=0)
