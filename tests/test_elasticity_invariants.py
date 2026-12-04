"""Invariants for price elasticity of demand, primary auctions, and block-trade liquidity impact."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bond_engine.elasticity import (
    AuctionMechanism,
    IsoelasticDemandCurve,
    LogitInstitutionalDemandCurve,
    OrderBookBid,
    TradeSide,
    clear_auction_fast_vectorized,
    clear_primary_auction,
    compute_block_execution_price,
)
from bond_engine.types import BondSpec, DayCountConvention, Frequency, ValidationError


def _benchmark_bond() -> BondSpec:
    return BondSpec(
        bond_id="ELAST-10Y",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2035, 1, 15),
        face_value="1000",
        coupon_rate="0.0725",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_E_360,
    )


def test_isoelastic_and_logit_demand_invariants_and_duration_coupling() -> None:
    iso = IsoelasticDemandCurve(
        base_price=Decimal("100"), base_quantity=Decimal("1000"), elasticity=Decimal("-12.0")
    )
    # Exact inverse round-trip
    q = iso.quantity_at_price(Decimal("101.5"))
    assert q < Decimal("1000")  # Law of Demand
    assert abs(iso.price_for_quantity(q) - Decimal("101.5")) < Decimal("1e-24")

    # Logit institutional curve: analytical point elasticity matches central finite difference
    logit = LogitInstitutionalDemandCurve(
        max_quantity=Decimal("2500"), midpoint_price=Decimal("100.0"), price_sensitivity=Decimal("0.45")
    )
    p = Decimal("100.5")
    dp = Decimal("1e-5")
    q0 = logit.quantity_at_price(p)
    dq_dp = (logit.quantity_at_price(p + dp) - logit.quantity_at_price(p - dp)) / (Decimal(2) * dp)
    fd_ed = dq_dp * (p / q0)
    exact_ed = logit.point_price_elasticity(p)
    assert exact_ed < Decimal(0)
    assert abs(exact_ed - fd_ed) < Decimal("1e-7")

    # Verify coupled duration-yield elasticity identity: E_y == (dQ/Q)/(dy/y) via finite difference
    bond = _benchmark_bond()
    settlement = date(2026, 6, 10)
    y0 = Decimal("0.0725")
    dy = Decimal("1e-6")
    from bond_engine.pricing import price_from_ytm

    q_y0 = logit.quantity_at_price(price_from_ytm(bond, settlement, y0).clean_price)
    q_up = logit.quantity_at_price(price_from_ytm(bond, settlement, y0 + dy).clean_price)
    q_dn = logit.quantity_at_price(price_from_ytm(bond, settlement, y0 - dy).clean_price)
    fd_ey = ((q_up - q_dn) / (Decimal(2) * dy)) * (y0 / q_y0)
    exact_ey = logit.point_yield_elasticity(bond, settlement, y0)
    assert exact_ey > Decimal(0)
    assert abs(exact_ey - fd_ey) < Decimal("1e-4")


def test_primary_auction_conservation_price_priority_and_monotonicity() -> None:
    bond = _benchmark_bond()
    settlement = date(2026, 6, 10)
    bids = [
        OrderBookBid(bid_id="B1", investor_id="INV1", limit_clean_price="101.00", quantity="300"),
        OrderBookBid(bid_id="B2", investor_id="INV2", limit_clean_price="100.50", quantity="400"),
        OrderBookBid(bid_id="B3", investor_id="INV3", limit_clean_price="100.50", quantity="600"),
        OrderBookBid(bid_id="B4", investor_id="INV4", limit_clean_price="99.80", quantity="500"),
        OrderBookBid(bid_id="B5", investor_id="INV5", limit_clean_price="99.00", quantity="700"),
    ]

    # Clear target = 800 (exhausts B1=300, splits 500 pro-rata across B2(400) & B3(600) -> 200 & 300)
    res_uni = clear_primary_auction(bond, settlement, bids, target_quantity="800", mechanism=AuctionMechanism.UNIFORM_PRICE)
    res_disc = clear_primary_auction(bond, settlement, bids, target_quantity="800", mechanism=AuctionMechanism.DISCRIMINATORY)

    # 1. Exact supply conservation invariant
    assert sum((a.filled_quantity for a in res_uni.allocations), Decimal(0)) == Decimal("800")
    assert res_uni.clearing_clean_price == Decimal("100.50")

    # 2. Exact pro-rata fairness at marginal clearing level
    alloc_map = {a.bid_id: a.filled_quantity for a in res_uni.allocations}
    assert alloc_map["B1"] == Decimal("300")
    assert alloc_map["B2"] == Decimal("200")
    assert alloc_map["B3"] == Decimal("300")
    assert alloc_map["B4"] == Decimal("0")
    assert alloc_map["B5"] == Decimal("0")

    # 3. Law of Demand: local price elasticity <= 0
    assert res_uni.local_price_elasticity <= Decimal(0)

    # 4. Discriminatory auction extracts >= Uniform-price issuer proceeds on identical book
    assert res_disc.issuer_proceeds >= res_uni.issuer_proceeds

    # 5. Monotonicity: larger issuance size requires >= clearing yield (<= clearing clean price)
    res_large = clear_primary_auction(bond, settlement, bids, target_quantity="1600")
    assert res_large.clearing_clean_price <= res_uni.clearing_clean_price
    assert res_large.clearing_ytm >= res_uni.clearing_ytm

    # 6. Undersubscribed auction fills exact total bid supply
    res_under = clear_primary_auction(bond, settlement, bids, target_quantity="5000")
    assert res_under.filled_quantity == Decimal("2500")
    assert res_under.oversubscription_ratio == Decimal("0.5")


def test_vectorized_auction_matches_exact_clearing_price() -> None:
    rng = np.random.default_rng(77)
    prices = np.round(rng.uniform(98.0, 102.0, size=200), 2)
    qtys = np.round(rng.uniform(5.0, 50.0, size=200), 2)
    target = float(np.sum(qtys) * 0.6)

    fast = clear_auction_fast_vectorized(prices, qtys, target)
    bids = [
        OrderBookBid(bid_id=f"B{i}", investor_id="I", limit_clean_price=f"{prices[i]:.2f}", quantity=f"{qtys[i]:.2f}")
        for i in range(len(prices))
    ]
    exact = clear_primary_auction(_benchmark_bond(), date(2026, 6, 10), bids, target_quantity=f"{target:.6f}")
    assert abs(fast["clearing_price"] - float(exact.clearing_clean_price)) < 1e-6
    assert fast["local_price_elasticity"] <= 0.0


def test_block_execution_slippage_and_monotonicity_invariants() -> None:
    bond = _benchmark_bond()
    settlement = date(2026, 6, 10)

    sell_small = compute_block_execution_price(
        bond, settlement, "0.0725", market_depth="200", trade_quantity="20", side=TradeSide.SELL, elasticity="-10"
    )
    sell_large = compute_block_execution_price(
        bond, settlement, "0.0725", market_depth="200", trade_quantity="100", side=TradeSide.SELL, elasticity="-10"
    )
    buy_large = compute_block_execution_price(
        bond, settlement, "0.0725", market_depth="200", trade_quantity="100", side=TradeSide.BUY, elasticity="-10"
    )

    # Slippage cost strictly positive; SELL lowers price / raises yield; BUY raises price / lowers yield
    assert sell_small.slippage_cost > Decimal(0)
    assert sell_large.slippage_cost > sell_small.slippage_cost
    assert sell_large.avg_execution_clean_price < sell_large.base_clean_price
    assert sell_large.yield_impact_bps > Decimal(0)
    assert buy_large.avg_execution_clean_price > buy_large.base_clean_price
    assert buy_large.yield_impact_bps < Decimal(0)
    assert buy_large.slippage_cost > Decimal(0)

    # Unit-elastic limiting case (elasticity == -1.0 -> alpha == -1.0 -> log formula branch)
    unit_sell = compute_block_execution_price(
        bond, settlement, "0.0725", market_depth="200", trade_quantity="50", side=TradeSide.SELL, elasticity="-1"
    )
    assert unit_sell.slippage_cost > Decimal(0)
    assert unit_sell.avg_execution_clean_price < unit_sell.base_clean_price

    # Positive elasticity violates Law of Demand -> rejected
    with pytest.raises(ValidationError):
        compute_block_execution_price(
            bond, settlement, "0.0725", market_depth="200", trade_quantity="50", side=TradeSide.SELL, elasticity="5.0"
        )
