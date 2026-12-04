"""Adversarial edge cases, input rejection invariants, and concurrent thread-safety stress tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal

import numpy as np
import pydantic
import pytest

from bond_engine.pricing import price_from_ytm, solve_ytm
from bond_engine.types import (
    AmortizationStep,
    BondSpec,
    DayCountConvention,
    Frequency,
    ValidationError,
)
from bond_engine.vectorized import VectorizedBondBatch


def test_extreme_maturities_one_day_and_100_year_leap_day() -> None:
    # 1-day remaining maturity bond
    short_b = BondSpec(
        bond_id="ONE-DAY",
        issue_date=date(2026, 1, 1),
        maturity_date=date(2026, 7, 1),
        face_value="100",
        coupon_rate="0.06",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    res_1d = price_from_ytm(short_b, date(2026, 6, 30), "0.06")
    rt_1d = solve_ytm(short_b, date(2026, 6, 30), clean_price=res_1d.clean_price)
    assert abs(rt_1d.ytm - Decimal("0.06")) < Decimal("1e-10")

    # 100-year ultra-long bond maturing on leap day Feb 29, 2128
    century_b = BondSpec(
        bond_id="CENTURY-LEAP",
        issue_date=date(2028, 2, 29),
        maturity_date=date(2128, 2, 29),
        face_value="1000",
        coupon_rate="0.055",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        end_of_month=True,
    )
    res_100y = price_from_ytm(century_b, date(2028, 3, 15), "0.0625")
    rt_100y = solve_ytm(century_b, date(2028, 3, 15), clean_price=res_100y.clean_price)
    assert abs(rt_100y.ytm - Decimal("0.0625")) < Decimal("1e-11")
    assert res_100y.remaining_cashflows == 200


def test_malformed_term_sheets_and_adversarial_inputs_rejected() -> None:
    # Maturity <= issue
    with pytest.raises(pydantic.ValidationError):
        BondSpec(bond_id="BAD1", issue_date=date(2026, 6, 1), maturity_date=date(2026, 6, 1))

    # Over-amortization (> 100% principal)
    with pytest.raises(pydantic.ValidationError):
        BondSpec(
            bond_id="BAD2",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            coupon_rate="0.05",
            amortization_schedule=(
                AmortizationStep(redemption_date=date(2027, 1, 1), principal_fraction="0.60"),
                AmortizationStep(redemption_date=date(2028, 1, 1), principal_fraction="0.50"),
            ),
        )

    # Floor > Cap on FRN
    with pytest.raises(pydantic.ValidationError):
        BondSpec(
            bond_id="BAD3",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            is_floating=True,
            floor_rate="0.09",
            cap_rate="0.06",
        )

    # Zero-coupon bond with non-zero coupon rate
    with pytest.raises(pydantic.ValidationError):
        BondSpec(
            bond_id="BAD4",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            frequency=Frequency.ZERO,
            coupon_rate="0.05",
        )

    # Non-finite NaN / Inf yield rejected
    valid_b = BondSpec(
        bond_id="OK",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_rate="0.06",
    )
    with pytest.raises(ValidationError):
        price_from_ytm(valid_b, date(2026, 1, 1), float("nan"))
    with pytest.raises(ValidationError):
        price_from_ytm(valid_b, date(2026, 1, 1), float("inf"))
    # Yield <= -freq domain singularity
    with pytest.raises(ValidationError):
        price_from_ytm(valid_b, date(2026, 1, 1), "-2.0")
    # Settlement on maturity date rejected
    with pytest.raises(ValidationError):
        price_from_ytm(valid_b, date(2030, 1, 1), "0.06")


def test_concurrent_thread_safety_bit_identical_results() -> None:
    """Decimal128 localcontext isolation must guarantee zero thread contention or rounding leaks."""
    bond = BondSpec(
        bond_id="CONC-BOND",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2035, 1, 15),
        face_value="10000",
        coupon_rate="0.075",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settlement = date(2026, 6, 10)
    expected = price_from_ytm(bond, settlement, "0.0715")

    def _worker(_: int) -> tuple[Decimal, Decimal]:
        res = price_from_ytm(bond, settlement, "0.0715")
        return res.clean_price, res.risk.convexity

    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(_worker, range(64)))

    for clean, conv in outputs:
        assert clean == expected.clean_price
        assert conv == expected.risk.convexity


def test_vectorized_extreme_yield_stress_50000_bonds() -> None:
    """Stress-test vectorized YTM solver across distressed (+150%) and negative (-25%) yields."""
    batch = VectorizedBondBatch.synthetic_homogeneous(50_000, seed=31415, max_periods=20)
    rng = np.random.default_rng(31415)
    yields = rng.uniform(-0.25, 1.50, size=50_000)
    priced = batch.price_batch(yields)
    solved = batch.ytm_batch(dirty_prices=priced.dirty_price)
    assert np.all(np.isfinite(solved))
    assert float(np.max(np.abs(solved - yields))) < 1e-10
