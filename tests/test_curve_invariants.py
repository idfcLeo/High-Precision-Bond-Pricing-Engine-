"""Invariants for zero-curve bootstrapping, no-arbitrage interpolation, and KRD partition of unity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bond_engine.cli import build_sample_market_quotes
from bond_engine.curve import YieldCurve
from bond_engine.pricing import STANDARD_KEY_TENORS, price_from_curve
from bond_engine.types import (
    ArbitrageError,
    BondSpec,
    DayCountConvention,
    Frequency,
    InterpolationMethod,
    MarketQuote,
)


@pytest.mark.parametrize("method", [InterpolationMethod.LOG_LINEAR_DF, InterpolationMethod.PCHIP_ZERO])
def test_bootstrap_exact_par_repricing_and_monotonic_discount_factors(method: InterpolationMethod) -> None:
    quotes = build_sample_market_quotes()
    curve = YieldCurve.bootstrap(quotes, method=method)

    # Invariant 1: DF(0) == 1.0
    assert curve.discount_factor(0) == Decimal(1)

    # Invariant 2: Strictly decreasing positive discount factors across fine grid
    grid = [Decimal(i) / Decimal(4) for i in range(1, 121)]  # 0.25Y to 30Y
    prev_df = Decimal(1)
    for t in grid:
        df = curve.discount_factor(t)
        assert Decimal(0) < df < prev_df
        prev_df = df

    # Invariant 3: Bootstrapped curve reprices every input quote to < 1e-12
    errs = curve.verify_par_repricing(quotes)
    assert max(errs.values()) < Decimal("1e-12")


@pytest.mark.parametrize("method", [InterpolationMethod.LOG_LINEAR_DF, InterpolationMethod.PCHIP_ZERO])
def test_vectorized_discount_factor_parity(method: InterpolationMethod) -> None:
    curve = YieldCurve.bootstrap(build_sample_market_quotes(), method=method)
    t_grid = np.linspace(0.0, 35.0, 250)
    vec_dfs = curve.discount_factors_vectorized(t_grid)
    dec_dfs = np.array([float(curve.discount_factor(float(t))) for t in t_grid])
    assert float(np.max(np.abs(vec_dfs - dec_dfs))) < 1e-14


def test_static_arbitrage_negative_forward_rejected() -> None:
    # 2Y DF > 1Y DF implies negative forward rate -> rejected when allow_negative_rates=False
    with pytest.raises(ArbitrageError):
        YieldCurve(
            tenors=(Decimal("1"), Decimal("2")),
            discount_factors=(Decimal("0.92"), Decimal("0.95")),
            zero_rates=(Decimal("0.08338"), Decimal("0.02565")),
            allow_negative_rates=False,
        )


def test_key_rate_durations_sum_to_effective_duration_invariant() -> None:
    curve = YieldCurve.bootstrap(build_sample_market_quotes(), method=InterpolationMethod.LOG_LINEAR_DF)
    bond = BondSpec(
        bond_id="KRD-10Y",
        issue_date=date(2026, 1, 15),
        maturity_date=date(2036, 1, 15),
        face_value="100",
        coupon_rate="0.0725",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    res = price_from_curve(bond, date(2026, 6, 15), curve, compute_krd=True)
    assert res.risk.key_rate_durations is not None
    assert res.risk.effective_duration is not None

    krd_sum = sum(res.risk.key_rate_durations.values(), Decimal(0))
    # Partition of unity of triangular tent bumps guarantees sum(KRD) == Effective Duration
    assert abs(krd_sum - res.risk.effective_duration) < Decimal("0.02")
    # 10Y tenor must carry the dominant key-rate exposure for a 10Y bond
    assert res.risk.key_rate_durations["10Y"] > Decimal("4.0")
    assert len(res.risk.key_rate_durations) == len(STANDARD_KEY_TENORS)
