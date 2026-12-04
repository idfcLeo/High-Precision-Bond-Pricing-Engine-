"""Dual-kernel parity (Decimal128 vs SIMD float64) and bit-exact determinism verification."""

from __future__ import annotations

import hashlib
from datetime import date, timedelta
from decimal import Decimal
from typing import List

import numpy as np

from bond_engine.cli import build_sample_market_quotes
from bond_engine.curve import YieldCurve
from bond_engine.pricing import price_from_curve
from bond_engine.types import (
    AmortizationStep,
    BondSpec,
    DayCountConvention,
    Frequency,
    StepUpCoupon,
    StubConvention,
)
from bond_engine.vectorized import VectorizedBondBatch


def _build_randomized_heterogeneous_portfolio(n: int = 120, seed: int = 7) -> List[BondSpec]:
    rng = np.random.default_rng(seed)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.ZERO]
    dcs = [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
    ]
    stubs = list(StubConvention)
    bonds: List[BondSpec] = []

    for i in range(n):
        freq = freqs[int(rng.integers(0, len(freqs)))]
        dc = dcs[int(rng.integers(0, len(dcs)))]
        stub = stubs[int(rng.integers(0, len(stubs)))]
        issue_offset = int(rng.integers(0, 700))
        tenor_days = int(rng.integers(365, 365 * 15))
        issue = date(2024, 1, 1) + timedelta(days=issue_offset)
        maturity = max(date(2026, 9, 1), issue + timedelta(days=tenor_days))
        cpn = "0" if freq == Frequency.ZERO else f"{float(rng.uniform(0.01, 0.14)):.4f}"

        step_ups = ()
        amorts = ()
        if freq != Frequency.ZERO and i % 7 == 0 and (maturity - issue).days > 1200:
            mid_d = issue + timedelta(days=(maturity - issue).days // 2)
            step_ups = (StepUpCoupon(effective_date=mid_d, coupon_rate="0.095"),)
        if freq != Frequency.ZERO and i % 9 == 0 and (maturity - issue).days > 1200:
            mid_d = issue + timedelta(days=(maturity - issue).days // 2)
            amorts = (AmortizationStep(redemption_date=mid_d, principal_fraction="0.30"),)

        bonds.append(
            BondSpec(
                bond_id=f"HET-{i:04d}",
                issue_date=issue,
                maturity_date=maturity,
                face_value="1000",
                coupon_rate=cpn,
                frequency=freq,
                day_count=dc,
                stub_convention=stub,
                step_up_schedule=step_ups,
                amortization_schedule=amorts,
            )
        )
    return bonds


def test_dual_kernel_exact_numerical_parity_heterogeneous_portfolio() -> None:
    settlement = date(2026, 6, 15)
    bonds = _build_randomized_heterogeneous_portfolio(n=120, seed=1234)
    rng = np.random.default_rng(1234)
    yields = rng.uniform(-0.02, 0.25, size=len(bonds))

    batch = VectorizedBondBatch.compile(bonds, settlement)
    report = batch.verify_parity_against_reference(
        yields,
        max_price_abs_err=1e-9,
        max_ytm_abs_err=1e-10,
    )
    assert report["checked_bonds"] == 120.0
    assert report["max_clean_price_abs_err"] < 1e-9
    assert report["max_mod_duration_abs_err"] < 1e-9
    assert report["max_ytm_roundtrip_abs_err"] < 1e-10


def test_batch_curve_discounting_parity_against_decimal_reference() -> None:
    settlement = date(2026, 6, 15)
    curve = YieldCurve.bootstrap(build_sample_market_quotes())
    bonds = _build_randomized_heterogeneous_portfolio(n=40, seed=55)
    z_spreads = np.linspace(-25.0, 220.0, len(bonds))

    batch = VectorizedBondBatch.compile(bonds, settlement)
    vec_dirty, vec_clean = batch.curve_price_batch(curve, z_spreads_bps=z_spreads)

    max_err = 0.0
    for i, b in enumerate(bonds):
        ref = price_from_curve(b, settlement, curve, z_spread_bps=float(z_spreads[i]))
        max_err = max(max_err, abs(float(ref.clean_price) - float(vec_clean[i])))
        max_err = max(max_err, abs(float(ref.dirty_price) - float(vec_dirty[i])))
    assert max_err < 1e-10


def test_bit_exact_determinism_across_repeated_batch_runs() -> None:
    batch = VectorizedBondBatch.synthetic_homogeneous(10_000, seed=99, max_periods=20)
    rng = np.random.default_rng(99)
    yields = rng.uniform(0.01, 0.15, size=10_000)

    out1 = batch.price_batch(yields)
    out2 = batch.price_batch(yields)
    h1 = hashlib.sha256(out1.clean_price.tobytes() + out1.convexity.tobytes()).hexdigest()
    h2 = hashlib.sha256(out2.clean_price.tobytes() + out2.convexity.tobytes()).hexdigest()
    assert h1 == h2

    # 10,000-bond vectorized YTM solver round-trip accuracy
    solved = batch.ytm_batch(dirty_prices=out1.dirty_price)
    assert float(np.max(np.abs(solved - yields))) < 1e-11
