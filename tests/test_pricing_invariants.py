"""Core pricing, risk sensitivity, Z-spread, ex-dividend, and BDT lattice option invariants."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.cli import build_sample_market_quotes
from bond_engine.curve import YieldCurve
from bond_engine.pricing import (
    price_from_curve,
    price_from_ytm,
    price_option_adjusted_bdt,
    solve_oas_bdt,
    solve_ytm,
    solve_z_spread,
)
from bond_engine.types import (
    BondSpec,
    CalendarName,
    DayCountConvention,
    Frequency,
    OptionScheduleEntry,
    decimal_ctx,
)


def _std_bond(**overrides) -> BondSpec:
    defaults = dict(
        bond_id="STD-10Y",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2035, 1, 15),
        face_value="1000",
        coupon_rate="0.07",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_E_360,
        calendar=CalendarName.NONE,
    )
    defaults.update(overrides)
    return BondSpec(**defaults)


def test_par_bond_identity_on_coupon_date() -> None:
    bond = _std_bond(coupon_rate="0.075")
    res = price_from_ytm(bond, date(2026, 1, 15), "0.075")
    assert res.accrued_interest == Decimal(0)
    assert abs(res.clean_price - Decimal("100")) < Decimal("1e-12")
    assert res.dirty_price == res.clean_price


@pytest.mark.parametrize("ytm", ["-0.035", "0.0", "0.045", "0.0825", "0.25", "0.65"])
def test_price_ytm_roundtrip_and_clean_dirty_identity(ytm: str) -> None:
    bond = _std_bond()
    settlement = date(2026, 4, 20)
    p_res = price_from_ytm(bond, settlement, ytm)

    # Invariant: Dirty == Clean + Accrued exact at Decimal128 (34-digit) precision
    with decimal_ctx():
        assert abs(p_res.dirty_price - (p_res.clean_price + p_res.accrued_interest)) < Decimal("1e-30")

    # Round-trip from Clean Price
    rt_clean = solve_ytm(bond, settlement, clean_price=p_res.clean_price)
    assert abs(rt_clean.ytm - Decimal(ytm)) < Decimal("1e-12")
    assert abs(rt_clean.dirty_price - p_res.dirty_price) < Decimal("1e-12")

    # Round-trip from Dirty Price
    rt_dirty = solve_ytm(bond, settlement, dirty_price=p_res.dirty_price)
    assert abs(rt_dirty.ytm - Decimal(ytm)) < Decimal("1e-12")


def test_monotonicity_convexity_and_analytical_vs_finite_diff_risk() -> None:
    bond = _std_bond()
    settlement = date(2026, 5, 1)
    y0 = Decimal("0.07")
    dy = Decimal("0.0001")  # 1bp

    r0 = price_from_ytm(bond, settlement, y0)
    r_up = price_from_ytm(bond, settlement, y0 + dy)
    r_dn = price_from_ytm(bond, settlement, y0 - dy)

    # Strict monotonicity: higher yield -> strictly lower price
    assert r_up.dirty_price < r0.dirty_price < r_dn.dirty_price

    # Strict positive convexity (Jensen's inequality)
    assert (r_up.dirty_price + r_dn.dirty_price) / Decimal(2) > r0.dirty_price
    assert r0.risk.convexity > Decimal(0)

    # Analytical Modified Duration & Convexity match central finite differences
    fd_mod_dur = (r_dn.dirty_price - r_up.dirty_price) / (Decimal(2) * r0.dirty_price * dy)
    fd_conv = (r_dn.dirty_price + r_up.dirty_price - Decimal(2) * r0.dirty_price) / (
        r0.dirty_price * dy * dy
    )
    assert abs(r0.risk.modified_duration - fd_mod_dur) < Decimal("1e-5")
    assert abs(r0.risk.convexity - fd_conv) < Decimal("1e-2")


def test_ex_dividend_clean_price_continuity() -> None:
    # 7-day ex-dividend window before 2026-07-15 coupon (cutoff = 2026-07-08)
    bond = _std_bond(ex_dividend_days=7, day_count=DayCountConvention.ACT_ACT_ICMA)
    r_cum = price_from_ytm(bond, date(2026, 7, 7), "0.07")
    r_ex = price_from_ytm(bond, date(2026, 7, 8), "0.07")

    assert not r_cum.is_ex_dividend and r_cum.accrued_interest > Decimal(0)
    assert r_ex.is_ex_dividend and r_ex.accrued_interest < Decimal(0)
    # Dirty price drops by ~1 coupon (~3.5), while clean price stays continuous (< 0.05 move for 1 day)!
    assert r_cum.dirty_price - r_ex.dirty_price > Decimal("3.0")
    assert abs(r_cum.clean_price - r_ex.clean_price) < Decimal("0.05")


def test_z_spread_roundtrip_invariant() -> None:
    curve = YieldCurve.bootstrap(build_sample_market_quotes())
    bond = _std_bond()
    settlement = date(2026, 6, 10)

    target_z_bps = Decimal("135")
    priced = price_from_curve(bond, settlement, curve, z_spread_bps=target_z_bps)
    solved_z = solve_z_spread(bond, settlement, curve, clean_price=priced.clean_price)
    assert abs(solved_z * Decimal("10000") - target_z_bps) < Decimal("1e-9")


def test_bdt_lattice_option_bounds_volatility_monotonicity_and_oas_roundtrip() -> None:
    curve = YieldCurve.bootstrap(build_sample_market_quotes())
    settlement = date(2026, 6, 10)

    opt_free = _std_bond(bond_id="OF-8Y", maturity_date=date(2033, 6, 15), coupon_rate="0.085")
    callable_b = _std_bond(
        bond_id="CALL-8Y",
        maturity_date=date(2033, 6, 15),
        coupon_rate="0.085",
        call_schedule=(
            OptionScheduleEntry(exercise_date=date(2029, 6, 15), strike_clean_price="101.0"),
            OptionScheduleEntry(exercise_date=date(2031, 6, 15), strike_clean_price="100.0"),
        ),
    )
    puttable_b = _std_bond(
        bond_id="PUT-8Y",
        maturity_date=date(2033, 6, 15),
        coupon_rate="0.085",
        put_schedule=(
            OptionScheduleEntry(exercise_date=date(2029, 6, 15), strike_clean_price="99.5"),
        ),
    )

    # 1. Option-free BDT matches exact curve price tightly
    ref_curve_res = price_from_curve(opt_free, settlement, curve)
    _, bdt_of_clean = price_option_adjusted_bdt(opt_free, settlement, curve, volatility=0.15, steps=80)
    assert abs(bdt_of_clean - ref_curve_res.clean_price) < Decimal("0.02")

    # 2. Strict option dominance invariants: P_callable <= P_option_free <= P_puttable
    _, p_call_lowvol = price_option_adjusted_bdt(callable_b, settlement, curve, volatility=0.10, steps=80)
    _, p_call_hivol = price_option_adjusted_bdt(callable_b, settlement, curve, volatility=0.25, steps=80)
    _, p_put_lowvol = price_option_adjusted_bdt(puttable_b, settlement, curve, volatility=0.10, steps=80)
    _, p_put_hivol = price_option_adjusted_bdt(puttable_b, settlement, curve, volatility=0.25, steps=80)

    assert p_call_lowvol < bdt_of_clean
    assert p_put_lowvol >= bdt_of_clean
    # Higher interest-rate volatility increases embedded option value
    assert p_call_hivol < p_call_lowvol
    assert p_put_hivol > p_put_lowvol

    # 3. Yield-to-Worst invariant: YTW <= min(YTM, YTC)
    call_res = price_from_ytm(callable_b, settlement, "0.07")
    assert call_res.ytc is not None and call_res.ytw is not None
    assert call_res.ytw <= call_res.ytm and call_res.ytw <= call_res.ytc

    # 4. OAS round-trip invariant
    _, target_clean = price_option_adjusted_bdt(
        callable_b, settlement, curve, volatility=0.15, oas=0.0125, steps=60
    )
    solved_oas = solve_oas_bdt(callable_b, settlement, curve, target_clean, volatility=0.15, steps=60)
    assert abs(solved_oas - Decimal("0.0125")) < Decimal("1e-6")
