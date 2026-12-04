"""Unit and invariant tests for contractual schedules, stubs, step-ups, amortization, and FRNs."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.curve import YieldCurve
from bond_engine.schedule import compute_accrued_interest, generate_cashflows
from bond_engine.types import (
    AmortizationStep,
    BondSpec,
    CalendarName,
    DayCountConvention,
    Frequency,
    StepUpCoupon,
    StubConvention,
)


def test_amortizing_bond_principal_conservation_invariant() -> None:
    bond = BondSpec(
        bond_id="AMORT-INV",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        face_value="250000",
        coupon_rate="0.08",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        amortization_schedule=(
            AmortizationStep(redemption_date=date(2027, 1, 1), principal_fraction="0.20"),
            AmortizationStep(redemption_date=date(2028, 1, 1), principal_fraction="0.30"),
            AmortizationStep(redemption_date=date(2029, 1, 1), principal_fraction="0.25"),
        ),
    )
    cfs = generate_cashflows(bond)
    total_principal = sum((cf.principal_amount for cf in cfs), Decimal(0))
    assert total_principal == bond.face_value

    # Coupons strictly shrink as notional amortizes down
    first_cpn = cfs[0].coupon_amount
    last_cpn = cfs[-1].coupon_amount
    assert last_cpn < first_cpn * Decimal("0.30")


def test_step_up_schedule_transitions_at_exact_effective_dates() -> None:
    bond = BondSpec(
        bond_id="STEP-UP",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2029, 1, 15),
        face_value="1000",
        coupon_rate="0.06",
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_E_360,
        step_up_schedule=(
            StepUpCoupon(effective_date=date(2027, 1, 15), coupon_rate="0.075"),
            StepUpCoupon(effective_date=date(2028, 1, 15), coupon_rate="0.090"),
        ),
    )
    cfs = generate_cashflows(bond)
    rates = [cf.coupon_rate for cf in cfs]
    assert rates == [Decimal("0.06"), Decimal("0.06"), Decimal("0.075"), Decimal("0.090")]


@pytest.mark.parametrize("stub", list(StubConvention))
def test_stub_conventions_cover_exact_issue_to_maturity_span(stub: StubConvention) -> None:
    bond = BondSpec(
        bond_id=f"STUB-{stub.value}",
        issue_date=date(2025, 3, 10),
        maturity_date=date(2027, 1, 15),
        face_value="100",
        coupon_rate="0.07",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        stub_convention=stub,
        calendar=CalendarName.NONE,
    )
    cfs = generate_cashflows(bond)
    assert cfs[0].accrual_start == bond.issue_date
    assert cfs[-1].accrual_end == bond.maturity_date
    # Contiguous non-overlapping accrual periods invariant
    for i in range(len(cfs) - 1):
        assert cfs[i].accrual_end == cfs[i + 1].accrual_start


def test_ex_dividend_negative_accrued_and_coupon_date_zero_accrued() -> None:
    bond = BondSpec(
        bond_id="EXDIV-TEST",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2030, 6, 15),
        face_value="100",
        coupon_rate="0.06",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        ex_dividend_days=7,
    )
    cfs = generate_cashflows(bond)

    # Exact coupon date -> accrued == 0
    acc_on_cpn, ex_on_cpn, _ = compute_accrued_interest(bond, date(2026, 6, 15), cfs)
    assert acc_on_cpn == Decimal(0)
    assert not ex_on_cpn

    # 8 days before coupon (outside 7-day ex-div window) -> positive accrued
    acc_cum, is_ex_cum, _ = compute_accrued_interest(bond, date(2026, 6, 7), cfs)
    assert acc_cum > Decimal(0)
    assert not is_ex_cum

    # 5 days before coupon (inside 7-day ex-div window) -> negative accrued
    acc_ex, is_ex_div, _ = compute_accrued_interest(bond, date(2026, 6, 10), cfs)
    assert acc_ex < Decimal(0)
    assert is_ex_div


def test_frn_floor_and_cap_clamping_invariant() -> None:
    # Steep curve from 3% to 12% to trigger both floor (5%) and cap (9%)
    curve = YieldCurve.from_zero_rates(
        tenors=["0.5", "1.0", "2.0", "5.0"],
        zero_rates=["0.03", "0.04", "0.08", "0.11"],
    )
    frn = BondSpec(
        bond_id="FRN-COLLAR",
        issue_date=date(2026, 1, 1),
        maturity_date=date(2030, 1, 1),
        face_value="100",
        coupon_rate="0.05",
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_360,
        is_floating=True,
        quoted_margin="0.01",
        floor_rate="0.05",
        cap_rate="0.09",
    )
    cfs = generate_cashflows(frn, settlement_date=date(2026, 1, 1), curve=curve)
    assert any(cf.coupon_rate == Decimal("0.05") for cf in cfs)
    assert any(cf.coupon_rate == Decimal("0.09") for cf in cfs)
    for cf in cfs:
        assert Decimal("0.05") <= cf.coupon_rate <= Decimal("0.09")
