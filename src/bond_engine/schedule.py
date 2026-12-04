"""Deterministic contractual cash-flow schedule and exact accrued interest engine."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import List, Optional, Tuple

from bond_engine.calendar import adjust_date
from bond_engine.curve import YieldCurve
from bond_engine.daycount import add_months, year_fraction
from bond_engine.types import (
    BondSpec,
    CashFlow,
    Frequency,
    HUNDRED,
    ONE,
    StubConvention,
    ValidationError,
    ZERO,
    decimal_ctx,
)


def _generate_unadjusted_periods(
    issue_date: date,
    maturity_date: date,
    frequency: Frequency,
    stub: StubConvention,
    end_of_month: bool,
) -> List[Tuple[date, date, date, date]]:
    """Generate list of (accrual_start, accrual_end, ref_start, ref_end) unadjusted tuples."""
    if frequency == Frequency.ZERO:
        return [(issue_date, maturity_date, issue_date, maturity_date)]

    period_months = 12 // frequency.value

    if stub in (StubConvention.SHORT_FRONT, StubConvention.LONG_FRONT):
        # Roll backward from maturity_date
        dates_rev = [maturity_date]
        step = 1
        while True:
            prev_d = add_months(maturity_date, -step * period_months, end_of_month=end_of_month)
            if prev_d <= issue_date:
                break
            dates_rev.append(prev_d)
            step += 1

        # Check whether issue_date aligns exactly with the next backward roll date
        next_back = add_months(maturity_date, -step * period_months, end_of_month=end_of_month)
        has_stub = next_back != issue_date

        if has_stub and stub == StubConvention.LONG_FRONT and len(dates_rev) >= 2:
            # Merge the short front stub into the first regular period
            dates_rev.pop()  # drop the earliest interior boundary
            dates_rev.append(issue_date)
        else:
            dates_rev.append(issue_date)

        dates = list(reversed(dates_rev))
        periods: List[Tuple[date, date, date, date]] = []
        for idx in range(len(dates) - 1):
            a_start = dates[idx]
            a_end = dates[idx + 1]
            # For front stub (idx == 0), notional reference period ends at a_end
            if idx == 0 and has_stub:
                ref_end = a_end
                ref_start = add_months(a_end, -period_months, end_of_month=end_of_month)
            else:
                ref_start = a_start
                ref_end = a_end
            periods.append((a_start, a_end, ref_start, ref_end))
        return periods

    # Forward roll (SHORT_BACK or LONG_BACK)
    dates = [issue_date]
    step = 1
    while True:
        next_d = add_months(issue_date, step * period_months, end_of_month=end_of_month)
        if next_d >= maturity_date:
            break
        dates.append(next_d)
        step += 1

    next_fwd = add_months(issue_date, step * period_months, end_of_month=end_of_month)
    has_stub = next_fwd != maturity_date

    if has_stub and stub == StubConvention.LONG_BACK and len(dates) >= 2:
        dates.pop()
        dates.append(maturity_date)
    else:
        dates.append(maturity_date)

    periods = []
    for idx in range(len(dates) - 1):
        a_start = dates[idx]
        a_end = dates[idx + 1]
        if idx == len(dates) - 2 and has_stub:
            ref_start = a_start
            ref_end = add_months(a_start, period_months, end_of_month=end_of_month)
        else:
            ref_start = a_start
            ref_end = a_end
        periods.append((a_start, a_end, ref_start, ref_end))
    return periods


def _effective_coupon_rate(
    bond: BondSpec,
    accrual_start: date,
    accrual_end: date,
    settlement_date: Optional[date],
    curve: Optional[YieldCurve],
) -> Decimal:
    """Determine contractual coupon rate for an accrual period (fixed, step-up, or FRN)."""
    if bond.is_floating:
        if curve is None or settlement_date is None:
            # Fallback to base coupon_rate + margin if no projection curve provided
            raw_rate = bond.coupon_rate + bond.quoted_margin
        else:
            with decimal_ctx():
                t1 = max(
                    ZERO,
                    year_fraction(settlement_date, accrual_start, bond.day_count, frequency=bond.frequency),
                )
                t2 = max(
                    t1 + Decimal("1e-6"),
                    year_fraction(settlement_date, accrual_end, bond.day_count, frequency=bond.frequency),
                )
                fwd = curve.forward_rate(t1, t2)
                raw_rate = fwd + bond.quoted_margin
        if bond.floor_rate is not None and raw_rate < bond.floor_rate:
            raw_rate = bond.floor_rate
        if bond.cap_rate is not None and raw_rate > bond.cap_rate:
            raw_rate = bond.cap_rate
        return raw_rate

    rate = bond.coupon_rate
    for step in bond.step_up_schedule:
        if accrual_start >= step.effective_date:
            rate = step.coupon_rate
    return rate


def generate_cashflows(
    bond: BondSpec,
    *,
    settlement_date: Optional[date] = None,
    curve: Optional[YieldCurve] = None,
) -> List[CashFlow]:
    """Generate the complete deterministic contractual cash-flow schedule for a BondSpec.

    Guarantees exact conservation of principal: sum(cf.principal_amount) == face_value * redemption_price / 100
    (for non-amortizing bonds, principal_amount equals face_value * redemption_price / 100 at maturity;
    for amortizing bonds, partial principal repayments + final maturity redemption conserve 100% of face).
    """
    raw_periods = _generate_unadjusted_periods(
        bond.issue_date,
        bond.maturity_date,
        bond.frequency,
        bond.stub_convention,
        bond.end_of_month,
    )

    # Map amortization steps onto the period whose unadjusted accrual_end matches or follows redemption_date
    remaining_amort = list(bond.amortization_schedule)
    amort_idx = 0

    with decimal_ctx():
        remaining_notional = bond.face_value
        redemption_ratio = bond.redemption_price / HUNDRED
        cashflows: List[CashFlow] = []

        for idx, (u_start, u_end, r_start, r_end) in enumerate(raw_periods):
            a_start = adjust_date(u_start, bond.accrual_adjustment, bond.calendar)
            a_end = adjust_date(u_end, bond.accrual_adjustment, bond.calendar)
            p_date = adjust_date(u_end, bond.payment_adjustment, bond.calendar)

            if bond.frequency == Frequency.ZERO:
                af = ZERO
                c_rate = ZERO
                coupon_amt = ZERO
            else:
                af = year_fraction(
                    a_start,
                    a_end,
                    bond.day_count,
                    ref_start=r_start,
                    ref_end=r_end,
                    frequency=bond.frequency,
                    end_of_month=bond.end_of_month,
                )
                c_rate = _effective_coupon_rate(bond, a_start, a_end, settlement_date, curve)
                coupon_amt = remaining_notional * c_rate * af

            # Accumulate any scheduled principal repayments falling in (u_start, u_end]
            principal_amt = ZERO
            while amort_idx < len(remaining_amort) and remaining_amort[amort_idx].redemption_date <= u_end:
                step_principal = bond.face_value * remaining_amort[amort_idx].principal_fraction
                principal_amt += step_principal
                amort_idx += 1

            is_final = idx == len(raw_periods) - 1
            if is_final:
                # Guarantee exact conservation of principal at maturity
                final_face_left = remaining_notional - principal_amt
                if final_face_left < Decimal("-1e-9"):
                    raise ValidationError("Amortization exceeds remaining face value")
                if final_face_left > ZERO:
                    principal_amt += final_face_left * redemption_ratio
                notional_after = ZERO
            else:
                notional_after = remaining_notional - principal_amt
                if notional_after < Decimal("-1e-9"):
                    raise ValidationError("Amortization exceeds remaining face value prior to maturity")

            cashflows.append(
                CashFlow(
                    accrual_start=a_start,
                    accrual_end=a_end,
                    payment_date=p_date,
                    ref_start=r_start,
                    ref_end=r_end,
                    notional_before=remaining_notional,
                    coupon_rate=c_rate,
                    accrual_factor=af,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                )
            )
            remaining_notional = max(ZERO, notional_after)

        return cashflows


def compute_accrued_interest(
    bond: BondSpec,
    settlement_date: date,
    cashflows: List[CashFlow],
) -> Tuple[Decimal, bool, Optional[CashFlow]]:
    """Compute exact accrued interest per 100 face and ex-dividend status.

    Returns:
        (accrued_per_100, is_ex_dividend, active_cashflow)
    Invariant:
        - Settlement on a coupon date yields accrued == 0.
        - Settlement within ex_dividend_days before accrual_end yields negative accrued
          equal to -(remaining fraction of coupon) per 100 face.
        - Zero-coupon bonds always have accrued == 0.
    """
    if settlement_date < bond.issue_date:
        raise ValidationError(
            f"settlement_date {settlement_date} precedes issue_date {bond.issue_date}"
        )
    if settlement_date >= bond.maturity_date:
        raise ValidationError(
            f"settlement_date {settlement_date} is on or after maturity_date {bond.maturity_date}"
        )

    if bond.frequency == Frequency.ZERO:
        return ZERO, False, cashflows[0] if cashflows else None

    with decimal_ctx():
        scale = HUNDRED / bond.face_value
        for cf in cashflows:
            if cf.accrual_start <= settlement_date < cf.accrual_end:
                if settlement_date == cf.accrual_start:
                    return ZERO, False, cf

                ex_div_cutoff = cf.accrual_end - timedelta(days=bond.ex_dividend_days)
                if bond.ex_dividend_days > 0 and settlement_date >= ex_div_cutoff:
                    # Ex-dividend: buyer foregoes upcoming coupon -> negative accrued interest
                    rem_af = year_fraction(
                        settlement_date,
                        cf.accrual_end,
                        bond.day_count,
                        ref_start=cf.ref_start,
                        ref_end=cf.ref_end,
                        frequency=bond.frequency,
                        end_of_month=bond.end_of_month,
                    )
                    neg_accrued = -(cf.notional_before * cf.coupon_rate * rem_af) * scale
                    return neg_accrued, True, cf

                accrued_af = year_fraction(
                    cf.accrual_start,
                    settlement_date,
                    bond.day_count,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    frequency=bond.frequency,
                    end_of_month=bond.end_of_month,
                )
                accrued = (cf.notional_before * cf.coupon_rate * accrued_af) * scale
                return accrued, False, cf

        return ZERO, False, None
