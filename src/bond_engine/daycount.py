"""Exact institutional day-count fraction implementations (ISDA / ICMA Rule 251)."""

from __future__ import annotations

import calendar as pycal
from datetime import date
from decimal import Decimal
from typing import Optional

from bond_engine.types import (
    DayCountConvention,
    Frequency,
    ValidationError,
    ZERO,
    decimal_ctx,
)


def is_leap_year(year: int) -> bool:
    return pycal.isleap(year)


def is_end_of_month(d: date) -> bool:
    return d.day == pycal.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, end_of_month: bool = False) -> date:
    """Deterministic month addition preserving EOM convention when requested."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    last_day = pycal.monthrange(target_year, target_month)[1]
    if end_of_month and is_end_of_month(d):
        return date(target_year, target_month, last_day)
    return date(target_year, target_month, min(d.day, last_day))


def _act_act_isda(d1: date, d2: date) -> Decimal:
    """ACT/ACT (ISDA): exact calendar-year split with 365/366 denominators."""
    with decimal_ctx():
        if d1.year == d2.year:
            denom = Decimal(366 if is_leap_year(d1.year) else 365)
            return Decimal((d2 - d1).days) / denom

        total = ZERO
        # First partial year [d1, Jan 1 of d1.year + 1)
        next_jan1 = date(d1.year + 1, 1, 1)
        denom1 = Decimal(366 if is_leap_year(d1.year) else 365)
        total += Decimal((next_jan1 - d1).days) / denom1

        # Whole intermediate years contribute exactly 1.0 each
        whole_years = d2.year - d1.year - 1
        if whole_years > 0:
            total += Decimal(whole_years)

        # Final partial year [Jan 1 of d2.year, d2)
        jan1_end = date(d2.year, 1, 1)
        denom2 = Decimal(366 if is_leap_year(d2.year) else 365)
        total += Decimal((d2 - jan1_end).days) / denom2
        return total


def _act_act_icma(
    d1: date,
    d2: date,
    ref_start: Optional[date],
    ref_end: Optional[date],
    frequency: Frequency,
    end_of_month: bool = False,
) -> Decimal:
    """ACT/ACT (ICMA Rule 251): exact regular, short-stub, and long-stub period splitting."""
    if frequency == Frequency.ZERO:
        # Zero-coupon convention falls back to ACT/ACT ISDA
        return _act_act_isda(d1, d2)

    freq = Decimal(frequency.value)
    period_months = 12 // frequency.value

    if ref_start is None or ref_end is None:
        # Construct notional regular reference period from d1
        ref_start = d1
        ref_end = add_months(d1, period_months, end_of_month=end_of_month)

    if ref_end <= ref_start:
        raise ValidationError(f"Invalid ICMA reference period: [{ref_start}, {ref_end}]")

    with decimal_ctx():
        # Regular or short stub: d2 lies within or at the end of a single reference period
        if d1 >= ref_start and d2 <= ref_end:
            ref_days = Decimal((ref_end - ref_start).days)
            return Decimal((d2 - d1).days) / (freq * ref_days)

        # Long stub or multi-period span: split into notional regular sub-periods
        # Standard ICMA Rule 251 steps backward from ref_end for front stubs,
        # or forward from ref_start for back stubs.
        total = ZERO
        if d1 < ref_start:
            # Step backward from ref_end to cover [d1, d2]
            cur_end = ref_end
            cur_start = ref_start
            while cur_start > d1:
                seg_start = max(d1, cur_start)
                seg_end = min(d2, cur_end)
                if seg_end > seg_start:
                    ref_days = Decimal((cur_end - cur_start).days)
                    total += Decimal((seg_end - seg_start).days) / (freq * ref_days)
                cur_end = cur_start
                cur_start = add_months(cur_end, -period_months, end_of_month=end_of_month)
            # Final segment containing d1
            seg_start = max(d1, cur_start)
            seg_end = min(d2, cur_end)
            if seg_end > seg_start:
                ref_days = Decimal((cur_end - cur_start).days)
                total += Decimal((seg_end - seg_start).days) / (freq * ref_days)
            return total

        # Step forward from ref_start to cover [d1, d2]
        cur_start = ref_start
        cur_end = ref_end
        while cur_start < d2:
            seg_start = max(d1, cur_start)
            seg_end = min(d2, cur_end)
            if seg_end > seg_start:
                ref_days = Decimal((cur_end - cur_start).days)
                total += Decimal((seg_end - seg_start).days) / (freq * ref_days)
            cur_start = cur_end
            cur_end = add_months(cur_start, period_months, end_of_month=end_of_month)
        return total


def _thirty_360_us(d1: date, d2: date, end_of_month: bool = False) -> Decimal:
    """30/360 US (Bond Basis / NASD) with optional EOM February adjustment."""
    y1, m1, day1 = d1.year, d1.month, d1.day
    y2, m2, day2 = d2.year, d2.month, d2.day

    if end_of_month:
        feb_eom1 = m1 == 2 and is_end_of_month(d1)
        feb_eom2 = m2 == 2 and is_end_of_month(d2)
        if feb_eom1 and feb_eom2:
            day2 = 30
        if feb_eom1:
            day1 = 30

    if day2 == 31 and day1 >= 30:
        day2 = 30
    if day1 == 31:
        day1 = 30

    with decimal_ctx():
        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)
        return Decimal(days) / Decimal(360)


def _thirty_e_360(d1: date, d2: date) -> Decimal:
    """30E/360 (Eurobond / ISMA 30E/360)."""
    day1 = min(d1.day, 30)
    day2 = min(d2.day, 30)
    with decimal_ctx():
        days = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)
        return Decimal(days) / Decimal(360)


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    *,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    end_of_month: bool = False,
) -> Decimal:
    """Compute exact deterministic year fraction between d1 and d2 under convention.

    Supports signed spans (if d2 < d1, returns -year_fraction(d2, d1)).
    """
    if d1 == d2:
        return ZERO
    if d2 < d1:
        with decimal_ctx():
            return -year_fraction(
                d2,
                d1,
                convention,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=frequency,
                end_of_month=end_of_month,
            )

    with decimal_ctx():
        if convention == DayCountConvention.ACT_365F:
            return Decimal((d2 - d1).days) / Decimal(365)
        if convention == DayCountConvention.ACT_360:
            return Decimal((d2 - d1).days) / Decimal(360)
        if convention == DayCountConvention.THIRTY_360_US:
            return _thirty_360_us(d1, d2, end_of_month=end_of_month)
        if convention == DayCountConvention.THIRTY_E_360:
            return _thirty_e_360(d1, d2)
        if convention == DayCountConvention.ACT_ACT_ISDA:
            return _act_act_isda(d1, d2)
        if convention == DayCountConvention.ACT_ACT_ICMA:
            return _act_act_icma(
                d1,
                d2,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=frequency,
                end_of_month=end_of_month,
            )

    raise ValidationError(f"Unsupported day-count convention: {convention}")
