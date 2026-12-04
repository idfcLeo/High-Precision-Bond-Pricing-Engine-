"""Unit and invariant tests for ISDA/ICMA day-count conventions and holiday calendars."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest

from bond_engine.calendar import adjust_date, advance_business_days, is_business_day
from bond_engine.daycount import add_months, year_fraction
from bond_engine.types import (
    BusinessDayConvention,
    CalendarName,
    DayCountConvention,
    Frequency,
    decimal_ctx,
)


def test_act_365f_and_act_360_exact() -> None:
    d1, d2 = date(2026, 1, 15), date(2026, 7, 15)  # 181 actual days
    with decimal_ctx():
        assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == Decimal(181) / Decimal(365)
        assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal(181) / Decimal(360)


def test_thirty_360_us_and_eurobond_rules() -> None:
    with decimal_ctx():
        # 31st-of-month edge case: Jan 31 to Mar 31
        d1, d2 = date(2026, 1, 31), date(2026, 3, 31)
        assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == Decimal(60) / Decimal(360)
        assert year_fraction(d1, d2, DayCountConvention.THIRTY_E_360) == Decimal(60) / Decimal(360)

        # Difference between 30/360 US and 30E/360 when d1.day < 30 and d2.day == 31
        d3, d4 = date(2026, 1, 15), date(2026, 3, 31)
        yf_us = year_fraction(d3, d4, DayCountConvention.THIRTY_360_US)
        yf_eu = year_fraction(d3, d4, DayCountConvention.THIRTY_E_360)
        assert yf_us == Decimal(76) / Decimal(360)
        assert yf_eu == Decimal(75) / Decimal(360)

        # EOM Feb rule for 30/360 US
        yf_feb = year_fraction(
            date(2026, 2, 28), date(2026, 8, 31), DayCountConvention.THIRTY_360_US, end_of_month=True
        )
        assert yf_feb == Decimal(180) / Decimal(360)


def test_act_act_isda_leap_year_split_and_additivity() -> None:
    # Span across non-leap 2027 into leap 2028
    d1 = date(2027, 7, 1)
    dm = date(2028, 2, 29)
    d2 = date(2028, 9, 15)

    with decimal_ctx():
        # Exact formula check
        expected = Decimal((date(2028, 1, 1) - d1).days) / Decimal(365) + Decimal(
            (d2 - date(2028, 1, 1)).days
        ) / Decimal(366)
        actual = year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA)
        assert abs(actual - expected) < Decimal("1e-32")

        # Additivity invariant across arbitrary interior point dm
        part1 = year_fraction(d1, dm, DayCountConvention.ACT_ACT_ISDA)
        part2 = year_fraction(dm, d2, DayCountConvention.ACT_ACT_ISDA)
        assert abs((part1 + part2) - actual) < Decimal("1e-32")


def test_act_act_icma_regular_short_and_long_stubs() -> None:
    with decimal_ctx():
        # Regular semi-annual period always equals exact 0.5
        yf_reg = year_fraction(
            date(2026, 1, 15),
            date(2026, 7, 15),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2026, 1, 15),
            ref_end=date(2026, 7, 15),
            frequency=Frequency.SEMI_ANNUAL,
        )
        assert yf_reg == Decimal("0.5")

        # Short front stub: issue 2026-03-15, first coupon 2026-07-15, ref [2026-01-15, 2026-07-15] (181 days)
        yf_short = year_fraction(
            date(2026, 3, 15),
            date(2026, 7, 15),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2026, 1, 15),
            ref_end=date(2026, 7, 15),
            frequency=Frequency.SEMI_ANNUAL,
        )
        assert yf_short == Decimal((date(2026, 7, 15) - date(2026, 3, 15)).days) / (Decimal(2) * Decimal(181))

        # Long front stub (ICMA Rule 251 splits into full period + partial preceding period)
        # Issue 2025-11-15 -> first coupon 2026-07-15 (8 months), ref [2026-01-15, 2026-07-15]
        yf_long = year_fraction(
            date(2025, 11, 15),
            date(2026, 7, 15),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2026, 1, 15),
            ref_end=date(2026, 7, 15),
            frequency=Frequency.SEMI_ANNUAL,
        )
        # Full [2026-01-15, 2026-07-15] = 0.5 + partial [2025-11-15, 2026-01-15] / (2 * [2025-07-15, 2026-01-15])
        prev_ref_days = (date(2026, 1, 15) - date(2025, 7, 15)).days
        stub_days = (date(2026, 1, 15) - date(2025, 11, 15)).days
        expected_long = Decimal("0.5") + Decimal(stub_days) / (Decimal(2) * Decimal(prev_ref_days))
        assert abs(yf_long - expected_long) < Decimal("1e-32")


@pytest.mark.parametrize("conv", list(DayCountConvention))
def test_year_fraction_antisymmetry_and_zero_span(conv: DayCountConvention) -> None:
    d1, d2 = date(2026, 2, 10), date(2026, 8, 10)
    with decimal_ctx():
        assert year_fraction(d1, d1, conv) == Decimal(0)
        fwd = year_fraction(d1, d2, conv)
        rev = year_fraction(d2, d1, conv)
        assert fwd > Decimal(0)
        assert fwd == -rev


def test_calendars_and_business_day_invariants() -> None:
    # IN_MUMBAI holidays
    assert not is_business_day(date(2026, 1, 26), CalendarName.IN_MUMBAI)  # Republic Day (Mon)
    assert not is_business_day(date(2026, 10, 2), CalendarName.IN_MUMBAI)  # Gandhi Jayanti (Fri)
    assert not is_business_day(date(2026, 4, 3), CalendarName.IN_MUMBAI)  # Good Friday 2026

    # TARGET Easter 2026 (Easter Sunday = April 5, 2026)
    assert not is_business_day(date(2026, 4, 3), CalendarName.TARGET)  # Good Friday
    assert not is_business_day(date(2026, 4, 6), CalendarName.TARGET)  # Easter Monday
    assert is_business_day(date(2026, 4, 7), CalendarName.TARGET)

    # US_GOV observed rule: July 4, 2026 is Saturday -> observed Friday July 3, 2026
    assert not is_business_day(date(2026, 7, 3), CalendarName.US_GOV)

    # Modified Following must NOT cross month boundary (May 30, 2026 is Saturday -> May 29 Friday)
    sat_end = date(2026, 5, 30)
    adj_mf = adjust_date(sat_end, BusinessDayConvention.MODIFIED_FOLLOWING, CalendarName.US_GOV)
    assert adj_mf.month == sat_end.month
    assert adj_mf == date(2026, 5, 29)
    assert is_business_day(adj_mf, CalendarName.US_GOV)

    # Following crosses month boundary -> June 1, 2026
    adj_f = adjust_date(sat_end, BusinessDayConvention.FOLLOWING, CalendarName.US_GOV)
    assert adj_f == date(2026, 6, 1)

    # Business-day advance round-trip
    start = date(2026, 6, 10)
    fwd5 = advance_business_days(start, 5, CalendarName.IN_MUMBAI)
    back5 = advance_business_days(fwd5, -5, CalendarName.IN_MUMBAI)
    assert back5 == start

    # EOM month addition preserves month-end across leap year
    assert add_months(date(2028, 2, 29), 6, end_of_month=True) == date(2028, 8, 31)
    assert add_months(date(2027, 8, 31), 6, end_of_month=True) == date(2028, 2, 29)
