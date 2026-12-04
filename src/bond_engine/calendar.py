"""Business-day conventions and institutional holiday calendars (IN_MUMBAI, US_GOV, TARGET)."""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from typing import FrozenSet

from bond_engine.types import BusinessDayConvention, CalendarName


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher) for Easter Sunday."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l_val = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_val) // 451
    month = (h + l_val - 7 * m + 114) // 31
    day = ((h + l_val - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th occurrence (1-indexed) of weekday (0=Mon..6=Sun) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (0=Mon..6=Sun) in month."""
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _us_observed(d: date) -> date:
    """US Federal/SIFMA weekend observation rule (Sat->Fri, Sun->Mon)."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=256)
def holidays_for_year(calendar: CalendarName, year: int) -> FrozenSet[date]:
    """Return deterministic set of market holidays for a given calendar and year."""
    if calendar == CalendarName.NONE:
        return frozenset()

    if calendar == CalendarName.TARGET:
        easter = _easter_sunday(year)
        return frozenset(
            {
                date(year, 1, 1),  # New Year's Day
                easter - timedelta(days=2),  # Good Friday
                easter + timedelta(days=1),  # Easter Monday
                date(year, 5, 1),  # Labour Day
                date(year, 12, 25),  # Christmas Day
                date(year, 12, 26),  # Boxing Day
            }
        )

    if calendar == CalendarName.US_GOV:
        hols = {
            _us_observed(date(year, 1, 1)),  # New Year's Day
            _nth_weekday(year, 1, 0, 3),  # MLK Jr. Day
            _nth_weekday(year, 2, 0, 3),  # Presidents' Day
            _last_weekday(year, 5, 0),  # Memorial Day
            _us_observed(date(year, 7, 4)),  # Independence Day
            _nth_weekday(year, 9, 0, 1),  # Labor Day
            _nth_weekday(year, 10, 0, 2),  # Columbus Day
            _us_observed(date(year, 11, 11)),  # Veterans Day
            _nth_weekday(year, 11, 3, 4),  # Thanksgiving
            _us_observed(date(year, 12, 25)),  # Christmas Day
        }
        if year >= 2021:
            hols.add(_us_observed(date(year, 6, 19)))  # Juneteenth
        return frozenset(hols)

    if calendar == CalendarName.IN_MUMBAI:
        # Core FIMMDA / RBI Mumbai fixed-income settlement holidays
        easter = _easter_sunday(year)
        hols = {
            date(year, 1, 26),  # Republic Day
            date(year, 4, 1),  # Annual Bank Closing (RBI)
            date(year, 4, 14),  # Dr. Ambedkar Jayanti
            date(year, 5, 1),  # Maharashtra Day
            easter - timedelta(days=2),  # Good Friday
            date(year, 8, 15),  # Independence Day
            date(year, 10, 2),  # Mahatma Gandhi Jayanti
            date(year, 12, 25),  # Christmas
        }
        return frozenset(hols)

    return frozenset()


def is_business_day(d: date, calendar: CalendarName) -> bool:
    """Return True if d is a valid settlement business day on the specified calendar."""
    if calendar == CalendarName.NONE:
        return True
    if d.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    return d not in holidays_for_year(calendar, d.year)


def adjust_date(
    d: date,
    convention: BusinessDayConvention,
    calendar: CalendarName,
) -> date:
    """Adjust a calendar date according to ISDA business-day conventions."""
    if convention == BusinessDayConvention.UNADJUSTED or calendar == CalendarName.NONE:
        return d

    if is_business_day(d, calendar):
        return d

    if convention == BusinessDayConvention.FOLLOWING:
        cur = d
        while not is_business_day(cur, calendar):
            cur += timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.PRECEDING:
        cur = d
        while not is_business_day(cur, calendar):
            cur -= timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        cur = d
        while not is_business_day(cur, calendar):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d
            while not is_business_day(cur, calendar):
                cur -= timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.MODIFIED_PRECEDING:
        cur = d
        while not is_business_day(cur, calendar):
            cur -= timedelta(days=1)
        if cur.month != d.month:
            cur = d
            while not is_business_day(cur, calendar):
                cur += timedelta(days=1)
        return cur

    return d


def advance_business_days(d: date, n_days: int, calendar: CalendarName) -> date:
    """Move forward (n_days > 0) or backward (n_days < 0) by n business days."""
    if n_days == 0:
        return d
    step = 1 if n_days > 0 else -1
    remaining = abs(n_days)
    cur = d
    while remaining > 0:
        cur += timedelta(days=step)
        if is_business_day(cur, calendar):
            remaining -= 1
    return cur
