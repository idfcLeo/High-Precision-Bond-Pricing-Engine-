"""Core domain types, exact Decimal128 context, and validated fixed-income term sheets."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from enum import Enum
from typing import Iterator, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# IEEE-754 decimal128 precision (34 significant digits) with banker's rounding
DECIMAL_PRECISION: int = 34
ZERO = Decimal("0")
ONE = Decimal("1")
HUNDRED = Decimal("100")
BPS_SCALE = Decimal("10000")


@contextmanager
def decimal_ctx(prec: int = DECIMAL_PRECISION) -> Iterator[None]:
    """Run deterministic financial calculations in an isolated Decimal128 context."""
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_HALF_EVEN
        yield


def to_decimal(value: Decimal | int | float | str) -> Decimal:
    """Safely convert numeric inputs to exact Decimal without binary float artifacts."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValidationError(f"Non-finite Decimal value: {value}")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        d = Decimal(value)
        if not d.is_finite():
            raise ValidationError(f"Non-finite numeric string: {value}")
        return d
    if isinstance(value, float):
        d = Decimal(str(value))
        if not d.is_finite():
            raise ValidationError(f"Non-finite float value: {value}")
        return d
    raise ValidationError(f"Unsupported numeric type: {type(value)!r}")


def quantize_money(value: Decimal, places: int = 6) -> Decimal:
    """Round only at settlement/presentation boundaries using banker's rounding."""
    quantum = Decimal(10) ** (-places)
    with decimal_ctx():
        return value.quantize(quantum, rounding=ROUND_HALF_EVEN)


class BondEngineError(Exception):
    """Base domain exception for the bond pricing engine."""


class ValidationError(BondEngineError):
    """Raised when a term sheet, market quote, or input violates domain invariants."""


class ConvergenceError(BondEngineError):
    """Raised when a numerical solver fails to converge within tolerances."""


class ArbitrageError(BondEngineError):
    """Raised when market curve data implies static arbitrage (e.g., negative DF)."""


class InvariantViolationError(BondEngineError):
    """Raised when a runtime numerical or financial invariant check fails."""


class DayCountConvention(str, Enum):
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class CalendarName(str, Enum):
    NONE = "NONE"
    IN_MUMBAI = "IN_MUMBAI"
    US_GOV = "US_GOV"
    TARGET = "TARGET"


class Frequency(int, Enum):
    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubConvention(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class Compounding(str, Enum):
    PERIODIC = "PERIODIC"
    CONTINUOUS = "CONTINUOUS"
    ANNUAL = "ANNUAL"


class InterpolationMethod(str, Enum):
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    PCHIP_ZERO = "PCHIP_ZERO"


class StepUpCoupon(BaseModel):
    """Coupon rate change taking effect on accrual periods starting on/after effective_date."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    coupon_rate: Decimal  # Annualized nominal rate, e.g. Decimal("0.085") for 8.5%

    @field_validator("coupon_rate", mode="before")
    @classmethod
    def _parse_rate(cls, v: object) -> Decimal:
        d = to_decimal(v)  # type: ignore[arg-type]
        if d < ZERO or d > Decimal("2.0"):
            raise ValueError("coupon_rate must be in [0, 2.0]")
        return d


class AmortizationStep(BaseModel):
    """Scheduled partial principal redemption as a fraction of original face value."""

    model_config = ConfigDict(frozen=True)

    redemption_date: date
    principal_fraction: Decimal  # e.g., Decimal("0.25") redeems 25% of original face

    @field_validator("principal_fraction", mode="before")
    @classmethod
    def _parse_frac(cls, v: object) -> Decimal:
        d = to_decimal(v)  # type: ignore[arg-type]
        if d <= ZERO or d > ONE:
            raise ValueError("principal_fraction must be in (0, 1]")
        return d


class OptionScheduleEntry(BaseModel):
    """Embedded call or put exercise point (strike expressed as clean price per 100 face)."""

    model_config = ConfigDict(frozen=True)

    exercise_date: date
    strike_clean_price: Decimal  # Clean price per 100 face (e.g., 102.0)

    @field_validator("strike_clean_price", mode="before")
    @classmethod
    def _parse_strike(cls, v: object) -> Decimal:
        d = to_decimal(v)  # type: ignore[arg-type]
        if d <= ZERO:
            raise ValueError("strike_clean_price must be positive")
        return d


class BondSpec(BaseModel):
    """Comprehensive, immutable fixed-income instrument term sheet."""

    model_config = ConfigDict(frozen=True)

    bond_id: str = Field(..., min_length=1, max_length=64)
    issue_date: date
    maturity_date: date
    face_value: Decimal = Field(default=HUNDRED)
    coupon_rate: Decimal = Field(default=ZERO)  # Annual nominal rate (e.g. 0.075 = 7.5%)
    frequency: Frequency = Field(default=Frequency.SEMI_ANNUAL)
    day_count: DayCountConvention = Field(default=DayCountConvention.ACT_ACT_ICMA)
    calendar: CalendarName = Field(default=CalendarName.NONE)
    payment_adjustment: BusinessDayConvention = Field(
        default=BusinessDayConvention.MODIFIED_FOLLOWING
    )
    accrual_adjustment: BusinessDayConvention = Field(
        default=BusinessDayConvention.UNADJUSTED
    )
    stub_convention: StubConvention = Field(default=StubConvention.SHORT_FRONT)
    end_of_month: bool = Field(default=False)
    ex_dividend_days: int = Field(default=0, ge=0, le=60)
    redemption_price: Decimal = Field(default=HUNDRED)  # Per 100 face at maturity

    # Complex term-sheet features
    step_up_schedule: Tuple[StepUpCoupon, ...] = Field(default_factory=tuple)
    amortization_schedule: Tuple[AmortizationStep, ...] = Field(default_factory=tuple)
    call_schedule: Tuple[OptionScheduleEntry, ...] = Field(default_factory=tuple)
    put_schedule: Tuple[OptionScheduleEntry, ...] = Field(default_factory=tuple)

    # Floating-rate note (FRN) parameters
    is_floating: bool = Field(default=False)
    quoted_margin: Decimal = Field(default=ZERO)  # Spread over reference forward rate
    floor_rate: Optional[Decimal] = Field(default=None)
    cap_rate: Optional[Decimal] = Field(default=None)

    @field_validator(
        "face_value",
        "coupon_rate",
        "redemption_price",
        "quoted_margin",
        mode="before",
    )
    @classmethod
    def _coerce_decimal(cls, v: object) -> Decimal:
        return to_decimal(v)  # type: ignore[arg-type]

    @field_validator("floor_rate", "cap_rate", mode="before")
    @classmethod
    def _coerce_opt_decimal(cls, v: object) -> Optional[Decimal]:
        if v is None:
            return None
        return to_decimal(v)  # type: ignore[arg-type]

    @model_validator(mode="after")
    def _validate_invariants(self) -> "BondSpec":
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.face_value <= ZERO:
            raise ValueError("face_value must be strictly positive")
        if self.redemption_price <= ZERO:
            raise ValueError("redemption_price must be strictly positive")
        if self.coupon_rate < ZERO or self.coupon_rate > Decimal("2.0"):
            raise ValueError("coupon_rate must be in [0, 2.0]")
        if self.frequency == Frequency.ZERO and self.coupon_rate != ZERO:
            raise ValueError("Zero-coupon bond (frequency=ZERO) must have coupon_rate == 0")
        if self.frequency == Frequency.ZERO and self.is_floating:
            raise ValueError("Floating-rate note cannot have frequency=ZERO")
        if self.floor_rate is not None and self.cap_rate is not None:
            if self.floor_rate > self.cap_rate:
                raise ValueError("floor_rate cannot exceed cap_rate")

        # Validate step-up dates strictly ordered and inside [issue_date, maturity_date)
        prev_step: Optional[date] = None
        for step in self.step_up_schedule:
            if not (self.issue_date <= step.effective_date < self.maturity_date):
                raise ValueError(
                    f"step_up effective_date {step.effective_date} outside [issue, maturity)"
                )
            if prev_step is not None and step.effective_date <= prev_step:
                raise ValueError("step_up_schedule dates must be strictly increasing")
            prev_step = step.effective_date

        # Validate amortization schedule conserves principal (<= 100% total)
        prev_amort: Optional[date] = None
        total_amort = ZERO
        for am in self.amortization_schedule:
            if not (self.issue_date < am.redemption_date <= self.maturity_date):
                raise ValueError(
                    f"amortization redemption_date {am.redemption_date} outside (issue, maturity]"
                )
            if prev_amort is not None and am.redemption_date <= prev_amort:
                raise ValueError("amortization_schedule dates must be strictly increasing")
            total_amort += am.principal_fraction
            prev_amort = am.redemption_date
        if total_amort > ONE + Decimal("1e-12"):
            raise ValueError(
                f"Total amortization principal_fraction ({total_amort}) exceeds 1.0"
            )

        # Validate option schedules
        for sched_name, sched in (
            ("call_schedule", self.call_schedule),
            ("put_schedule", self.put_schedule),
        ):
            prev_opt: Optional[date] = None
            for entry in sched:
                if not (self.issue_date < entry.exercise_date < self.maturity_date):
                    raise ValueError(
                        f"{sched_name} exercise_date {entry.exercise_date} must be strictly between issue and maturity"
                    )
                if prev_opt is not None and entry.exercise_date <= prev_opt:
                    raise ValueError(f"{sched_name} dates must be strictly increasing")
                prev_opt = entry.exercise_date

        return self


class CashFlow(BaseModel):
    """Single contractual bond cash flow (coupon and/or principal)."""

    model_config = ConfigDict(frozen=True)

    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    notional_before: Decimal
    coupon_rate: Decimal
    accrual_factor: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal

    @property
    def total_amount(self) -> Decimal:
        with decimal_ctx():
            return self.coupon_amount + self.principal_amount


class RiskMetrics(BaseModel):
    """Analytical and effective fixed-income risk sensitivities."""

    model_config = ConfigDict(frozen=True)

    macaulay_duration: Decimal
    modified_duration: Decimal
    dv01: Decimal  # Price change per 1bp (0.0001) yield move per 100 face
    convexity: Decimal
    effective_duration: Optional[Decimal] = None
    effective_convexity: Optional[Decimal] = None
    key_rate_durations: Optional[dict[str, Decimal]] = None


class PricingResult(BaseModel):
    """Complete deterministic bond valuation output (prices quoted per 100 face + total)."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    settlement_date: date
    clean_price: Decimal  # Per 100 face
    dirty_price: Decimal  # Per 100 face
    accrued_interest: Decimal  # Per 100 face (negative if ex-dividend)
    total_dirty_value: Decimal  # Scaled to actual face_value
    ytm: Decimal
    risk: RiskMetrics
    z_spread_bps: Optional[Decimal] = None
    g_spread_bps: Optional[Decimal] = None
    ytc: Optional[Decimal] = None
    ytp: Optional[Decimal] = None
    ytw: Optional[Decimal] = None
    oas_bps: Optional[Decimal] = None
    option_adjusted_clean_price: Optional[Decimal] = None
    is_ex_dividend: bool = False
    remaining_cashflows: int = 0


class MarketQuote(BaseModel):
    """Benchmark market instrument used for zero-curve bootstrapping."""

    model_config = ConfigDict(frozen=True)

    tenor_years: Decimal
    rate: Decimal  # Annualized yield/par coupon rate (e.g., 0.0685 for 6.85%)
    instrument_type: str = Field(default="PAR_BOND")  # "ZERO" or "PAR_BOND"
    frequency: Frequency = Field(default=Frequency.SEMI_ANNUAL)

    @field_validator("tenor_years", "rate", mode="before")
    @classmethod
    def _coerce(cls, v: object) -> Decimal:
        return to_decimal(v)  # type: ignore[arg-type]

    @model_validator(mode="after")
    def _check(self) -> "MarketQuote":
        if self.tenor_years <= ZERO:
            raise ValueError("tenor_years must be strictly positive")
        if self.instrument_type not in ("ZERO", "PAR_BOND"):
            raise ValueError("instrument_type must be 'ZERO' or 'PAR_BOND'")
        if self.rate < Decimal("-0.20") or self.rate > Decimal("2.0"):
            raise ValueError("rate out of valid economic bounds [-0.20, 2.0]")
        return self


def ensure_finite_sequence(values: Sequence[float]) -> None:
    """Validate that a numeric sequence contains only finite values."""
    import math

    for idx, v in enumerate(values):
        if not math.isfinite(v):
            raise ValidationError(f"Non-finite value at index {idx}: {v}")
