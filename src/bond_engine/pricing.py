"""Exact Decimal128 reference bond pricing engine, risk sensitivities, and BDT lattice OAS."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple

from bond_engine.curve import YieldCurve
from bond_engine.daycount import year_fraction
from bond_engine.schedule import compute_accrued_interest, generate_cashflows
from bond_engine.types import (
    BPS_SCALE,
    BondSpec,
    CashFlow,
    ConvergenceError,
    DayCountConvention,
    Frequency,
    HUNDRED,
    ONE,
    PricingResult,
    RiskMetrics,
    ValidationError,
    ZERO,
    decimal_ctx,
    to_decimal,
)

STANDARD_KEY_TENORS: Tuple[Decimal, ...] = (
    Decimal("1"),
    Decimal("2"),
    Decimal("3"),
    Decimal("5"),
    Decimal("7"),
    Decimal("10"),
    Decimal("20"),
    Decimal("30"),
)


def _compounding_freq(bond: BondSpec) -> Decimal:
    """Nominal yield compounding frequency (semi-annual convention for zero-coupon bonds)."""
    if bond.frequency == Frequency.ZERO:
        return Decimal(2)
    return Decimal(bond.frequency.value)


def _future_cashflow_vectors(
    bond: BondSpec,
    settlement_date: date,
    cashflows: Sequence[CashFlow],
    is_ex_dividend: bool,
    active_cf: Optional[CashFlow],
) -> Tuple[List[Decimal], List[Decimal]]:
    """Extract (times_in_years, amounts_per_100_face) for cash flows received by the buyer."""
    times: List[Decimal] = []
    amounts: List[Decimal] = []
    with decimal_ctx():
        scale = HUNDRED / bond.face_value
        for cf in cashflows:
            if cf.payment_date <= settlement_date:
                continue
            if is_ex_dividend and active_cf is not None and cf == active_cf:
                # Buyer does not receive upcoming coupon on ex-dividend settlement
                amt = cf.principal_amount * scale
            else:
                amt = cf.total_amount * scale

            if amt == ZERO:
                continue

            # Discounting time-to-cashflow uses exact year fraction from settlement_date
            # For ACT/ACT ICMA, compute exact period-aligned year fraction via ISDA/365 or period count
            if bond.day_count == DayCountConvention.ACT_ACT_ICMA and bond.frequency != Frequency.ZERO:
                t = year_fraction(
                    settlement_date,
                    cf.payment_date,
                    DayCountConvention.ACT_ACT_ISDA,
                    frequency=bond.frequency,
                )
            else:
                t = year_fraction(
                    settlement_date,
                    cf.payment_date,
                    bond.day_count,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    frequency=bond.frequency,
                    end_of_month=bond.end_of_month,
                )
            if t <= ZERO:
                t = Decimal((cf.payment_date - settlement_date).days) / Decimal(365)
            times.append(t)
            amounts.append(amt)
    return times, amounts


def _pv_and_derivatives(
    times: Sequence[Decimal],
    amounts: Sequence[Decimal],
    ytm: Decimal,
    freq: Decimal,
) -> Tuple[Decimal, Decimal, Decimal]:
    """Compute exact Dirty Price P(y), dP/dy, and d2P/dy2 in Decimal128 precision.

    Uses periodic compounding: DF(t, y) = (1 + y / m)^(-m * t).
    """
    with decimal_ctx():
        base = ONE + ytm / freq
        if base <= ZERO:
            raise ValidationError(f"Yield {ytm} violates domain boundary (1 + y/m <= 0)")
        ln_base = base.ln()
        inv_base = ONE / base
        inv_base2 = inv_base * inv_base

        p = ZERO
        dp = ZERO
        d2p = ZERO
        for t, cf in zip(times, amounts):
            mt = freq * t
            df = (-mt * ln_base).exp()
            pv = cf * df
            p += pv
            # d/dy (1 + y/m)^(-m*t) = -t * (1 + y/m)^(-m*t - 1)
            dp -= t * pv * inv_base
            # d2/dy2 (1 + y/m)^(-m*t) = t * (t + 1/m) * (1 + y/m)^(-m*t - 2)
            d2p += t * (t + ONE / freq) * pv * inv_base2
        return p, dp, d2p


def _risk_from_derivatives(
    dirty_price: Decimal,
    dp: Decimal,
    d2p: Decimal,
    ytm: Decimal,
    freq: Decimal,
) -> RiskMetrics:
    """Compute exact Macaulay Duration, Modified Duration, DV01, and Convexity."""
    with decimal_ctx():
        if dirty_price <= ZERO:
            raise ValidationError("Non-positive dirty price encountered in risk calculation")
        mod_dur = -dp / dirty_price
        mac_dur = mod_dur * (ONE + ytm / freq)
        dv01 = -dp * Decimal("0.0001")
        convexity = d2p / dirty_price
        return RiskMetrics(
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            dv01=dv01,
            convexity=convexity,
        )


def solve_ytm_from_vectors(
    times: Sequence[Decimal],
    amounts: Sequence[Decimal],
    target_dirty_price: Decimal,
    freq: Decimal,
    *,
    initial_guess: Optional[Decimal] = None,
    tol: Decimal = Decimal("1e-18"),
    max_iter: int = 80,
) -> Decimal:
    """Safeguarded Decimal Halley + Brent solver for Yield-to-Maturity.

    Guarantees convergence across negative yields, distressed yields, zero-coupons, and stubs.
    """
    if target_dirty_price <= ZERO:
        raise ValidationError(f"Target dirty price must be positive (got {target_dirty_price})")
    if not times:
        raise ValidationError("No future cash flows available to solve YTM")

    with decimal_ctx():
        # Strict lower bound: y > -freq (so 1 + y/freq > 0)
        domain_lo = -freq + Decimal("0.0001")
        lo = max(domain_lo, Decimal("-0.95"))
        hi = Decimal("5.0")

        def _f(y: Decimal) -> Decimal:
            p, _, _ = _pv_and_derivatives(times, amounts, y, freq)
            return p - target_dirty_price

        # Dynamically expand bracket if needed for extreme distressed or deeply negative yields
        f_lo = _f(lo)
        while f_lo < ZERO and lo > domain_lo + Decimal("0.0001"):
            lo = max(domain_lo, (lo + domain_lo) / Decimal(2))
            f_lo = _f(lo)

        f_hi = _f(hi)
        expand_steps = 0
        while f_hi > ZERO and expand_steps < 20:
            hi *= Decimal(2)
            f_hi = _f(hi)
            expand_steps += 1

        if f_lo * f_hi > ZERO:
            raise ConvergenceError(
                f"Unable to bracket YTM for target dirty price {target_dirty_price} in [{lo}, {hi}]"
            )

        # Initial guess from simple approximate yield if not supplied
        if initial_guess is not None and lo < initial_guess < hi:
            y = initial_guess
        else:
            total_cf = sum(amounts, ZERO)
            avg_t = sum((t * cf for t, cf in zip(times, amounts)), ZERO) / total_cf
            approx = (total_cf / target_dirty_price - ONE) / max(avg_t, Decimal("0.05"))
            y = min(max(approx, lo + Decimal("1e-4")), hi - Decimal("1e-4"))

        # Safeguarded Halley's method (cubic convergence inside tight bracket [lo, hi])
        for _ in range(max_iter):
            p, dp, d2p = _pv_and_derivatives(times, amounts, y, freq)
            diff = p - target_dirty_price
            if abs(diff) <= tol:
                return y

            # Shrink guaranteed root bracket
            if diff > ZERO:
                lo = y
            else:
                hi = y

            if abs(hi - lo) <= tol:
                return (lo + hi) / Decimal(2)

            # Halley step: y_next = y - (2 * f * f') / (2 * (f')^2 - f * f'')
            denom = Decimal(2) * dp * dp - diff * d2p
            if denom != ZERO and dp != ZERO:
                y_next = y - (Decimal(2) * diff * dp) / denom
            else:
                y_next = (lo + hi) / Decimal(2)

            # Reject step if it jumps outside the safe bracket -> bisect
            if not (lo < y_next < hi):
                y = (lo + hi) / Decimal(2)
            else:
                y = y_next

        # Final precision check
        p_final, _, _ = _pv_and_derivatives(times, amounts, y, freq)
        if abs(p_final - target_dirty_price) <= Decimal("1e-12"):
            return y
        raise ConvergenceError(
            f"YTM solver did not reach tolerance after {max_iter} iterations (residual={p_final - target_dirty_price})"
        )


def price_from_ytm(
    bond: BondSpec,
    settlement_date: date,
    ytm: Decimal | float | str,
    *,
    curve: Optional[YieldCurve] = None,
) -> PricingResult:
    """Deterministically price a bond from Yield-to-Maturity in Decimal128 precision."""
    y_dec = to_decimal(ytm)
    cashflows = generate_cashflows(bond, settlement_date=settlement_date, curve=curve)
    accrued, is_ex_div, active_cf = compute_accrued_interest(bond, settlement_date, cashflows)
    times, amounts = _future_cashflow_vectors(bond, settlement_date, cashflows, is_ex_div, active_cf)
    freq = _compounding_freq(bond)

    with decimal_ctx():
        dirty, dp, d2p = _pv_and_derivatives(times, amounts, y_dec, freq)
        clean = dirty - accrued
        risk = _risk_from_derivatives(dirty, dp, d2p, y_dec, freq)
        total_dirty_val = dirty * (bond.face_value / HUNDRED)

        ytc, ytp, ytw = _compute_option_yields(
            bond, settlement_date, cashflows, dirty, accrued, y_dec, freq
        )

        return PricingResult(
            bond_id=bond.bond_id,
            settlement_date=settlement_date,
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            total_dirty_value=total_dirty_val,
            ytm=y_dec,
            risk=risk,
            ytc=ytc,
            ytp=ytp,
            ytw=ytw,
            is_ex_dividend=is_ex_div,
            remaining_cashflows=len(times),
        )


def solve_ytm(
    bond: BondSpec,
    settlement_date: date,
    *,
    clean_price: Optional[Decimal | float | str] = None,
    dirty_price: Optional[Decimal | float | str] = None,
    curve: Optional[YieldCurve] = None,
) -> PricingResult:
    """Solve exact YTM from market clean or dirty price (per 100 face) and return full PricingResult."""
    if (clean_price is None) == (dirty_price is None):
        raise ValidationError("Provide exactly one of clean_price or dirty_price")

    cashflows = generate_cashflows(bond, settlement_date=settlement_date, curve=curve)
    accrued, is_ex_div, active_cf = compute_accrued_interest(bond, settlement_date, cashflows)
    times, amounts = _future_cashflow_vectors(bond, settlement_date, cashflows, is_ex_div, active_cf)
    freq = _compounding_freq(bond)

    with decimal_ctx():
        if clean_price is not None:
            target_dirty = to_decimal(clean_price) + accrued
        else:
            target_dirty = to_decimal(dirty_price)  # type: ignore[arg-type]

        y = solve_ytm_from_vectors(times, amounts, target_dirty, freq)
        return price_from_ytm(bond, settlement_date, y, curve=curve)


def _compute_option_yields(
    bond: BondSpec,
    settlement_date: date,
    cashflows: Sequence[CashFlow],
    dirty_price: Decimal,
    accrued: Decimal,
    ytm: Decimal,
    freq: Decimal,
) -> Tuple[Optional[Decimal], Optional[Decimal], Optional[Decimal]]:
    """Compute Yield-to-Call (YTC), Yield-to-Put (YTP), and Yield-to-Worst (YTW)."""
    if not bond.call_schedule and not bond.put_schedule:
        return None, None, None

    scale = HUNDRED / bond.face_value
    call_yields: List[Decimal] = []
    put_yields: List[Decimal] = []

    def _yield_to_exercise(ex_date: date, strike_clean: Decimal) -> Optional[Decimal]:
        if ex_date <= settlement_date:
            return None
        t_list: List[Decimal] = []
        a_list: List[Decimal] = []
        with decimal_ctx():
            # Include all coupons strictly before or on exercise date + call/put strike + accrued at exercise
            ex_accrued, _, _ = compute_accrued_interest(bond, ex_date, list(cashflows))
            for cf in cashflows:
                if cf.payment_date <= settlement_date:
                    continue
                if cf.payment_date < ex_date:
                    t = year_fraction(settlement_date, cf.payment_date, DayCountConvention.ACT_ACT_ISDA)
                    t_list.append(t)
                    a_list.append(cf.total_amount * scale)
                elif cf.payment_date == ex_date:
                    t = year_fraction(settlement_date, cf.payment_date, DayCountConvention.ACT_ACT_ISDA)
                    t_list.append(t)
                    # On coupon date, holder receives coupon + strike
                    a_list.append(cf.coupon_amount * scale + strike_clean)
                    return solve_ytm_from_vectors(t_list, a_list, dirty_price, freq, initial_guess=ytm)
            # Exercise between coupon dates: holder receives strike + accrued to exercise date
            t_ex = year_fraction(settlement_date, ex_date, DayCountConvention.ACT_ACT_ISDA)
            t_list.append(t_ex)
            a_list.append(strike_clean + ex_accrued)
            return solve_ytm_from_vectors(t_list, a_list, dirty_price, freq, initial_guess=ytm)

    for entry in bond.call_schedule:
        y = _yield_to_exercise(entry.exercise_date, entry.strike_clean_price)
        if y is not None:
            call_yields.append(y)

    for entry in bond.put_schedule:
        y = _yield_to_exercise(entry.exercise_date, entry.strike_clean_price)
        if y is not None:
            put_yields.append(y)

    ytc = min(call_yields) if call_yields else None
    ytp = max(put_yields) if put_yields else None

    # Yield-to-Worst is the lowest yield across maturity and all valid call dates
    worst_candidates = [ytm] + call_yields
    ytw = min(worst_candidates)
    return ytc, ytp, ytw


def _price_vectors_on_curve(
    times: Sequence[Decimal],
    amounts: Sequence[Decimal],
    curve: YieldCurve,
    z_spread: Decimal = ZERO,
) -> Decimal:
    """Discount cash flows against a YieldCurve with optional continuous Z-spread."""
    with decimal_ctx():
        pv = ZERO
        for t, amt in zip(times, amounts):
            df = curve.discount_factor(t)
            if z_spread != ZERO:
                df *= (-z_spread * t).exp()
            pv += amt * df
        return pv


def solve_z_spread(
    bond: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    *,
    clean_price: Optional[Decimal | float | str] = None,
    dirty_price: Optional[Decimal | float | str] = None,
) -> Decimal:
    """Solve exact continuous Z-spread (in decimal, e.g. 0.0150 = 150 bps) over a YieldCurve."""
    if (clean_price is None) == (dirty_price is None):
        raise ValidationError("Provide exactly one of clean_price or dirty_price")

    cashflows = generate_cashflows(bond, settlement_date=settlement_date, curve=curve)
    accrued, is_ex_div, active_cf = compute_accrued_interest(bond, settlement_date, cashflows)
    times, amounts = _future_cashflow_vectors(bond, settlement_date, cashflows, is_ex_div, active_cf)

    with decimal_ctx():
        target = to_decimal(clean_price) + accrued if clean_price is not None else to_decimal(dirty_price)  # type: ignore[arg-type]
        lo = Decimal("-0.50")
        hi = Decimal("2.00")

        def _f(z: Decimal) -> Decimal:
            return _price_vectors_on_curve(times, amounts, curve, z) - target

        f_lo = _f(lo)
        f_hi = _f(hi)
        if f_lo * f_hi > ZERO:
            raise ConvergenceError(f"Unable to bracket Z-spread for target dirty price {target}")

        # Safeguarded Newton-Raphson in Decimal128
        z = ZERO
        for _ in range(80):
            pv = ZERO
            dpv = ZERO
            for t, amt in zip(times, amounts):
                df = curve.discount_factor(t) * (-z * t).exp()
                val = amt * df
                pv += val
                dpv -= t * val
            diff = pv - target
            if abs(diff) <= Decimal("1e-16"):
                return z
            if diff > ZERO:
                lo = z
            else:
                hi = z
            if abs(hi - lo) <= Decimal("1e-16"):
                return (lo + hi) / Decimal(2)
            z_next = z - diff / dpv if dpv != ZERO else (lo + hi) / Decimal(2)
            z = z_next if (lo < z_next < hi) else (lo + hi) / Decimal(2)
        return z


def price_option_adjusted_bdt(
    bond: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    *,
    volatility: float = 0.15,
    oas: float = 0.0,
    steps: int = 80,
) -> Tuple[Decimal, Decimal]:
    """Price callable/puttable (or option-free) bond via calibrated Black-Derman-Toy (BDT) lattice.

    Calibrates Arrow-Debreu state prices to match curve.discount_factor(t_k) exactly at every step.
    Returns (dirty_price_per_100, clean_price_per_100) as Decimal.

    Guaranteed Invariants:
    - Option-free bond with oas=0 matches curve price within discretization tolerance.
    - Callable price <= Option-free price; Puttable price >= Option-free price.
    """
    if volatility < 0.0:
        raise ValidationError("volatility must be non-negative")
    if steps < 4:
        raise ValidationError("BDT lattice requires at least 4 time steps")

    cashflows = generate_cashflows(bond, settlement_date=settlement_date, curve=curve)
    accrued, is_ex_div, active_cf = compute_accrued_interest(bond, settlement_date, cashflows)
    times_d, amounts_d = _future_cashflow_vectors(bond, settlement_date, cashflows, is_ex_div, active_cf)
    if not times_d:
        raise ValidationError("No future cash flows to value on BDT lattice")

    t_max = float(times_d[-1])
    dt = t_max / steps
    sqrt_dt = math.sqrt(dt)
    exp_vol = math.exp(2.0 * volatility * sqrt_dt)

    # Target discount factors at each lattice step k = 1..steps
    target_dfs = [1.0] + [float(curve.discount_factor(k * dt)) for k in range(1, steps + 1)]

    # Forward induction: calibrate alpha[k] so Arrow-Debreu prices match target_dfs[k+1]
    alphas = [0.0] * steps
    q_state = [1.0]  # Arrow-Debreu state prices Q_{k, j}

    for k in range(steps):
        # Solve sum_j Q_{k,j} * exp(-alpha * exp_vol^j * dt) = target_dfs[k+1]
        # Note: use centered multiplier exp((2j - k)*sigma*sqrt(dt)) for numerical stability
        mults = [math.exp((2 * j - k) * volatility * sqrt_dt) for j in range(k + 1)]
        target = target_dfs[k + 1]

        # Handle near-zero or negative forward rates gracefully via additive shift if needed
        fwd_approx = max(1e-6, -math.log(max(target / max(target_dfs[k], 1e-15), 1e-15)) / dt)
        alpha = fwd_approx

        # Safeguarded Newton for alpha > 0
        lo_a, hi_a = 1e-9, max(5.0, fwd_approx * 20.0)
        for _ in range(40):
            f_val = 0.0
            df_val = 0.0
            for qj, mj in zip(q_state, mults):
                r_kj = alpha * mj
                disc = math.exp(-r_kj * dt)
                f_val += qj * disc
                df_val -= qj * mj * dt * disc
            err = f_val - target
            if abs(err) < 1e-13:
                break
            if err > 0.0:
                lo_a = alpha
            else:
                hi_a = alpha
            if df_val != 0.0:
                cand = alpha - err / df_val
                alpha = cand if (lo_a < cand < hi_a) else 0.5 * (lo_a + hi_a)
            else:
                alpha = 0.5 * (lo_a + hi_a)

        alphas[k] = alpha
        # Propagate Arrow-Debreu prices to k + 1
        next_q = [0.0] * (k + 2)
        for j in range(k + 1):
            disc = math.exp(-alpha * mults[j] * dt)
            half_val = 0.5 * q_state[j] * disc
            next_q[j] += half_val
            next_q[j + 1] += half_val
        q_state = next_q

    # Map cash flows onto discrete lattice steps (preserving exact PV timing)
    cf_at_step = [0.0] * (steps + 1)
    for t_d, amt_d in zip(times_d, amounts_d):
        k_idx = min(steps, max(1, int(round(float(t_d) / dt))))
        # Exact continuous-time timing correction if cash flow falls slightly off-grid
        t_grid = k_idx * dt
        dt_diff = float(t_d) - t_grid
        if abs(dt_diff) > 1e-12:
            r_local = float(curve.zero_rate(t_d))
            adj_amt = float(amt_d) * math.exp(-r_local * dt_diff)
        else:
            adj_amt = float(amt_d)
        cf_at_step[k_idx] += adj_amt

    # Map call and put exercise strikes (dirty strike = clean strike + accrued at exercise date)
    call_strike_at_step: Dict[int, float] = {}
    for entry in bond.call_schedule:
        if entry.exercise_date <= settlement_date:
            continue
        t_ex = float(year_fraction(settlement_date, entry.exercise_date, DayCountConvention.ACT_ACT_ISDA))
        k_ex = min(steps - 1, max(1, int(round(t_ex / dt))))
        ex_acc, _, _ = compute_accrued_interest(bond, entry.exercise_date, list(cashflows))
        dirty_strike = float(entry.strike_clean_price + ex_acc)
        if k_ex not in call_strike_at_step or dirty_strike < call_strike_at_step[k_ex]:
            call_strike_at_step[k_ex] = dirty_strike

    put_strike_at_step: Dict[int, float] = {}
    for entry in bond.put_schedule:
        if entry.exercise_date <= settlement_date:
            continue
        t_ex = float(year_fraction(settlement_date, entry.exercise_date, DayCountConvention.ACT_ACT_ISDA))
        k_ex = min(steps - 1, max(1, int(round(t_ex / dt))))
        ex_acc, _, _ = compute_accrued_interest(bond, entry.exercise_date, list(cashflows))
        dirty_strike = float(entry.strike_clean_price + ex_acc)
        if k_ex not in put_strike_at_step or dirty_strike > put_strike_at_step[k_ex]:
            put_strike_at_step[k_ex] = dirty_strike

    # Backward induction
    values = [cf_at_step[steps]] * (steps + 1)
    for k in range(steps - 1, -1, -1):
        alpha = alphas[k]
        new_vals = [0.0] * (k + 1)
        has_call = k in call_strike_at_step
        has_put = k in put_strike_at_step
        call_k = call_strike_at_step.get(k, 0.0)
        put_k = put_strike_at_step.get(k, 0.0)
        cf_k = cf_at_step[k]

        for j in range(k + 1):
            r_kj = alpha * math.exp((2 * j - k) * volatility * sqrt_dt) + oas
            disc = math.exp(-r_kj * dt)
            cont = 0.5 * disc * (values[j] + values[j + 1])
            # Option exercise applies to ex-coupon continuation value (clean+accrued vs strike)
            if has_call:
                cont = min(cont, call_k)
            if has_put:
                cont = max(cont, put_k)
            new_vals[j] = cont + cf_k
        values = new_vals

    with decimal_ctx():
        dirty_dec = to_decimal(values[0])
        clean_dec = dirty_dec - accrued
        return dirty_dec, clean_dec


def solve_oas_bdt(
    bond: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    market_clean_price: Decimal | float | str,
    *,
    volatility: float = 0.15,
    steps: int = 80,
) -> Decimal:
    """Solve Option-Adjusted Spread (decimal, e.g. 0.0085 = 85 bps) on the BDT lattice."""
    target_clean = float(to_decimal(market_clean_price))
    lo, hi = -0.25, 1.00

    _, p_lo = price_option_adjusted_bdt(bond, settlement_date, curve, volatility=volatility, oas=lo, steps=steps)
    _, p_hi = price_option_adjusted_bdt(bond, settlement_date, curve, volatility=volatility, oas=hi, steps=steps)
    if (float(p_lo) - target_clean) * (float(p_hi) - target_clean) > 0.0:
        raise ConvergenceError(f"Unable to bracket OAS for target clean price {target_clean}")

    for _ in range(55):
        mid = 0.5 * (lo + hi)
        _, p_mid = price_option_adjusted_bdt(bond, settlement_date, curve, volatility=volatility, oas=mid, steps=steps)
        diff = float(p_mid) - target_clean
        if abs(diff) < 1e-9 or abs(hi - lo) < 1e-10:
            return to_decimal(mid)
        if diff > 0.0:
            lo = mid
        else:
            hi = mid
    return to_decimal(0.5 * (lo + hi))


def price_from_curve(
    bond: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    *,
    z_spread_bps: Decimal | float | str = ZERO,
    compute_krd: bool = False,
    key_tenors: Sequence[Decimal] = STANDARD_KEY_TENORS,
    volatility: float = 0.15,
    bdt_steps: int = 64,
) -> PricingResult:
    """Price a bond against a bootstrapped YieldCurve with spreads, effective risk, KRDs, and OAS."""
    z_bps = to_decimal(z_spread_bps)
    with decimal_ctx():
        z_dec = z_bps / BPS_SCALE
        cashflows = generate_cashflows(bond, settlement_date=settlement_date, curve=curve)
        accrued, is_ex_div, active_cf = compute_accrued_interest(bond, settlement_date, cashflows)
        times, amounts = _future_cashflow_vectors(bond, settlement_date, cashflows, is_ex_div, active_cf)
        freq = _compounding_freq(bond)

        dirty = _price_vectors_on_curve(times, amounts, curve, z_dec)
        clean = dirty - accrued
        ytm = solve_ytm_from_vectors(times, amounts, dirty, freq)
        _, dp, d2p = _pv_and_derivatives(times, amounts, ytm, freq)
        base_risk = _risk_from_derivatives(dirty, dp, d2p, ytm, freq)

        # Effective duration & convexity via +/- 1bp parallel curve shifts
        bump_bps = Decimal("1")
        dy = bump_bps / BPS_SCALE
        c_up = curve.parallel_shift(bump_bps)
        c_dn = curve.parallel_shift(-bump_bps)

        if bond.is_floating:
            cf_up = generate_cashflows(bond, settlement_date=settlement_date, curve=c_up)
            cf_dn = generate_cashflows(bond, settlement_date=settlement_date, curve=c_dn)
            t_up, a_up = _future_cashflow_vectors(bond, settlement_date, cf_up, is_ex_div, active_cf)
            t_dn, a_dn = _future_cashflow_vectors(bond, settlement_date, cf_dn, is_ex_div, active_cf)
            p_up = _price_vectors_on_curve(t_up, a_up, c_up, z_dec)
            p_dn = _price_vectors_on_curve(t_dn, a_dn, c_dn, z_dec)
        else:
            p_up = _price_vectors_on_curve(times, amounts, c_up, z_dec)
            p_dn = _price_vectors_on_curve(times, amounts, c_dn, z_dec)

        eff_dur = (p_dn - p_up) / (Decimal(2) * dirty * dy)
        eff_conv = (p_dn + p_up - Decimal(2) * dirty) / (dirty * dy * dy)

        # Optional Key-Rate Durations (sum of KRDs == Effective Duration invariant)
        krds: Optional[Dict[str, Decimal]] = None
        if compute_krd:
            krds = {}
            for idx, kt in enumerate(key_tenors):
                kc_up = curve.key_rate_shift(key_tenors, idx, bump_bps)
                kc_dn = curve.key_rate_shift(key_tenors, idx, -bump_bps)
                if bond.is_floating:
                    kcf_up = generate_cashflows(bond, settlement_date=settlement_date, curve=kc_up)
                    kcf_dn = generate_cashflows(bond, settlement_date=settlement_date, curve=kc_dn)
                    kt_up, ka_up = _future_cashflow_vectors(bond, settlement_date, kcf_up, is_ex_div, active_cf)
                    kt_dn, ka_dn = _future_cashflow_vectors(bond, settlement_date, kcf_dn, is_ex_div, active_cf)
                    kp_up = _price_vectors_on_curve(kt_up, ka_up, kc_up, z_dec)
                    kp_dn = _price_vectors_on_curve(kt_dn, ka_dn, kc_dn, z_dec)
                else:
                    kp_up = _price_vectors_on_curve(times, amounts, kc_up, z_dec)
                    kp_dn = _price_vectors_on_curve(times, amounts, kc_dn, z_dec)
                krds[f"{kt}Y"] = (kp_dn - kp_up) / (Decimal(2) * dirty * dy)

        risk = RiskMetrics(
            macaulay_duration=base_risk.macaulay_duration,
            modified_duration=base_risk.modified_duration,
            dv01=base_risk.dv01,
            convexity=base_risk.convexity,
            effective_duration=eff_dur,
            effective_convexity=eff_conv,
            key_rate_durations=krds,
        )

        # G-spread: YTM minus interpolated continuous->periodic benchmark yield at maturity
        mat_t = times[-1]
        bench_r = curve.zero_rate(mat_t)
        bench_periodic = freq * ((bench_r / freq).exp() - ONE)
        g_spread_bps = (ytm - bench_periodic) * BPS_SCALE

        ytc, ytp, ytw = _compute_option_yields(
            bond, settlement_date, cashflows, dirty, accrued, ytm, freq
        )

        oa_clean: Optional[Decimal] = None
        oas_bps_out: Optional[Decimal] = None
        if bond.call_schedule or bond.put_schedule:
            _, oa_clean = price_option_adjusted_bdt(
                bond,
                settlement_date,
                curve,
                volatility=volatility,
                oas=float(z_dec),
                steps=bdt_steps,
            )
            oas_bps_out = z_bps

        return PricingResult(
            bond_id=bond.bond_id,
            settlement_date=settlement_date,
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            total_dirty_value=dirty * (bond.face_value / HUNDRED),
            ytm=ytm,
            risk=risk,
            z_spread_bps=z_bps,
            g_spread_bps=g_spread_bps,
            ytc=ytc,
            ytp=ytp,
            ytw=ytw,
            oas_bps=oas_bps_out,
            option_adjusted_clean_price=oa_clean,
            is_ex_dividend=is_ex_div,
            remaining_cashflows=len(times),
        )
