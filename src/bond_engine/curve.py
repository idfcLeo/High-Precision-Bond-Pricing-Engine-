"""Zero-coupon yield curve bootstrapping, no-arbitrage interpolation, and key-rate shifts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bond_engine.types import (
    ArbitrageError,
    InterpolationMethod,
    MarketQuote,
    ONE,
    ValidationError,
    ZERO,
    decimal_ctx,
    to_decimal,
)


def _compute_pchip_slopes(xs: Sequence[float], ys: Sequence[float]) -> List[float]:
    """Fritsch-Carlson monotone piecewise cubic Hermite slopes (C1 smooth, zero overshoot)."""
    n = len(xs)
    if n < 2:
        return [0.0] * n
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    delta = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [delta[0], delta[0]]

    d = [0.0] * n
    # Interior points: weighted harmonic mean when adjacent secants share sign
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] > 0.0:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
        else:
            d[i] = 0.0

    # Endpoints: non-centered three-point formula clamped for monotonicity
    def _endpoint(h0: float, h1: float, del0: float, del1: float) -> float:
        slope = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1)
        if slope * del0 <= 0.0:
            return 0.0
        if del0 * del1 <= 0.0 and abs(slope) > abs(3.0 * del0):
            return 3.0 * del0
        return slope

    d[0] = _endpoint(h[0], h[1], delta[0], delta[1])
    d[-1] = _endpoint(h[-1], h[-2], delta[-1], delta[-2])
    return d


@dataclass(frozen=True)
class YieldCurve:
    """Deterministic zero-coupon yield curve with exact Decimal & fast vectorized queries.

    Internally stores pillar tenors t_i > 0, continuous zero rates r_i, and discount factors DF_i.
    At t = 0, DF(0) = 1.0 exactly.
    """

    tenors: Tuple[Decimal, ...]
    discount_factors: Tuple[Decimal, ...]
    zero_rates: Tuple[Decimal, ...]  # Continuous compounding: DF(t) = exp(-r(t) * t)
    method: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF
    allow_negative_rates: bool = False

    def __post_init__(self) -> None:
        if len(self.tenors) == 0:
            raise ValidationError("YieldCurve requires at least one pillar tenor")
        if not (len(self.tenors) == len(self.discount_factors) == len(self.zero_rates)):
            raise ValidationError("YieldCurve arrays must have equal length")

        prev_t = ZERO
        prev_df = ONE
        for t, df in zip(self.tenors, self.discount_factors):
            if t <= prev_t:
                raise ValidationError(f"Curve tenors must be strictly increasing (got {t} after {prev_t})")
            if df <= ZERO:
                raise ArbitrageError(f"Non-positive discount factor {df} at tenor {t}")
            if not self.allow_negative_rates and df > prev_df + Decimal("1e-12"):
                raise ArbitrageError(
                    f"Static arbitrage detected: DF({t})={df} > DF({prev_t})={prev_df} (negative forward rate)"
                )
            prev_t = t
            prev_df = df

        # Precompute float arrays and PCHIP slopes for fast vectorized pricing
        ts_f = [float(t) for t in self.tenors]
        rs_f = [float(r) for r in self.zero_rates]
        dfs_f = [float(df) for df in self.discount_factors]
        log_dfs_f = [math.log(df) for df in dfs_f]
        object.__setattr__(self, "_ts_np", np.array(ts_f, dtype=np.float64))
        object.__setattr__(self, "_rs_np", np.array(rs_f, dtype=np.float64))
        object.__setattr__(self, "_log_dfs_np", np.array(log_dfs_f, dtype=np.float64))
        object.__setattr__(self, "_pchip_slopes", tuple(_compute_pchip_slopes(ts_f, rs_f)))

    @classmethod
    def from_zero_rates(
        cls,
        tenors: Sequence[Decimal | float | str],
        zero_rates: Sequence[Decimal | float | str],
        method: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
        allow_negative_rates: bool = False,
    ) -> "YieldCurve":
        """Build a curve directly from continuously compounded zero rates."""
        with decimal_ctx():
            ts = tuple(to_decimal(t) for t in tenors)
            rs = tuple(to_decimal(r) for r in zero_rates)
            dfs = tuple((-r * t).exp() for t, r in zip(ts, rs))
        return cls(
            tenors=ts,
            discount_factors=dfs,
            zero_rates=rs,
            method=method,
            allow_negative_rates=allow_negative_rates,
        )

    @classmethod
    def bootstrap(
        cls,
        quotes: Sequence[MarketQuote],
        method: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
        allow_negative_rates: bool = False,
    ) -> "YieldCurve":
        """Sequentially bootstrap an exact zero-coupon curve from ZERO and PAR_BOND quotes.

        Guarantees that every input instrument reprices to its exact market value (< 1e-12).
        """
        if not quotes:
            raise ValidationError("Cannot bootstrap YieldCurve from empty quotes")

        sorted_quotes = sorted(quotes, key=lambda q: q.tenor_years)
        tenors: List[Decimal] = []
        dfs: List[Decimal] = []
        zeros: List[Decimal] = []

        def _interp_df_so_far(t_query: Decimal) -> Decimal:
            """Log-linear discount factor interpolation on already-bootstrapped pillars."""
            if t_query <= ZERO:
                return ONE
            if not tenors:
                raise ValidationError("No prior pillars available during bootstrap")
            with decimal_ctx():
                if t_query <= tenors[0]:
                    # Constant zero rate from 0 to first pillar
                    r0 = zeros[0]
                    return (-r0 * t_query).exp()
                for idx in range(len(tenors) - 1):
                    t0, t1 = tenors[idx], tenors[idx + 1]
                    if t0 <= t_query <= t1:
                        w = (t_query - t0) / (t1 - t0)
                        log_df = (ONE - w) * dfs[idx].ln() + w * dfs[idx + 1].ln()
                        return log_df.exp()
                # Flat zero rate extrapolation beyond last bootstrapped pillar
                r_last = zeros[-1]
                return (-r_last * t_query).exp()

        with decimal_ctx():
            for q in sorted_quotes:
                t = q.tenor_years
                if tenors and t <= tenors[-1]:
                    raise ValidationError(f"Duplicate or unsorted tenor in quotes: {t}")

                if q.instrument_type == "ZERO" or q.frequency.value == 0:
                    # Simple/periodic zero instrument: DF(t) = (1 + r*t)^-1 for t <= 1, else (1 + r/f)^(-f*t)
                    if q.frequency.value == 0 or t <= ONE:
                        df = ONE / (ONE + q.rate * t)
                    else:
                        f = Decimal(q.frequency.value)
                        df = (ONE + q.rate / f) ** (-f * t)
                else:
                    # PAR_BOND: sum_{k=1..m} (c/f)*DF(t_k) + DF(T) = 1.0
                    f = Decimal(q.frequency.value)
                    dt = ONE / f
                    cpn = q.rate / f
                    # Generate intermediate coupon dates strictly before maturity T
                    n_steps = int((t * f).to_integral_value())
                    if abs(Decimal(n_steps) * dt - t) > Decimal("1e-9"):
                        # Handle non-integer tenor with front stub at t - k*dt
                        times: List[Decimal] = []
                        cur = t - dt
                        while cur > Decimal("1e-9"):
                            times.append(cur)
                            cur -= dt
                        times.reverse()
                    else:
                        times = [Decimal(k) * dt for k in range(1, n_steps)]

                    # Partition coupon dates into known (<= last pillar) and unknown (> last pillar)
                    known_pv = ZERO
                    unknown_times: List[Decimal] = []
                    last_t = tenors[-1] if tenors else ZERO
                    for tk in times:
                        if tenors and tk <= last_t:
                            known_pv += cpn * _interp_df_so_far(tk)
                        else:
                            unknown_times.append(tk)

                    if not unknown_times:
                        # Closed-form exact bootstrap step
                        df = (ONE - known_pv) / (ONE + cpn)
                    else:
                        # Safeguarded Newton-Raphson for DF(t) with log-linear DF between last_t and t
                        prev_t = last_t
                        prev_log_df = dfs[-1].ln() if dfs else ZERO
                        weights = [(tk - prev_t) / (t - prev_t) for tk in unknown_times]

                        def _par_res_and_deriv(df_cand: Decimal) -> Tuple[Decimal, Decimal]:
                            log_cand = df_cand.ln()
                            pv = known_pv
                            dpv = ONE + cpn
                            inv_df = ONE / df_cand
                            for w in weights:
                                df_k = ((ONE - w) * prev_log_df + w * log_cand).exp()
                                cpn_df = cpn * df_k
                                pv += cpn_df
                                dpv += w * cpn_df * inv_df
                            pv += (ONE + cpn) * df_cand
                            return pv - ONE, dpv

                        lo = Decimal("1e-12")
                        hi = Decimal("5.0")
                        f_lo, _ = _par_res_and_deriv(lo)
                        f_hi, _ = _par_res_and_deriv(hi)
                        if f_lo * f_hi > ZERO:
                            raise ArbitrageError(
                                f"Unable to bootstrap arbitrage-free DF at tenor {t} (rate={q.rate})"
                            )
                        df = (-q.rate * t).exp()
                        if not (lo < df < hi):
                            df = (lo + hi) / Decimal(2)
                        for _ in range(40):
                            f_val, df_val = _par_res_and_deriv(df)
                            if abs(f_val) < Decimal("1e-24") or (hi - lo) < Decimal("1e-24"):
                                break
                            if f_val < ZERO:
                                lo = df
                            else:
                                hi = df
                            cand = df - f_val / df_val if df_val != ZERO else (lo + hi) / Decimal(2)
                            df = cand if (lo < cand < hi) else (lo + hi) / Decimal(2)

                if df <= ZERO:
                    raise ArbitrageError(f"Bootstrapped non-positive DF={df} at tenor {t}")
                r_zero = -df.ln() / t
                tenors.append(t)
                dfs.append(df)
                zeros.append(r_zero)

        curve = cls(
            tenors=tuple(tenors),
            discount_factors=tuple(dfs),
            zero_rates=tuple(zeros),
            method=method,
            allow_negative_rates=allow_negative_rates,
        )

        # For non-local interpolators (PCHIP_ZERO), slopes at pillar i depend on pillar i+1,
        # so single-pass sequential bootstrap leaves small par residuals on interior coupons.
        # Perform global fixed-point re-calibration so every quote reprices to < 1e-14 under PCHIP.
        if method == InterpolationMethod.PCHIP_ZERO:
            cur_zeros = list(zeros)
            with decimal_ctx():
                for _ in range(40):
                    max_err = ZERO
                    for idx, q in enumerate(sorted_quotes):
                        if q.instrument_type == "ZERO" or q.frequency.value == 0:
                            continue
                        t = q.tenor_years
                        prev_t = tenors[idx - 1] if idx > 0 else ZERO
                        f = Decimal(q.frequency.value)
                        dt = ONE / f
                        cpn = q.rate / f
                        # Evaluate exact PCHIP par residual and local sensitivity dR/dr_idx
                        pv = ZERO
                        d_pv_dr = ZERO
                        cur_t = t - dt
                        while cur_t > Decimal("1e-9"):
                            df_k = curve.discount_factor(cur_t)
                            pv += cpn * df_k
                            if cur_t > prev_t and t > prev_t:
                                w = (cur_t - prev_t) / (t - prev_t)
                                d_pv_dr -= cpn * cur_t * w * df_k
                            cur_t -= dt
                        df_mat = curve.discount_factor(t)
                        pv += (ONE + cpn) * df_mat
                        d_pv_dr -= (ONE + cpn) * t * df_mat
                        residual = pv - ONE
                        if abs(residual) > max_err:
                            max_err = abs(residual)
                        if d_pv_dr != ZERO:
                            cur_zeros[idx] = cur_zeros[idx] - residual / d_pv_dr
                            cur_dfs = [(-r * ti).exp() for ti, r in zip(tenors, cur_zeros)]
                            curve = cls(
                                tenors=tuple(tenors),
                                discount_factors=tuple(cur_dfs),
                                zero_rates=tuple(cur_zeros),
                                method=method,
                                allow_negative_rates=allow_negative_rates,
                            )
                    if max_err < Decimal("1e-15"):
                        break

        return curve

    def zero_rate(self, t: Decimal | float) -> Decimal:
        """Continuously compounded zero rate r(t) in exact Decimal precision."""
        t_dec = to_decimal(t)
        if t_dec <= ZERO:
            return self.zero_rates[0]

        with decimal_ctx():
            if t_dec <= self.tenors[0]:
                return self.zero_rates[0]
            if t_dec >= self.tenors[-1]:
                return self.zero_rates[-1]

            # Binary search for bracketing interval [t_i, t_{i+1}]
            lo, hi = 0, len(self.tenors) - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if self.tenors[mid] <= t_dec:
                    lo = mid
                else:
                    hi = mid

            t0, t1 = self.tenors[lo], self.tenors[hi]
            if self.method == InterpolationMethod.LOG_LINEAR_DF:
                w = (t_dec - t0) / (t1 - t0)
                log_df = (ONE - w) * self.discount_factors[lo].ln() + w * self.discount_factors[hi].ln()
                return -log_df / t_dec

            # PCHIP cubic Hermite interpolation on continuous zero rates
            h = t1 - t0
            s = (t_dec - t0) / h
            s2 = s * s
            s3 = s2 * s
            h00 = Decimal(2) * s3 - Decimal(3) * s2 + ONE
            h10 = s3 - Decimal(2) * s2 + s
            h01 = Decimal(-2) * s3 + Decimal(3) * s2
            h11 = s3 - s2
            slopes: Tuple[float, ...] = getattr(self, "_pchip_slopes")
            m0 = to_decimal(slopes[lo])
            m1 = to_decimal(slopes[hi])
            return (
                h00 * self.zero_rates[lo]
                + h10 * h * m0
                + h01 * self.zero_rates[hi]
                + h11 * h * m1
            )

    def discount_factor(self, t: Decimal | float) -> Decimal:
        """Exact discount factor DF(t) = exp(-r(t) * t), with DF(0) == 1."""
        t_dec = to_decimal(t)
        if t_dec <= ZERO:
            return ONE
        with decimal_ctx():
            if self.method == InterpolationMethod.LOG_LINEAR_DF:
                if t_dec <= self.tenors[0]:
                    return (-self.zero_rates[0] * t_dec).exp()
                if t_dec >= self.tenors[-1]:
                    return (-self.zero_rates[-1] * t_dec).exp()
                lo, hi = 0, len(self.tenors) - 1
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    if self.tenors[mid] <= t_dec:
                        lo = mid
                    else:
                        hi = mid
                t0, t1 = self.tenors[lo], self.tenors[hi]
                w = (t_dec - t0) / (t1 - t0)
                log_df = (ONE - w) * self.discount_factors[lo].ln() + w * self.discount_factors[hi].ln()
                return log_df.exp()

            r = self.zero_rate(t_dec)
            return (-r * t_dec).exp()

    def forward_rate(self, t1: Decimal | float, t2: Decimal | float) -> Decimal:
        """Simple annualized forward rate between t1 and t2: (DF(t1)/DF(t2) - 1) / (t2 - t1)."""
        t1_d = to_decimal(t1)
        t2_d = to_decimal(t2)
        if t2_d <= t1_d:
            raise ValidationError(f"forward_rate requires t2 > t1 (got {t1_d}, {t2_d})")
        with decimal_ctx():
            df1 = self.discount_factor(t1_d)
            df2 = self.discount_factor(t2_d)
            return (df1 / df2 - ONE) / (t2_d - t1_d)

    def continuous_forward_rate(self, t1: Decimal | float, t2: Decimal | float) -> Decimal:
        """Continuously compounded forward rate: ln(DF(t1)/DF(t2)) / (t2 - t1)."""
        t1_d = to_decimal(t1)
        t2_d = to_decimal(t2)
        if t2_d <= t1_d:
            raise ValidationError(f"continuous_forward_rate requires t2 > t1 (got {t1_d}, {t2_d})")
        with decimal_ctx():
            df1 = self.discount_factor(t1_d)
            df2 = self.discount_factor(t2_d)
            return (df1 / df2).ln() / (t2_d - t1_d)

    def discount_factors_vectorized(self, t_array: np.ndarray) -> np.ndarray:
        """SIMD-vectorized discount factor lookup for float64 NumPy arrays of any shape."""
        t_arr = np.asarray(t_array, dtype=np.float64)
        flat = t_arr.ravel()
        out = np.ones_like(flat)
        pos_mask = flat > 0.0
        if not np.any(pos_mask):
            return out.reshape(t_arr.shape)

        t_pos = flat[pos_mask]
        ts: np.ndarray = getattr(self, "_ts_np")
        rs: np.ndarray = getattr(self, "_rs_np")
        log_dfs: np.ndarray = getattr(self, "_log_dfs_np")

        if self.method == InterpolationMethod.LOG_LINEAR_DF:
            # Interpolate log(DF) linearly inside [ts[0], ts[-1]], flat zero rate outside
            log_df_interp = np.interp(t_pos, ts, log_dfs)
            below = t_pos < ts[0]
            above = t_pos > ts[-1]
            if np.any(below):
                log_df_interp[below] = -rs[0] * t_pos[below]
            if np.any(above):
                log_df_interp[above] = -rs[-1] * t_pos[above]
            out[pos_mask] = np.exp(log_df_interp)
        else:
            # Vectorized PCHIP zero-rate interpolation
            slopes = np.asarray(getattr(self, "_pchip_slopes"), dtype=np.float64)
            idx = np.clip(np.searchsorted(ts, t_pos, side="right") - 1, 0, len(ts) - 2)
            t0 = ts[idx]
            t1 = ts[idx + 1]
            h = t1 - t0
            s = np.clip((t_pos - t0) / h, 0.0, 1.0)
            s2 = s * s
            s3 = s2 * s
            r_interp = (
                (2.0 * s3 - 3.0 * s2 + 1.0) * rs[idx]
                + (s3 - 2.0 * s2 + s) * h * slopes[idx]
                + (-2.0 * s3 + 3.0 * s2) * rs[idx + 1]
                + (s3 - s2) * h * slopes[idx + 1]
            )
            r_interp = np.where(t_pos <= ts[0], rs[0], r_interp)
            r_interp = np.where(t_pos >= ts[-1], rs[-1], r_interp)
            out[pos_mask] = np.exp(-r_interp * t_pos)

        return out.reshape(t_arr.shape)

    def parallel_shift(self, shift_bps: Decimal | float) -> "YieldCurve":
        """Return a new YieldCurve shifted in parallel by shift_bps basis points."""
        shift = to_decimal(shift_bps) / Decimal("10000")
        with decimal_ctx():
            new_zeros = tuple(r + shift for r in self.zero_rates)
        return YieldCurve.from_zero_rates(
            tenors=self.tenors,
            zero_rates=new_zeros,
            method=self.method,
            allow_negative_rates=True,
        )

    def key_rate_shift(
        self,
        key_tenors: Sequence[Decimal],
        target_index: int,
        shift_bps: Decimal | float,
    ) -> "YieldCurve":
        """Apply a triangular tent-function key-rate shift so sum of all KRD tents == parallel shift."""
        shift = to_decimal(shift_bps) / Decimal("10000")
        k_target = key_tenors[target_index]
        k_prev = key_tenors[target_index - 1] if target_index > 0 else None
        k_next = key_tenors[target_index + 1] if target_index < len(key_tenors) - 1 else None

        # Ensure all key tenors exist on the bumped curve for exact tent fidelity
        merged_tenors = sorted(set(self.tenors) | set(key_tenors))
        new_zeros: List[Decimal] = []
        with decimal_ctx():
            for t in merged_tenors:
                base_r = self.zero_rate(t)
                weight = ZERO
                if t == k_target:
                    weight = ONE
                elif k_prev is None and t < k_target:
                    weight = ONE
                elif k_next is None and t > k_target:
                    weight = ONE
                elif k_prev is not None and k_prev < t < k_target:
                    weight = (t - k_prev) / (k_target - k_prev)
                elif k_next is not None and k_target < t < k_next:
                    weight = (k_next - t) / (k_next - k_target)
                new_zeros.append(base_r + weight * shift)

        return YieldCurve.from_zero_rates(
            tenors=merged_tenors,
            zero_rates=new_zeros,
            method=self.method,
            allow_negative_rates=True,
        )

    def verify_par_repricing(self, quotes: Sequence[MarketQuote]) -> Dict[str, Decimal]:
        """Verify that bootstrapped curve reprices all input quotes with near-zero residual."""
        errors: Dict[str, Decimal] = {}
        with decimal_ctx():
            for q in quotes:
                t = q.tenor_years
                if q.instrument_type == "ZERO" or q.frequency.value == 0:
                    if q.frequency.value == 0 or t <= ONE:
                        target_df = ONE / (ONE + q.rate * t)
                    else:
                        f = Decimal(q.frequency.value)
                        target_df = (ONE + q.rate / f) ** (-f * t)
                    err = abs(self.discount_factor(t) - target_df)
                else:
                    f = Decimal(q.frequency.value)
                    dt = ONE / f
                    cpn = q.rate / f
                    pv = ZERO
                    cur = t
                    while cur > Decimal("1e-9"):
                        pv += cpn * self.discount_factor(cur)
                        cur -= dt
                    pv += self.discount_factor(t)
                    err = abs(pv - ONE)
                errors[f"{q.instrument_type}_{t}Y"] = err
        return errors
