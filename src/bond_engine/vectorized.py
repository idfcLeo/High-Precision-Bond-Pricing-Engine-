"""High-throughput SIMD-vectorized NumPy batch pricing & YTM engine with exact parity guard."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bond_engine.curve import YieldCurve
from bond_engine.pricing import (
    _compounding_freq,
    _future_cashflow_vectors,
    price_from_ytm,
    solve_ytm,
)
from bond_engine.schedule import compute_accrued_interest, generate_cashflows
from bond_engine.types import (
    BondSpec,
    InvariantViolationError,
    ValidationError,
)


@dataclass(frozen=True)
class BatchPricingOutput:
    """Contiguous float64 arrays of vectorized pricing and risk outputs."""

    dirty_price: np.ndarray
    clean_price: np.ndarray
    accrued_interest: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    dv01: np.ndarray
    convexity: np.ndarray


class VectorizedBondBatch:
    """Structure-of-Arrays (SoA) compiled bond portfolio for SIMD-accelerated batch valuation.

    Stores cash-flow times and amounts in cache-aligned 2D float64 matrices (N_bonds, max_cf)
    so pricing, risk sensitivities, and Halley YTM root-finding execute without Python loops.
    """

    def __init__(
        self,
        bond_ids: Tuple[str, ...],
        times: np.ndarray,
        amounts: np.ndarray,
        mask: np.ndarray,
        accrued: np.ndarray,
        freqs: np.ndarray,
        face_values: np.ndarray,
        bonds: Optional[Tuple[BondSpec, ...]] = None,
        settlement_date: Optional[date] = None,
    ) -> None:
        self.bond_ids = bond_ids
        self.times = np.ascontiguousarray(times, dtype=np.float64)
        self.amounts = np.ascontiguousarray(amounts, dtype=np.float64)
        self.mask = np.ascontiguousarray(mask, dtype=np.float64)
        self.accrued = np.ascontiguousarray(accrued, dtype=np.float64)
        self.freqs = np.ascontiguousarray(freqs, dtype=np.float64)
        self.face_values = np.ascontiguousarray(face_values, dtype=np.float64)
        self._bonds = bonds
        self._settlement_date = settlement_date

    @property
    def size(self) -> int:
        return int(self.times.shape[0])

    @classmethod
    def compile(
        cls,
        bonds: Sequence[BondSpec],
        settlement_date: date,
        *,
        curve: Optional[YieldCurve] = None,
    ) -> "VectorizedBondBatch":
        """Compile heterogeneous BondSpec instances into a contiguous SoA tensor layout."""
        if not bonds:
            raise ValidationError("Cannot compile an empty bond batch")

        per_bond_t: List[List[float]] = []
        per_bond_a: List[List[float]] = []
        accrued_list: List[float] = []
        freq_list: List[float] = []
        face_list: List[float] = []
        ids: List[str] = []
        max_cf = 0

        for b in bonds:
            cfs = generate_cashflows(b, settlement_date=settlement_date, curve=curve)
            acc, is_ex, active = compute_accrued_interest(b, settlement_date, cfs)
            ts, amts = _future_cashflow_vectors(b, settlement_date, cfs, is_ex, active)
            t_f = [float(x) for x in ts]
            a_f = [float(x) for x in amts]
            max_cf = max(max_cf, len(t_f))
            per_bond_t.append(t_f)
            per_bond_a.append(a_f)
            accrued_list.append(float(acc))
            freq_list.append(float(_compounding_freq(b)))
            face_list.append(float(b.face_value))
            ids.append(b.bond_id)

        n = len(bonds)
        times_mat = np.zeros((n, max_cf), dtype=np.float64)
        amounts_mat = np.zeros((n, max_cf), dtype=np.float64)
        mask_mat = np.zeros((n, max_cf), dtype=np.float64)

        for i in range(n):
            k = len(per_bond_t[i])
            if k > 0:
                times_mat[i, :k] = per_bond_t[i]
                amounts_mat[i, :k] = per_bond_a[i]
                mask_mat[i, :k] = 1.0

        return cls(
            bond_ids=tuple(ids),
            times=times_mat,
            amounts=amounts_mat,
            mask=mask_mat,
            accrued=np.array(accrued_list, dtype=np.float64),
            freqs=np.array(freq_list, dtype=np.float64),
            face_values=np.array(face_list, dtype=np.float64),
            bonds=tuple(bonds),
            settlement_date=settlement_date,
        )

    @classmethod
    def synthetic_homogeneous(
        cls,
        n_bonds: int,
        *,
        seed: int = 42,
        max_periods: int = 20,
    ) -> "VectorizedBondBatch":
        """Generate deterministic synthetic portfolio tensors for high-scale stress benchmarking."""
        if n_bonds <= 0:
            raise ValidationError("n_bonds must be positive")
        rng = np.random.default_rng(seed)
        periods = rng.integers(2, max_periods + 1, size=n_bonds)
        coupons = rng.uniform(0.02, 0.12, size=n_bonds)
        stubs = rng.uniform(0.05, 0.50, size=n_bonds)

        col_idx = np.arange(max_periods, dtype=np.float64)[None, :]  # (1, M)
        mask = (col_idx < periods[:, None]).astype(np.float64)
        times = (stubs[:, None] + col_idx * 0.5) * mask

        # Semi-annual coupon = 100 * coupon / 2, plus 100 face at final cash flow
        amounts = (50.0 * coupons[:, None]) * mask
        last_idx = periods - 1
        amounts[np.arange(n_bonds), last_idx] += 100.0

        accrued = 50.0 * coupons * (0.5 - stubs) / 0.5
        freqs = np.full(n_bonds, 2.0, dtype=np.float64)
        faces = np.full(n_bonds, 100.0, dtype=np.float64)
        ids = tuple(f"SYN_{i:06d}" for i in range(n_bonds))

        return cls(
            bond_ids=ids,
            times=times,
            amounts=amounts,
            mask=mask,
            accrued=accrued,
            freqs=freqs,
            face_values=faces,
        )

    def price_batch(self, yields: np.ndarray | float) -> BatchPricingOutput:
        """Vectorized pricing & exact analytical risk across all N bonds in a single pass."""
        y = np.broadcast_to(np.asarray(yields, dtype=np.float64), (self.size,))
        if not np.all(np.isfinite(y)):
            raise ValidationError("yields array contains non-finite values")

        base = 1.0 + y / self.freqs
        if np.any(base <= 0.0):
            raise ValidationError("yields violate domain boundary (1 + y/m <= 0)")

        ln_base = np.log(base)[:, None]  # (N, 1)
        freq_col = self.freqs[:, None]
        inv_base = 1.0 / base
        inv_base2 = inv_base * inv_base

        # DF = exp(-m * t * ln(1 + y/m))
        df = np.exp(-freq_col * self.times * ln_base) * self.mask
        pv = self.amounts * df

        dirty = np.sum(pv, axis=1)
        clean = dirty - self.accrued

        # Exact derivatives: dP/dy and d2P/dy2
        t_pv = self.times * pv
        dp = -np.sum(t_pv, axis=1) * inv_base
        d2p = np.sum(t_pv * (self.times + 1.0 / freq_col), axis=1) * inv_base2

        mod_dur = -dp / dirty
        mac_dur = mod_dur * base
        dv01 = -dp * 1e-4
        convexity = d2p / dirty

        return BatchPricingOutput(
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=self.accrued.copy(),
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            dv01=dv01,
            convexity=convexity,
        )

    def ytm_batch(
        self,
        *,
        clean_prices: Optional[np.ndarray] = None,
        dirty_prices: Optional[np.ndarray] = None,
        tol: float = 1e-12,
        max_iter: int = 30,
    ) -> np.ndarray:
        """Vectorized safeguarded Halley's method YTM solver across N bonds simultaneously."""
        if (clean_prices is None) == (dirty_prices is None):
            raise ValidationError("Provide exactly one of clean_prices or dirty_prices")

        if clean_prices is not None:
            target = np.asarray(clean_prices, dtype=np.float64) + self.accrued
        else:
            target = np.asarray(dirty_prices, dtype=np.float64)

        if target.shape != (self.size,):
            raise ValidationError(f"Expected price vector of shape ({self.size},), got {target.shape}")
        if not np.all(np.isfinite(target)) or np.any(target <= 0.0):
            raise ValidationError("All target dirty prices must be finite and strictly positive")

        freq_col = self.freqs[:, None]
        inv_freq_col = 1.0 / freq_col

        # Guaranteed safe bracket per bond
        lo = np.maximum(-self.freqs + 1e-4, -0.95)
        hi = np.full(self.size, 5.0, dtype=np.float64)

        # Initial guess from duration-weighted simple yield
        total_cf = np.sum(self.amounts, axis=1)
        avg_t = np.maximum(np.sum(self.times * self.amounts, axis=1) / total_cf, 0.05)
        y = np.clip((total_cf / target - 1.0) / avg_t, lo + 1e-3, hi - 1e-3)

        active = np.ones(self.size, dtype=bool)
        for _ in range(max_iter):
            if not np.any(active):
                break

            idx = np.flatnonzero(active)
            y_a = y[idx]
            f_a = self.freqs[idx]
            f_a_col = f_a[:, None]
            t_a = self.times[idx]
            amt_a = self.amounts[idx]
            msk_a = self.mask[idx]

            base = 1.0 + y_a / f_a
            ln_base = np.log(base)[:, None]
            inv_base = 1.0 / base
            inv_base2 = inv_base * inv_base

            df = np.exp(-f_a_col * t_a * ln_base) * msk_a
            pv = amt_a * df
            p = np.sum(pv, axis=1)
            diff = p - target[idx]

            converged = np.abs(diff) <= tol
            active[idx[converged]] = False

            rem = ~converged
            if not np.any(rem):
                break

            r_idx = idx[rem]
            diff_r = diff[rem]
            lo_r = np.where(diff_r > 0.0, y[r_idx], lo[r_idx])
            hi_r = np.where(diff_r <= 0.0, y[r_idx], hi[r_idx])
            lo[r_idx] = lo_r
            hi[r_idx] = hi_r

            t_pv = t_a[rem] * pv[rem]
            dp = -np.sum(t_pv, axis=1) * inv_base[rem]
            d2p = np.sum(t_pv * (t_a[rem] + inv_freq_col[r_idx]), axis=1) * inv_base2[rem]

            denom = 2.0 * dp * dp - diff_r * d2p
            safe_halley = (np.abs(denom) > 1e-30) & (np.abs(dp) > 1e-30)
            step = np.where(safe_halley, (2.0 * diff_r * dp) / np.where(safe_halley, denom, 1.0), 0.0)
            y_cand = y[r_idx] - step
            in_bracket = safe_halley & (y_cand > lo_r) & (y_cand < hi_r)
            y[r_idx] = np.where(in_bracket, y_cand, 0.5 * (lo_r + hi_r))

        return y

    def curve_price_batch(
        self,
        curve: YieldCurve,
        z_spreads_bps: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized discounting of N bonds against a YieldCurve -> (dirty_prices, clean_prices)."""
        dfs = curve.discount_factors_vectorized(self.times) * self.mask
        if z_spreads_bps is not None:
            z = np.asarray(z_spreads_bps, dtype=np.float64)[:, None] * 1e-4
            dfs = dfs * np.exp(-z * self.times)
        dirty = np.sum(self.amounts * dfs, axis=1)
        clean = dirty - self.accrued
        return dirty, clean

    def verify_parity_against_reference(
        self,
        yields: np.ndarray,
        *,
        sample_indices: Optional[Sequence[int]] = None,
        max_price_abs_err: float = 1e-9,
        max_ytm_abs_err: float = 1e-10,
    ) -> Dict[str, float]:
        """Audit vectorized kernel outputs against exact Decimal128 reference kernel."""
        if self._bonds is None or self._settlement_date is None:
            raise ValidationError("Parity verification requires a batch compiled from BondSpec objects")

        vec_out = self.price_batch(yields)
        solved_ytms = self.ytm_batch(dirty_prices=vec_out.dirty_price)

        indices = list(sample_indices) if sample_indices is not None else list(range(self.size))
        max_p_err = 0.0
        max_d_err = 0.0
        max_y_err = 0.0

        for idx in indices:
            ref = price_from_ytm(self._bonds[idx], self._settlement_date, float(yields[idx]))
            p_err = abs(float(ref.clean_price) - float(vec_out.clean_price[idx]))
            d_err = abs(float(ref.risk.modified_duration) - float(vec_out.modified_duration[idx]))
            y_err = abs(float(yields[idx]) - float(solved_ytms[idx]))

            max_p_err = max(max_p_err, p_err)
            max_d_err = max(max_d_err, d_err)
            max_y_err = max(max_y_err, y_err)

        if max_p_err > max_price_abs_err:
            raise InvariantViolationError(
                f"Vectorized price parity violated: max_abs_err={max_p_err:.3e} > {max_price_abs_err:.3e}"
            )
        if max_y_err > max_ytm_abs_err:
            raise InvariantViolationError(
                f"Vectorized YTM round-trip parity violated: max_abs_err={max_y_err:.3e} > {max_ytm_abs_err:.3e}"
            )

        return {
            "checked_bonds": float(len(indices)),
            "max_clean_price_abs_err": max_p_err,
            "max_mod_duration_abs_err": max_d_err,
            "max_ytm_roundtrip_abs_err": max_y_err,
        }
