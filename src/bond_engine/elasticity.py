"""Price elasticity of demand, institutional book-building auctions, and block-trade liquidity impact."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bond_engine.pricing import price_from_ytm, solve_ytm
from bond_engine.types import (
    BPS_SCALE,
    BondSpec,
    HUNDRED,
    ONE,
    ValidationError,
    ZERO,
    decimal_ctx,
    to_decimal,
)


class AuctionMechanism(str, Enum):
    UNIFORM_PRICE = "UNIFORM_PRICE"  # Dutch / Single clearing price
    DISCRIMINATORY = "DISCRIMINATORY"  # Multiple-price / Pay-as-bid


class TradeSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderBookBid(BaseModel):
    """Single institutional bid in a primary bond issuance or secondary RFQ order book."""

    model_config = ConfigDict(frozen=True)

    bid_id: str = Field(..., min_length=1, max_length=64)
    investor_id: str = Field(..., min_length=1, max_length=64)
    limit_clean_price: Decimal  # Maximum clean price per 100 face investor will pay
    quantity: Decimal  # Face-value notional demanded

    @field_validator("limit_clean_price", "quantity", mode="before")
    @classmethod
    def _coerce(cls, v: object) -> Decimal:
        return to_decimal(v)  # type: ignore[arg-type]

    @model_validator(mode="after")
    def _validate(self) -> "OrderBookBid":
        if self.limit_clean_price <= ZERO:
            raise ValueError("limit_clean_price must be strictly positive")
        if self.quantity <= ZERO:
            raise ValueError("quantity must be strictly positive")
        return self


@dataclass(frozen=True)
class BidAllocation:
    """Deterministic clearing allocation for a single investor bid."""

    bid_id: str
    investor_id: str
    limit_clean_price: Decimal
    requested_quantity: Decimal
    filled_quantity: Decimal
    execution_clean_price: Decimal


@dataclass(frozen=True)
class AuctionClearingResult:
    """Complete primary issuance / order-book clearing outcome with elasticity diagnostics."""

    bond_id: str
    mechanism: AuctionMechanism
    target_quantity: Decimal
    total_bid_quantity: Decimal
    filled_quantity: Decimal
    oversubscription_ratio: Decimal
    clearing_clean_price: Decimal
    weighted_avg_clean_price: Decimal
    clearing_ytm: Decimal
    weighted_avg_ytm: Decimal
    tail_bps: Decimal  # Clearing yield minus weighted-average yield (in bps)
    local_price_elasticity: Decimal  # Arc price elasticity of demand around clearing price (<= 0)
    local_yield_elasticity: Decimal  # Yield elasticity of demand (>= 0)
    issuer_proceeds: Decimal
    allocations: Tuple[BidAllocation, ...]


@dataclass(frozen=True)
class BlockExecutionResult:
    """Liquidity- and elasticity-adjusted pricing for an institutional block order."""

    bond_id: str
    side: TradeSide
    trade_quantity: Decimal
    market_depth: Decimal
    base_clean_price: Decimal
    base_ytm: Decimal
    marginal_clean_price: Decimal
    avg_execution_clean_price: Decimal
    avg_execution_ytm: Decimal
    price_impact_pct: Decimal
    yield_impact_bps: Decimal
    slippage_cost: Decimal
    point_price_elasticity: Decimal


@dataclass(frozen=True)
class IsoelasticDemandCurve:
    """Constant-elasticity bond demand curve: Q(P) = base_quantity * (P / base_price)^elasticity.

    Law of Demand invariant: elasticity < 0 => dQ/dP < 0 everywhere for P > 0.
    """

    base_price: Decimal
    base_quantity: Decimal
    elasticity: Decimal  # Strictly negative (e.g., -12.5 for liquid IG corporate bond)

    def __post_init__(self) -> None:
        if self.base_price <= ZERO:
            raise ValidationError("base_price must be strictly positive")
        if self.base_quantity <= ZERO:
            raise ValidationError("base_quantity must be strictly positive")
        if self.elasticity >= ZERO:
            raise ValidationError(
                f"Law of Demand violated: price elasticity must be strictly negative (got {self.elasticity})"
            )

    def quantity_at_price(self, price: Decimal | float) -> Decimal:
        p = to_decimal(price)
        if p <= ZERO:
            raise ValidationError("price must be strictly positive")
        with decimal_ctx():
            ratio = p / self.base_price
            return self.base_quantity * (self.elasticity * ratio.ln()).exp()

    def price_for_quantity(self, quantity: Decimal | float) -> Decimal:
        q = to_decimal(quantity)
        if q <= ZERO:
            raise ValidationError("quantity must be strictly positive")
        with decimal_ctx():
            ratio = q / self.base_quantity
            return self.base_price * ((ONE / self.elasticity) * ratio.ln()).exp()

    def point_price_elasticity(self, price: Decimal | float) -> Decimal:
        p = to_decimal(price)
        if p <= ZERO:
            raise ValidationError("price must be strictly positive")
        return self.elasticity


@dataclass(frozen=True)
class LogitInstitutionalDemandCurve:
    """S-shaped institutional spread-sensitive demand curve: Q(P) = Q_max / (1 + exp(beta*(P - P_mid))).

    Models realistic primary-market book-building where demand saturates at deep discounts
    and collapses sharply when issue price exceeds fair value.
    """

    max_quantity: Decimal
    midpoint_price: Decimal
    price_sensitivity: Decimal  # beta > 0 (units: 1 / price point)

    def __post_init__(self) -> None:
        if self.max_quantity <= ZERO:
            raise ValidationError("max_quantity must be strictly positive")
        if self.midpoint_price <= ZERO:
            raise ValidationError("midpoint_price must be strictly positive")
        if self.price_sensitivity <= ZERO:
            raise ValidationError("price_sensitivity (beta) must be strictly positive")

    def quantity_at_price(self, price: Decimal | float) -> Decimal:
        p = to_decimal(price)
        if p <= ZERO:
            raise ValidationError("price must be strictly positive")
        with decimal_ctx():
            z = self.price_sensitivity * (p - self.midpoint_price)
            # Numerically stable sigmoid
            if z > Decimal("60"):
                return self.max_quantity * (-z).exp()
            if z < Decimal("-60"):
                return self.max_quantity
            return self.max_quantity / (ONE + z.exp())

    def price_for_quantity(self, quantity: Decimal | float) -> Decimal:
        q = to_decimal(quantity)
        if not (ZERO < q < self.max_quantity):
            raise ValidationError(
                f"quantity {q} must lie strictly inside (0, max_quantity={self.max_quantity})"
            )
        with decimal_ctx():
            odds = (self.max_quantity / q) - ONE
            return self.midpoint_price + odds.ln() / self.price_sensitivity

    def point_price_elasticity(self, price: Decimal | float) -> Decimal:
        """Exact closed-form elasticity: E_d(P) = -beta * P * (1 - Q(P) / Q_max) <= 0."""
        p = to_decimal(price)
        if p <= ZERO:
            raise ValidationError("price must be strictly positive")
        with decimal_ctx():
            q = self.quantity_at_price(p)
            share = q / self.max_quantity
            return -self.price_sensitivity * p * (ONE - share)

    def point_yield_elasticity(
        self,
        bond: BondSpec,
        settlement_date: date,
        ytm: Decimal | float,
    ) -> Decimal:
        """Exact coupled identity: E_y = (dQ/Q)/(dy/y) = -E_d(P) * y * ModDuration * (Dirty/Clean).

        Note: dP_clean/dy = dP_dirty/dy = -ModDuration * P_dirty, so:
        E_y = E_d * (y / P_clean) * (-ModDuration * P_dirty) >= 0 (higher yield attracts more demand).
        """
        res = price_from_ytm(bond, settlement_date, ytm)
        with decimal_ctx():
            ed = self.point_price_elasticity(res.clean_price)
            return -ed * res.ytm * res.risk.modified_duration * (res.dirty_price / res.clean_price)


def compute_arc_elasticity(
    p1: Decimal,
    q1: Decimal,
    p2: Decimal,
    q2: Decimal,
) -> Decimal:
    """Midpoint arc price elasticity of demand: ((q2 - q1)/q_avg) / ((p2 - p1)/p_avg)."""
    with decimal_ctx():
        if p1 == p2 or (q1 + q2) == ZERO or (p1 + p2) == ZERO:
            return ZERO
        dq_rel = (q2 - q1) / ((q1 + q2) / Decimal(2))
        dp_rel = (p2 - p1) / ((p1 + p2) / Decimal(2))
        return dq_rel / dp_rel


def clear_primary_auction(
    bond: BondSpec,
    settlement_date: date,
    bids: Sequence[OrderBookBid],
    target_quantity: Decimal | float | str,
    mechanism: AuctionMechanism = AuctionMechanism.UNIFORM_PRICE,
) -> AuctionClearingResult:
    """Deterministically clear an institutional primary bond auction with exact pro-rata tie-breaking.

    Guarantees:
    - Conservation of supply: sum(filled_i) == min(target_quantity, sum(bid_i))
    - Price priority: no bid strictly above clearing price is left unfilled;
      no bid strictly below clearing price is filled.
    - Non-positive local price elasticity (Law of Demand).
    """
    target_q = to_decimal(target_quantity)
    if target_q <= ZERO:
        raise ValidationError("target_quantity must be strictly positive")
    if not bids:
        raise ValidationError("Cannot clear auction with zero bids")

    # Deterministic price-descending, bid_id-ascending sort
    ordered = sorted(bids, key=lambda b: (-b.limit_clean_price, b.bid_id))

    with decimal_ctx():
        total_bid_q = sum((b.quantity for b in ordered), ZERO)
        oversub = total_bid_q / target_q

        # Group bids by exact limit_clean_price level for pro-rata marginal clearing
        levels: List[Tuple[Decimal, List[OrderBookBid], Decimal]] = []
        for b in ordered:
            if levels and levels[-1][0] == b.limit_clean_price:
                levels[-1][1].append(b)
                levels[-1] = (levels[-1][0], levels[-1][1], levels[-1][2] + b.quantity)
            else:
                levels.append((b.limit_clean_price, [b], b.quantity))

        remaining = target_q
        clearing_price = levels[-1][0]
        clearing_level_idx = len(levels) - 1
        allocations: List[BidAllocation] = []

        # First pass: determine exact filled quantities and clearing price
        filled_by_level: List[Tuple[Decimal, List[Tuple[OrderBookBid, Decimal]]]] = []
        for idx, (lvl_price, lvl_bids, lvl_qty) in enumerate(levels):
            if remaining <= ZERO:
                filled_by_level.append((lvl_price, [(b, ZERO) for b in lvl_bids]))
                continue

            clearing_price = lvl_price
            clearing_level_idx = idx
            if lvl_qty <= remaining:
                filled_by_level.append((lvl_price, [(b, b.quantity) for b in lvl_bids]))
                remaining -= lvl_qty
            else:
                # Exact pro-rata allocation at marginal clearing level
                pro_rata = remaining / lvl_qty
                lvl_allocs: List[Tuple[OrderBookBid, Decimal]] = []
                allocated_here = ZERO
                for b_idx, b in enumerate(lvl_bids):
                    if b_idx == len(lvl_bids) - 1:
                        # Last marginal bidder absorbs sub-epsilon residual to enforce exact conservation
                        fill = remaining - allocated_here
                    else:
                        fill = b.quantity * pro_rata
                        allocated_here += fill
                    lvl_allocs.append((b, fill))
                filled_by_level.append((lvl_price, lvl_allocs))
                remaining = ZERO

        # Second pass: assign execution prices according to auction mechanism
        total_filled = ZERO
        weighted_price_num = ZERO
        for lvl_price, lvl_allocs in filled_by_level:
            for b, fill in lvl_allocs:
                exec_price = (
                    clearing_price if mechanism == AuctionMechanism.UNIFORM_PRICE else b.limit_clean_price
                )
                if fill > ZERO:
                    total_filled += fill
                    weighted_price_num += fill * exec_price
                allocations.append(
                    BidAllocation(
                        bid_id=b.bid_id,
                        investor_id=b.investor_id,
                        limit_clean_price=b.limit_clean_price,
                        requested_quantity=b.quantity,
                        filled_quantity=fill,
                        execution_clean_price=exec_price,
                    )
                )

        weighted_avg_price = weighted_price_num / total_filled

        # Couple directly with exact bond pricer to map clearing & avg prices -> exact YTMs
        clear_res = solve_ytm(bond, settlement_date, clean_price=clearing_price)
        avg_res = solve_ytm(bond, settlement_date, clean_price=weighted_avg_price)
        tail_bps = (clear_res.ytm - avg_res.ytm) * BPS_SCALE

        # Cumulative demand curve Q(P) across distinct price levels for local arc elasticity
        cum_q_by_level: List[Tuple[Decimal, Decimal]] = []
        running = ZERO
        for lvl_price, _, lvl_qty in levels:
            running += lvl_qty
            cum_q_by_level.append((lvl_price, running))

        if len(cum_q_by_level) >= 2:
            if clearing_level_idx > 0:
                p_hi, q_hi = cum_q_by_level[clearing_level_idx - 1]
                p_lo, q_lo = cum_q_by_level[clearing_level_idx]
            else:
                p_hi, q_hi = cum_q_by_level[0]
                p_lo, q_lo = cum_q_by_level[1]
            local_ed = compute_arc_elasticity(p_lo, q_lo, p_hi, q_hi)
        else:
            local_ed = ZERO

        local_ey = (
            -local_ed
            * clear_res.ytm
            * clear_res.risk.modified_duration
            * (clear_res.dirty_price / clear_res.clean_price)
        )

        # Total dirty proceeds received by issuer (clean price + accrued per 100 face)
        issuer_proceeds = total_filled * (weighted_avg_price + avg_res.accrued_interest) / HUNDRED

        return AuctionClearingResult(
            bond_id=bond.bond_id,
            mechanism=mechanism,
            target_quantity=target_q,
            total_bid_quantity=total_bid_q,
            filled_quantity=total_filled,
            oversubscription_ratio=oversub,
            clearing_clean_price=clearing_price,
            weighted_avg_clean_price=weighted_avg_price,
            clearing_ytm=clear_res.ytm,
            weighted_avg_ytm=avg_res.ytm,
            tail_bps=tail_bps,
            local_price_elasticity=local_ed,
            local_yield_elasticity=local_ey,
            issuer_proceeds=issuer_proceeds,
            allocations=tuple(allocations),
        )


def clear_auction_fast_vectorized(
    limit_prices: np.ndarray,
    quantities: np.ndarray,
    target_quantity: float,
) -> Dict[str, float]:
    """High-throughput vectorized clearing engine for large institutional bid books (50k+ bids)."""
    prices = np.asarray(limit_prices, dtype=np.float64)
    qtys = np.asarray(quantities, dtype=np.float64)
    if prices.shape != qtys.shape or prices.ndim != 1 or prices.size == 0:
        raise ValidationError("limit_prices and quantities must be matching non-empty 1D arrays")
    if target_quantity <= 0.0:
        raise ValidationError("target_quantity must be strictly positive")

    order = np.argsort(-prices, kind="mergesort")  # Deterministic stable descending sort
    p_sorted = prices[order]
    q_sorted = qtys[order]
    cum_q = np.cumsum(q_sorted)
    total_q = float(cum_q[-1])

    if total_q <= target_quantity:
        clearing_price = float(p_sorted[-1])
        filled = total_q
        w_avg = float(np.dot(p_sorted, q_sorted) / total_q)
        idx = prices.size - 1
    else:
        idx = int(np.searchsorted(cum_q, target_quantity, side="left"))
        clearing_price = float(p_sorted[idx])
        filled = target_quantity
        prev_q = float(cum_q[idx - 1]) if idx > 0 else 0.0
        marginal_q = target_quantity - prev_q
        disc_num = float(np.dot(p_sorted[:idx], q_sorted[:idx])) + clearing_price * marginal_q
        w_avg = disc_num / target_quantity

    # Estimate local arc elasticity around the clearing index using distinct prices
    left_idx = max(0, idx - max(1, prices.size // 20))
    right_idx = min(prices.size - 1, idx + max(1, prices.size // 20))
    p1, q1 = float(p_sorted[left_idx]), float(cum_q[left_idx])
    p2, q2 = float(p_sorted[right_idx]), float(cum_q[right_idx])
    if abs(p2 - p1) > 1e-12 and (q1 + q2) > 0.0:
        local_ed = ((q2 - q1) / (0.5 * (q1 + q2))) / ((p2 - p1) / (0.5 * (p1 + p2)))
    else:
        local_ed = 0.0

    return {
        "clearing_price": clearing_price,
        "discriminatory_avg_price": w_avg,
        "filled_quantity": filled,
        "total_bid_quantity": total_q,
        "oversubscription_ratio": total_q / target_quantity,
        "local_price_elasticity": local_ed,
    }


def compute_block_execution_price(
    bond: BondSpec,
    settlement_date: date,
    base_ytm: Decimal | float | str,
    *,
    market_depth: Decimal | float | str,
    trade_quantity: Decimal | float | str,
    side: TradeSide,
    elasticity: Decimal | float | str,
) -> BlockExecutionResult:
    """Compute exact integral liquidity-adjusted execution price for an institutional block trade.

    Models an isoelastic liquidity curve with local price elasticity E_d < 0:
      - BUY block of size dQ absorbs supply -> price rises: P(q) = P0 * (1 + q / Q_depth)^(1 / |E_d|)
      - SELL block of size dQ consumes demand -> price falls: P(q) = P0 * (1 + q / Q_depth)^(-1 / |E_d|)

    Closed-form average execution price integrates P(q) from q=0 to dQ exactly:
      P_avg = (1 / dQ) * integral_0^dQ P(q) dq.
    Invariant: slippage_cost >= 0 strictly for both BUY and SELL; approaches 0 as dQ -> 0 or |E_d| -> inf.
    """
    q_depth = to_decimal(market_depth)
    d_q = to_decimal(trade_quantity)
    ed = to_decimal(elasticity)
    if q_depth <= ZERO:
        raise ValidationError("market_depth must be strictly positive")
    if d_q <= ZERO:
        raise ValidationError("trade_quantity must be strictly positive")
    if ed >= ZERO:
        raise ValidationError("elasticity must be strictly negative (Law of Demand)")

    base_res = price_from_ytm(bond, settlement_date, base_ytm)
    p0 = base_res.clean_price

    with decimal_ctx():
        abs_ed = abs(ed)
        # Exponent alpha: +1/|E_d| for BUY (adverse price increase), -1/|E_d| for SELL (adverse price drop)
        alpha = (ONE / abs_ed) if side == TradeSide.BUY else -(ONE / abs_ed)
        u = d_q / q_depth
        one_plus_u = ONE + u

        marginal_p = p0 * (alpha * one_plus_u.ln()).exp()

        # Exact closed-form integral of (1 + q/Q_depth)^alpha over [0, dQ] divided by dQ
        exp_plus_1 = alpha + ONE
        if abs(exp_plus_1) < Decimal("1e-12"):
            # Limiting case alpha == -1 (unit elastic sell): integral is ln(1 + u) / u
            avg_mult = one_plus_u.ln() / u
        else:
            avg_mult = ((exp_plus_1 * one_plus_u.ln()).exp() - ONE) / (exp_plus_1 * u)

        avg_p = p0 * avg_mult
        exec_res = solve_ytm(bond, settlement_date, clean_price=avg_p)

        price_impact_pct = ((avg_p - p0) / p0) * HUNDRED
        yield_impact_bps = (exec_res.ytm - base_res.ytm) * BPS_SCALE

        # Non-negative economic slippage cost (per face value traded)
        if side == TradeSide.BUY:
            slippage_per_100 = avg_p - p0
        else:
            slippage_per_100 = p0 - avg_p
        slippage_cost = slippage_per_100 * (d_q / HUNDRED)

        return BlockExecutionResult(
            bond_id=bond.bond_id,
            side=side,
            trade_quantity=d_q,
            market_depth=q_depth,
            base_clean_price=p0,
            base_ytm=base_res.ytm,
            marginal_clean_price=marginal_p,
            avg_execution_clean_price=avg_p,
            avg_execution_ytm=exec_res.ytm,
            price_impact_pct=price_impact_pct,
            yield_impact_bps=yield_impact_bps,
            slippage_cost=slippage_cost,
            point_price_elasticity=ed,
        )
