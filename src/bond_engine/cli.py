"""One-command CLI runner for end-to-end evaluation, invariant proofs, benchmarks, and dashboard."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from bond_engine.curve import YieldCurve
from bond_engine.elasticity import (
    AuctionMechanism,
    LogitInstitutionalDemandCurve,
    OrderBookBid,
    TradeSide,
    clear_auction_fast_vectorized,
    clear_primary_auction,
    compute_block_execution_price,
)
from bond_engine.pricing import price_from_curve, price_from_ytm
from bond_engine.report import write_evaluation_artifacts
from bond_engine.types import (
    AmortizationStep,
    BondSpec,
    BusinessDayConvention,
    CalendarName,
    DayCountConvention,
    Frequency,
    InterpolationMethod,
    MarketQuote,
    OptionScheduleEntry,
    StepUpCoupon,
    StubConvention,
)
from bond_engine.vectorized import VectorizedBondBatch

console = Console()


def build_sample_market_quotes() -> List[MarketQuote]:
    """Realistic INR Sovereign / G-Sec benchmark par curve (FIMMDA-style tenors)."""
    return [
        MarketQuote(tenor_years="0.25", rate="0.0645", instrument_type="ZERO", frequency=Frequency.ZERO),
        MarketQuote(tenor_years="0.50", rate="0.0658", instrument_type="ZERO", frequency=Frequency.ZERO),
        MarketQuote(tenor_years="1.0", rate="0.0672", instrument_type="ZERO", frequency=Frequency.ZERO),
        MarketQuote(tenor_years="2.0", rate="0.0684", instrument_type="PAR_BOND", frequency=Frequency.SEMI_ANNUAL),
        MarketQuote(tenor_years="3.0", rate="0.0695", instrument_type="PAR_BOND", frequency=Frequency.SEMI_ANNUAL),
        MarketQuote(tenor_years="5.0", rate="0.0710", instrument_type="PAR_BOND", frequency=Frequency.SEMI_ANNUAL),
        MarketQuote(tenor_years="7.0", rate="0.0718", instrument_type="PAR_BOND", frequency=Frequency.SEMI_ANNUAL),
        MarketQuote(tenor_years="10.0", rate="0.0725", instrument_type="PAR_BOND", frequency=Frequency.SEMI_ANNUAL),
        MarketQuote(tenor_years="15.0", rate="0.0738", instrument_type="PAR_BOND", frequency=Frequency.SEMI_ANNUAL),
        MarketQuote(tenor_years="30.0", rate="0.0748", instrument_type="PAR_BOND", frequency=Frequency.SEMI_ANNUAL),
    ]


def build_sample_portfolio() -> List[Tuple[str, BondSpec, Decimal]]:
    """Diverse fixed-income instruments exercising all term-sheet & day-count conventions."""
    return [
        (
            "10Y Sovereign Benchmark (30E/360)",
            BondSpec(
                bond_id="IN002026GSEC10",
                issue_date=date(2025, 1, 15),
                maturity_date=date(2035, 1, 15),
                face_value="1000",
                coupon_rate="0.0725",
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.THIRTY_E_360,
                calendar=CalendarName.IN_MUMBAI,
            ),
            Decimal("0"),
        ),
        (
            "AAA Corporate Step-Up (ACT/ACT ICMA)",
            BondSpec(
                bond_id="YUBI-CORP-STEPUP",
                issue_date=date(2025, 3, 20),
                maturity_date=date(2032, 6, 15),
                face_value="100000",
                coupon_rate="0.0780",
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.ACT_ACT_ICMA,
                calendar=CalendarName.IN_MUMBAI,
                stub_convention=StubConvention.SHORT_FRONT,
                step_up_schedule=(
                    StepUpCoupon(effective_date=date(2028, 6, 15), coupon_rate="0.0840"),
                    StepUpCoupon(effective_date=date(2030, 6, 15), coupon_rate="0.0900"),
                ),
            ),
            Decimal("85"),
        ),
        (
            "Amortizing Infra NCD (ACT/365F)",
            BondSpec(
                bond_id="INFRA-AMORT-2031",
                issue_date=date(2025, 4, 1),
                maturity_date=date(2031, 4, 1),
                face_value="100000",
                coupon_rate="0.0865",
                frequency=Frequency.QUARTERLY,
                day_count=DayCountConvention.ACT_365F,
                calendar=CalendarName.IN_MUMBAI,
                amortization_schedule=(
                    AmortizationStep(redemption_date=date(2028, 4, 1), principal_fraction="0.25"),
                    AmortizationStep(redemption_date=date(2029, 4, 1), principal_fraction="0.25"),
                    AmortizationStep(redemption_date=date(2030, 4, 1), principal_fraction="0.25"),
                ),
            ),
            Decimal("110"),
        ),
        (
            "Callable Corporate (BDT Lattice OAS)",
            BondSpec(
                bond_id="CORP-CALL-2033",
                issue_date=date(2025, 6, 1),
                maturity_date=date(2033, 6, 1),
                face_value="1000",
                coupon_rate="0.0875",
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.THIRTY_360_US,
                calendar=CalendarName.US_GOV,
                call_schedule=(
                    OptionScheduleEntry(exercise_date=date(2029, 6, 1), strike_clean_price="102.0"),
                    OptionScheduleEntry(exercise_date=date(2031, 6, 1), strike_clean_price="100.5"),
                ),
            ),
            Decimal("95"),
        ),
        (
            "Capped/Floored FRN (ACT/360)",
            BondSpec(
                bond_id="FRN-MIBOR-2030",
                issue_date=date(2025, 7, 1),
                maturity_date=date(2030, 7, 1),
                face_value="10000",
                coupon_rate="0.0700",
                frequency=Frequency.QUARTERLY,
                day_count=DayCountConvention.ACT_360,
                calendar=CalendarName.IN_MUMBAI,
                accrual_adjustment=BusinessDayConvention.MODIFIED_FOLLOWING,
                is_floating=True,
                quoted_margin="0.0125",
                floor_rate="0.0650",
                cap_rate="0.0950",
            ),
            Decimal("45"),
        ),
        (
            "Zero-Coupon STRIPS (ACT/ACT ISDA)",
            BondSpec(
                bond_id="GSEC-STRIP-2036",
                issue_date=date(2026, 1, 1),
                maturity_date=date(2036, 1, 1),
                face_value="1000",
                coupon_rate="0",
                frequency=Frequency.ZERO,
                day_count=DayCountConvention.ACT_ACT_ISDA,
                calendar=CalendarName.NONE,
            ),
            Decimal("15"),
        ),
        (
            "Ex-Dividend Gilt (7-Day Window)",
            BondSpec(
                bond_id="UK-GILT-EXDIV",
                issue_date=date(2024, 6, 15),
                maturity_date=date(2031, 6, 15),
                face_value="1000",
                coupon_rate="0.0600",
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.ACT_ACT_ICMA,
                calendar=CalendarName.TARGET,
                ex_dividend_days=7,
            ),
            Decimal("20"),
        ),
    ]


def run_benchmarks(batch_size: int = 100_000) -> Dict[str, Any]:
    """Run deterministic performance, latency percentile, and throughput benchmarks."""
    quotes = build_sample_market_quotes()
    settlement = date(2026, 6, 10)  # Inside ex-dividend window for 2026-06-15 coupon

    # 1. Curve bootstrap benchmark
    t0 = time.perf_counter()
    for _ in range(50):
        curve = YieldCurve.bootstrap(quotes, method=InterpolationMethod.LOG_LINEAR_DF)
    bootstrap_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    # 2. Single-bond exact Decimal128 pricing latency distribution
    sample_bond = build_sample_portfolio()[0][1]
    single_times_us: List[float] = []
    for i in range(400):
        y = Decimal("0.0650") + Decimal(i) * Decimal("0.0001")
        s = time.perf_counter()
        price_from_ytm(sample_bond, settlement, y)
        single_times_us.append((time.perf_counter() - s) * 1e6)

    arr_us = np.array(single_times_us, dtype=np.float64)

    # 3. High-throughput vectorized batch pricing & YTM solving (N = 100,000 bonds)
    batch = VectorizedBondBatch.synthetic_homogeneous(batch_size, seed=2026, max_periods=20)
    rng = np.random.default_rng(2026)
    yields = rng.uniform(0.03, 0.12, size=batch_size)

    # Warm-up pass
    _ = batch.price_batch(yields)

    t0 = time.perf_counter()
    out = batch.price_batch(yields)
    batch_price_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    solved_y = batch.ytm_batch(dirty_prices=out.dirty_price)
    batch_ytm_s = time.perf_counter() - t0
    max_ytm_err = float(np.max(np.abs(solved_y - yields)))

    t0 = time.perf_counter()
    _, _ = batch.curve_price_batch(curve)
    batch_curve_s = time.perf_counter() - t0

    # 4. Large institutional auction book clearing benchmark (50,000 bids)
    n_bids = 50_000
    bid_prices = rng.normal(loc=99.85, scale=0.65, size=n_bids).clip(92.0, 105.0)
    bid_qtys = rng.lognormal(mean=2.0, sigma=0.8, size=n_bids)
    t0 = time.perf_counter()
    auc_fast = clear_auction_fast_vectorized(bid_prices, bid_qtys, target_quantity=float(np.sum(bid_qtys) * 0.45))
    auction_50k_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "batch_size": batch_size,
        "curve_bootstrap_ms": round(bootstrap_ms, 4),
        "single_bond_p50_us": round(float(np.percentile(arr_us, 50)), 2),
        "single_bond_p95_us": round(float(np.percentile(arr_us, 95)), 2),
        "single_bond_p99_us": round(float(np.percentile(arr_us, 99)), 2),
        "batch_price_ms": round(batch_price_s * 1000.0, 3),
        "batch_price_bonds_per_sec": round(batch_size / batch_price_s, 1),
        "batch_ytm_ms": round(batch_ytm_s * 1000.0, 3),
        "batch_ytm_bonds_per_sec": round(batch_size / batch_ytm_s, 1),
        "batch_ytm_max_roundtrip_err": max_ytm_err,
        "batch_curve_price_ms": round(batch_curve_s * 1000.0, 3),
        "batch_curve_bonds_per_sec": round(batch_size / batch_curve_s, 1),
        "auction_50k_ms": round(auction_50k_ms, 3),
        "auction_50k_clearing_price": round(auc_fast["clearing_price"], 4),
    }


def run_pytest_suite() -> Dict[str, Any]:
    """Execute the automated invariant & adversarial test suite via pytest."""
    repo_root = Path(__file__).resolve().parents[2]
    tests_dir = repo_root / "tests"
    if not tests_dir.exists():
        return {"passed": 0, "failed": 0, "total": 0, "exit_code": 0}

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(tests_dir), "-q", "--tb=short"],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    passed = 0
    failed = 0
    for token in output.split():
        if token.isdigit():
            prev_num = int(token)
        else:
            if token.startswith("passed"):
                passed = prev_num
            elif token.startswith("failed"):
                failed = prev_num
    return {
        "passed": passed,
        "failed": failed,
        "total": passed + failed,
        "exit_code": proc.returncode,
        "summary_line": [ln for ln in output.splitlines() if "passed" in ln or "failed" in ln][-1:] or [""],
    }


def run_all(output_dir: Path, skip_tests: bool = False) -> int:
    """Execute full end-to-end verification, sample evaluation, benchmarks, and artifact generation."""
    wall_start = time.perf_counter()
    console.print(
        Panel.fit(
            "[bold cyan]Yubi Engineering Campus Challenge — Problem 1[/bold cyan]\n"
            "[white]High-Precision Bond Pricing, Yield Curve & Price Elasticity Engine[/white]",
            border_style="cyan",
        )
    )

    # 1. Automated invariant & adversarial test suite
    if skip_tests:
        test_summary = {"passed": 0, "failed": 0, "total": 0, "exit_code": 0, "summary_line": ["skipped"]}
    else:
        console.print("\n[bold]1. Running Automated Invariant & Edge-Case Test Suite...[/bold]")
        test_summary = run_pytest_suite()
        if test_summary["exit_code"] != 0:
            console.print(f"[bold red]Test suite failed:[/bold red] {test_summary['summary_line']}")
            return int(test_summary["exit_code"])
        console.print(
            f"   [green]PASSED[/green] {test_summary['passed']}/{test_summary['total']} invariant & unit tests"
        )

    # 2. Curve bootstrapping & repricing invariant
    console.print("\n[bold]2. Bootstrapping Benchmark Zero Curve & Verifying No-Arbitrage...[/bold]")
    quotes = build_sample_market_quotes()
    curve = YieldCurve.bootstrap(quotes, method=InterpolationMethod.LOG_LINEAR_DF)
    reprice_errs = curve.verify_par_repricing(quotes)
    max_reprice_err = max(float(v) for v in reprice_errs.values())
    console.print(
        f"   Bootstrapped {len(quotes)} market quotes | Max par repricing error: [green]{max_reprice_err:.2e}[/green]"
    )

    # 3. Complex portfolio valuation (Exact Decimal128) + Vectorized parity check
    console.print("\n[bold]3. Pricing Complex Term-Sheet Portfolio (Exact Decimal128 Reference)...[/bold]")
    settlement = date(2026, 6, 10)
    portfolio = build_sample_portfolio()
    portfolio_rows: List[Dict[str, Any]] = []
    bond_table = Table(show_header=True, header_style="bold cyan")
    for col in ("Bond ID", "Structure", "Clean", "Accrued", "Dirty", "YTM %", "ModDur", "DV01", "BDT OA Clean"):
        bond_table.add_column(col, justify="right" if col not in ("Bond ID", "Structure") else "left")

    fixed_bonds: List[BondSpec] = []
    fixed_ytms: List[float] = []
    for label, spec, z_bps in portfolio:
        res = price_from_curve(spec, settlement, curve, z_spread_bps=z_bps, compute_krd=(spec.bond_id == "IN002026GSEC10"))
        if not spec.is_floating:
            fixed_bonds.append(spec)
            fixed_ytms.append(float(res.ytm))
        row = {
            "bond_id": spec.bond_id,
            "instrument_class": label,
            "clean_price": float(res.clean_price),
            "accrued_interest": float(res.accrued_interest),
            "dirty_price": float(res.dirty_price),
            "ytm_pct": float(res.ytm * Decimal(100)),
            "modified_duration": float(res.risk.modified_duration),
            "dv01": float(res.risk.dv01),
            "convexity": float(res.risk.convexity),
            "ytw_pct": float(res.ytw * Decimal(100)) if res.ytw is not None else None,
            "option_adjusted_clean_price": (
                float(res.option_adjusted_clean_price) if res.option_adjusted_clean_price is not None else None
            ),
            "is_ex_dividend": res.is_ex_dividend,
        }
        portfolio_rows.append(row)
        oa_str = f"{row['option_adjusted_clean_price']:.4f}" if row["option_adjusted_clean_price"] is not None else "—"
        bond_table.add_row(
            spec.bond_id,
            label,
            f"{row['clean_price']:.4f}",
            f"{row['accrued_interest']:.4f}",
            f"{row['dirty_price']:.4f}",
            f"{row['ytm_pct']:.3f}%",
            f"{row['modified_duration']:.3f}",
            f"{row['dv01']:.4f}",
            oa_str,
        )
    console.print(bond_table)

    # Parity audit between Decimal128 reference kernel and SIMD Vectorized float64 kernel
    compiled_batch = VectorizedBondBatch.compile(fixed_bonds, settlement)
    parity_audit = compiled_batch.verify_parity_against_reference(np.array(fixed_ytms, dtype=np.float64))
    console.print(
        f"   Dual-kernel parity verified across {int(parity_audit['checked_bonds'])} complex bonds | "
        f"Max clean price diff: [green]{parity_audit['max_clean_price_abs_err']:.2e}[/green]"
    )

    # 4. Price Elasticity of Demand: Primary Issuance Book-Building + Block Execution Impact
    console.print("\n[bold]4. Evaluating Price Elasticity of Demand (Primary Auction & Block Impact)...[/bold]")
    bench_bond = portfolio[0][1]
    # Construct deterministic realistic institutional bid ladder around fair value
    rng = np.random.default_rng(101)
    bids: List[OrderBookBid] = []
    for i in range(60):
        # Institutional investors bid between 98.20 and 101.40 in 5-paise ticks
        raw_p = 99.90 + float(rng.normal(0.0, 0.55))
        tick_p = round(min(max(raw_p, 98.20), 101.40) * 20.0) / 20.0
        qty = round(float(rng.uniform(10.0, 65.0)), 2)
        bids.append(
            OrderBookBid(
                bid_id=f"BID-{i+1:03d}",
                investor_id=f"INST-{(i % 18) + 1:02d}",
                limit_clean_price=f"{tick_p:.2f}",
                quantity=f"{qty:.2f}",
            )
        )

    target_issue = Decimal("1000.00")  # INR 1,000 Cr primary issuance
    auction = clear_primary_auction(
        bench_bond,
        settlement,
        bids,
        target_quantity=target_issue,
        mechanism=AuctionMechanism.UNIFORM_PRICE,
    )

    block_sell = compute_block_execution_price(
        bench_bond,
        settlement,
        auction.clearing_ytm,
        market_depth="250",
        trade_quantity="75",
        side=TradeSide.SELL,
        elasticity="-14.0",
    )
    block_buy = compute_block_execution_price(
        bench_bond,
        settlement,
        auction.clearing_ytm,
        market_depth="250",
        trade_quantity="75",
        side=TradeSide.BUY,
        elasticity="-14.0",
    )

    console.print(
        f"   Primary Auction (1000 Cr): Cover [cyan]{auction.oversubscription_ratio:.2f}x[/cyan] | "
        f"Clearing Clean [cyan]{auction.clearing_clean_price:.4f}[/cyan] ({auction.clearing_ytm * 100:.3f}%) | "
        f"Local E_d = [yellow]{auction.local_price_elasticity:.3f}[/yellow] | "
        f"E_y = [yellow]{auction.local_yield_elasticity:.3f}[/yellow]"
    )
    console.print(
        f"   75 Cr Block SELL Impact (depth 250 Cr, E_d=-14): "
        f"Yield impact [red]{block_sell.yield_impact_bps:+.2f} bps[/red] | Slippage cost {block_sell.slippage_cost:.4f} Cr"
    )

    # 5. Reproducible Performance Benchmarks
    console.print("\n[bold]5. Running Throughput & Latency Benchmarks (N = 100,000 Bonds)...[/bold]")
    benchmarks = run_benchmarks(batch_size=100_000)

    bench_table = Table(show_header=True, header_style="bold magenta")
    bench_table.add_column("Benchmark Workload")
    bench_table.add_column("Measured Performance", justify="right")
    bench_table.add_row("Zero-Curve Bootstrap (10 pillars)", f"{benchmarks['curve_bootstrap_ms']:.3f} ms")
    bench_table.add_row(
        "Single-Bond Exact Decimal128 (p50 / p99)",
        f"{benchmarks['single_bond_p50_us']:.1f} µs / {benchmarks['single_bond_p99_us']:.1f} µs",
    )
    bench_table.add_row(
        "Vectorized Batch Pricing (100,000 bonds)",
        f"{benchmarks['batch_price_ms']:.2f} ms ({benchmarks['batch_price_bonds_per_sec']:,.0f} bonds/s)",
    )
    bench_table.add_row(
        "Vectorized Halley YTM Solver (100,000 bonds)",
        f"{benchmarks['batch_ytm_ms']:.2f} ms ({benchmarks['batch_ytm_bonds_per_sec']:,.0f} bonds/s)",
    )
    bench_table.add_row(
        "Vectorized Curve Discounting (100,000 bonds)",
        f"{benchmarks['batch_curve_price_ms']:.2f} ms ({benchmarks['batch_curve_bonds_per_sec']:,.0f} bonds/s)",
    )
    bench_table.add_row(
        "Institutional Auction Clearing (50,000 bids)",
        f"{benchmarks['auction_50k_ms']:.2f} ms",
    )
    console.print(bench_table)

    # Build chart data points for the self-contained HTML dashboard
    zero_pts = [[float(t), float(curve.zero_rate(t) * Decimal(100))] for t in curve.tenors]
    par_pts = [[float(q.tenor_years), float(q.rate * Decimal(100))] for q in quotes]

    base_p_res = price_from_ytm(bench_bond, settlement, Decimal("0.0725"))
    base_y = float(base_p_res.ytm)
    base_p = float(base_p_res.clean_price)
    base_dirty = float(base_p_res.dirty_price)
    base_md = float(base_p_res.risk.modified_duration)
    py_exact: List[List[float]] = []
    py_linear: List[List[float]] = []
    for y_bp in range(400, 1150, 25):
        y_val = y_bp / 10000.0
        r = price_from_ytm(bench_bond, settlement, y_val)
        py_exact.append([y_val * 100.0, float(r.clean_price)])
        py_linear.append([y_val * 100.0, base_p - base_md * base_dirty * (y_val - base_y)])

    # Cumulative demand curve sorted by price ascending for clean X-axis plotting
    price_buckets: Dict[float, float] = {}
    for b in bids:
        p = float(b.limit_clean_price)
        price_buckets[p] = price_buckets.get(p, 0.0) + float(b.quantity)
    sorted_p_desc = sorted(price_buckets.keys(), reverse=True)
    cum = 0.0
    demand_pts: List[List[float]] = []
    for p in sorted_p_desc:
        cum += price_buckets[p]
        demand_pts.append([p, cum])
    demand_pts.reverse()

    block_sell_pts: List[List[float]] = []
    block_buy_pts: List[List[float]] = []
    for pct in range(5, 85, 5):
        q_trade = Decimal("250") * Decimal(pct) / Decimal(100)
        bs = compute_block_execution_price(
            bench_bond, settlement, auction.clearing_ytm,
            market_depth="250", trade_quantity=q_trade, side=TradeSide.SELL, elasticity="-14.0",
        )
        bb = compute_block_execution_price(
            bench_bond, settlement, auction.clearing_ytm,
            market_depth="250", trade_quantity=q_trade, side=TradeSide.BUY, elasticity="-14.0",
        )
        block_sell_pts.append([float(pct), abs(float(bs.yield_impact_bps))])
        block_buy_pts.append([float(pct), abs(float(bb.yield_impact_bps))])

    # Deterministic fingerprint of portfolio outputs (excluding wall-clock timings)
    det_payload = json.dumps(portfolio_rows, sort_keys=True).encode("utf-8")
    determinism_sha256 = hashlib.sha256(det_payload).hexdigest()[:16]

    summary: Dict[str, Any] = {
        "determinism_sha256": determinism_sha256,
        "test_suite": test_summary,
        "curve_max_reprice_error": max_reprice_err,
        "parity_audit": parity_audit,
        "portfolio_results": portfolio_rows,
        "elasticity": {
            "auction": {
                "target_quantity": float(auction.target_quantity),
                "total_bid_quantity": float(auction.total_bid_quantity),
                "filled_quantity": float(auction.filled_quantity),
                "oversubscription_ratio": float(auction.oversubscription_ratio),
                "clearing_clean_price": float(auction.clearing_clean_price),
                "clearing_ytm_pct": float(auction.clearing_ytm * Decimal(100)),
                "weighted_avg_clean_price": float(auction.weighted_avg_clean_price),
                "tail_bps": float(auction.tail_bps),
                "local_price_elasticity": float(auction.local_price_elasticity),
                "local_yield_elasticity": float(auction.local_yield_elasticity),
            },
            "block_sell_75cr": {
                "avg_clean_price": float(block_sell.avg_execution_clean_price),
                "yield_impact_bps": float(block_sell.yield_impact_bps),
                "slippage_cost": float(block_sell.slippage_cost),
            },
            "block_buy_75cr": {
                "avg_clean_price": float(block_buy.avg_execution_clean_price),
                "yield_impact_bps": float(block_buy.yield_impact_bps),
                "slippage_cost": float(block_buy.slippage_cost),
            },
        },
        "benchmarks": benchmarks,
        "charts": {
            "zero_curve": zero_pts,
            "par_curve": par_pts,
            "price_yield_exact": py_exact,
            "price_yield_linear": py_linear,
            "demand_curve": demand_pts,
            "block_sell_impact": block_sell_pts,
            "block_buy_impact": block_buy_pts,
        },
    }

    json_path, html_path = write_evaluation_artifacts(summary, output_dir)
    elapsed = time.perf_counter() - wall_start

    console.print(
        Panel.fit(
            f"[bold green]End-to-End Execution Complete in {elapsed:.2f}s[/bold green]\n"
            f"Determinism Digest: [cyan]{determinism_sha256}[/cyan]\n"
            f"JSON Report: [white]{json_path}[/white]\n"
            f"Interactive Dashboard: [white]{html_path}[/white]",
            border_style="green",
        )
    )
    return 0


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="bond-engine",
        description="Yubi High-Precision Bond Pricing, Yield Curve & Price Elasticity Engine",
    )
    sub = parser.add_subparsers(dest="command")

    p_all = sub.add_parser("run-all", help="Run tests, portfolio valuation, elasticity, benchmarks, and dashboard")
    p_all.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p_all.add_argument("--skip-tests", action="store_true")

    p_bench = sub.add_parser("benchmark", help="Run performance benchmarks only")
    p_bench.add_argument("--batch-size", type=int, default=100_000)

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        res = run_benchmarks(batch_size=args.batch_size)
        print(json.dumps(res, indent=2))
        raise SystemExit(0)

    out_dir = getattr(args, "output_dir", Path("artifacts"))
    skip = getattr(args, "skip_tests", False)
    code = run_all(output_dir=out_dir, skip_tests=skip)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
