# Yubi Engineering Campus Challenge — High-Precision Bond Pricing Engine

**Problem Statement 1:** Deterministic, high-throughput fixed-income pricing engine handling market data curves, complex term-sheet conventions, ISDA/ICMA day-count fractions, contractual cash-flow schedules, embedded options, and institutional price elasticity of demand.

---

## One-Command Execution

Run the full end-to-end pipeline (47 invariant/adversarial tests, zero-curve bootstrapping, multi-instrument portfolio valuation, dual-kernel parity audit, primary auction & block-trade elasticity simulation, 100k-bond throughput benchmarks, and self-contained HTML dashboard generation) in **~6 seconds**:

### Via Docker (Recommended — Zero Local Setup)
```bash
docker build -t yubi-bond-engine:latest . && docker run --rm -v "$(pwd)/artifacts:/app/artifacts" yubi-bond-engine:latest
```

### Via Make / Local Python (3.11–3.13)
```bash
pip install -r requirements.txt && pip install --no-deps -e .
make run
```

Outputs are written to `artifacts/evaluation_summary.json` and `artifacts/dashboard.html`.

---

## Architecture & Execution Flow

```text
Market Quotes (ZERO / PAR_BOND)         Term Sheets (Fixed, Step-Up, Amortizing, FRN, Callable, Ex-Div)
              │                                                    │
              ▼                                                    ▼
   [ curve.py: YieldCurve ]                         [ schedule.py + daycount.py + calendar.py ]
   • Sequential Newton + Global PCHIP               • 6 ISDA/ICMA Rule 251 day-count conventions
   • Static no-arbitrage enforcement                • IN_MUMBAI / US_GOV / TARGET holiday calendars
   • Parallel & KRD tent shifts                     • Principal conservation & ex-div negative accrued
              │                                                    │
              └─────────────────────────┬──────────────────────────┘
                                        ▼
         ┌──────────────────────────────┴──────────────────────────────┐
         ▼                                                             ▼
[ pricing.py: Exact Decimal128 Kernel ]             [ vectorized.py: SIMD Float64 Batch Kernel ]
• 34-digit IEEE decimal128 (ROUND_HALF_EVEN)        • Contiguous SoA (N x M) cash-flow tensors
• Safeguarded Halley + Brent YTM & Z-spread         • >1.7M bonds/sec pricing, >350k bonds/sec YTM
• BDT binomial lattice (OAS & callable/puttable)    • Audited parity guard (< 1e-13 vs Decimal128)
         │                                                             │
         └──────────────────────────────┬──────────────────────────────┘
                                        ▼
                  [ elasticity.py: Price Elasticity & Clearing ]
                  • Isoelastic & Logit institutional demand curves
                  • Coupled yield-duration elasticity: E_y = -E_d * y * D_mod
                  • Uniform/Discriminatory auction clearing (50k bids in ~4.5 ms)
                  • Closed-form integral block-trade slippage & yield impact
                                        │
                                        ▼
                  [ report.py: JSON Metrics + Interactive SVG Dashboard ]
```

---

## Repository Structure

```text
yubi-challenge-bond-pricing/
├── README.md                  # Architecture, execution flow, and run commands
├── SUBMISSION.md              # Technical engineering report (<= 800 words)
├── Dockerfile                 # Pinned reproducible container (Python 3.13.4-slim)
├── Makefile                   # One-command build, test, benchmark, and Docker targets
├── pyproject.toml             # Package metadata and pinned runtime dependencies
├── requirements.txt           # Frozen exact dependency versions
├── src/bond_engine/
│   ├── types.py               # Decimal128 context, immutable Pydantic term-sheet models
│   ├── calendar.py            # Business-day conventions & IN_MUMBAI/US_GOV/TARGET calendars
│   ├── daycount.py            # ACT/ACT ICMA (Rule 251), ISDA, 30/360 US, 30E/360, ACT/360, ACT/365F
│   ├── schedule.py            # Stubs, step-ups, amortization, collared FRNs, ex-dividend accrued
│   ├── curve.py               # Zero-curve bootstrapper (Log-Linear DF & global PCHIP) + KRD shifts
│   ├── pricing.py             # Decimal128 reference pricer, Halley YTM/Z-spread, BDT lattice OAS
│   ├── vectorized.py          # SoA NumPy batch pricing/YTM kernel + reference parity verifier
│   ├── elasticity.py          # Demand curves, primary issuance auction clearing, block liquidity impact
│   ├── report.py              # Self-contained SVG/HTML analytics dashboard & JSON emitter
│   └── cli.py                 # End-to-end CLI entrypoint
└── tests/
    ├── test_daycount_and_calendar.py
    ├── test_schedules.py
    ├── test_curve_invariants.py
    ├── test_pricing_invariants.py
    ├── test_vectorized_parity.py
    ├── test_elasticity_invariants.py
    └── test_adversarial_and_stress.py
```

---

## Running Specific Sub-Commands

```bash
# Run only the 47 automated invariant and adversarial tests
python -m pytest tests/ -v

# Run only throughput and latency benchmarks
python -m bond_engine.cli benchmark --batch-size 100000

# Run full evaluation pipeline with custom artifact directory
python -m bond_engine.cli run-all --output-dir artifacts
```
