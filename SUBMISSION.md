**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** [Full Name]  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** https://github.com/idfcLeo/High-Precision-Bond-Pricing-Engine-  
**Target Commit Hash:** `1f5d0d81dd73173d5ab5633bfdc887b6e0f238f5` (core engine snapshot; see `HEAD` for frozen submission)

## 1. Problem Definition
Institutional fixed-income platforms need deterministic, auditable valuation across complex term sheets alongside high-throughput risk analytics and market clearing. Naive floating-point pricers introduce rounding drift, mishandle stub/day-count rules, and ignore institutional price elasticity of demand during auctions and block trades.

## 2. Solution Approach with Usecase
1. **Market Ingestion:** Bootstrap an arbitrage-free zero curve (`LOG_LINEAR_DF` or `PCHIP_ZERO`) from `ZERO` and `PAR_BOND` quotes.
2. **Term-Sheet Compilation:** Validate immutable `BondSpec` contracts (bullets, step-ups, amortizing NCDs, collared FRNs, callable/puttable, zero-coupon, ex-dividend) across `IN_MUMBAI`, `US_GOV`, and `TARGET` calendars.
3. **Dual-Kernel Valuation:** Compute settlement-grade prices, accrued interest, YTM/YTC/YTW, Z/G-spreads, Key-Rate Durations, and Black-Derman-Toy (BDT) Option-Adjusted Prices on an exact `Decimal128` kernel, or batch-price 100k+ bonds via a SIMD-vectorized kernel.
4. **Demand Elasticity & Clearing:** Couple bond duration to `Isoelastic`, `Logit`, and discrete order-book demand curves to clear Uniform/Discriminatory auctions and price block slippage.

**Trade-Off Rationale:** Separating a 34-digit `Decimal128` reference kernel from a Structure-of-Arrays (SoA) `float64` NumPy kernel preserves settlement auditability without sacrificing throughput; both kernels are audited to `< 1e-9` parity.

## 3. User Interface Design
Running `make run` prints a Rich CLI scorecard and emits a self-contained HTML/SVG dashboard (`artifacts/dashboard.html`) plotting zero/par curves, exact vs. linear convexity, auction clearing with elasticity markers, block-impact profiles, and portfolio metrics.

## 4. System Architecture & Technical Approach
- **Day-Count & Schedules:** Six ISDA/ICMA conventions including ICMA Rule 251 stub splitting and `ACT/ACT ISDA` leap splits, enforcing principal conservation and negative ex-dividend accrued interest.
- **Bootstrapping:** Safeguarded Newton-Raphson solves log-linear pillars; non-local Fritsch-Carlson `PCHIP_ZERO` splines run Gauss-Seidel Newton calibration to eliminate interior coupon residuals.
- **Pricing & Solvers:** Periodic discounting uses cubic-converging safeguarded **Halley's method** with bracketed fallback. Embedded options use an Arrow-Debreu calibrated BDT binomial lattice.
- **Vectorized Kernel:** Compiles schedules into contiguous `(N, max_cf)` `float64` tensors for loop-free SIMD pricing and Halley YTM solving.
- **Price Elasticity:** Enforces $E_d \le 0$ and couples Modified Duration to yield elasticity ($E_y = -E_d \cdot y \cdot D_{\text{mod}} \cdot P_{\text{dirty}}/P_{\text{clean}}$). Block execution integrates isoelastic liquidity impact over $[0, \Delta Q]$.

## 5. Invariants, Concurrency & Edge Conditions
**Verified Invariants (47 Automated Tests):**
- Bit-exact determinism (`PYTHONHASHSEED=0`, single-threaded BLAS, thread-isolated `decimal.localcontext(prec=34)`).
- Exact `Dirty = Clean + Accrued` (`< 1e-30`), par-bond identity, and YTM/Z-spread/OAS round-trips (`< 1e-12`).
- Dual-kernel parity (`< 1e-9`), curve repricing (`< 1e-12`), monotonic discount factors, and KRD sum matching Effective Duration.
- BDT dominance ($P_{\text{call}} \le P_{\text{free}} \le P_{\text{put}}$) and volatility monotonicity.
- Principal conservation, auction supply conservation, and non-negative block slippage.

**Adversarial Coverage:** 1-day and 100-year leap-day (`2128-02-29`) bonds, `-25%` to `+150%` yields, ex-dividend continuity, NaN/Inf/schema rejection, and 8-thread concurrency.

## 6. Empirical Benchmarks & Performance Metrics
*Environment:* Python 3.13.4, NumPy 2.2.6, Windows x86_64, `N = 100,000` bonds (`max_cf = 20`), 10-pillar INR curve, 50k bids.
- **Curve Bootstrap:** `13.14 ms` (repricing error `3.37e-28`).
- **Single-Bond `Decimal128`:** p50 `804.5 µs`, p99 `1,404.5 µs`.
- **Vectorized Pricing (100k):** `56.99 ms` (**1.75M bonds/sec**).
- **Vectorized Halley YTM (100k):** `280.39 ms` (**356.6k bonds/sec**, error `< 1e-12`).
- **Vectorized Curve Discounting (100k):** `43.14 ms` (**2.32M bonds/sec**).
- **Dual-Kernel Parity:** max clean price error `9.95e-14`.
- **Auction Clearing (50k bids):** `4.46 ms`. Full pipeline: `5.92 s`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Padded `(N, max_cf)` tensors trade memory on sparse portfolios for contiguous SIMD speed; `Decimal128` trades single-bond speed for audit precision.
- **10× Scale Bottlenecks:** Long-maturity outliers inflate dense padding; Python schedule compilation becomes CPU-bound; single-process NumPy saturates L3 bandwidth.
- **Remediation:** Bucket portfolios into tenor-grouped CSR ragged arrays, port schedule/BDT hot paths to Rust (PyO3), and shard across stateless workers sharing immutable curves.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity (Gemini 4 Neon) for scaffolding, implementation, and test design.
- **Diagnosed Bug & Fix:** Initial `YieldCurve.bootstrap()` used single-pass log-linear bootstrapping for `PCHIP_ZERO`; because Fritsch-Carlson slopes depend non-locally on adjacent pillars, our par-repricing invariant caught a `2.18e-4` drift on 15Y–30Y quotes. Also, unary negation (`-year_fraction(...)`) executed outside `decimal_ctx(prec=34)`, silently truncating signed spans to 28 digits. Adding global Gauss-Seidel Newton PCHIP calibration (`< 1e-14`) and scoping unary negation inside `decimal_ctx` resolved both.
