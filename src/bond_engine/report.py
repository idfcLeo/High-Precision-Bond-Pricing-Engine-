"""Self-contained interactive HTML analytics dashboard & JSON report generator."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def _svg_line_chart(
    title: str,
    x_label: str,
    y_label: str,
    series: Sequence[Tuple[str, str, Sequence[Tuple[float, float]]]],
    *,
    width: int = 560,
    height: int = 260,
    markers: Sequence[Tuple[float, float, str, str]] = (),
) -> str:
    """Render a crisp, zero-dependency inline SVG multi-series line chart."""
    pad_l, pad_r, pad_t, pad_b = 62, 24, 34, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [pt[0] for _, _, pts in series for pt in pts]
    all_y = [pt[1] for _, _, pts in series for pt in pts]
    if not all_x or not all_y:
        return ""

    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    if x_max == x_min:
        x_max += 1.0
    if y_max == y_min:
        y_max += 1.0
    y_pad = 0.08 * (y_max - y_min)
    y_min -= y_pad
    y_max += y_pad

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    lines: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="22" fill="#e2e8f0" font-size="13" font-weight="600">{html.escape(title)}</text>',
    ]

    # Gridlines & axis ticks
    for i in range(5):
        frac = i / 4.0
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{yv:.2f}</text>'
        )

        xv = x_min + frac * (x_max - x_min)
        xp = sx(xv)
        lines.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + plot_h}" stroke="#1e293b" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{xp:.1f}" y="{height - 22}" fill="#94a3b8" font-size="10" text-anchor="middle">{xv:.2f}</text>'
        )

    # Axis labels
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" fill="#cbd5e1" font-size="11" text-anchor="middle">{html.escape(x_label)}</text>'
    )
    lines.append(
        f'<text x="16" y="{pad_t + plot_h / 2:.1f}" fill="#cbd5e1" font-size="11" text-anchor="middle" '
        f'transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})">{html.escape(y_label)}</text>'
    )

    # Plot series polylines
    legend_x = width - pad_r
    for idx, (label, color, pts) in enumerate(series):
        coord_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{coord_str}"/>'
        )
        lx = legend_x - idx * 125
        lines.append(
            f'<circle cx="{lx - 78}" cy="18" r="4" fill="{color}"/>'
            f'<text x="{lx - 70}" y="22" fill="#cbd5e1" font-size="10">{html.escape(label)}</text>'
        )

    # Optional annotated markers (e.g., clearing point)
    for mx, my, mcolor, mlabel in markers:
        px, py = sx(mx), sy(my)
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{mcolor}" stroke="#fff" stroke-width="1.5"/>')
        lines.append(
            f'<text x="{min(px + 8, width - 110):.1f}" y="{max(py - 8, pad_t + 14):.1f}" '
            f'fill="{mcolor}" font-size="10" font-weight="600">{html.escape(mlabel)}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def write_evaluation_artifacts(summary: Dict[str, Any], output_dir: Path) -> Tuple[Path, Path]:
    """Write machine-readable JSON summary and self-contained interactive HTML dashboard."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "evaluation_summary.json"
    html_path = output_dir / "dashboard.html"

    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    # Build inline SVG charts from real measured run data
    curve_svg = _svg_line_chart(
        "Bootstrapped INR Sovereign Zero Curve (Log-Linear DF vs PCHIP)",
        "Tenor (Years)",
        "Rate (%)",
        [
            ("Zero Rate (%)", "#38bdf8", summary["charts"]["zero_curve"]),
            ("Par Quote (%)", "#a78bfa", summary["charts"]["par_curve"]),
        ],
    )

    convexity_svg = _svg_line_chart(
        "Price-Yield Convexity Profile (10Y Sovereign Benchmark)",
        "Yield to Maturity (%)",
        "Clean Price (per 100)",
        [
            ("Exact Price", "#34d399", summary["charts"]["price_yield_exact"]),
            ("Duration Linear", "#f472b6", summary["charts"]["price_yield_linear"]),
        ],
    )

    demand_svg = _svg_line_chart(
        "Institutional Demand Curve & Primary Auction Clearing",
        "Clean Price (per 100)",
        "Cumulative Demand (Cr)",
        [
            ("Order Book Demand", "#fbbf24", summary["charts"]["demand_curve"]),
        ],
        markers=[
            (
                summary["elasticity"]["auction"]["clearing_clean_price"],
                summary["elasticity"]["auction"]["target_quantity"],
                "#ef4444",
                f"Clear @ {summary['elasticity']['auction']['clearing_clean_price']:.2f}",
            )
        ],
    )

    block_svg = _svg_line_chart(
        "Block Trade Yield Impact vs Order Size (Isoelastic Liquidity)",
        "Block Size (% of Depth)",
        "Abs Yield Impact (bps)",
        [
            ("SELL Impact", "#f87171", summary["charts"]["block_sell_impact"]),
            ("BUY Impact", "#60a5fa", summary["charts"]["block_buy_impact"]),
        ],
    )

    # Portfolio valuation table rows
    bond_rows: List[str] = []
    for row in summary["portfolio_results"]:
        oas_txt = f"{row['option_adjusted_clean_price']:.4f}" if row["option_adjusted_clean_price"] is not None else "—"
        ytw_txt = f"{row['ytw_pct']:.3f}%" if row["ytw_pct"] is not None else "—"
        bond_rows.append(
            "<tr>"
            f"<td><code>{html.escape(row['bond_id'])}</code></td>"
            f"<td>{html.escape(row['instrument_class'])}</td>"
            f"<td class='num'>{row['clean_price']:.4f}</td>"
            f"<td class='num'>{row['accrued_interest']:.4f}</td>"
            f"<td class='num'>{row['dirty_price']:.4f}</td>"
            f"<td class='num'>{row['ytm_pct']:.3f}%</td>"
            f"<td class='num'>{row['modified_duration']:.3f}</td>"
            f"<td class='num'>{row['dv01']:.4f}</td>"
            f"<td class='num'>{row['convexity']:.2f}</td>"
            f"<td class='num'>{ytw_txt}</td>"
            f"<td class='num'>{oas_txt}</td>"
            "</tr>"
        )

    bench = summary["benchmarks"]
    parity = summary["parity_audit"]
    auc = summary["elasticity"]["auction"]
    tests = summary["test_suite"]

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Yubi Challenge — High-Precision Bond Pricing Engine</title>
<style>
  :root {{
    --bg: #020617; --card: #0f172a; --border: #1e293b;
    --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .wrap {{ max-width: 1240px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .badge {{ background: rgba(34,197,94,0.14); color: var(--ok); border: 1px solid rgba(34,197,94,0.35); padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; color: var(--accent); margin-top: 4px; }}
  .kpi .hint {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; margin-bottom: 24px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 20px; }}
  .card h2 {{ margin: 0 0 12px; font-size: 16px; color: #e2e8f0; }}
  .chart {{ width: 100%; height: auto; display: block; border: 1px solid var(--border); border-radius: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  code {{ background: #1e293b; padding: 2px 6px; border-radius: 4px; font-size: 11.5px; color: #7dd3fc; }}
  footer {{ color: var(--muted); font-size: 12px; text-align: center; margin-top: 20px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>High-Precision Bond Pricing &amp; Elasticity Engine</h1>
      <div class="sub">Yubi Engineering Campus Challenge &mdash; Problem Statement 1 | Dual-Kernel Decimal128 + Vectorized Float64</div>
    </div>
    <div class="badge">INVARIANTS VERIFIED: {tests['passed']}/{tests['total']} PASSED</div>
  </header>

  <section class="kpis">
    <div class="kpi">
      <div class="lbl">Batch Pricing Throughput</div>
      <div class="val">{bench['batch_price_bonds_per_sec']:,.0f}/s</div>
      <div class="hint">{bench['batch_size']:,} bonds in {bench['batch_price_ms']:.2f} ms</div>
    </div>
    <div class="kpi">
      <div class="lbl">Batch YTM Solver</div>
      <div class="val">{bench['batch_ytm_bonds_per_sec']:,.0f}/s</div>
      <div class="hint">Halley + Bracketed Fallback ({bench['batch_ytm_ms']:.2f} ms)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Decimal128 Parity Error</div>
      <div class="val">{parity['max_clean_price_abs_err']:.2e}</div>
      <div class="hint">Max clean price diff vs exact reference</div>
    </div>
    <div class="kpi">
      <div class="lbl">Single-Bond p99 Latency</div>
      <div class="val">{bench['single_bond_p99_us']:.1f} &micro;s</div>
      <div class="hint">p50: {bench['single_bond_p50_us']:.1f} &micro;s (Exact Decimal128)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Auction Clearing (50k Bids)</div>
      <div class="val">{bench['auction_50k_ms']:.2f} ms</div>
      <div class="hint">Local E<sub>d</sub> = {auc['local_price_elasticity']:.2f} | Cover {auc['oversubscription_ratio']:.2f}x</div>
    </div>
  </section>

  <section class="grid-2">
    <div>{curve_svg}</div>
    <div>{convexity_svg}</div>
    <div>{demand_svg}</div>
    <div>{block_svg}</div>
  </section>

  <section class="card">
    <h2>Complex Term-Sheet Portfolio Valuation (Exact Decimal128 Reference Kernel)</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Bond ID</th><th>Structure</th><th class="num">Clean</th><th class="num">Accrued</th>
            <th class="num">Dirty</th><th class="num">YTM</th><th class="num">Mod Dur</th>
            <th class="num">DV01</th><th class="num">Convexity</th><th class="num">YTW</th><th class="num">BDT OA Clean</th>
          </tr>
        </thead>
        <tbody>
          {''.join(bond_rows)}
        </tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Primary Issuance Book-Building &amp; Price Elasticity of Demand Summary</h2>
    <table>
      <thead>
        <tr>
          <th>Metric</th><th class="num">Value</th><th>Domain Interpretation</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Target Issuance Size</td><td class="num">{auc['target_quantity']:.2f} Cr</td><td>Total primary debt supply offered</td></tr>
        <tr><td>Total Institutional Demand</td><td class="num">{auc['total_bid_quantity']:.2f} Cr</td><td>Oversubscription ratio: {auc['oversubscription_ratio']:.2f}x</td></tr>
        <tr><td>Uniform Clearing Clean Price / YTM</td><td class="num">{auc['clearing_clean_price']:.4f} / {auc['clearing_ytm_pct']:.3f}%</td><td>Exact marginal clearing level with pro-rata tie-break</td></tr>
        <tr><td>Local Price Elasticity (E<sub>d</sub>)</td><td class="num">{auc['local_price_elasticity']:.3f}</td><td>Strictly &le; 0 (Law of Demand verified)</td></tr>
        <tr><td>Local Yield Elasticity (E<sub>y</sub>)</td><td class="num">{auc['local_yield_elasticity']:.3f}</td><td>Coupled to Modified Duration: E<sub>y</sub> = &minus;E<sub>d</sub> &middot; y &middot; D<sub>mod</sub></td></tr>
        <tr><td>Auction Tail Spread</td><td class="num">{auc['tail_bps']:.2f} bps</td><td>Clearing yield minus weighted-average accepted yield</td></tr>
      </tbody>
    </table>
  </section>

  <footer>Generated deterministically by <code>yubi-bond-pricing-engine</code> &bull; Zero external CDN or API dependencies</footer>
</div>
</body>
</html>
"""
    html_path.write_text(page, encoding="utf-8")
    return json_path, html_path
