"""CRO pack (M12, ADR 0011): a print-ready risk report built from the dashboard data and the model
validation reports. `bastion cro-pack` writes HTML; `--pdf` prints it with headless Chrome.

The pack is generated text plus tables only: every number comes from `docs/dashboard/data.json`
(itself hashed) or a validation JSON, so the pack is reproducible from committed files.
"""

from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
from pathlib import Path

from bastion import paths
from bastion.api.appetite import Reading, evaluate
from bastion.api.dashboard import (
    DATA_PATH,
    _m,
    _pct,
    _rag,
    _rating,
    _table,
    appetite_table,
    desk_section,
)
from bastion.mrm.report import VALIDATION_DIR

OUT_DIR = paths.REPO_ROOT / "docs" / "cro-pack"
CHROME_CANDIDATES = (
    "google-chrome",
    "chromium",
    "chromium-browser",
    "/opt/pw-browsers/chromium-1243/chrome-linux64/chrome",
)
STATUS_ORDER = {"green": 0, "n/a": 0, "amber": 1, "red": 2}
TOP_FINDINGS = 4

PRINT_CSS = """
@page{size:Letter;margin:16mm 14mm}
*{box-sizing:border-box}body{margin:0;color:#111827;background:#fff;font:10.5pt/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:190mm;margin:0 auto;padding:8mm 0}
h1{font-size:22pt;margin:0 0 2mm}h2{font-size:14pt;margin:8mm 0 2mm;border-bottom:1px solid #d1d5db;padding-bottom:1mm;break-after:avoid}
h3{font-size:11.5pt;margin:5mm 0 1mm;break-after:avoid}.sub{color:#4b5563;margin:0 0 3mm}
.cover{border-left:4px solid #1d4ed8;padding-left:5mm;margin-bottom:6mm}.overall{font-size:13pt;font-weight:650}
.page{break-before:page}table{border-collapse:collapse;width:100%;font-size:9.5pt;font-variant-numeric:tabular-nums;break-inside:auto}
tr{break-inside:avoid}th,td{text-align:left;padding:1.4mm 2mm;border-bottom:1px solid #e5e7eb;vertical-align:top}th{color:#4b5563;font-weight:600}
td.r,th.r{text-align:right}.ok{color:#15803d}.warn{color:#b45309}.bad{color:#b91c1c}ul{margin:1mm 0 3mm;padding-left:6mm}li{margin:0.8mm 0}
.bar{height:2.2mm;background:#1d4ed8;border-radius:1mm}footer{color:#6b7280;font-size:8.5pt;margin-top:8mm}
"""


def _worst(readings: list[Reading]) -> str:
    return max((r.status for r in readings), key=lambda s: STATUS_ORDER[s], default="green")


def executive_summary(data: dict, readings: list[Reading]) -> list[str]:
    """Plain-language bullets, one per breach or notable result, generated from the numbers."""
    out = []
    for r in readings:
        if r.status in ("amber", "red"):
            out.append(
                f"{r.label} is {r.fmt()}, {r.status} against the {r.fmt(r.amber)} amber / {r.fmt(r.red)} red trigger."
            )
    banks = data["stress"]["banks"]
    if banks:
        w = min(banks, key=lambda b: b["min_cet1_ratio"])
        brk = [b for b in banks if b["breaking_severity"] is not None]
        first = min(brk, key=lambda b: b["breaking_severity"]) if brk else None
        s = (f"Under the Fed 2026 severely adverse scenario the weakest of the {len(banks)} largest banks is "
             f"{w['name']}, with CET1 falling from {w['cet1_ratio_start']:.1f}% to {w['min_cet1_ratio']:.1f}%.")  # fmt: skip
        if first:
            s += f" {first['name']} is the first to reach the 4.5% minimum, at {first['breaking_severity']:.2f} times that scenario."
        out.append(s)
    sa = data["stress"]["portfolio_losses_sa"]
    top = max((p for p in sa if p != "all_loans"), key=lambda p: sa[p])
    out.append(f"Industry nine-quarter loan losses are {sa['all_loans']:.1f}% under severely adverse versus "
               f"{data['stress']['portfolio_losses_base']['all_loans']:.1f}% in the baseline; {top.replace('_', ' ')} is the largest at {sa[top]:.1f}%.")  # fmt: skip
    ir = data["irrbb"]
    out.append(f"{ir['outliers']:,} of {ir['banks_screened']:,} banks ({100 * ir['outliers'] / max(ir['banks_screened'], 1):.0f}%) fail the 15% EVE "
               f"outlier test on {ir['date']} filings, rising to {ir['outliers_run_prone']:,} if uninsured deposits are treated as non-core.")  # fmt: skip
    if not any(r.status in ("amber", "red") for r in readings):
        out.insert(0, "All risk appetite metrics are within their green thresholds.")
    return out


def _findings(model_id: str) -> list[dict]:
    jp = VALIDATION_DIR / f"{model_id}.json"
    if not jp.is_file():
        return []
    checks = json.loads(jp.read_text()).get("checks", [])
    rank = {"FAIL": 0, "WARN": 1}
    bad = [c for c in checks if c["status"] in rank]
    return sorted(bad, key=lambda c: rank[c["status"]])[:TOP_FINDINGS]


def render(data: dict) -> str:
    e = html.escape
    readings = evaluate(data)
    overall = _worst(readings)
    v = data["market"]["var"]
    st = data["stress"]
    ir = data["irrbb"]
    cp = data["counterparty"]["saccr_unmargined"]
    summary = "".join(f"<li>{e(s)}</li>" for s in executive_summary(data, readings))
    var_rows = [[e(k.replace("_", " ")), _m(x["var"]), _m(x["es"])] for k, x in v.items()]
    losses = st["portfolio_losses_sa"]
    mx = max(losses.values()) or 1.0
    loss_rows = [[e(p.replace("_", " ")), _pct(st["portfolio_losses_base"][p], 2), _pct(x, 2),
                  f'<div class="bar" style="width:{100 * x / mx:.0f}%"></div>'] for p, x in losses.items()]  # fmt: skip
    bank_rows = [[e(b["name"]), _pct(b["cet1_ratio_start"]), _pct(b["min_cet1_ratio"]), _pct(b["stress_capital_buffer"]),
                  "none" if b["breaking_severity"] is None else f"{b['breaking_severity']:.2f}"]
                 for b in sorted(st["banks"], key=lambda b: b["min_cet1_ratio"])]  # fmt: skip
    irr_rows = [[e(b["name"]), f"{b['assets_bn']:,.0f}", _pct(100 * b["outlier_ratio"]), e(b["worst_scenario"]),
                 _pct(100 * b["outlier_ratio_run_prone"])] for b in ir["large_bank_top"]]  # fmt: skip
    ews_rows = [[e(b["name"]), _pct(100 * b["pd_4q"], 2) if "pd_4q" in b else "n/a", f"{100 * b['score_percentile']:.1f}",
                 _pct(None if b["unrealised_gl_to_tier1"] is None else 100 * b["unrealised_gl_to_tier1"]),
                 _pct(None if b["uninsured_share"] is None else 100 * b["uninsured_share"])]
                for b in data["ews_watchlist"]["banks"][:10]]  # fmt: skip
    model_blocks = []
    for m in data["models"]:
        f = _findings(m["id"])
        items = "".join(
            f'<li><span class="{"bad" if c["status"] == "FAIL" else "warn"}">{e(c["status"])}</span> {e(c["category"])}: '
            f"{e(c['name'])}, {e(str(c['value']))} (threshold {e(str(c['threshold']))})</li>"
            for c in f
        )
        model_blocks.append(
            f'<h3>{e(m["name"])}: {_rating(m["rating"])}</h3><p class="sub">Tier {m["tier"]}, {e(m["pillar"])}; '
            f"{m.get('fails') or 0} fail, {m.get('warns') or 0} warn; next review {e(str(m.get('next_review')))}.</p>"
            + (f"<ul>{items}</ul>" if items else "")
        )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bastion CRO pack</title><style>{PRINT_CSS}</style></head><body><main>
<div class="cover"><h1>Chief Risk Officer pack</h1>
<p class="sub">Bastion public-data bank risk platform. Call Reports as of {e(data["filing_date"])}; market data as of {e(data["market"]["asof"])};
stress jump-off {e(st["jump_off"])}. Trading and swap books are synthetic. Not a regulatory submission.</p>
<p class="overall">Overall risk appetite status: {_rag(overall)}</p></div>
<h2>Executive summary</h2><ul>{summary}</ul>
<h2>Risk appetite</h2>{appetite_table(data)}
<h2 class="page">Market risk</h2>
<p class="sub">One-day 99% VaR and ES on the synthetic multi-asset trading book, 500-day window, full revaluation.</p>
{_table(["method", "VaR 99%", "ES 99%"], var_rows, {1, 2})}
{desk_section(data)}
<h2>Counterparty credit risk</h2>
<p class="sub">SA-CCR (BCBS 279) on the interest-rate swap netting set, unmargined, as of {e(data["counterparty"]["asof"])}.</p>
{_table(["replacement cost", "PFE add-on", "multiplier", "EAD"], [[_m(cp["rc"]), _m(cp["addon"]), f"{cp['multiplier']:.3f}", _m(cp["ead"])]], {0, 1, 2, 3})}
<h2>Stress testing</h2>
<p class="sub">Top-down satellite models on the Fed 2026 scenarios; nine-quarter cumulative loss rates.</p>
{_table(["portfolio", "baseline", "severely adverse", ""], loss_rows, {1, 2})}
<h3>Largest banks, severely adverse</h3>
{_table(["bank", "CET1 start", "min CET1", "SCB", "breaking severity"], bank_rows, {1, 2, 3, 4})}
<h2 class="page">Interest rate risk in the banking book</h2>
<p class="sub">EVE under the six BCBS shocks with capped non-maturity deposits; largest outliers among banks over $10bn.</p>
{_table(["bank", "assets $bn", "worst EVE / Tier 1", "scenario", "run-prone"], irr_rows, {1, 2, 4})}
<h2>Early-warning watchlist</h2>
<p class="sub">Ten highest scores on the {e(data["ews_watchlist"]["date"])} filings. PD is the prior-corrected probability of failure within four quarters (ADR 0013).</p>
{_table(["bank", "4-quarter PD", "score percentile", "unrealised G/L / Tier 1", "uninsured deposits"], ews_rows, {1, 2, 3, 4})}
<h2 class="page">Model risk</h2>
<p class="sub">Independent validation results (SR 11-7 style), with the most severe findings per model.</p>
{"".join(model_blocks)}
<h2>Limitations</h2><ul>
<li>Bank figures come from public Call Reports; repricing, deposit behaviour and loan mix are proxies, not bank internal data.</li>
<li>Stress losses are top-down industry satellites scaled by each bank's own recent charge-offs; no bank-level credit model yet (needs the credit milestones).</li>
<li>Risk appetite thresholds are illustrative policy settings, not calibrated to any institution.</li></ul>
<footer>Generated {e(data["generated_on"])} by <code>bastion cro-pack</code>. Data hash {e(data.get("content_hash", "")[:12])}.</footer>
</main></body></html>
"""


def find_chrome() -> str | None:
    env = os.environ.get("BASTION_CHROME")
    if env:
        return env
    for c in CHROME_CANDIDATES:
        p = shutil.which(c) or (c if Path(c).is_file() else None)
        if p:
            return p
    return None


def to_pdf(html_path: Path, pdf_path: Path, chrome: str | None = None) -> Path:
    exe = chrome or find_chrome()
    if exe is None:
        raise RuntimeError("no Chrome or Chromium found; set BASTION_CHROME to its path")
    subprocess.run(
        [exe, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
        check=True, capture_output=True, timeout=120,
    )  # fmt: skip
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Chrome did not write {pdf_path}")
    return pdf_path


def build(out_dir: Path = OUT_DIR, data_path: Path = DATA_PATH, pdf: bool = False) -> list[Path]:
    data = json.loads(data_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    h = out_dir / "cro-pack.html"
    h.write_text(render(data))
    out = [h]
    if pdf:
        out.append(to_pdf(h, out_dir / "cro-pack.pdf"))
    return out
