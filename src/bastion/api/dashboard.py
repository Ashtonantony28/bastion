"""Risk dashboard (M12): `refresh` computes headline numbers from the lakehouse into a committed
JSON file; `build` renders a static, self-contained site from that JSON plus the validation
reports, so CI can build the dashboard without any downloaded data."""

from __future__ import annotations

import html
import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from bastion import paths
from bastion.api import service
from bastion.api.data import Lakehouse, NotFound
from bastion.hashing import frame_hash
from bastion.mrm import inventory
from bastion.mrm.report import VALIDATION_DIR

DATA_PATH = paths.REPO_ROOT / "docs" / "dashboard" / "data.json"
SITE_DIR = paths.REPO_ROOT / "site"
FIGURES = paths.REPO_ROOT / "docs" / "results" / "figures"
N_STRESS_BANKS = 20
N_WATCH = 15
OUTLIER = 0.15


def _ews_watchlist(lh: Lakehouse, d: str) -> dict:
    from bastion.ews.model import LABEL, PRODUCTION, fit, window

    df = lh._q("select * from ews_features order by cert, repdte")
    df[LABEL] = df[LABEL].astype(bool)
    train = window(df, PRODUCTION.train_from, PRODUCTION.train_to)
    span = (str(PRODUCTION.train_from)[:10], str(PRODUCTION.train_to)[:10])
    if (
        train[LABEL].nunique() < 2
    ):  # small samples (the CI fixtures): every labelled quarter before d
        train = df[pd.to_datetime(df["repdte"]) < pd.Timestamp(d)]
        span = (str(train["repdte"].min())[:10], str(train["repdte"].max())[:10])
    models = fit(train, "camels_rate_run")
    now = df[pd.to_datetime(df["repdte"]) == pd.Timestamp(d)].copy()
    sc = models.score(now)
    now["score"] = sc["p_logit"].to_numpy()
    now["pd"] = sc["pd_logit"].to_numpy()
    now["pctile"] = now["score"].rank(pct=True)
    names = lh._q("select cert, name from bank_institution")
    top = now.nlargest(N_WATCH, "score").merge(names, on="cert", how="left")
    cols = {
        "unrealized_gain_to_tier1": "unrealised_gl_to_tier1",
        "uninsured_deposit_share": "uninsured_share",
    }
    out = []
    for _, r in top.iterrows():
        rec = {
            "cert": int(r["cert"]),
            "name": str(r["name"]),
            "score_percentile": float(r["pctile"]),
            "pd_4q": float(r["pd"]),
        }
        rec.update({v: (None if pd.isna(r.get(k)) else float(r[k])) for k, v in cols.items()})
        out.append(rec)
    return {"date": d, "train_window": list(span), "banks": out}


def _irrbb_screen(lh: Lakehouse) -> dict:
    """Screen every bank in the latest quarter that has the full ALM extract (not every filing has one)."""
    from bastion.alm.balance_sheet import COVERAGE_MIN

    d = str(lh._q("select max(repdte) as d from alm_position")["d"].iloc[0])[:10]
    curve = lh.curve(d)
    alm = lh._q("select * from alm_position where repdte = ? and rbct1j > 0", [d])
    names = lh._q("select cert, name from bank_institution").set_index("cert")["name"]
    rows = []
    for _, r in alm.iterrows():
        try:
            m = service.bank_irrbb(r, curve)
        except (ValueError, ZeroDivisionError):
            continue
        if m["securities_bucket_coverage"] < COVERAGE_MIN:
            continue
        c = m["bcbs_caps"]
        rows.append({"cert": int(r["cert"]), "name": str(names.get(int(r["cert"]), r["cert"])), "assets_bn": float(r["asset"]) / 1e6,
                     "outlier_ratio": c["outlier_ratio"], "worst_scenario": c["worst_scenario"],
                     "outlier_ratio_run_prone": m["run_prone"]["outlier_ratio"]})  # fmt: skip
    cols = [
        "cert",
        "name",
        "assets_bn",
        "outlier_ratio",
        "worst_scenario",
        "outlier_ratio_run_prone",
    ]
    f = (
        pd.DataFrame(rows, columns=cols)
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["outlier_ratio"])
    )
    big = f[f["assets_bn"] >= 10]
    return {
        "date": d,
        "banks_screened": int(len(f)),
        "outliers": int((f["outlier_ratio"] > OUTLIER).sum()),
        "outliers_run_prone": int((f["outlier_ratio_run_prone"] > OUTLIER).sum()),
        "large_bank_top": big.nlargest(10, "outlier_ratio").to_dict(orient="records"),
    }


def _desk(log_path: Path | None) -> dict | None:
    """Tickforge desk summary (ADR 0012), or None when no paper log is available."""
    from bastion.market import desk
    from bastion.reports.desk import latest_log

    p = log_path or latest_log()
    if p is None:
        return None
    s = desk.summarise(desk.read_log(p))
    return {**s, "log": f"{p.parent.name}/{p.name}"}


def refresh(
    lh: Lakehouse | None = None, out: Path = DATA_PATH, desk_log: Path | None = None
) -> Path:
    from bastion.market.ccr import saccr
    from bastion.market.ccr.swap import load_netting_set
    from bastion.market.portfolio import load_book

    lh = lh or Lakehouse()
    d = lh.latest_filing()
    book = load_book()
    var = {m: service.var_es(lh.market, book, None, m) for m in service.METHODS}
    mkt_asof = var["fhs"]["asof"]
    curve = lh.curve(mkt_asof)
    doc, swaps = load_netting_set()
    sa = service.saccr_ead(
        [saccr.IrTrade(s.notional, s.start, s.end, 1.0 if s.payer else -1.0, s.price(curve)) for s in swaps],
        False, 0.0, 0.0, 0.0, 0.0, 10,
    )  # fmt: skip
    drv, nco = lh.stress_inputs
    sm = service.StressModel.fit(drv, nco)
    banks = []
    for _, b in lh.largest_banks(d, N_STRESS_BANKS).iterrows():
        try:
            row = lh.bank(int(b["cert"]), d)
            try:
                alm = lh.alm(int(b["cert"]), d)
            except NotFound:
                alm = None
            if not row["rwajt"] or not row["lnlsgr"] or not row["idt1cer"]:
                continue
            r = service.stress_bank(sm, row, alm, 1.0)
        except NotFound:
            continue
        banks.append(
            {
                k: r[k]
                for k in (
                    "cert",
                    "name",
                    "cet1_ratio_start",
                    "min_cet1_ratio",
                    "stress_capital_buffer",
                    "breaking_severity",
                )
            }
        )
    models = []
    for e in inventory.load():
        jp = VALIDATION_DIR / f"{e.id}.json"
        meta = json.loads(jp.read_text()) if jp.is_file() else {}
        models.append({"id": e.id, "name": e.doc["name"], "pillar": e.doc["pillar"], "tier": e.tier,
                       "rating": meta.get("rating", "not validated"), "fails": meta.get("fails"), "warns": meta.get("warns"),
                       "next_review": meta.get("next_review")})  # fmt: skip
    data = {
        "generated_on": date.today().isoformat(),
        "filing_date": d,
        "market": {
            "asof": mkt_asof,
            "notional_book": "synthetic multi-asset book (trading_book.yaml)",
            "var": var,
        },
        "counterparty": {"asof": mkt_asof, "saccr_unmargined": sa},
        "stress": {
            "jump_off": str(sm.jump_off.date()),
            "portfolio_losses_sa": sm.portfolio_losses(1.0),
            "portfolio_losses_base": sm.portfolio_losses(0.0),
            "banks": banks,
        },  # fmt: skip
        "irrbb": _irrbb_screen(lh),
        "ews_watchlist": _ews_watchlist(lh, d),
        "models": models,
        "desk": _desk(desk_log),
    }
    data["content_hash"] = frame_hash(
        pd.json_normalize(
            json.loads(
                json.dumps({k: v for k, v in data.items() if k != "generated_on"}, default=str)
            )
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, default=str) + "\n")
    return out


# ----------------------------------------------------------------------------- rendering
CSS = """
:root{--bg:#ffffff;--fg:#111827;--muted:#6b7280;--card:#f9fafb;--line:#e5e7eb;--ok:#15803d;--warn:#b45309;--bad:#b91c1c;--accent:#1d4ed8}
@media (prefers-color-scheme:dark){:root{--bg:#0b0f17;--fg:#e5e7eb;--muted:#9ca3af;--card:#111827;--line:#1f2937;--ok:#4ade80;--warn:#fbbf24;--bad:#f87171;--accent:#93c5fd}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px}h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
.sub{color:var(--muted);margin:0 0 16px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}.tile .k{color:var(--muted);font-size:13px}.tile .v{font-size:24px;font-weight:650;font-variant-numeric:tabular-nums}
.tile .n{color:var(--muted);font-size:12px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600}td.r,th.r{text-align:right}
.scroll{overflow-x:auto}.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}.bar{height:8px;background:var(--accent);border-radius:4px}
img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fff}footer{color:var(--muted);font-size:13px;margin-top:40px}
a{color:var(--accent)}
"""


def _m(x: float) -> str:
    return f"${x / 1e6:,.2f}m"


def _pct(x: float | None, nd: int = 1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}%"


def _table(headers: list[str], rows: list[list[str]], right: set[int] | None = None) -> str:
    right = right or set()
    th = "".join(
        f'<th class="{"r" if i in right else ""}">{html.escape(h)}</th>'
        for i, h in enumerate(headers)
    )
    body = "".join(
        "<tr>"
        + "".join(f'<td class="{"r" if i in right else ""}">{c}</td>' for i, c in enumerate(r))
        + "</tr>"
        for r in rows
    )
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _rating(r: str) -> str:
    cls = {"satisfactory": "ok", "satisfactory with findings": "warn"}.get(r, "bad")
    return f'<span class="{cls}">{html.escape(r)}</span>'


def _rag(status: str) -> str:
    cls = {"green": "ok", "amber": "warn", "red": "bad"}.get(status, "")
    return f'<span class="{cls}" style="white-space:nowrap">&#9679; {html.escape(status)}</span>'


def appetite_table(data: dict) -> str:
    from bastion.api.appetite import evaluate

    rows = []
    for r in evaluate(data):
        trig = f"{'&ge;' if r.worse == 'above' else '&le;'} {r.fmt(r.amber)} / {r.fmt(r.red)}"
        rows.append([html.escape(r.label), r.fmt(), trig, _rag(r.status)])
    return _table(["metric", "value", "amber / red trigger", "status"], rows, {1})


def desk_section(data: dict) -> str:
    d = data.get("desk")
    if not d:
        return ""
    bt = d["backtest"]
    rows = [
        ["window (UTC)", f"{html.escape(d['start'][:16])} to {html.escape(d['end'][11:16])}"],
        ["fills / final inventory", f"{d['fills']:,} / {d['final_position_btc']:.5f} BTC"],
        ["marked equity", f"{d['equity_usdt']:,.4f} USDT"],
        [
            "spread capture / inventory P&L",
            f"{d['spread_pnl_usdt']:,.4f} / {d['inventory_pnl_usdt']:,.4f} USDT",
        ],
        [
            "1-minute 99% VaR exceptions",
            f"{bt['exceptions']} of {bt['observations']} (expected {bt['expected']:.1f})",
        ],
        ["limit breaches", f"{d['limit_breaches']} of {len(d['limits'])}"],
        [
            "replay reconciliation",
            f"{d['reconciliation_max_abs_usdt']:.1e} USDT; log hash {html.escape(d['last_hash'][:12])}",
        ],
    ]
    return (
        "<h2>Trading desk: Tickforge paper market maker</h2>"
        '<p class="sub">BTCUSDT paper market making on the live public feed, read through the '
        "tickforge-paper-log/1 contract and re-risked independently by Bastion.</p>"
        + _table(["item", "value"], rows, {1})
    )


def render(data: dict) -> str:
    e = html.escape
    v = data["market"]["var"]
    st = data["stress"]
    ir = data["irrbb"]
    worst = min(st["banks"], key=lambda b: b["min_cet1_ratio"]) if st["banks"] else None
    flagged = [m for m in data["models"] if m["rating"] == "flagged for review"]
    tiles = [
        (
            "1-day 99% VaR (filtered HS)",
            _m(v["fhs"]["var"]),
            f"ES 99% {_m(v['fhs']['es'])}, as of {v['fhs']['asof']}",
        ),
        (
            "SA-CCR EAD, swap netting set",
            _m(data["counterparty"]["saccr_unmargined"]["ead"]),
            "unmargined, BCBS 279",
        ),
        (
            "Weakest large bank, severely adverse",
            _pct(worst["min_cet1_ratio"]) if worst else "n/a",
            e(worst["name"]) if worst else "",
        ),
        (
            "IRRBB outliers (EVE > 15% of Tier 1)",
            f"{ir['outliers']:,}",
            f"of {ir['banks_screened']:,} banks; {ir['outliers_run_prone']:,} if uninsured deposits run",
        ),
        (
            "Models flagged for review",
            f"{len(flagged)} of {len(data['models'])}",
            ", ".join(m["id"] for m in flagged) or "none",
        ),
    ]
    tile_html = "".join(
        f'<div class="tile"><div class="k">{k}</div><div class="v">{val}</div><div class="n">{n}</div></div>'
        for k, val, n in tiles
    )
    var_rows = [[e(k.replace("_", " ")), _m(x["var"]), _m(x["es"])] for k, x in v.items()]
    losses = st["portfolio_losses_sa"]
    mx = max(losses.values()) or 1.0
    loss_rows = [
        [
            e(p.replace("_", " ")),
            _pct(st["portfolio_losses_base"][p], 2),
            _pct(x, 2),
            f'<div class="bar" style="width:{100 * x / mx:.0f}%"></div>',
        ]
        for p, x in losses.items()
    ]
    bank_rows = [[e(b["name"]), _pct(b["cet1_ratio_start"]), _pct(b["min_cet1_ratio"]), _pct(b["stress_capital_buffer"]),
                  "none &le; 20" if b["breaking_severity"] is None else f"{b['breaking_severity']:.2f}"] for b in sorted(st["banks"], key=lambda b: b["min_cet1_ratio"])]  # fmt: skip
    irr_rows = [
        [
            e(b["name"]),
            f"{b['assets_bn']:,.0f}",
            _pct(100 * b["outlier_ratio"]),
            e(b["worst_scenario"]),
            _pct(100 * b["outlier_ratio_run_prone"]),
        ]
        for b in ir["large_bank_top"]
    ]
    ews_rows = [[e(b["name"]), _pct(100 * b["pd_4q"], 2) if "pd_4q" in b else "n/a", f"{100 * b['score_percentile']:.1f}", _pct(None if b["unrealised_gl_to_tier1"] is None else 100 * b["unrealised_gl_to_tier1"]),
                 _pct(None if b["uninsured_share"] is None else 100 * b["uninsured_share"])] for b in data["ews_watchlist"]["banks"]]  # fmt: skip
    model_rows = [
        [
            f'<a href="validation/{m["id"]}.html">{e(m["name"])}</a>',
            e(m["pillar"]),
            str(m["tier"]),
            _rating(m["rating"]),
            str(m.get("fails", "")),
            str(m.get("warns", "")),
            e(str(m.get("next_review", ""))),
        ]
        for m in data["models"]
    ]
    figs = "".join(
        f'<figure><img src="figures/{f}" alt="{e(f)}" loading="lazy"></figure>'
        for f in ("m8_cet1_paths.png", "m4_var_backtest.png", "m5_exposure_profiles.png")
        if (FIGURES / f).is_file()
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bastion risk dashboard</title><style>{CSS}</style></head><body><main>
<h1>Bastion risk dashboard</h1>
<p class="sub">Public-data bank risk platform. Call Reports as of {e(data["filing_date"])}; market data as of {e(data["market"]["asof"])}. Synthetic trading and swap books. Not a regulatory submission.</p>
<div class="tiles">{tile_html}</div>
<h2>Risk appetite</h2>{appetite_table(data)}
<h2>Market risk: trading book</h2>{_table(["method", "VaR 99%", "ES 99%"], var_rows, {1, 2})}
{desk_section(data)}
<h2>Stress test: Fed 2026 scenarios (top-down)</h2>
<p class="sub">Nine-quarter cumulative loss rates from {e(st["jump_off"])}.</p>
{_table(["portfolio", "baseline", "severely adverse", ""], loss_rows, {1, 2})}
<h3>Largest banks, severely adverse</h3>
{_table(["bank", "CET1 start", "min CET1", "SCB", "breaking severity"], bank_rows, {1, 2, 3, 4})}
<h2>Interest rate risk in the banking book</h2>
<p class="sub">{ir["outliers"]:,} of {ir["banks_screened"]:,} banks fail the 15% EVE outlier test (BCBS caps on non-maturity deposits); {ir["outliers_run_prone"]:,} if uninsured deposits are treated as non-core. Largest exposures among banks over $10bn:</p>
{_table(["bank", "assets $bn", "worst EVE / Tier 1", "scenario", "run-prone"], irr_rows, {1, 2, 4})}
<h2>Early-warning watchlist</h2>
<p class="sub">Highest model scores on the {e(data["ews_watchlist"]["date"])} filings (logistic model, CAMELS plus rate and run features, trained {e(data["ews_watchlist"]["train_window"][0])} to {e(data["ews_watchlist"]["train_window"][1])}). PD is the prior-corrected probability of failure within four quarters (ADR 0013).</p>
{_table(["bank", "4-quarter PD", "score percentile", "unrealised G/L / Tier 1", "uninsured deposits"], ews_rows, {1, 2, 3, 4})}
<h2>Model inventory</h2>{_table(["model", "pillar", "tier", "rating", "fail", "warn", "next review"], model_rows, {2, 4, 5})}
<h2>Figures</h2>{figs}
<footer>Generated {e(data["generated_on"])} by <code>bastion dashboard build</code>. Data hash {e(data.get("content_hash", "")[:12])}.</footer>
</main></body></html>
"""


def build(out_dir: Path = SITE_DIR, data_path: Path = DATA_PATH) -> Path:
    import markdown

    data = json.loads(data_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(render(data))
    if FIGURES.is_dir():
        shutil.copytree(FIGURES, out_dir / "figures", dirs_exist_ok=True)
    vdir = out_dir / "validation"
    vdir.mkdir(exist_ok=True)
    for md in sorted(VALIDATION_DIR.glob("*.md")):
        body = markdown.markdown(md.read_text(), extensions=["tables"])
        (vdir / f"{md.stem}.html").write_text(
            f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(md.stem)}</title><style>{CSS}</style></head><body><main>{body}<p><a href="../index.html">Back to dashboard</a></p></main></body></html>'
        )
    return out_dir / "index.html"
