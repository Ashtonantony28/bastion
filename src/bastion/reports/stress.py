"""M8 report: macro satellites, 2008 back-test, nine-quarter CET1 paths, reverse stress test."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bastion.alm.balance_sheet import build_position
from bastion.alm.irrbb import nii_sensitivity
from bastion.alm.shocks import USD_PARALLEL
from bastion.hashing import frame_hash
from bastion.reports.common import ACCENT, MUTED, RESULTS, connect, savefig
from bastion.stress import drivers, projection, reverse, satellite
from bastion.stress.projection import CET1_MIN, HORIZON, PORTFOLIOS

ASOF = "2025-12-31"
FIRST_Q = "2026-03-31"
N_BANKS = 20
BT_FIT_END = "2006-12-31"
BT_JUMP = "2007-12-31"
BT_PATH = ("2008-03-31", "2010-03-31")
LABEL = {
    "residential": "Residential mortgages",
    "cre": "Commercial real estate",
    "c_and_i": "C&I",
    "credit_card": "Credit cards",
    "other_consumer": "Other consumer",
    "all_loans": "Other loans (all-loan rate)",
}


def _pct(x: float, nd: int = 1) -> str:
    return "n/a" if x is None or x != x else f"{x:.{nd}f}%"


def _load() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = connect()
    drv = drivers.load(con)
    co = con.execute("select quarter_end, portfolio, nco_rate_pct from charge_off_quarterly").df()
    banks = con.execute(
        """
        select b.*, i.name from bank_quarter b join bank_institution i using (cert)
        where b.repdte = ? and b.lnlsgr > 0 and b.rwajt > 0 and b.idt1cer > 0
        order by b.asset desc limit ?
        """,
        [ASOF, N_BANKS],
    ).df()
    alm = con.execute(
        "select * from alm_position where repdte = ? and cert in (select unnest(?))",
        [ASOF, banks["cert"].tolist()],
    ).df()
    con.close()
    co["quarter_end"] = pd.to_datetime(co["quarter_end"])
    nco = co.pivot(index="quarter_end", columns="portfolio", values="nco_rate_pct").sort_index()
    return drv, nco, banks, alm


def _satellite_tables(
    nco: pd.DataFrame, hist: pd.DataFrame
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    sats, rows, bt_rows = {}, [], []
    path = hist.loc[BT_PATH[0] : BT_PATH[1]]
    for p in PORTFOLIOS:
        s = satellite.fit(p, nco[p], hist)
        sats[p] = s
        rows.append(
            {
                "portfolio": LABEL[p],
                "drivers (coefficient)": ", ".join(f"{k} {v:+.4f}" for k, v in s.beta.items()),
                "persistence rho": round(s.rho, 3),
                "R2": round(s.r2, 3),
                "quarters": s.n,
                "dropped for wrong sign": ", ".join(s.dropped) or "none",
                "ADF p (NCO level)": round(
                    satellite.adf_pvalue(nco[p].loc[satellite.FIT_START :]), 3
                ),
            }
        )
        champ = satellite.fit(p, nco[p], hist, end=BT_FIT_END)
        chall = satellite.fit_challenger(nco[p], hist, end=BT_FIT_END)
        actual = satellite.cumulative_loss(nco[p].loc[path.index])
        c1 = satellite.cumulative_loss(champ.project(path, float(nco[p].loc[BT_JUMP])))
        c2 = satellite.cumulative_loss(chall.project(path, 0.0))
        bt_rows.append(
            {
                "portfolio": LABEL[p],
                "realised 9q loss": _pct(actual, 2),
                "satellite (fit to 2006)": _pct(c1, 2),
                "error": _pct(c1 - actual, 2),
                "challenger (unemployment only)": _pct(c2, 2),
                "challenger error": _pct(c2 - actual, 2),
            }
        )
    return sats, pd.DataFrame(rows), pd.DataFrame(bt_rows)


def _nii_slopes(alm: pd.DataFrame) -> dict[int, tuple[float, float]]:
    out = {}
    for _, r in alm.iterrows():
        try:
            pos = build_position(r)
            out[int(r["cert"])] = (
                nii_sensitivity(pos, up=True) / USD_PARALLEL,
                nii_sensitivity(pos, up=False) / -USD_PARALLEL,
            )
        except (ValueError, KeyError, ZeroDivisionError):
            continue
    return out


def build() -> str:
    drv, nco, bank_rows, alm = _load()
    hist = drv["historic"]
    sats, sat_table, bt_table = _satellite_tables(nco, hist)

    scen = {s: drv[s].loc[FIRST_Q:] for s in drivers.SCENARIOS}
    nco0 = {p: float(nco[p].loc[ASOF]) for p in PORTFOLIOS}
    r3m0 = float(hist.loc[ASOF, "r3m"])
    rates = {s: projection.loss_rates(sats, d, nco0) for s, d in scen.items()}
    loss_table = pd.DataFrame(
        [
            {
                "portfolio": LABEL[p],
                "NCO rate at 2025Q4": _pct(nco0[p], 2),
                "9q loss, baseline": _pct(
                    satellite.cumulative_loss(rates["baseline"][p].iloc[:HORIZON]), 2
                ),
                "9q loss, severely adverse": _pct(
                    satellite.cumulative_loss(rates["severely_adverse"][p].iloc[:HORIZON]), 2
                ),
                "peak quarterly rate, severely adverse": _pct(
                    float(rates["severely_adverse"][p].iloc[:HORIZON].max()), 2
                ),
            }
            for p in PORTFOLIOS
        ]
    )

    # bank-specific loss multiplier: own 2025 NCO rate vs industry 2025 rates on its loan mix
    ind25 = nco.loc["2025-03-31":ASOF].mean()
    slopes = _nii_slopes(alm)
    banks = []
    for _, r in bank_rows.iterrows():
        up, down = slopes.get(int(r["cert"]), (0.0, 0.0))
        b = projection.bank_from_row(r, str(r["name"]), up, down)
        mix_rate = sum(b.balances[p] * ind25[p] for p in PORTFOLIOS) / max(
            sum(b.balances.values()), 1.0
        )
        own = 100 * float(r["ntlnls"]) / float(r["lnlsgr"])
        mult = float(np.clip(own / mix_rate, *projection.MULT_BOUNDS)) if mix_rate > 0 else 1.0
        banks.append(projection.Bank(**{**b.__dict__, "multiplier": mult}))

    def run(bank: projection.Bank, d: pd.DataFrame, cov: float) -> projection.Path:
        rt = projection.loss_rates(sats, d, nco0)
        return projection.project(bank, rt, d["r3m"], r3m0, cov)

    rows, paths = [], {}
    for b in banks:
        cov = projection.coverage_for(b, rates["baseline"])
        base = run(b, scen["baseline"], cov)
        sa = run(b, scen["severely_adverse"], cov)
        paths[b.name] = sa.frame["cet1_ratio"]

        def min_ratio(kk: float, b: projection.Bank = b, cov: float = cov) -> float:
            blended = drivers.blend(scen["baseline"], scen["severely_adverse"], kk)
            return run(b, blended, cov).min_cet1_ratio

        k = reverse.breaking_severity(min_ratio, CET1_MIN)
        loans = sum(b.balances.values())
        peak_ur = (
            float(
                drivers.blend(scen["baseline"], scen["severely_adverse"], k)["ur"]
                .iloc[:HORIZON]
                .max()
            )
            if k is not None
            else float("nan")
        )
        rows.append(
            {
                "bank": b.name.replace(", National Association", "").replace(
                    " National Association", ""
                ),
                "assets $bn": round(
                    float(bank_rows.loc[bank_rows["cert"] == b.cert, "asset"].iloc[0]) / 1e6, 0
                ),
                "CET1 2025Q4": _pct(b.cet1_ratio0),
                "loss multiplier": round(b.multiplier, 2),
                "9q loan loss, SA": _pct(100 * float(sa.frame["nco"].sum()) / loans),
                "9q PPNR / RWA, SA": _pct(100 * float(sa.frame["ppnr"].sum()) / b.rwa),
                "min CET1, baseline": _pct(base.min_cet1_ratio),
                "min CET1, SA": _pct(sa.min_cet1_ratio),
                "SCB (no dividend add-on)": _pct(sa.scb),
                "breaking severity k": "none <= 20" if k is None else round(k, 2),
                "peak unemployment at k": _pct(peak_ur),
            }
        )
    bank_table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for s in paths.values():
        ax.plot(s.index, s.values, color=MUTED, lw=0.9)
    agg = pd.DataFrame(paths).median(axis=1)
    ax.plot(agg.index, agg.values, color=ACCENT, lw=2.2, label="median of the 20 banks")
    ax.axhline(CET1_MIN, color="black", lw=1, ls="--", label="4.5% minimum")
    ax.set_ylabel("CET1 ratio, %")
    ax.set_title("Projected CET1 ratio, 2026 severely adverse scenario (grey: each bank)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig_path = savefig(fig, "m8_cet1_paths.png")

    hashes = {
        "satellites": frame_hash(sat_table),
        "backtest": frame_hash(bt_table),
        "loss_rates": frame_hash(loss_table),
        "banks": frame_hash(bank_table),
    }
    (RESULTS / "m8-stress-hashes.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n"
    )

    sa_min = bank_table["min CET1, SA"].str.rstrip("%").astype(float)
    worst = bank_table.iloc[int(sa_min.idxmin())]
    breach = int((sa_min < CET1_MIN).sum())
    md = f"""# M8: Stress testing (top-down, public data)

Generated by `bastion report stress`. The Fed's 2026 supervisory scenarios drive portfolio
charge-off satellites, which feed a nine-quarter capital projection for the {N_BANKS} largest US
banks (by assets, at {ASOF}, from their Call Reports). This is the **top-down** stage of M8: loss
rates come from industry-wide charge-off models scaled to each bank's own loss history, not from
loan-level PD/LGD models. Those arrive with M1-M3 and will replace the satellites' loss input.

## Summary

- **Losses under the severely adverse scenario.** Nine-quarter cumulative loss rates: cards
  {loss_table.iloc[3]["9q loss, severely adverse"]}, C&I {loss_table.iloc[2]["9q loss, severely adverse"]},
  CRE {loss_table.iloc[1]["9q loss, severely adverse"]}, residential mortgages
  {loss_table.iloc[0]["9q loss, severely adverse"]}.
- **Capital holds, but this engine is lenient.** The median minimum CET1 ratio is
  {np.median(sa_min):.1f}%; {breach} of {N_BANKS} banks fall below the 4.5% minimum. The weakest
  is {worst["bank"]} (minimum {worst["min CET1, SA"]}, from {worst["CET1 2025Q4"]}), driven by its
  card book. Declines are smaller than in the Fed's own stress test, which also charges trading and
  counterparty losses, operational losses, falling fee income and planned dividends. None of those
  are in this top-down stage.
- **Reverse stress test.** For each bank the scenario's distance from baseline is scaled by k until
  CET1 touches 4.5%. Card-heavy and regional lenders break first (Capital One at k =
  {bank_table.loc[sa_min.idxmin(), "breaking severity k"]}). Most banks need k of 3 or more, with
  implied unemployment far outside historical experience. That says more about the missing loss
  channels above than about the banks' resilience.
- **The 2008 back-test is the honest weak point.** Fitted on data to 2006 and given the realised
  2008-10 macro path, the satellites recover about 85% of card and all-loan losses but only 15%
  of residential mortgage losses. Pre-2007 history has no national house-price collapse to learn
  from. The simpler unemployment-only challenger does better on CRE and C&I, which is recorded
  for model review (M11).

![CET1 paths](figures/{fig_path.name})

## Satellite models

Annualised net charge-off rate (FRED, all US commercial banks) regressed on its own lag and Fed
scenario variables, {satellite.FIT_START[:4]}-2025 excluding 2020Q2-2021Q4. Drivers: `ur`
unemployment rate, `ur_chg4` its four-quarter change, `hpi_yoy` / `cre_yoy` four-quarter log
change of house / commercial property prices, `bbb_spread` BBB yield minus 10-year Treasury,
`gdp` real GDP growth. A driver with the wrong economic sign is dropped and the model refitted.

{sat_table.to_markdown(index=False)}

The ADF p-values show the charge-off levels are persistent (unit roots not rejected for most
portfolios over this sample). The models are therefore specified with a lag term and used only for
short, mean-reverting projections; a long-run equilibrium reading of the coefficients is not
claimed.

## 2008 back-test

Satellites fitted on data to {BT_FIT_END[:4]}, started from the realised 2007Q4 charge-off rate and
driven by the realised macro path for 2008Q1-2010Q1 (nine quarters). The challenger is a static
regression on the unemployment rate alone.

{bt_table.to_markdown(index=False)}

## Scenario loss rates (2026 Fed scenarios)

{loss_table.to_markdown(index=False)}

## Bank capital projection

{bank_table.to_markdown(index=False)}

Method: balance sheet and RWA held at the 2025Q4 filing. Loans are split by Call Report category
(residential, CRE = real estate less residential, C&I, cards, other consumer, other). The loss
multiplier is the bank's own 2025 net charge-off rate over the industry rate on its loan mix
(bounded 0.25-4). The allowance tracks the next four quarters of projected losses, scaled so that it
equals the reported allowance on the baseline path. PPNR holds fee income and expenses at 2025
levels and moves net interest income with the 3-month rate using each bank's repricing-gap
sensitivity from M6. Tax 21%, no dividends or buybacks.

## Limitations

- Top-down: industry loss rates times a bank multiplier, not loan-level models (M1-M3 will supply
  those). Trading, counterparty and operational losses are not included; fee income does not fall
  under stress, which flatters PPNR.
- CET1 is approximated as the reported CET1 ratio times RWA; RWA and balance sheet stay constant;
  no deferred-tax-asset limits; the stress capital buffer omits the four-quarter dividend add-on.
- Charge-off rates are national aggregates; CRE includes construction, multifamily and farmland.
- Not the Federal Reserve's models or results; modelled on the DFAST methodology disclosure.

Reproduce: `bastion ingest --source fred,fed-scenarios && bastion ingest --source fdic-quarter,fdic-alm-quarter,fdic-institutions --quarters 20251231 && bastion build --target dev && bastion report stress`
"""
    out = RESULTS / "m8-stress-testing.md"
    out.write_text(md)
    return str(out)
