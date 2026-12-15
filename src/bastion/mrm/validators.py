"""Validators: one function per inventory model, each re-running the model's evidence from the
lakehouse and grading it against stated thresholds. Thresholds are fixed here, before results are
seen, and changing one is a reviewed change.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from bastion.mrm.inventory import ModelEntry
from bastion.mrm.report import Validation, grade
from bastion.reports.common import connect
from quantval import (
    acerbi_szekely_z2,
    basel_traffic_light,
    christoffersen,
    hosmer_lemeshow,
    kupiec_pof,
    psi,
)
from quantval.backtest import Z2_RED, Z2_YELLOW

PSI_WARN, PSI_FAIL = 0.10, 0.25  # industry convention (e.g. Yurdakul 2018)
P_WARN, P_FAIL = 0.05, 0.01


def _p(x: float) -> str:
    return f"{x:.3f}"


# --------------------------------------------------------------------------- early warning
def validate_ews(entry: ModelEntry) -> Validation:
    from bastion.ews.model import CRISIS, LABEL, PRODUCTION, Y2023, evaluate, fit, window
    from bastion.reports.ews import load_features

    v = Validation(entry)
    fs = "camels_rate_run"
    df = load_features()
    train = window(df, Y2023.train_from, Y2023.train_to)
    feats = list(fit.__globals__["FEATURE_SETS"][fs])
    miss = float(train[feats].isna().mean().max())
    v.add(
        "data quality",
        "max missing share of any feature (2006-2019)",
        f"{miss:.1%}",
        "<= 20% / 40%",
        grade(miss, 0.20, 0.40, False),
    )
    pos = int(train[LABEL].sum())
    v.add(
        "data quality",
        "failure labels in training window",
        str(pos),
        ">= 100 / 30",
        grade(pos, 100, 30),
    )

    crisis = evaluate(df, CRISIS, fs)
    y23 = evaluate(df, Y2023, fs)
    for name, r in (("2010-12 (crisis tail)", crisis), ("2022-12-31 filings", y23)):
        oot, ins = r.out_of_time["logit"]["auc"], r.in_sample["logit"]["auc"]
        v.add(
            "discrimination",
            f"out-of-time AUC, logit, {name}",
            f"{oot:.3f} (in-sample {ins:.3f})",
            ">= 0.80 / 0.70",
            grade(oot, 0.80, 0.70),
            note=f"{r.out_of_time['logit']['positives']} failures in test",
        )
    gap = crisis.in_sample["logit"]["auc"] - crisis.out_of_time["logit"]["auc"]
    v.add(
        "discrimination",
        "in-sample minus out-of-time AUC (crisis)",
        f"{gap:+.3f}",
        "<= 0.05 / 0.10",
        grade(gap, 0.05, 0.10, False),
        note="overfitting check",
    )

    s = crisis.test_scores
    y = s[LABEL].astype(int).to_numpy()
    for col, label in (
        ("pd_logit", "prior-corrected PD"),
        ("p_logit", "raw balanced-weight score"),
    ):
        p = s[col].to_numpy()
        h, hp = hosmer_lemeshow(y, p)
        champion = col == "pd_logit"
        v.add(
            "calibration" if champion else "benchmarking",
            f"Hosmer-Lemeshow, {label} (crisis test)",
            f"H = {h:,.1f}, p = {hp:.3g}",
            f"p >= {P_WARN} / {P_FAIL}" if champion else "info",
            grade(hp, P_WARN, P_FAIL) if champion else "INFO",
            note="ADR 0013" if champion else "balanced class weights inflate raw scores",
        )
    pdm = s["pd_logit"].to_numpy()
    rel = pdm.mean() / max(y.mean(), 1e-12) - 1
    v.add(
        "calibration",
        "mean PD vs observed failure rate (crisis test)",
        f"{pdm.mean():.2%} vs {y.mean():.2%} ({rel:+.0%})",
        "abs rel err <= 30% / 60%",
        grade(abs(rel), 0.30, 0.60, False),
    )

    gbm_auc, log_auc = crisis.out_of_time["gbm"]["auc"], crisis.out_of_time["logit"]["auc"]
    v.add(
        "benchmarking",
        "challenger (monotone LightGBM) OOT AUC minus champion (crisis)",
        f"{gbm_auc - log_auc:+.3f}",
        "<= +0.03 / +0.06",
        grade(gbm_auc - log_auc, 0.03, 0.06, False),
        note="a much better challenger suggests the champion misses structure",
    )

    # stability: the production refresh (ADR 0013) scores the latest filings
    train = window(df, PRODUCTION.train_from, PRODUCTION.train_to)
    models = fit(train, fs)
    latest = df["repdte"].max()
    now = df[pd.to_datetime(df["repdte"]) == pd.Timestamp(latest)]
    sp = psi(models.score(train)["p_logit"], models.score(now)["p_logit"])
    v.add(
        "stability",
        f"score PSI, production window 2006-2024 vs {pd.Timestamp(latest).date()}",
        f"{sp:.3f}",
        f"<= {PSI_WARN} / {PSI_FAIL}",
        grade(sp, PSI_WARN, PSI_FAIL, False),
    )
    csi = {f: psi(train[f].dropna(), now[f].dropna()) for f in feats if now[f].notna().sum() > 100}
    worst = max(csi, key=lambda k: csi[k])
    v.add(
        "stability",
        "largest feature CSI",
        f"{worst} {csi[worst]:.3f}",
        f"<= {PSI_WARN} / {PSI_FAIL}",
        grade(csi[worst], PSI_WARN, PSI_FAIL, False),
    )

    yr = y23.test_scores
    failed = yr[yr[LABEL]]
    if len(failed):
        med = float(failed["pctile_logit"].median())
        v.add(
            "outcome analysis",
            "median risk percentile of banks failing within 4q of 2022-12-31",
            f"{med:.0%}",
            ">= 90% / 70%",
            grade(med, 0.90, 0.70),
            note=f"{len(failed)} banks",
        )
    v.notes.append("Scores come from the camels_rate_run feature set (M7 headline model).")
    return v


# --------------------------------------------------------------------------- market VaR
def validate_var(entry: ModelEntry) -> Validation:
    from bastion.market import backtest, factors, var
    from bastion.market.portfolio import load_book
    from bastion.reports.market import BT_END, BT_START

    v = Validation(entry)
    con = connect()
    md = factors.load(con)
    con.close()
    m = var.shock_matrix(md.shocks()).loc[BT_START:]
    nan_share = float(m.isna().mean().max())
    v.add(
        "data quality",
        "max missing share of any risk factor shock since 2007",
        f"{nan_share:.2%}",
        "<= 1% / 5%",
        grade(nan_share, 0.01, 0.05, False),
    )
    zcols = [c for c in m.columns if c.startswith("z")]
    stale = float((m[zcols].abs().sum(axis=1) == 0).mean())
    v.add(
        "data quality",
        "share of days with no curve move (stale data)",
        f"{stale:.2%}",
        "<= 2% / 5%",
        grade(stale, 0.02, 0.05, False),
    )

    bt = backtest.run(md, load_book(), BT_START, BT_END).frame
    for meth, role in (("fhs", "champion FHS"), ("hs", "challenger HS")):
        hits = backtest.exceptions(bt, meth)
        k = kupiec_pof(int(hits.sum()), len(hits), 0.99)
        c = christoffersen(hits, 0.99)
        if meth == "fhs":
            v.add(
                "outcome analysis",
                f"Kupiec POF, {role}, {len(hits):,} days",
                f"{int(hits.sum())} exceptions, p = {_p(k.p_value)}",
                f"p >= {P_WARN} / {P_FAIL}",
                grade(k.p_value, P_WARN, P_FAIL),
            )
            v.add(
                "outcome analysis",
                f"Christoffersen independence, {role}",
                f"p = {_p(c.p_ind)}",
                f"p >= {P_WARN} / {P_FAIL}",
                grade(c.p_ind, P_WARN, P_FAIL),
            )
        else:
            # the challenger is graded for information only: its failure is the evidence for the
            # champion's volatility filtering, not a defect of the champion
            v.add(
                "benchmarking",
                f"challenger HS: exceptions / Kupiec p / independence p ({len(hits):,} days)",
                f"{int(hits.sum())} / {_p(k.p_value)} / {_p(c.p_ind)}",
                "info (champion should beat it)",
                "INFO",
            )
        if meth == "fhs":
            last = hits[-250:]
            zone = basel_traffic_light(int(last.sum()))
            v.add(
                "outcome analysis",
                "Basel traffic light, champion, last 250 days",
                f"{int(last.sum())} ({zone.value})",
                "green / yellow",
                {"green": "PASS", "yellow": "WARN"}.get(zone.value, "FAIL"),
            )
            z2 = acerbi_szekely_z2(
                -bt["pnl"].to_numpy(), bt["var975_fhs"].to_numpy(), bt["es975_fhs"].to_numpy()
            )
            v.add(
                "outcome analysis",
                "Acerbi-Szekely Z2 ES test, champion",
                f"{z2:+.2f}",
                f">= {Z2_YELLOW} / {Z2_RED}",
                grade(z2, Z2_YELLOW, Z2_RED),
            )
    yrs = pd.to_datetime(bt["next_date"]).dt.year
    worst = bt.assign(hit=backtest.exceptions(bt, "fhs"), y=yrs).groupby("y")["hit"].sum()
    v.add(
        "stability",
        "worst calendar year exceptions, champion",
        f"{int(worst.max())} in {int(worst.idxmax())}",
        "<= 6 / 10 (approx. 250 days)",
        grade(float(worst.max()), 6, 10, False),
    )
    return v


# --------------------------------------------------------------------------- counterparty
def validate_ccr(entry: ModelEntry) -> Validation:
    from bastion.market.ccr import exposure, saccr
    from bastion.market.ccr.hull_white import HullWhite
    from bastion.market.ccr.swap import Swap, load_netting_set
    from bastion.reports.ccr import _inputs, _validation

    v = Validation(entry)
    curve, spread, _, model = _inputs()
    try:
        import QuantLib as ql  # noqa: N813

        diffs = []
        today = ql.Date(31, ql.December, 2025)
        ql.Settings.instance().evaluationDate = today
        dc, cal = ql.SimpleDayCounter(), ql.NullCalendar()
        dates = [today] + [today + ql.Period(int(round(t * 12)), ql.Months) for t in curve.t]
        zs = [float(curve.z[0])] + [float(z) for z in curve.z]
        h = ql.YieldTermStructureHandle(
            ql.ZeroCurve(dates, zs, dc, cal, ql.Linear(), ql.Continuous)
        )
        idx = ql.IborIndex(
            "X6M", ql.Period(6, ql.Months), 0, ql.USDCurrency(), cal, ql.Unadjusted, False, dc, h
        )
        for start, end, payer, rate in (
            (0, 10, True, 0.035),
            (2, 7, False, 0.04),
            (0, 30, True, 0.045),
        ):
            sched = ql.Schedule(
                today + ql.Period(12 * start, ql.Months),
                today + ql.Period(12 * end, ql.Months),
                ql.Period(6, ql.Months),
                cal,
                ql.Unadjusted,
                ql.Unadjusted,
                ql.DateGeneration.Forward,
                False,
            )
            sw = ql.VanillaSwap(
                ql.Swap.Payer if payer else ql.Swap.Receiver,
                1.0,
                sched,
                rate,
                dc,
                sched,
                idx,
                0.0,
                dc,
            )
            sw.setPricingEngine(ql.DiscountingSwapEngine(h))
            diffs.append(
                abs(Swap("t", 1.0, rate, float(start), float(end), payer).price(curve) - sw.NPV())
            )
        mx = max(diffs)
        v.add(
            "conceptual soundness",
            "swap pricer vs QuantLib, max abs diff per unit notional (3 swaps)",
            f"{mx:.1e}",
            "<= 1e-8 / 1e-6",
            grade(mx, 1e-8, 1e-6, False),
        )
    except ImportError:
        v.add(
            "conceptual soundness",
            "swap pricer vs QuantLib",
            "QuantLib not installed",
            "available",
            "WARN",
        )

    val_table, val = _validation(model, spread, 0.6)
    zmax = float(val_table["z-score"].abs().max())
    v.add(
        "conceptual soundness",
        "Monte Carlo discounted EE vs analytic Jamshidian, max abs z",
        f"{zmax:.2f}",
        "<= 3 / 4",
        grade(zmax, 3, 4, False),
    )
    zc = abs(val["cva_mc"] - val["cva_analytic"]) / val["cva_se"]
    v.add(
        "conceptual soundness",
        "CVA Monte Carlo vs semi-analytic, abs z",
        f"{zc:.2f}",
        "<= 3 / 4",
        grade(zc, 3, 4, False),
    )

    d3 = saccr.option_delta("put", True, 0.06, 0.05, 1.0)
    ex1 = saccr.ead(
        [
            saccr.IrTrade(10_000, 0.0, 10.0, 1.0, 30.0, "USD"),
            saccr.IrTrade(10_000, 0.0, 4.0, -1.0, -20.0, "USD"),
            saccr.IrTrade(5_000, 1.0, 11.0, d3, 50.0, "EUR", maturity=1.0),
        ]
    )
    v.add(
        "benchmarking",
        "SA-CCR vs BCBS 279 Example 1 EAD (569)",
        f"{ex1.ead:,.1f}",
        "within 1 / 5",
        grade(abs(ex1.ead - 569), 1, 5, False),
    )

    doc, swaps = load_netting_set()
    lgd = 1 - doc["counterparty"]["recovery"]
    cvas = []
    for scale in (0.75, 1.0, 1.25):
        mdl = HullWhite(model.a, model.sigma * scale, curve)
        sim = exposure.simulate(mdl, swaps, 4000, 20251231)
        cvas.append(exposure.cva_mc_se(sim, sim.netted()[:, sim.report_idx], spread, lgd)[0])
    mono = cvas[0] < cvas[1] < cvas[2]
    v.add(
        "sensitivity",
        "netted CVA at sigma x0.75 / x1 / x1.25 ($m), must rise with vol",
        " / ".join(f"{c / 1e6:.2f}" for c in cvas),
        "increasing",
        "PASS" if mono else "FAIL",
    )
    v.add(
        "conceptual soundness",
        "fitted mean reversion a",
        f"{model.a:.4f}",
        "> 0.001 (not at bound)",
        "PASS" if model.a > 0.0011 else "WARN",
        note="a at its lower bound means the fit wants no mean reversion",
    )
    return v


# --------------------------------------------------------------------------- IRRBB
def validate_irrbb(entry: ModelEntry) -> Validation:
    from bastion.alm import backtest
    from bastion.reports.alm import BACKTESTS, curve_at

    v = Validation(entry)
    con = connect()
    results = {}
    for t0, t1 in BACKTESTS:
        q = "select * from {} where repdte = ?"
        results[t0] = backtest.run(
            con.execute(q.format("alm_position"), [t0]).df(),
            con.execute(q.format("bank_quarter"), [t0]).df(),
            con.execute(q.format("bank_quarter"), [t1]).df(),
            curve_at(con, t0), curve_at(con, t1), t0, t1,
        )  # fmt: skip
    con.close()
    for t0, r in results.items():
        b, c = r.summary["pred_behavioural"], r.summary["pred_contractual"]
        yr = f"{t0[:4]}->{int(t0[:4]) + 1}"
        v.add(
            "data quality",
            f"banks in fair-value backtest, {yr}",
            f"{b['banks']:,}",
            ">= 1,000 / 300",
            grade(b["banks"], 1000, 300),
        )
        v.add(
            "outcome analysis",
            f"correlation predicted vs reported fair-value change, {yr}",
            f"{b['corr']:.2f}",
            ">= 0.50 / 0.30",
            grade(b["corr"], 0.50, 0.30),
        )
        err = b["aggregate_predicted_pct"] - b["aggregate_observed_pct"]
        v.add(
            "outcome analysis",
            f"aggregate predicted minus observed, {yr}",
            f"{err:+.1f}pp",
            "abs err <= 3pp / 5pp",
            grade(abs(err), 3, 5, False),
        )
        v.add(
            "benchmarking",
            f"challenger (contractual midpoints) correlation, {yr}",
            f"{c['corr']:.2f} vs champion {b['corr']:.2f}",
            "info",
            "INFO",
        )
    return v


# --------------------------------------------------------------------------- stress satellites
BT01_FIT_END = "1999-12-31"  # second out-of-time back-test (ADR 0013): the 2001 recession
BT01_PATH = ("2000-03-31", "2002-03-31")
ORDER_G = {"PASS": 0, "WARN": 1, "FAIL": 2}


def validate_stress(entry: ModelEntry) -> Validation:
    from bastion.reports.stress import BT_FIT_END, BT_JUMP, BT_PATH, FIRST_Q, LABEL, _load
    from bastion.stress import drivers, satellite
    from bastion.stress.projection import HORIZON, PORTFOLIOS

    v = Validation(entry)
    drv, nco, _, _ = _load()
    hist = drv["historic"]
    gaps = int(nco.loc[satellite.FIT_START :].isna().sum().sum())
    v.add(
        "data quality",
        "missing quarterly charge-off observations since 1991",
        str(gaps),
        "0 / 4",
        grade(gaps, 0, 4, False),
    )
    path = hist.loc[BT_PATH[0] : BT_PATH[1]]
    base, sa = drv["baseline"].loc[FIRST_Q:], drv["severely_adverse"].loc[FIRST_Q:]
    for p in PORTFOLIOS:
        full = satellite.fit(p, nco[p], hist)
        ok = all(np.sign(b) == satellite.SIGNS[k] for k, b in full.beta.items())
        v.add(
            "conceptual soundness",
            f"economic signs hold, {LABEL[p]}",
            ", ".join(full.beta),
            "all signs as expected",
            "PASS" if ok and full.beta else "FAIL",
            note=f"dropped: {', '.join(full.dropped) or 'none'}",
        )
        early = satellite.fit(p, nco[p], hist, end=BT_FIT_END)
        actual = satellite.cumulative_loss(nco[p].loc[path.index])
        pred = satellite.cumulative_loss(early.project(path, float(nco[p].loc[BT_JUMP])))
        rel = (pred - actual) / actual
        v.add(
            "outcome analysis",
            f"2008 back-test relative error, {LABEL[p]}",
            f"{rel:+.0%} ({pred:.2f}% vs {actual:.2f}%)",
            "abs err <= 30% / 60%",
            grade(abs(rel), 0.30, 0.60, False),
        )
        k08, x08 = satellite.range_exceedance(
            early, hist.loc[satellite.FIT_START : BT_FIT_END], path
        )
        v.add(
            "outcome analysis",
            f"2008 path outside the pre-2007 training range, {LABEL[p]}",
            f"{k08 or 'none'} {x08:.0%}",
            "info (explains back-test error)",
            "INFO",
        )
        e01 = satellite.fit(p, nco[p], hist, end=BT01_FIT_END)
        path01 = hist.loc[BT01_PATH[0] : BT01_PATH[1]]
        a01 = satellite.cumulative_loss(nco[p].loc[path01.index])
        p01 = satellite.cumulative_loss(e01.project(path01, float(nco[p].loc[BT01_FIT_END])))
        r01, d01 = (p01 - a01) / a01, abs(p01 - a01)
        g01 = min(
            grade(abs(r01), 0.30, 0.60, False),
            grade(d01, 0.25, 0.50, False),
            key=ORDER_G.__getitem__,
        )
        v.add(
            "outcome analysis",
            f"2001 recession back-test error, {LABEL[p]}",
            f"{r01:+.0%}, {p01 - a01:+.2f}pp ({p01:.2f}% vs {a01:.2f}%)",
            "abs err <= 30% / 60%, or <= 0.25pp / 0.5pp",
            g01,
            note="ADR 0013",
        )
        k26, x26 = satellite.range_exceedance(full, hist.loc[satellite.FIT_START :], sa)
        v.add(
            "conceptual soundness",
            f"Fed 2026 severely adverse drivers inside the training range, {LABEL[p]}",
            f"{k26 or 'all inside'} {x26:.0%} outside" if x26 else "all inside",
            "<= 0% / 25% of range",
            grade(x26, 0.0, 0.25, False),
            note="ADR 0013",
        )
        ch = satellite.fit_challenger(nco[p], hist, end=BT_FIT_END)
        crel = (satellite.cumulative_loss(ch.project(path, 0.0)) - actual) / actual
        v.add(
            "benchmarking",
            f"challenger back-test relative error, {LABEL[p]}",
            f"{crel:+.0%}",
            "info (compare champion)",
            "INFO",
        )
        losses = [
            satellite.cumulative_loss(
                full.project(drivers.blend(base, sa, k), float(nco[p].iloc[-1])).iloc[:HORIZON]
            )
            for k in (0.0, 1.0, 2.0)
        ]
        mono = losses[0] <= losses[1] <= losses[2]
        v.add(
            "sensitivity",
            f"9q loss rises with severity k=0/1/2, {LABEL[p]}",
            " / ".join(f"{x:.2f}%" for x in losses),
            "non-decreasing",
            "PASS" if mono else "FAIL",
        )
        drift = {k for k in early.beta} ^ {k for k in full.beta}
        v.add(
            "stability",
            f"driver set, fit to 2006 vs fit to 2025, {LABEL[p]}",
            "same" if not drift else f"differs: {', '.join(sorted(drift))}",
            "same",
            "PASS" if not drift else "WARN",
        )
    return v


# --------------------------------------------------------------------------- desk VaR
DESK_MIN_FORECASTS = (250, 50)
DESK_RECON_USDT = (1e-4, 1e-2)


def validate_desk(entry: ModelEntry) -> Validation:
    from bastion.market import desk
    from bastion.reports.desk import latest_log

    v = Validation(entry)
    p = latest_log()
    if p is None:
        v.add("data quality", "Tickforge paper log available", "none", "a verified run", "FAIL")
        return v
    try:
        log = desk.read_log(p)
        s = desk.summarise(log)
    except desk.ContractError as exc:
        v.add(
            "data quality",
            "log satisfies tickforge-paper-log/1",
            str(exc),
            "no contract error",
            "FAIL",
        )
        return v
    v.add("data quality", "log satisfies tickforge-paper-log/1 (hash chain, fields, replayed position)",
          f"{s['events']:,} events, hash {s['last_hash'][:12]}", "no contract error", "PASS")  # fmt: skip
    r = s["reconciliation_max_abs_usdt"]
    v.add("data quality", "replayed equity vs desk marks, max abs (USDT)", f"{r:.1e}",
          f"<= {DESK_RECON_USDT[0]:g} / {DESK_RECON_USDT[1]:g}", grade(r, *DESK_RECON_USDT, False))  # fmt: skip
    bt = s["backtest"]
    n = bt["observations"]
    v.add("outcome analysis", "one-minute VaR forecasts in the back-test", f"{n}",
          f">= {DESK_MIN_FORECASTS[0]} / {DESK_MIN_FORECASTS[1]}", grade(n, *DESK_MIN_FORECASTS))  # fmt: skip
    if "kupiec_p" in bt:
        v.add("outcome analysis", "Kupiec POF, 99% VaR", f"{bt['exceptions']} exceptions, p {_p(bt['kupiec_p'])}",
              f"p >= {P_WARN} / {P_FAIL}", grade(bt["kupiec_p"], P_WARN, P_FAIL))  # fmt: skip
        v.add("outcome analysis", "Christoffersen conditional coverage", _p(bt["christoffersen_cc_p"]),
              f"p >= {P_WARN} / {P_FAIL}", grade(bt["christoffersen_cc_p"], P_WARN, P_FAIL))  # fmt: skip
    v.add("benchmarking", "challenger exceptions (inventory-only VaR)",
          f"{bt['exceptions_inventory_var']} vs champion {bt['exceptions']}", "info", "INFO")  # fmt: skip
    v.add("benchmarking", "challenger exceptions (opening-position VaR)",
          f"{bt['exceptions_opening_position_var']} vs champion {bt['exceptions']}", "info", "INFO")  # fmt: skip
    v.add("outcome analysis", "desk limit breaches in the run", f"{s['limit_breaches']} of {len(s['limits'])}",
          "0 / 1", grade(s["limit_breaches"], 0, 1, False))  # fmt: skip
    v.notes.append(
        f"Run {p.parent.name}: {s['start'][:16]} to {s['end'][:16]} UTC, {s['fills']:,} fills."
    )
    return v


VALIDATORS: dict[str, Callable[[ModelEntry], Validation]] = {
    "desk-var": validate_desk,
    "ews-bank-failure": validate_ews,
    "market-var": validate_var,
    "ccr-exposure": validate_ccr,
    "alm-irrbb": validate_irrbb,
    "stress-satellites": validate_stress,
}
