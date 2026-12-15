"""Risk calculations behind the API and the dashboard. Each function composes the validated model
code (market, ccr, alm, stress) and adds no modelling of its own, so the M11 validation covers it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bastion.alm.balance_sheet import BCBS_CAPS, RUN_PRONE, build_position
from bastion.alm.curves import ZeroCurve
from bastion.alm.irrbb import eve, nii_sensitivity, outlier_ratio
from bastion.alm.shocks import USD_PARALLEL
from bastion.market import var
from bastion.market.backtest import state_at
from bastion.market.ccr import saccr
from bastion.market.factors import MarketData
from bastion.stress import drivers, projection, reverse, satellite
from bastion.stress.projection import CET1_MIN, HORIZON, PORTFOLIOS
from quantval import basel_traffic_light, christoffersen, kupiec_pof

METHODS = ("hs", "fhs", "delta_normal", "monte_carlo")
VAR_WINDOW = 500
STRESS_FIRST_Q = "2026-03-31"
INDUSTRY_YEAR = 4  # quarters of industry loss history used for the bank loss multiplier


# --------------------------------------------------------------------------- market risk
def var_es(
    md: MarketData,
    book: list[dict],
    asof: str | None,
    method: str,
    alpha: float = 0.99,
    window: int = VAR_WINDOW,
) -> dict:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    m = var.shock_matrix(md.shocks())
    d = pd.Timestamp(asof) if asof else m.index[-1]
    if d not in m.index:
        d = m.index[m.index.searchsorted(d, side="right") - 1]
    i = m.index.get_loc(d)
    if i + 1 < window:
        raise ValueError(f"need {window} days of history before {d.date()}, have {i + 1}")
    w = m.iloc[i - window + 1 : i + 1]
    st = state_at(md, d)
    if method == "delta_normal":
        v, es = var.delta_normal(book, st, w, alpha)
    else:
        if method == "hs":
            pnl = var.hs(book, st, w)
        elif method == "fhs":
            vol = var.ewma_vol(m)
            pnl = var.fhs(book, st, w, vol, vol.loc[d])
        else:
            pnl = var.monte_carlo(book, st, w)
        v, es = var.var_es(pnl, alpha)
    return {
        "asof": str(d.date()),
        "method": method,
        "alpha": alpha,
        "window_days": window,
        "var": v,
        "es": es,
    }


def backtest_stats(hits: list[bool] | np.ndarray, alpha: float = 0.99) -> dict:
    h = np.asarray(hits, dtype=bool)
    if len(h) < 2:
        raise ValueError("need at least two observations")
    k = kupiec_pof(int(h.sum()), len(h), alpha)
    c = christoffersen(h, alpha)
    last = h[-250:]
    return {
        "observations": int(len(h)),
        "exceptions": int(h.sum()),
        "expected": float((1 - alpha) * len(h)),
        "kupiec_p": k.p_value,
        "christoffersen_independence_p": c.p_ind,
        "conditional_coverage_p": c.p_cc,
        "traffic_light_last_250": basel_traffic_light(int(last.sum())).value
        if len(h) >= 250
        else None,
    }


# --------------------------------------------------------------------------- counterparty
def saccr_ead(
    trades: list[saccr.IrTrade],
    margined: bool,
    collateral: float,
    threshold: float,
    mta: float,
    nica: float,
    mpor_days: int,
) -> dict:
    r = saccr.ead(
        trades,
        collateral=collateral,
        margined=margined,
        threshold=threshold,
        mta=mta,
        nica=nica,
        mpor_days=mpor_days,
    )
    return {
        "rc": r.rc,
        "addon": r.addon,
        "multiplier": r.multiplier,
        "ead": r.ead,
        "effective_notional": r.effective_notional,
    }


# --------------------------------------------------------------------------- IRRBB
def bank_irrbb(alm_row: pd.Series, curve: ZeroCurve) -> dict:
    out: dict = {}
    for label, nmd in (("bcbs_caps", BCBS_CAPS), ("run_prone", RUN_PRONE)):
        pos = build_position(alm_row, nmd)
        res = eve(pos, curve)
        t1 = pos.tier1
        out[label] = {
            "base_eve_k": res.base_eve,
            "delta_eve_k": res.delta,
            "delta_eve_to_tier1": {k: (v / t1 if t1 > 0 else None) for k, v in res.delta.items()},
            "worst_scenario": res.worst()[0],
            "outlier_ratio": outlier_ratio(pos, res),
            "outlier": bool(outlier_ratio(pos, res) > 0.15),
            "nii_up200_k": nii_sensitivity(pos, up=True),
            "nii_down200_k": nii_sensitivity(pos, up=False),
        }
    out["securities_bucket_coverage"] = build_position(alm_row).securities_coverage
    return out


# --------------------------------------------------------------------------- stress
@dataclass(frozen=True)
class StressModel:
    sats: dict[str, satellite.Satellite]
    nco: pd.DataFrame
    drivers: dict[str, pd.DataFrame]

    @classmethod
    def fit(cls, drv: dict[str, pd.DataFrame], nco: pd.DataFrame) -> StressModel:
        return cls({p: satellite.fit(p, nco[p], drv["historic"]) for p in PORTFOLIOS}, nco, drv)

    @property
    def jump_off(self) -> pd.Timestamp:
        return pd.Timestamp(self.nco.dropna().index.max())

    def scenario(self, severity: float) -> pd.DataFrame:
        base = self.drivers["baseline"].loc[STRESS_FIRST_Q:]
        sa = self.drivers["severely_adverse"].loc[STRESS_FIRST_Q:]
        return drivers.blend(base, sa, severity)

    def rates(self, severity: float) -> pd.DataFrame:
        nco0 = {p: float(self.nco[p].loc[self.jump_off]) for p in PORTFOLIOS}
        return projection.loss_rates(self.sats, self.scenario(severity), nco0)

    def portfolio_losses(self, severity: float) -> dict[str, float]:
        r = self.rates(severity)
        return {p: satellite.cumulative_loss(r[p].iloc[:HORIZON]) for p in PORTFOLIOS}


def stress_bank(
    model: StressModel,
    bank_row: pd.Series,
    alm_row: pd.Series | None,
    severity: float,
    reverse_test: bool = True,
) -> dict:
    up = down = 0.0
    if alm_row is not None:
        pos = build_position(alm_row)
        up, down = (
            nii_sensitivity(pos, up=True) / USD_PARALLEL,
            nii_sensitivity(pos, up=False) / -USD_PARALLEL,
        )
    b = projection.bank_from_row(bank_row, str(bank_row.get("name", bank_row["cert"])), up, down)
    ind = model.nco.loc[: model.jump_off].iloc[-INDUSTRY_YEAR:].mean()
    mix = sum(b.balances[p] * ind[p] for p in PORTFOLIOS) / max(sum(b.balances.values()), 1.0)
    own = 100 * float(bank_row["ntlnls"] or 0.0) / float(bank_row["lnlsgr"])
    b = projection.Bank(
        **{
            **b.__dict__,
            "multiplier": float(np.clip(own / mix, *projection.MULT_BOUNDS)) if mix > 0 else 1.0,
        }
    )
    r3m0 = float(model.drivers["historic"].loc[: model.jump_off, "r3m"].iloc[-1])
    cov = projection.coverage_for(b, model.rates(0.0))

    def run(k: float) -> projection.Path:
        d = model.scenario(k)
        return projection.project(b, model.rates(k), d["r3m"], r3m0, cov)

    path = run(severity)
    f = path.frame.reset_index()
    f["quarter_end"] = f["quarter_end"].astype(str).str[:10]
    k_break = (
        reverse.breaking_severity(lambda k: run(k).min_cet1_ratio, CET1_MIN)
        if reverse_test
        else None
    )
    return {
        "cert": b.cert,
        "name": b.name,
        "severity": severity,
        "cet1_ratio_start": b.cet1_ratio0,
        "min_cet1_ratio": path.min_cet1_ratio,
        "stress_capital_buffer": path.scb,
        "loss_multiplier": b.multiplier,
        "breaches_minimum": path.min_cet1_ratio < CET1_MIN,
        "breaking_severity": k_break,
        "path": f.to_dict(orient="records"),
    }
