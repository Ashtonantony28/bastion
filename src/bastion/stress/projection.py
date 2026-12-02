"""Nine-quarter capital projection for one bank under a scenario (DFAST-style, simplified).

Per quarter t = 1..9, balance sheet and RWA held constant at the jump-off filing:
  NCO_t       = sum_p balance_p * rate_p,t / 4 * bank_multiplier
  ALLL_t      = coverage * (expected NCO over quarters t+1..t+4)   (reserve tracks forward losses)
  provision_t = NCO_t + ALLL_t - ALLL_{t-1}
  PPNR_t      = NII_0/4 + s * (r3m_t - r3m_0)/4 + NONII_0/4 - NONIX_0/4  (s differs up/down)
  net income  = (PPNR_t - provision_t) * (1 - tax)
  CET1_t      = CET1_{t-1} + net income  (no dividends or buybacks: capital actions are omitted)
coverage is set so that ALLL_0 equals the jump-off allowance under the baseline path. s is the
bank's 12-month NII sensitivity per unit parallel rate move from the M6 repricing-gap model.
The stress capital buffer is max(2.5%, CET1 ratio_0 - minimum projected CET1 ratio) without the
dividend add-on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bastion.stress.satellite import Satellite

HORIZON = 9
LOOKAHEAD = 4
TAX = 0.21
CET1_MIN = 4.5
SCB_FLOOR = 2.5
MULT_BOUNDS = (0.25, 4.0)
PORTFOLIOS = ("residential", "cre", "c_and_i", "credit_card", "other_consumer", "all_loans")


@dataclass(frozen=True)
class Bank:
    cert: int
    name: str
    balances: dict[str, float]  # $000 by portfolio ('all_loans' = loans not in another bucket)
    alll0: float
    cet1_0: float
    rwa: float
    nii0: float  # annual
    nonii0: float
    nonix0: float
    nii_per_unit_rate: float  # $000 change in annual NII per +1.00 (100%) parallel move up
    multiplier: float = 1.0
    nii_per_unit_rate_down: float | None = None  # same, for falling rates (defaults to up)

    def nii_change(self, d_rate: float) -> float:
        """Annual NII change for a parallel move d_rate (decimal)."""
        down = (
            self.nii_per_unit_rate
            if self.nii_per_unit_rate_down is None
            else self.nii_per_unit_rate_down
        )
        return (self.nii_per_unit_rate if d_rate >= 0 else down) * d_rate

    @property
    def cet1_ratio0(self) -> float:
        return 100 * self.cet1_0 / self.rwa


def bank_from_row(
    r: pd.Series,
    name: str,
    nii_per_unit_rate: float = 0.0,
    nii_per_unit_rate_down: float | None = None,
) -> Bank:
    g = lambda c: float(r.get(c, 0.0) or 0.0)  # noqa: E731
    lncon, lncrcd, lnre, lnreres = g("lncon"), g("lncrcd"), g("lnre"), g("lnreres")
    bal = {
        "residential": lnreres,
        "cre": max(lnre - lnreres, 0.0),
        "c_and_i": g("lnci"),
        "credit_card": lncrcd,
        "other_consumer": max(lncon - lncrcd, 0.0),
    }
    bal["all_loans"] = max(g("lnlsgr") - sum(bal.values()), 0.0)
    rwa = g("rwajt")
    return Bank(
        cert=int(r["cert"]),
        name=name,
        balances=bal,
        alll0=g("lnatres"),
        cet1_0=g("idt1cer") / 100 * rwa,
        rwa=rwa,
        nii0=g("intinc") - g("eintexp"),
        nonii0=g("nonii"),
        nonix0=g("nonix"),
        nii_per_unit_rate=nii_per_unit_rate,
        nii_per_unit_rate_down=nii_per_unit_rate_down,
    )


def loss_rates(
    sats: dict[str, Satellite], drivers: pd.DataFrame, nco0: dict[str, float]
) -> pd.DataFrame:
    """Projected annualised NCO rates (%) per portfolio over the scenario quarters."""
    return pd.DataFrame({p: sats[p].project(drivers, nco0[p]) for p in PORTFOLIOS})


def bank_nco(bank: Bank, rates: pd.DataFrame) -> pd.Series:
    w = pd.Series(bank.balances)[list(rates.columns)]
    return (rates * w).sum(axis=1) / 100 / 4 * bank.multiplier


@dataclass(frozen=True)
class Path:
    frame: pd.DataFrame  # per-quarter projection
    min_cet1_ratio: float
    scb: float


def project(bank: Bank, rates: pd.DataFrame, r3m: pd.Series, r3m0: float, coverage: float) -> Path:
    """rates and r3m cover at least HORIZON + LOOKAHEAD scenario quarters (the Fed tables have 13)."""
    nco = bank_nco(bank, rates)
    n = min(len(nco), HORIZON + LOOKAHEAD)
    fwd = np.array([nco.iloc[t + 1 : t + 1 + LOOKAHEAD].sum() for t in range(n)])
    alll_prev, cet1, rows = bank.alll0, bank.cet1_0, []
    for t in range(HORIZON):
        alll = coverage * fwd[t]
        prov = float(nco.iloc[t]) + alll - alll_prev
        nii = bank.nii0 / 4 + bank.nii_change((float(r3m.iloc[t]) - r3m0) / 100) / 4
        ppnr = nii + bank.nonii0 / 4 - bank.nonix0 / 4
        ni = (ppnr - prov) * (1 - TAX)
        cet1 += ni
        rows.append(
            {
                "quarter_end": nco.index[t],
                "nco": float(nco.iloc[t]),
                "provision": prov,
                "alll": alll,
                "ppnr": ppnr,
                "net_income": ni,
                "cet1": cet1,
                "cet1_ratio": 100 * cet1 / bank.rwa,
            }
        )
        alll_prev = alll
    f = pd.DataFrame(rows).set_index("quarter_end")
    mn = float(min(f["cet1_ratio"].min(), bank.cet1_ratio0))
    return Path(f, mn, max(SCB_FLOOR, bank.cet1_ratio0 - mn))


def coverage_for(bank: Bank, base_rates: pd.DataFrame) -> float:
    """Allowance / baseline expected NCO over the first four scenario quarters."""
    expected = float(bank_nco(bank, base_rates).iloc[:LOOKAHEAD].sum())
    return bank.alll0 / expected if expected > 0 else 0.0
