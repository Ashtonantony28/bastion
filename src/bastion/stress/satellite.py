"""Portfolio net charge-off satellites: NCO_t = c + rho * NCO_{t-1} + beta' x_t.

- Drivers per portfolio are fixed a priori (CANDIDATES) with expected signs (SIGNS). A variable
  whose fitted coefficient has the wrong sign is dropped and the model refitted (economic-sign
  constraint); the persistence term is kept only inside [0, 1).
- The fit window excludes the pandemic quarters (2020Q2-2021Q4), when unemployment spiked under
  income support and losses fell; including them would bias the unemployment loading toward zero.
- Projection is dynamic (projected NCO feeds the lag) and floored at zero.
- Challenger: a static one-variable model in the unemployment rate (no lag), for the 2008
  back-test.
Modelled on the Fed's DFAST methodology disclosure (top-down satellite form), not a replica of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

CANDIDATES: dict[str, tuple[str, ...]] = {
    "residential": ("ur", "ur_chg4", "hpi_yoy"),
    "cre": ("ur", "ur_chg4", "cre_yoy"),
    "c_and_i": ("ur", "ur_chg4", "bbb_spread", "gdp"),
    "credit_card": ("ur", "ur_chg4", "gdp"),
    "other_consumer": ("ur", "ur_chg4", "gdp"),
    "all_loans": ("ur", "ur_chg4", "hpi_yoy", "bbb_spread"),
}
SIGNS = {"ur": 1, "ur_chg4": 1, "hpi_yoy": -1, "cre_yoy": -1, "bbb_spread": 1, "gdp": -1}
EXCLUDE = ("2020-06-30", "2021-12-31")
FIT_START = "1991-03-31"


@dataclass(frozen=True)
class Satellite:
    portfolio: str
    const: float
    rho: float
    beta: dict[str, float]
    r2: float
    n: int
    dropped: tuple[str, ...]

    def project(self, drivers: pd.DataFrame, nco0: float) -> pd.Series:
        prev, out = nco0, []
        for _, x in drivers.iterrows():
            v = self.const + self.rho * prev + sum(b * x[k] for k, b in self.beta.items())
            prev = max(v, 0.0)
            out.append(prev)
        return pd.Series(out, index=drivers.index, name=self.portfolio)


def _sample(nco: pd.Series, drivers: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    df = pd.DataFrame({"y": nco, "lag": nco.shift(1)}).join(drivers, how="inner")
    df = df.loc[start:end].dropna()
    excl = (df.index >= EXCLUDE[0]) & (df.index <= EXCLUDE[1])
    return df[~excl]


def fit(
    portfolio: str,
    nco: pd.Series,
    drivers: pd.DataFrame,
    start: str = FIT_START,
    end: str = "2025-12-31",
) -> Satellite:
    df = _sample(nco, drivers, start, end)
    use, dropped = list(CANDIDATES[portfolio]), []
    while True:
        res = sm.OLS(df["y"], sm.add_constant(df[["lag", *use]])).fit()
        wrong = [k for k in use if np.sign(res.params[k]) != SIGNS[k]]
        if not wrong:
            break
        worst = max(wrong, key=lambda k: abs(res.tvalues[k]))
        use.remove(worst)
        dropped.append(worst)
    rho = float(np.clip(res.params["lag"], 0.0, 0.99))
    return Satellite(
        portfolio,
        float(res.params["const"]),
        rho,
        {k: float(res.params[k]) for k in use},
        float(res.rsquared),
        int(res.nobs),
        tuple(dropped),
    )


def fit_challenger(
    nco: pd.Series, drivers: pd.DataFrame, start: str = FIT_START, end: str = "2025-12-31"
) -> Satellite:
    df = _sample(nco, drivers, start, end)
    res = sm.OLS(df["y"], sm.add_constant(df[["ur"]])).fit()
    return Satellite(
        "challenger",
        float(res.params["const"]),
        0.0,
        {"ur": float(res.params["ur"])},
        float(res.rsquared),
        int(res.nobs),
        (),
    )


def adf_pvalue(x: pd.Series) -> float:
    return float(adfuller(x.dropna(), autolag="AIC", result_object=False)[1])


def cumulative_loss(rates_pct: pd.Series) -> float:
    """Cumulative loss over the path, percent of (constant) balance: sum of quarterly rates / 4."""
    return float(rates_pct.sum() / 4.0)


def range_exceedance(
    sat: Satellite, train: pd.DataFrame, scenario: pd.DataFrame
) -> tuple[str, float]:
    """Largest distance of a scenario driver outside its training range, as a share of that range
    (0 = inside). A satellite is linear, so far outside its range it extrapolates (ADR 0013)."""
    worst, share = "", 0.0
    for k in sat.beta:
        lo, hi = float(train[k].min()), float(train[k].max())
        width = max(hi - lo, 1e-12)
        out = max(lo - float(scenario[k].min()), float(scenario[k].max()) - hi, 0.0) / width
        if out > share:
            worst, share = k, out
    return worst, share
