"""Macro drivers from the Fed supervisory scenario tables (historic, baseline, severely adverse).

Fitting and projection use the same source (the Fed's own historic table and scenario paths), so a
driver means the same thing in-sample and under a scenario. All rates are percent; growth rates
are annualised percent as published, except the price indices, which become log changes over
four quarters (percent).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VINTAGE = 2026
FED = {
    "ur": "Unemployment rate",
    "gdp": "Real GDP growth",
    "r3m": "3-month Treasury rate",
    "y10": "10-year Treasury yield",
    "bbb": "BBB corporate yield",
    "hpi": "House Price Index (Level)",
    "cre_px": "Commercial Real Estate Price Index (Level)",
}
SCENARIOS = ("baseline", "severely_adverse")


def _wide(long: pd.DataFrame) -> pd.DataFrame:
    w = long.pivot_table(index="quarter_end", columns="variable", values="value", aggfunc="first")
    w.index = pd.to_datetime(w.index)
    return w.rename(columns={v: k for k, v in FED.items()})[list(FED)].sort_index()


def derive(w: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=w.index)
    out["ur"] = w["ur"]
    out["ur_chg4"] = w["ur"] - w["ur"].shift(4)
    out["gdp"] = w["gdp"]
    out["r3m"] = w["r3m"]
    out["bbb_spread"] = w["bbb"] - w["y10"]
    out["hpi_yoy"] = 100 * np.log(w["hpi"] / w["hpi"].shift(4))
    out["cre_yoy"] = 100 * np.log(w["cre_px"] / w["cre_px"].shift(4))
    return out


def load(con, vintage: int = VINTAGE) -> dict[str, pd.DataFrame]:
    """{'historic': drivers, 'baseline': history + baseline path, 'severely_adverse': ...}."""
    q = "select scenario, quarter_end, variable, value from scenario_paths where vintage_year = ?"
    long = con.execute(q, [vintage]).df()
    hist = _wide(long[long["scenario"] == "historic"])
    out = {"historic": derive(hist)}
    for s in SCENARIOS:
        path = _wide(long[long["scenario"] == s])
        joined = pd.concat([hist[hist.index < path.index.min()], path])
        out[s] = derive(joined)
    return out


def blend(base: pd.DataFrame, stress: pd.DataFrame, k: float) -> pd.DataFrame:
    """Scenario at severity k: baseline + k * (severely adverse - baseline)."""
    return base + k * (stress - base)
