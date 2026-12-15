"""Stress testing (M8): satellites, projection arithmetic, reverse stress search, drivers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bastion.stress import drivers, projection, reverse, satellite

Q = pd.date_range("1991-03-31", periods=140, freq="QE")


def _drivers(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ur = 5 + np.cumsum(rng.normal(0, 0.3, len(Q)))
    return pd.DataFrame(
        {
            "ur": ur,
            "ur_chg4": pd.Series(ur).diff(4).fillna(0).to_numpy(),
            "hpi_yoy": rng.normal(3, 5, len(Q)),
            "cre_yoy": rng.normal(2, 6, len(Q)),
            "bbb_spread": 2 + rng.normal(0, 0.5, len(Q)),
            "gdp": rng.normal(2, 2, len(Q)),
            "r3m": np.full(len(Q), 3.0),
        },
        index=Q,
    )


def _simulate(
    d: pd.DataFrame, const: float, rho: float, beta: dict[str, float], noise: float = 0.02
) -> pd.Series:
    rng = np.random.default_rng(1)
    y, prev = [], 1.0
    for _, x in d.iterrows():
        prev = const + rho * prev + sum(b * x[k] for k, b in beta.items()) + rng.normal(0, noise)
        y.append(prev)
    return pd.Series(y, index=d.index)


def test_satellite_recovers_coefficients():
    d = _drivers()
    nco = _simulate(d, 0.1, 0.8, {"ur_chg4": 0.3, "hpi_yoy": -0.02})
    s = satellite.fit("residential", nco, d)
    assert s.rho == pytest.approx(0.8, abs=0.03)
    assert s.beta["ur_chg4"] == pytest.approx(0.3, abs=0.03)
    assert s.beta["hpi_yoy"] == pytest.approx(-0.02, abs=0.005)
    assert s.n == 140 - 1 - 7  # first lag lost; seven pandemic quarters excluded


def test_wrong_sign_driver_is_dropped():
    d = _drivers(2)
    nco = _simulate(d, 0.5, 0.5, {"ur": -0.2})  # unemployment lowering losses: economically wrong
    s = satellite.fit("credit_card", nco, d)
    assert "ur" not in s.beta and "ur" in s.dropped
    assert all(np.sign(v) == satellite.SIGNS[k] for k, v in s.beta.items())


def test_projection_is_dynamic_and_floored():
    s = satellite.Satellite("x", -0.5, 0.5, {"ur": 0.1}, 1.0, 10, ())
    d = pd.DataFrame({"ur": [5.0, 5.0, 5.0]}, index=Q[:3])
    out = s.project(d, nco0=2.0)
    assert out.iloc[0] == pytest.approx(-0.5 + 0.5 * 2 + 0.5)
    assert out.iloc[1] == pytest.approx(-0.5 + 0.5 * out.iloc[0] + 0.5)
    s2 = satellite.Satellite("x", -5.0, 0.5, {}, 1.0, 10, ())
    assert (s2.project(d, 1.0) == 0.0).all()


def _bank(**kw) -> projection.Bank:
    base = dict(
        cert=1, name="Test", balances={p: 0.0 for p in projection.PORTFOLIOS},
        alll0=40.0, cet1_0=1000.0, rwa=10_000.0, nii0=400.0, nonii0=100.0, nonix0=300.0,
        nii_per_unit_rate=0.0,
    )  # fmt: skip
    base["balances"] = {**base["balances"], "c_and_i": 4000.0}
    base.update(kw)
    return projection.Bank(**base)


def test_projection_hand_calculation():
    b = _bank()
    n = projection.HORIZON + projection.LOOKAHEAD
    idx = pd.date_range("2026-03-31", periods=n, freq="QE")
    rates = pd.DataFrame({p: np.full(n, 0.0) for p in projection.PORTFOLIOS}, index=idx)
    rates["c_and_i"] = 4.0  # 4% annual -> 40 per quarter on 4,000
    cov = projection.coverage_for(b, rates)
    assert cov == pytest.approx(40.0 / 160.0)
    path = projection.project(b, rates, pd.Series(3.0, index=idx), 3.0, cov)
    q1 = path.frame.iloc[0]
    assert q1["nco"] == pytest.approx(40.0)
    assert q1["provision"] == pytest.approx(40.0)  # allowance unchanged: flat losses
    assert q1["ppnr"] == pytest.approx(100 + 25 - 75)
    assert q1["net_income"] == pytest.approx((50 - 40) * (1 - projection.TAX))
    assert q1["cet1_ratio"] == pytest.approx(100 * (1000 + 7.9) / 10_000)


def test_rate_path_moves_nii_asymmetrically():
    b = _bank(nii_per_unit_rate=1000.0, nii_per_unit_rate_down=500.0)
    assert b.nii_change(0.01) == pytest.approx(10.0)
    assert b.nii_change(-0.01) == pytest.approx(-5.0)


def test_reverse_bisection():
    k = reverse.breaking_severity(lambda kk: 12.0 - 2.0 * kk, 4.5)
    assert k == pytest.approx(3.75, abs=1e-3)
    assert reverse.breaking_severity(lambda kk: 12.0, 4.5) is None
    assert reverse.breaking_severity(lambda kk: 4.0, 4.5) == 0.0


def test_driver_derivation_and_blend():
    idx = pd.date_range("2024-03-31", periods=8, freq="QE")
    w = pd.DataFrame(
        {"ur": np.arange(8.0), "gdp": 1.0, "r3m": 4.0, "y10": 4.0, "bbb": 5.5,
         "hpi": 100 * 1.01 ** np.arange(8), "cre_px": 100.0},
        index=idx,
    )  # fmt: skip
    d = drivers.derive(w)
    assert d["bbb_spread"].iloc[0] == pytest.approx(1.5)
    assert d["hpi_yoy"].iloc[4] == pytest.approx(100 * 4 * np.log(1.01))
    assert d["ur_chg4"].iloc[5] == pytest.approx(4.0)
    base, stress = d.fillna(0), d.fillna(0) * 2
    assert drivers.blend(base, stress, 0.0).equals(base)
    assert np.allclose(drivers.blend(base, stress, 1.0), stress)


def test_range_exceedance_measures_extrapolation():
    import pandas as pd

    from bastion.stress.satellite import Satellite, range_exceedance

    sat = Satellite("x", 0.0, 0.0, {"hpi_yoy": -0.1}, 0.5, 10, ())
    train = pd.DataFrame({"hpi_yoy": [-1.0, 0.0, 9.0]})
    assert range_exceedance(sat, train, pd.DataFrame({"hpi_yoy": [0.0, 5.0]})) == ("", 0.0)
    k, x = range_exceedance(sat, train, pd.DataFrame({"hpi_yoy": [-6.0, 2.0]}))
    assert k == "hpi_yoy" and abs(x - 0.5) < 1e-12
