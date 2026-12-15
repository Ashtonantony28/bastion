"""Risk API and dashboard (M12) against the CI lakehouse built from committed fixtures.

The fixture FRED series are monthly, so daily market history is replaced by a seeded synthetic
`MarketData`; everything else (banks, ALM, charge-offs, scenarios, inventory) is the real CI mart.
"""

from __future__ import annotations

import json
import subprocess
import sys
from functools import cached_property

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bastion import fixtures, paths
from bastion.api import dashboard, service
from bastion.api.app import _STRESS_CACHE, create_app, default_lakehouse
from bastion.api.data import Lakehouse
from bastion.market.ccr import saccr
from bastion.market.factors import NODES, MarketData

EQUITY = ["market", "buseq", "hlth", "money", "enrgy", "utils", "durbl", "manuf"]
FX = ["cad", "eur", "gbp", "jpy"]


def synthetic_market(n: int = 700, seed: int = 7) -> MarketData:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2023-12-29", periods=n)
    eq = pd.DataFrame(rng.normal(0, 0.011, (n, len(EQUITY))), idx, [f"equity_{c}" for c in EQUITY])
    fx = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0, 0.005, (n, len(FX))), axis=0)), idx, [f"fx_{c}" for c in FX]
    )
    base = 0.03 + 0.01 * np.log1p(NODES) / np.log1p(30)
    zero = pd.DataFrame(
        base + np.cumsum(rng.normal(0, 0.0005, (n, 1)), axis=0),
        idx,
        [f"z{x:g}" for x in NODES],
    )
    vix = pd.Series(18 + np.cumsum(rng.normal(0, 0.3, n)), idx).clip(lower=9)
    spread = pd.Series(0.02 + np.cumsum(rng.normal(0, 0.0003, n)), idx).clip(lower=0.005)
    return MarketData(idx, eq, fx, zero, vix, spread)


class FixtureLake(Lakehouse):
    @cached_property
    def market(self) -> MarketData:
        return synthetic_market()


@pytest.fixture(scope="module")
def lake(tmp_path_factory) -> FixtureLake:
    import os

    os.environ["BASTION_DATA"] = str(tmp_path_factory.mktemp("lake"))
    # a subprocess, because dbt-duckdb keeps its connection open in the calling process
    r = subprocess.run(
        [sys.executable, "-m", "bastion.cli", "build", "--target", "ci"], check=False
    )
    assert r.returncode == 0, "dbt build on fixtures failed"
    return FixtureLake(paths.warehouse_path("ci"))


@pytest.fixture(scope="module")
def client(lake):
    app = create_app()
    app.dependency_overrides[default_lakehouse] = lambda: lake
    _STRESS_CACHE.clear()
    yield TestClient(app)
    _STRESS_CACHE.clear()


BOOK = [
    {"type": "equity", "factor": "equity_buseq", "notional": 4e7},
    {"type": "bond", "coupon": 0.04, "maturity": 10.0, "notional": 4e7},
    {"type": "fx_forward", "factor": "fx_eur", "notional": 2.5e7},
    {"type": "option", "kind": "put", "strike": 0.95, "expiry": 0.25, "notional": 6e7},
]


def test_health_and_inventory(client):
    assert client.get("/health").json()["status"] == "ok"
    models = client.get("/models").json()
    assert {m["id"] for m in models} >= {"market-var", "ccr-exposure", "stress-satellites"}
    card = client.get("/models/market-var").json()
    assert card["card"]["pillar"] == "market"
    assert client.get("/models/nope").status_code == 404


@pytest.mark.parametrize("method", service.METHODS)
def test_var_every_method_matches_service(client, lake, method):
    r = client.post("/market/var", json={"positions": BOOK, "method": method})
    assert r.status_code == 200, r.text
    body = r.json()
    direct = service.var_es(lake.market, BOOK, None, method)
    assert body["var"] == pytest.approx(direct["var"]) and body["es"] >= body["var"] > 0
    assert body["asof"] == "2023-12-29"


def test_var_rejects_bad_requests(client):
    no_factor = {"positions": [{"type": "equity", "notional": 1e6}]}
    assert client.post("/market/var", json=no_factor).status_code == 422
    unknown = {"positions": [{"type": "equity", "factor": "equity_xyz", "notional": 1e6}]}
    assert client.post("/market/var", json=unknown).status_code == 422
    short = {"positions": BOOK, "asof": "2022-01-03"}
    assert "history" in client.post("/market/var", json=short).json()["detail"]


def test_backtest_counts_and_traffic_light(client):
    hits = [False] * 250
    for i in range(0, 250, 25):
        hits[i] = True  # 10 exceptions in 250 days: red zone
    body = client.post("/market/backtest", json={"exceptions": hits}).json()
    assert body["exceptions"] == 10 and body["expected"] == pytest.approx(2.5)
    assert body["traffic_light_last_250"] == "red" and body["kupiec_p"] < 0.01


def test_saccr_matches_library(client):
    trades = [
        {"notional": 1e8, "start": 0, "end": 10, "delta": 1, "mtm": 3e5},
        {"notional": 5e7, "start": 0, "end": 4, "delta": -1, "mtm": -1e5},
    ]
    body = client.post("/ccr/saccr", json={"trades": trades}).json()
    ref = saccr.ead([saccr.IrTrade(**t) for t in trades], collateral=0.0, margined=False)
    assert body["ead"] == pytest.approx(ref.ead) and body["ead"] > 0


def test_irrbb_for_fixture_bank(client):
    cert = fixtures.FIXTURE_FAILED_CERT
    r = client.get(f"/banks/{cert}/irrbb", params={"date": "2022-12-31"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["bcbs_caps"]["delta_eve_k"]) >= {"parallel_up", "parallel_down"}
    assert isinstance(body["run_prone"]["outlier"], bool)
    assert client.get("/banks/1/irrbb", params={"date": "2022-12-31"}).status_code == 404


def test_portfolio_losses_monotone_in_severity(client):
    lo = client.get("/stress/portfolio-losses", params={"severity": 0}).json()
    hi = client.get("/stress/portfolio-losses", params={"severity": 1.5}).json()
    assert hi["nine_quarter_loss_pct"]["all_loans"] > lo["nine_quarter_loss_pct"]["all_loans"]


def test_bank_stress_path_and_reverse(client, lake):
    cert = int(lake.largest_banks(lake.latest_filing(), 1)["cert"].iloc[0])
    body = client.get(f"/banks/{cert}/stress", params={"severity": 1.0}).json()
    assert len(body["path"]) >= 9 and body["min_cet1_ratio"] <= body["cet1_ratio_start"]
    k = body["breaking_severity"]
    assert k is None or k > 0
    base = client.get(f"/banks/{cert}/stress", params={"severity": 0, "reverse_test": False}).json()
    assert base["min_cet1_ratio"] >= body["min_cet1_ratio"] and base["breaking_severity"] is None
    assert client.get("/banks/1/stress").status_code == 404


def test_dashboard_refresh_is_deterministic_and_builds(lake, tmp_path):
    a = json.loads(dashboard.refresh(lake, tmp_path / "a.json").read_text())
    b = json.loads(dashboard.refresh(lake, tmp_path / "b.json").read_text())
    assert a["content_hash"] == b["content_hash"]
    assert set(a["market"]["var"]) == set(service.METHODS)
    assert a["stress"]["banks"], "fixture banks should be stressed"
    index = dashboard.build(tmp_path / "site", tmp_path / "a.json")
    page = index.read_text()
    assert "<html" in page and "Market risk" in page and "Stress test" in page
    assert "<script src=" not in page  # self-contained


def test_appetite_status_boundaries():
    from bastion.api.appetite import status

    assert status(1.0, 2.0, 3.0, "above") == "green"
    assert status(2.0, 2.0, 3.0, "above") == "amber"
    assert status(3.0, 2.0, 3.0, "above") == "red"
    assert status(8.0, 7.0, 4.5, "below") == "green"
    assert status(7.0, 7.0, 4.5, "below") == "amber"
    assert status(4.0, 7.0, 4.5, "below") == "red"
    assert status(None, 1, 2, "above") == "n/a"
    with pytest.raises(ValueError):
        status(1.0, 1, 2, "sideways")


def test_every_appetite_metric_has_a_calculation(lake, tmp_path):
    from bastion.api.appetite import evaluate

    data = json.loads(dashboard.refresh(lake, tmp_path / "d.json").read_text())
    readings = evaluate(data)
    assert {r.id for r in readings} >= {"trading_var", "saccr_ead", "min_cet1_severely_adverse"}
    assert all(r.status in ("green", "amber", "red", "n/a") for r in readings)


def test_cro_pack_html_and_summary(lake, tmp_path):
    from bastion.api import cro_pack

    dp = dashboard.refresh(lake, tmp_path / "d.json")
    (h,) = cro_pack.build(tmp_path / "pack", dp, pdf=False)
    page = h.read_text()
    assert "Overall risk appetite status" in page and "Model risk" in page
    assert "<script" not in page
    data = json.loads(dp.read_text())
    bullets = cro_pack.executive_summary(data, [])
    assert any("severely adverse" in b for b in bullets)


@pytest.mark.skipif(
    not __import__("bastion.api.cro_pack", fromlist=["x"]).find_chrome(), reason="no Chrome"
)
def test_cro_pack_pdf(lake, tmp_path):
    from bastion.api import cro_pack

    dp = dashboard.refresh(lake, tmp_path / "d.json")
    paths_ = cro_pack.build(tmp_path / "pack", dp, pdf=True)
    assert paths_[1].read_bytes()[:5] == b"%PDF-"
