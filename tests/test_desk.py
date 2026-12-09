"""Tickforge desk contract (M12, ADR 0012) on seeded synthetic logs written in the exact
tickforge-paper-log/1 format (hash-chained JSON lines, Tickforge's own serialisation)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from bastion.market import desk

S = desk.SCALE
LIMITS = {
    "max_position_btc": 0.01,
    "max_notional_usdt": 1500,
    "var99_1m_usdt": 3.0,
    "max_drawdown_usdt": 25.0,
}


def write_log(path, minutes: int = 120, seed: int = 3, vol: float = 0.0008, lot: int = 100_000):
    """A random-walk mid with fills on both sides, marked every minute, as Tickforge writes it."""
    rng = np.random.default_rng(seed)
    prev, lines = "0" * 64, []

    def log(t, ev, **kw):
        nonlocal prev
        body = json.dumps({"t": t, "ev": ev, **kw}, separators=(",", ":"), sort_keys=True)
        h = hashlib.sha256((prev + body).encode()).hexdigest()
        lines.append(json.dumps({"h": h, "prev": prev, "b": body}, separators=(",", ":")))
        prev = h

    t0, mid, pos, cash, fills = 1_796_834_200_000_000_000, 50_000.0, 0, 0.0, 0
    for m in range(minutes):
        for k in range(4):
            t = t0 + m * 60_000_000_000 + k * 10_000_000_000
            mid *= float(np.exp(rng.normal(0, vol / 2)))
            side = "B" if (rng.random() < 0.5 and pos < 5 * lot) or pos <= -5 * lot else "S"
            px = int(round((mid - 0.5 if side == "B" else mid + 0.5) * 100)) * 1_000_000
            log(t, "quote", side=side, px=px)
            sgn = 1 if side == "B" else -1
            pos += sgn * lot
            cash -= sgn * px / S * lot / S
            fills += 1
            log(t + 1, "fill", side=side, px=px, qty=lot, why="queue", pos=pos, mid=round(mid, 4))
        t = t0 + (m + 1) * 60_000_000_000 - 1
        log(t, "mark", pos=pos, equity=round(cash + pos / S * mid, 6), fees=0.0, fills=fills,
            mid=round(mid, 4), sigma=1.0)  # fmt: skip
    path.write_text("\n".join(lines) + "\n")
    return path


def test_reads_and_reconciles(tmp_path):
    log = desk.read_log(write_log(tmp_path / "paper.log"))
    m = desk.reconstruct(log)
    assert len(m) == 120 and log.last_hash != "0" * 64
    assert (m["equity"] - m["equity_desk"]).abs().max() < 1e-5


def test_tampered_line_breaks_chain(tmp_path):
    p = write_log(tmp_path / "paper.log")
    lines = p.read_text().splitlines()
    e = json.loads(lines[5])
    e["b"] = e["b"].replace('"qty":100000', '"qty":200000')
    lines[5] = json.dumps(e, separators=(",", ":"))
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(desk.ContractError, match="hash chain"):
        desk.read_log(p)


def test_position_mismatch_is_a_contract_error(tmp_path):
    p = tmp_path / "paper.log"
    body = json.dumps({"t": 1, "ev": "fill", "side": "B", "px": 5 * S, "qty": 10, "why": "x", "pos": 99},
                      separators=(",", ":"), sort_keys=True)  # fmt: skip
    h = hashlib.sha256(("0" * 64 + body).encode()).hexdigest()
    p.write_text(json.dumps({"h": h, "prev": "0" * 64, "b": body}) + "\n")
    with pytest.raises(desk.ContractError, match="replayed"):
        desk.reconstruct(desk.read_log(p))


def test_missing_field_rejected(tmp_path):
    p = tmp_path / "paper.log"
    body = json.dumps({"t": 1, "ev": "mark", "pos": 0}, separators=(",", ":"), sort_keys=True)
    h = hashlib.sha256(("0" * 64 + body).encode()).hexdigest()
    p.write_text(json.dumps({"h": h, "prev": "0" * 64, "b": body}) + "\n")
    with pytest.raises(desk.ContractError, match="lacks"):
        desk.read_log(p)


def test_attribution_sums_to_pnl_and_var_backtests(tmp_path):
    log = desk.read_log(write_log(tmp_path / "paper.log", minutes=400))
    m = desk.reconstruct(log)
    r = desk.risk(m)
    assert np.allclose(r["spread_pnl"] + r["inventory_pnl"], r["pnl"])
    assert (r["var"] >= 0).all()
    s = desk.summarise(log, limits=LIMITS)
    # the synthetic desk's P&L is inventory risk plus a positive half-spread, so 99% VaR holds
    assert s["backtest"]["exceptions"] <= 0.05 * s["backtest"]["observations"]
    assert s["spread_pnl_usdt"] > 0


def test_limit_breach_detected(tmp_path):
    log = desk.read_log(write_log(tmp_path / "paper.log", lot=400_000))  # inventory up to 0.02 BTC
    s = desk.summarise(log, limits=LIMITS)
    by = {c["limit"]: c for c in s["limits"]}
    assert by["max_position_btc"]["breach"] and s["limit_breaches"] >= 1


def test_limits_file_matches_contract():
    lim = desk.load_limits()
    assert set(lim) == set(LIMITS)


def test_opening_position_var_underforecasts_active_desk(tmp_path):
    s = desk.summarise(desk.read_log(write_log(tmp_path / "paper.log", minutes=400)), limits=LIMITS)
    assert s["backtest"]["exceptions_opening_position_var"] >= s["backtest"]["exceptions"]


def test_desk_report_and_dashboard_section(tmp_path, monkeypatch):
    from bastion.api import dashboard
    from bastion.reports import common
    from bastion.reports import desk as desk_report

    monkeypatch.setattr(desk_report, "RESULTS", tmp_path)
    monkeypatch.setattr(common, "FIGURES", tmp_path / "figures")
    p = (
        write_log(tmp_path / "run" / "paper.log", minutes=90)
        if (tmp_path / "run").mkdir() is None
        else None
    )
    out = desk_report.build(p)
    text = out.read_text()
    assert "Desk VaR back-test" in text and (tmp_path / "figures" / "m12_desk_var.png").is_file()
    d = dashboard._desk(p)
    assert d is not None and d["log"] == "run/paper.log"
    assert "Tickforge paper market maker" in dashboard.desk_section({"desk": d})
