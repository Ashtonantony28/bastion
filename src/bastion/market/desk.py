"""Tickforge trading desk (M12, ADR 0012): read a Tickforge paper-trading decision log through the
`tickforge-paper-log/1` contract, check its hash chain, and run independent desk risk on it.

Bastion recomputes everything from the log alone: position from fills, equity from cash plus
position at mid, a one-minute desk VaR forecast from trailing mid returns, its back-test against
realised P&L, P&L attribution (spread capture versus inventory) and limit checks against the
shared limits file `docs/contracts/desk_limits.yaml`. Units follow Tickforge: prices and
quantities are integers scaled by 1e8 (USDT per BTC and BTC); `mid` and `equity` are USDT floats.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bastion import paths
from quantval import christoffersen, kupiec_pof

CONTRACT = "tickforge-paper-log/1"
SCALE = 100_000_000
GENESIS = "0" * 64
LIMITS_FILE = paths.REPO_ROOT / "docs" / "contracts" / "desk_limits.yaml"
REQUIRED = {
    "quote": {"t", "side", "px"},
    "cancel": {"t", "side", "why"},
    "fill": {"t", "side", "px", "qty", "why", "pos"},
    "mark": {"t", "pos", "equity", "fees", "fills", "mid", "sigma"},
}
VAR_LEVEL = 0.99
VAR_WINDOW = 30  # trailing one-minute returns behind each VaR forecast
MIN_HISTORY = 10


class ContractError(ValueError):
    """The log does not satisfy the tickforge-paper-log/1 contract."""


@dataclass(frozen=True)
class DeskLog:
    events: pd.DataFrame  # one row per event: t (ns), ev, and every field that event carries
    last_hash: str
    lines: int


def read_log(path: Path) -> DeskLog:
    """Parse and verify a paper.log. Every line is {"h", "prev", "b"} with
    h = sha256(prev + b) and prev equal to the previous line's h (genesis is 64 zeros)."""
    prev = GENESIS
    rows = []
    for i, ln in enumerate(path.read_text().splitlines(), start=1):
        try:
            e = json.loads(ln)
            body = json.loads(e["b"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ContractError(f"line {i}: not a log record ({exc})") from exc
        if e["prev"] != prev or hashlib.sha256((prev + e["b"]).encode()).hexdigest() != e["h"]:
            raise ContractError(f"line {i}: hash chain broken")
        prev = e["h"]
        ev = body.get("ev")
        if ev not in REQUIRED:
            raise ContractError(f"line {i}: unknown event {ev!r}")
        missing = REQUIRED[ev] - body.keys()
        if missing:
            raise ContractError(f"line {i}: {ev} lacks {sorted(missing)}")
        rows.append(body)
    if not rows:
        raise ContractError("empty log")
    ev = pd.DataFrame(rows)
    if not ev["t"].is_monotonic_increasing:
        raise ContractError("timestamps go backwards")
    return DeskLog(ev, prev, len(rows))


def reconstruct(log: DeskLog, maker_fee_bps: float = 0.0) -> pd.DataFrame:
    """Independent replay of position and cash from fills; returns marks with Bastion's own equity
    alongside the desk's reported equity, so the two books can be reconciled."""
    ev = log.events
    pos, cash, rows, peak = 0, 0.0, [], 0
    for r in ev.itertuples(index=False):
        if r.ev == "fill":
            sgn = 1 if r.side == "B" else -1
            notional = r.px / SCALE * r.qty / SCALE
            pos += sgn * int(r.qty)
            cash -= sgn * notional + notional * maker_fee_bps / 1e4
            if pos != r.pos:
                raise ContractError(f"fill at t={r.t}: reported position {r.pos} != replayed {pos}")
            peak = max(peak, abs(pos))
        elif r.ev == "mark":
            rows.append({"t": r.t, "pos": pos, "mid": r.mid, "equity_desk": r.equity,
                         "equity": cash + pos / SCALE * r.mid, "fills": r.fills, "fees": r.fees,
                         "peak_pos": max(peak, abs(pos))})  # fmt: skip
            peak = abs(pos)
    m = pd.DataFrame(rows)
    if m.empty:
        raise ContractError("log has no mark events")
    m.index = pd.to_datetime(m.pop("t"), unit="ns", utc=True)
    m["pos_btc"] = m["pos"] / SCALE
    m["peak_btc"] = m.pop("peak_pos") / SCALE  # largest absolute inventory since the previous mark
    return m


def risk(marks: pd.DataFrame, level: float = VAR_LEVEL, window: int = VAR_WINDOW) -> pd.DataFrame:
    """One-minute desk VaR forecast and realised P&L per mark interval.

    VaR_t = E_t * mid_{t-1} * q. q is the historical (1 - level) quantile loss of the trailing
    `window` one-minute mid returns, floored at the normal quantile of their standard deviation so
    that a quiet window cannot forecast zero risk. A market maker's inventory changes inside the
    minute, so the exposure E_t is the larger of the opening position and the average intra-minute
    peak inventory over the trailing window (a start-of-interval position alone under-forecasts).
    That inventory VaR misses adverse selection: a market maker loses on the flow it trades even
    when it ends the minute flat. The champion forecast is therefore the larger of the inventory
    VaR and a desk-P&L VaR (historical (1 - level) loss quantile of the trailing realised one-minute
    P&L, floored at mean minus the normal quantile times its standard deviation).
    Realised P&L is the change in Bastion's equity; an exception is a loss larger than the forecast.
    """
    from scipy.stats import norm

    ret = marks["mid"].pct_change()
    pnl = marks["equity"].diff()
    out = []
    for i in range(1, len(marks)):
        hist = ret.iloc[max(1, i - window) : i].dropna()
        if len(hist) < MIN_HISTORY:
            continue
        peak = float(marks["peak_btc"].iloc[max(1, i - window) : i].mean())
        expo = max(abs(marks["pos_btc"].iloc[i - 1]), peak) * marks["mid"].iloc[i - 1]
        q_hs = -float(np.quantile(hist, 1 - level))
        q_n = float(norm.ppf(level) * hist.std(ddof=1))
        q = max(q_hs, q_n, 0.0)
        v_inv = expo * q
        ph = pnl.iloc[max(1, i - window) : i].dropna()
        v_pnl = max(
            -float(np.quantile(ph, 1 - level)),
            -float(ph.mean() - norm.ppf(level) * ph.std(ddof=1)),
            0.0,
        )
        v = max(v_inv, v_pnl)
        naive = abs(marks["pos_btc"].iloc[i - 1]) * marks["mid"].iloc[i - 1] * q
        p = float(pnl.iloc[i])
        inv = marks["pos_btc"].iloc[i - 1] * (marks["mid"].iloc[i] - marks["mid"].iloc[i - 1])
        out.append({"t": marks.index[i], "exposure_usdt": expo, "var": v, "var_inventory": v_inv, "var_naive": naive, "pnl": p,
                    "inventory_pnl": inv, "spread_pnl": p - inv, "exception": -p > v, "exception_inventory": -p > v_inv,
                    "exception_naive": -p > naive})  # fmt: skip
    return pd.DataFrame(out).set_index("t") if out else pd.DataFrame()


def load_limits(path: Path = LIMITS_FILE) -> dict:
    doc = yaml.safe_load(path.read_text())
    if doc.get("contract") != CONTRACT:
        raise ContractError(f"limits file is for {doc.get('contract')}, expected {CONTRACT}")
    return doc["limits"]


def limit_checks(marks: pd.DataFrame, r: pd.DataFrame, limits: dict) -> list[dict]:
    eq = marks["equity"]
    drawdown = float((eq.cummax() - eq).max())
    checks = [
        ("max_position_btc", float(marks["pos_btc"].abs().max())),
        ("var99_1m_usdt", float(r["var"].max()) if len(r) else 0.0),
        ("max_drawdown_usdt", drawdown),
        ("max_notional_usdt", float((marks["pos_btc"].abs() * marks["mid"]).max())),
    ]
    return [{"limit": k, "observed": v, "limit_value": float(limits[k]), "breach": v > float(limits[k])}
            for k, v in checks]  # fmt: skip


def summarise(log: DeskLog, level: float = VAR_LEVEL, limits: dict | None = None) -> dict:
    m = reconstruct(log)
    r = risk(m, level)
    recon = float((m["equity"] - m["equity_desk"]).abs().max())
    hits = r["exception"].to_numpy(dtype=bool) if len(r) else np.zeros(0, dtype=bool)
    bt: dict = {"observations": int(len(hits)), "exceptions": int(hits.sum()),
                "expected": float((1 - level) * len(hits)),
                "exceptions_inventory_var": int(r["exception_inventory"].sum()) if len(r) else 0,
                "exceptions_opening_position_var": int(r["exception_naive"].sum()) if len(r) else 0}  # fmt: skip
    if len(hits) >= 2:
        bt["kupiec_p"] = kupiec_pof(int(hits.sum()), len(hits), level).p_value
        bt["christoffersen_cc_p"] = christoffersen(hits, level).p_cc
    lim = limit_checks(m, r, limits if limits is not None else load_limits())
    return {
        "contract": CONTRACT,
        "last_hash": log.last_hash,
        "events": log.lines,
        "start": str(m.index[0]),
        "end": str(m.index[-1]),
        "minutes": len(m),
        "fills": int(m["fills"].iloc[-1]),
        "final_position_btc": float(m["pos_btc"].iloc[-1]),
        "equity_usdt": float(m["equity"].iloc[-1]),
        "reconciliation_max_abs_usdt": recon,
        "spread_pnl_usdt": float(r["spread_pnl"].sum()) if len(r) else 0.0,
        "inventory_pnl_usdt": float(r["inventory_pnl"].sum()) if len(r) else 0.0,
        "mean_var_usdt": float(r["var"].mean()) if len(r) else 0.0,
        "backtest": bt,
        "limits": lim,
        "limit_breaches": int(sum(c["breach"] for c in lim)),
    }
