"""FastAPI risk service (M12). Run with `bastion serve`; OpenAPI docs at /docs.

Endpoints are thin wrappers over `bastion.api.service`, which composes validated model code.
Market and bank endpoints need the dev lakehouse; SA-CCR, backtest and model inventory do not.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from bastion.api import service
from bastion.api.data import Lakehouse, NotFound
from bastion.market.ccr import saccr
from bastion.mrm import inventory
from bastion.mrm.report import VALIDATION_DIR

API_VERSION = "1.0"


class Position(BaseModel):
    type: Literal["equity", "fx_forward", "bond", "corporate_bond", "option"]
    notional: float
    factor: str | None = None
    coupon: float | None = None
    maturity: float | None = Field(default=None, gt=0, le=30)
    kind: Literal["call", "put"] | None = None
    strike: float | None = Field(default=None, gt=0)
    expiry: float | None = Field(default=None, gt=0, le=5)

    @model_validator(mode="after")
    def _fields_for_type(self) -> Position:
        need = {
            "equity": ("factor",), "fx_forward": ("factor",), "bond": ("coupon", "maturity"),
            "corporate_bond": ("coupon", "maturity"), "option": ("kind", "strike", "expiry"),
        }[self.type]  # fmt: skip
        missing = [f for f in need if getattr(self, f) is None]
        if missing:
            raise ValueError(f"{self.type} position needs {', '.join(missing)}")
        return self


class VarRequest(BaseModel):
    positions: list[Position] = Field(min_length=1)
    asof: str | None = None
    method: Literal["hs", "fhs", "delta_normal", "monte_carlo"] = "fhs"
    alpha: float = Field(default=0.99, gt=0.5, lt=1)
    window_days: int = Field(default=service.VAR_WINDOW, ge=100, le=2500)


class IrTradeIn(BaseModel):
    notional: float = Field(gt=0)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    delta: float = Field(ge=-1, le=1)
    mtm: float
    currency: str = "USD"
    maturity: float | None = None


class SaccrRequest(BaseModel):
    trades: list[IrTradeIn] = Field(min_length=1)
    margined: bool = False
    collateral: float = 0.0
    threshold: float = 0.0
    mta: float = 0.0
    nica: float = 0.0
    mpor_days: int = Field(default=10, ge=5)


class BacktestRequest(BaseModel):
    exceptions: list[bool] = Field(min_length=2)
    alpha: float = Field(default=0.99, gt=0.5, lt=1)


@lru_cache(maxsize=1)
def default_lakehouse() -> Lakehouse:
    return Lakehouse()


LakeDep = Annotated[Lakehouse, Depends(default_lakehouse)]


def _stress_model(lh: Lakehouse) -> service.StressModel:
    key = id(lh)
    if key not in _STRESS_CACHE:
        drv, nco = lh.stress_inputs
        _STRESS_CACHE[key] = service.StressModel.fit(drv, nco)
    return _STRESS_CACHE[key]


_STRESS_CACHE: dict[int, service.StressModel] = {}


def create_app() -> FastAPI:
    app = FastAPI(title="Bastion risk API", version=API_VERSION, description=__doc__)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": API_VERSION}

    @app.get("/models")
    def models() -> list[dict]:
        out = []
        for e in inventory.load():
            jp = VALIDATION_DIR / f"{e.id}.json"
            meta = json.loads(jp.read_text()) if jp.is_file() else {}
            out.append({"id": e.id, "name": e.doc["name"], "pillar": e.doc["pillar"], "tier": e.tier,
                        "rating": meta.get("rating", "not validated"), "next_review": meta.get("next_review")})  # fmt: skip
        return out

    @app.get("/models/{model_id}")
    def model(model_id: str) -> dict:
        entries = {e.id: e for e in inventory.load()}
        if model_id not in entries:
            raise HTTPException(404, f"unknown model {model_id}")
        jp = VALIDATION_DIR / f"{model_id}.json"
        return {
            "card": entries[model_id].doc,
            "validation": json.loads(jp.read_text()) if jp.is_file() else None,
        }

    @app.post("/market/var")
    def market_var(req: VarRequest, lh: LakeDep) -> dict:
        book = [p.model_dump(exclude_none=True) for p in req.positions]
        try:
            return service.var_es(lh.market, book, req.asof, req.method, req.alpha, req.window_days)
        except KeyError as e:
            raise HTTPException(422, f"unknown risk factor {e}") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.post("/market/backtest")
    def market_backtest(req: BacktestRequest) -> dict:
        return service.backtest_stats(req.exceptions, req.alpha)

    @app.post("/ccr/saccr")
    def ccr_saccr(req: SaccrRequest) -> dict:
        trades = [saccr.IrTrade(**t.model_dump()) for t in req.trades]
        return service.saccr_ead(
            trades, req.margined, req.collateral, req.threshold, req.mta, req.nica, req.mpor_days
        )

    @app.get("/banks/{cert}/irrbb")
    def bank_irrbb(cert: int, lh: LakeDep, date: str | None = None) -> dict:
        d = date or lh.latest_filing()
        try:
            return {"cert": cert, "date": d, **service.bank_irrbb(lh.alm(cert, d), lh.curve(d))}
        except NotFound as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/banks/{cert}/stress")
    def bank_stress(
        cert: int,
        lh: LakeDep,
        severity: float = Query(
            1.0, ge=0, le=10, description="0 = baseline, 1 = Fed severely adverse"
        ),
        reverse_test: bool = True,
    ) -> dict:
        m = _stress_model(lh)
        d = str(m.jump_off.date())
        try:
            row = lh.bank(cert, d)
        except NotFound as e:
            raise HTTPException(404, str(e)) from e
        try:
            alm = lh.alm(cert, d)
        except NotFound:
            alm = None
        if not row["rwajt"] or not row["lnlsgr"]:
            raise HTTPException(422, f"bank {cert} has no loans or RWA at {d}")
        return service.stress_bank(m, row, alm, severity, reverse_test)

    @app.get("/stress/portfolio-losses")
    def portfolio_losses(lh: LakeDep, severity: float = Query(1.0, ge=0, le=10)) -> dict:
        return {
            "severity": severity,
            "nine_quarter_loss_pct": _stress_model(lh).portfolio_losses(severity),
        }

    return app


app = create_app()
