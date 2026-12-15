"""Data access for the risk service. The service functions take plain objects, so tests can supply
synthetic data; `Lakehouse` reads the DuckDB marts (read-only) and caches what it loads."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import duckdb
import pandas as pd

from bastion import paths
from bastion.alm.curves import ZeroCurve
from bastion.market import factors
from bastion.market.factors import MarketData


class NotFound(LookupError):
    pass


@dataclass
class Lakehouse:
    db_path: Path = field(default_factory=lambda: paths.warehouse_path("dev"))

    def _q(self, sql: str, params: list | None = None) -> pd.DataFrame:
        con = duckdb.connect(str(self.db_path), read_only=True)
        try:
            return con.execute(sql, params or []).df()
        finally:
            con.close()

    @cached_property
    def market(self) -> MarketData:
        con = duckdb.connect(str(self.db_path), read_only=True)
        try:
            return factors.load(con)
        finally:
            con.close()

    def curve(self, d: str) -> ZeroCurve:
        from bastion.alm.curves import bootstrap

        x = self._q(
            "select tenor_months / 12.0 as t, par_yield_pct from treasury_par_curve where curve_date ="
            " (select max(curve_date) from treasury_par_curve where curve_date <= ?)",
            [d],
        )
        if x.empty:
            raise NotFound(f"no Treasury curve on or before {d}")
        return bootstrap(x["t"], x["par_yield_pct"])

    def latest_filing(self) -> str:
        return str(self._q("select max(repdte) as d from bank_quarter")["d"].iloc[0])[:10]

    def bank(self, cert: int, d: str) -> pd.Series:
        x = self._q(
            "select b.*, coalesce(i.name, cast(b.cert as varchar)) as name from bank_quarter b "
            "left join bank_institution i using (cert) where b.cert = ? and b.repdte = ?",
            [cert, d],
        )
        if x.empty:
            raise NotFound(f"bank {cert} has no filing at {d}")
        return x.iloc[0]

    def alm(self, cert: int, d: str) -> pd.Series:
        x = self._q("select * from alm_position where cert = ? and repdte = ?", [cert, d])
        if x.empty:
            raise NotFound(f"bank {cert} has no ALM extract at {d}")
        return x.iloc[0]

    def largest_banks(self, d: str, n: int) -> pd.DataFrame:
        return self._q(
            "select b.cert, coalesce(i.name, cast(b.cert as varchar)) as name, b.asset from bank_quarter b "
            "left join bank_institution i using (cert) where b.repdte = ? order by b.asset desc limit ?",
            [d, n],
        )

    @cached_property
    def stress_inputs(self) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        from bastion.stress import drivers

        con = duckdb.connect(str(self.db_path), read_only=True)
        try:
            drv = drivers.load(con)
            co = con.execute(
                "select quarter_end, portfolio, nco_rate_pct from charge_off_quarterly"
            ).df()
        finally:
            con.close()
        co["quarter_end"] = pd.to_datetime(co["quarter_end"])
        return drv, co.pivot(
            index="quarter_end", columns="portfolio", values="nco_rate_pct"
        ).sort_index()
