"""Risk appetite (M12, ADR 0011): headline metrics from the dashboard data, scored green / amber /
red against the thresholds in `risk_appetite.yaml`. Pure functions of the data dict, so the CRO
pack and the dashboard always agree."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

APPETITE_FILE = Path(__file__).with_name("risk_appetite.yaml")
BREAK_MULTIPLE = (
    2.0  # a bank "breaks early" if it hits 4.5% CET1 before 2x the severely adverse shock
)


@dataclass(frozen=True)
class Reading:
    id: str
    label: str
    unit: str
    value: float | None
    amber: float
    red: float
    worse: str
    status: str  # green | amber | red | n/a

    def fmt(self, x: float | None = None) -> str:
        v = self.value if x is None else x
        if v is None:
            return "n/a"
        return {
            "usd": f"${v / 1e6:,.2f}m",
            "pct": f"{v:.2f}%",
            "share": f"{100 * v:.1f}%",
            "count": f"{v:,.0f}",
        }[self.unit]


def status(value: float | None, amber: float, red: float, worse: str) -> str:
    if value is None:
        return "n/a"
    if worse == "above":
        return "red" if value >= red else "amber" if value >= amber else "green"
    if worse == "below":
        return "red" if value <= red else "amber" if value <= amber else "green"
    raise ValueError(f"worse must be above or below, got {worse}")


def metrics(data: dict, today: date | None = None) -> dict[str, float | None]:
    today = today or date.today()
    fhs = data["market"]["var"]["fhs"]
    banks = data["stress"]["banks"]
    ir = data["irrbb"]
    overdue = sum(
        1 for m in data["models"]
        if m["rating"] == "not validated" or (m.get("next_review") and date.fromisoformat(m["next_review"]) < today)
    )  # fmt: skip
    return {
        "trading_var": fhs["var"],
        "trading_es": fhs["es"],
        "saccr_ead": data["counterparty"]["saccr_unmargined"]["ead"],
        "min_cet1_severely_adverse": min((b["min_cet1_ratio"] for b in banks), default=None),
        "banks_breaking_below_2x": float(
            sum(
                1
                for b in banks
                if b["breaking_severity"] is not None and b["breaking_severity"] < BREAK_MULTIPLE
            )
        ),
        "irrbb_outlier_share": ir["outliers"] / ir["banks_screened"]
        if ir["banks_screened"]
        else None,
        "models_flagged": float(
            sum(1 for m in data["models"] if m["rating"] == "flagged for review")
        ),
        "validations_overdue": float(overdue),
        "desk_limit_breaches": float(data["desk"]["limit_breaches"]) if data.get("desk") else None,
    }


def evaluate(data: dict, path: Path = APPETITE_FILE, today: date | None = None) -> list[Reading]:
    spec = yaml.safe_load(path.read_text())
    vals = metrics(data, today)
    out = []
    for m in spec["metrics"]:
        if m["id"] not in vals:
            raise KeyError(f"risk appetite metric {m['id']} has no calculation")
        v = vals[m["id"]]
        out.append(Reading(m["id"], m["label"], m["unit"], v, float(m["amber"]), float(m["red"]), m["worse"],
                           status(v, float(m["amber"]), float(m["red"]), m["worse"])))  # fmt: skip
    return out
