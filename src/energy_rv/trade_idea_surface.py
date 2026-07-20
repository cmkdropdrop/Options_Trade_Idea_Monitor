"""Current option-surface state for the classic trade idea generator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class SurfaceMeasure:
    family: str
    field: str
    display_name: str
    formula: str
    unit: str = "IV"


SURFACE_MEASURES: dict[str, SurfaceMeasure] = {
    "atm_straddle": SurfaceMeasure(
        "atm_straddle",
        "atm_iv",
        "ATM implied volatility",
        "0.5 × ATM call IV + 0.5 × ATM put IV",
    ),
    "risk_reversal_25d": SurfaceMeasure(
        "risk_reversal_25d",
        "downside_skew",
        "25-delta downside skew",
        "25D put IV − 25D call IV",
    ),
    "butterfly_25d": SurfaceMeasure(
        "butterfly_25d",
        "bf25",
        "25-delta smile curvature",
        "0.5 × (25D put IV + 25D call IV) − ATM IV",
    ),
    "put_wing_10d_25d": SurfaceMeasure(
        "put_wing_10d_25d",
        "put_wing",
        "10D-versus-25D put-wing steepness",
        "10D put IV − 25D put IV",
    ),
    "atm_calendar_30x90": SurfaceMeasure(
        "atm_calendar_30x90",
        "atm_calendar_30x90",
        "30x90-day ATM volatility spread",
        "90D ATM IV − 30D ATM IV",
    ),
}


def _robust_z(history: pd.Series, current: float) -> float:
    clean = pd.to_numeric(history, errors="coerce").dropna().to_numpy(dtype=float)
    if len(clean) < 10 or not np.isfinite(current):
        return math.nan
    center = float(np.median(clean))
    mad = float(np.median(np.abs(clean - center)))
    scale = 1.4826 * mad
    return float((current - center) / scale) if scale > 1e-12 else math.nan


def _percentile(history: pd.Series, current: float) -> float:
    clean = pd.to_numeric(history, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(clean) or not np.isfinite(current):
        return math.nan
    return float(np.mean(clean <= current))


def with_classic_surface_measures(panel: pd.DataFrame) -> pd.DataFrame:
    required = {
        "analysis_date",
        "asset",
        "tenor_dte",
        "atm_iv",
        "downside_skew",
        "bf25",
        "put_wing",
        "atm_iv_30",
        "atm_iv_90",
        "quality_score",
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"surface panel is missing required columns: {missing}")
    output = panel.copy()
    output["analysis_date"] = pd.to_datetime(output["analysis_date"]).dt.normalize()
    output["atm_calendar_30x90"] = output["atm_iv_90"] - output["atm_iv_30"]
    return output


def build_current_surface_monitor(panel: pd.DataFrame) -> dict[str, Any]:
    """Return license-safe current surface nodes and descriptive historical context.

    Robust z-scores and percentiles describe how unusual a current surface quantity
    is.  They are deliberately tagged as non-selection fields; only a validated
    feature model can promote a trade candidate.
    """

    work = with_classic_surface_measures(panel)
    latest_date = pd.Timestamp(work["analysis_date"].max())
    latest = work[work["analysis_date"].eq(latest_date)].copy()
    nodes: list[dict[str, Any]] = []
    for row in latest.sort_values(["asset", "tenor_dte"]).itertuples(index=False):
        node_history = work[
            work["asset"].eq(row.asset) & work["tenor_dte"].eq(row.tenor_dte)
        ]
        measures: list[dict[str, Any]] = []
        for measure in SURFACE_MEASURES.values():
            if measure.family == "atm_calendar_30x90" and int(row.tenor_dte) != 60:
                continue
            value = float(getattr(row, measure.field))
            robust_z = _robust_z(node_history[measure.field], value)
            measures.append(
                {
                    "trade_family": measure.family,
                    "measure": measure.display_name,
                    "formula": measure.formula,
                    "value": value,
                    "unit": measure.unit,
                    "historical_percentile": _percentile(
                        node_history[measure.field], value
                    ),
                    "robust_z": robust_z,
                    "state_label": (
                        "UNUSUAL_SURFACE_STATE"
                        if np.isfinite(robust_z) and abs(robust_z) >= 2.0
                        else "WITHIN_HISTORICAL_RANGE"
                    ),
                    "used_as_trade_selector": False,
                }
            )
        nodes.append(
            {
                "asset": str(row.asset),
                "tenor_dte": int(row.tenor_dte),
                "quality_score": float(row.quality_score),
                "measures": measures,
            }
        )
    return {
        "as_of": latest_date.date().isoformat(),
        "nodes": nodes,
        "interpretation": (
            "The monitor describes the current surface. Historical z-scores and percentiles "
            "are context only; they do not select candidates."
        ),
    }


def candidate_surface_state(
    monitor: dict[str, Any], *, asset: str, tenor_dte: int, family: str
) -> dict[str, Any]:
    """Extract the positive-orientation surface quantity for one candidate."""

    effective_tenor = 60 if family == "atm_calendar_30x90" else int(tenor_dte)
    for node in monitor.get("nodes", []):
        if node.get("asset") != asset or int(node.get("tenor_dte", -1)) != effective_tenor:
            continue
        for measure in node.get("measures", []):
            if measure.get("trade_family") == family:
                return {
                    **measure,
                    "asset": asset,
                    "tenor_dte": effective_tenor,
                    "quality_score": node.get("quality_score"),
                    "as_of": monitor.get("as_of"),
                }
    raise KeyError(f"no current surface state for {family} {asset} {effective_tenor}D")

