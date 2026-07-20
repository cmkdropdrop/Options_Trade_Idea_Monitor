"""Point-in-time targets for the classic surface trade idea generator.

The generator is deliberately trained on the subsequent change in the quoted
surface quantity that defines each classic package.  This is a smaller and more
auditable claim than realised strategy P&L: fixed-contract simulations are used
for availability and conservative transaction costs, while the model answers
whether the relevant part of the surface is likely to reprice.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np
import pandas as pd

from .trade_idea_surface import with_classic_surface_measures

TARGET_COLUMN: Final = "gross_repricing_per_gross_vega"
TARGET_KIND: Final = "LINEARIZED_CLASSIC_SURFACE_REPRICING"
TARGET_UNIT: Final = "vol points per gross vega"


@dataclass(frozen=True, slots=True)
class ClassicSurfaceTarget:
    family: str
    surface_field: str
    gross_vega_multiplier: float
    interpretation: str


CLASSIC_SURFACE_TARGETS: Final[Mapping[str, ClassicSurfaceTarget]] = MappingProxyType(
    {
        "atm_straddle": ClassicSurfaceTarget(
            "atm_straddle",
            "atm_iv",
            1.0,
            "Change in ATM IV; a parallel one-point move is one point per gross vega.",
        ),
        "risk_reversal_25d": ClassicSurfaceTarget(
            "risk_reversal_25d",
            "downside_skew",
            0.5,
            "Change in 25D put-minus-call IV, scaled for a vega-balanced two-leg package.",
        ),
        "butterfly_25d": ClassicSurfaceTarget(
            "butterfly_25d",
            "bf25",
            0.5,
            "Change in half-weighted 25D wings minus ATM IV, scaled by package gross vega.",
        ),
        "put_wing_10d_25d": ClassicSurfaceTarget(
            "put_wing_10d_25d",
            "put_wing",
            0.5,
            "Change in 10D-put minus 25D-put IV, scaled for a vega-balanced two-leg package.",
        ),
        "atm_calendar_30x90": ClassicSurfaceTarget(
            "atm_calendar_30x90",
            "atm_calendar_30x90",
            0.5,
            "Change in 90D-minus-30D ATM IV, scaled by the four-leg package gross vega.",
        ),
    }
)

_REQUIRED_LABEL_COLUMNS = {
    "trade_family",
    "asset",
    "tenor_dte",
    "signal_date",
    "entry_date",
    "exit_date",
    "executable",
    TARGET_COLUMN,
    "cost_per_gross_vega",
    "long_net_pnl_per_gross_vega",
    "short_net_pnl_per_gross_vega",
}


def _normalised_dates(values: pd.Series, name: str) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"{name} contains invalid dates")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed.dt.normalize()


def build_classic_surface_repricing_labels(
    labels: pd.DataFrame,
    feature_panel: pd.DataFrame,
) -> pd.DataFrame:
    """Attach delayed-entry classic-surface repricing targets to trade labels.

    Features remain observed on ``signal_date``.  The surface measurement starts
    at the already delayed ``entry_date`` and ends at ``exit_date``.  Existing
    fixed-leg P&L is retained under explicit ``measured_delta_hedged_*`` audit
    columns and is never presented as the model target.
    """

    missing = sorted(_REQUIRED_LABEL_COLUMNS - set(labels.columns))
    if missing:
        raise ValueError(f"trade labels are missing required columns: {missing}")
    unknown = sorted(set(labels["trade_family"].astype(str)) - set(CLASSIC_SURFACE_TARGETS))
    if unknown:
        raise ValueError(f"unsupported classic surface target families: {unknown}")

    work = labels.copy()
    for name in ("signal_date", "entry_date", "exit_date"):
        work[name] = _normalised_dates(work[name], name)
    chronology = work["signal_date"].lt(work["entry_date"]) & work["entry_date"].lt(
        work["exit_date"]
    )
    if not chronology.all():
        raise ValueError("surface targets require signal_date < entry_date < exit_date")

    measured_columns = {
        TARGET_COLUMN: "measured_delta_hedged_gross_repricing_per_gross_vega",
        "long_net_pnl_per_gross_vega": (
            "measured_delta_hedged_long_net_pnl_per_gross_vega"
        ),
        "short_net_pnl_per_gross_vega": (
            "measured_delta_hedged_short_net_pnl_per_gross_vega"
        ),
    }
    for source, destination in measured_columns.items():
        if destination not in work:
            work[destination] = pd.to_numeric(work[source], errors="coerce")

    surface = with_classic_surface_measures(feature_panel)
    fields = tuple(dict.fromkeys(spec.surface_field for spec in CLASSIC_SURFACE_TARGETS.values()))
    lookup = surface[
        ["analysis_date", "asset", "tenor_dte", "quality_score", *fields]
    ].copy()
    lookup["analysis_date"] = _normalised_dates(lookup["analysis_date"], "analysis_date")
    lookup["asset"] = lookup["asset"].astype(str)
    lookup["tenor_dte"] = pd.to_numeric(lookup["tenor_dte"], errors="raise").astype(int)
    if lookup.duplicated(["analysis_date", "asset", "tenor_dte"]).any():
        raise ValueError("feature panel is not unique by date, asset and tenor")

    work["asset"] = work["asset"].astype(str)
    work["tenor_dte"] = pd.to_numeric(work["tenor_dte"], errors="raise").astype(int)
    entry = lookup.rename(
        columns={
            "analysis_date": "entry_date",
            "quality_score": "surface_entry_quality",
            **{field: f"surface_entry__{field}" for field in fields},
        }
    )
    exit_ = lookup.rename(
        columns={
            "analysis_date": "exit_date",
            "quality_score": "surface_exit_quality",
            **{field: f"surface_exit__{field}" for field in fields},
        }
    )
    work = work.merge(
        entry,
        on=["entry_date", "asset", "tenor_dte"],
        how="left",
        validate="many_to_one",
    ).merge(
        exit_,
        on=["exit_date", "asset", "tenor_dte"],
        how="left",
        validate="many_to_one",
    )

    work["model_target_kind"] = TARGET_KIND
    work["model_target_unit"] = TARGET_UNIT
    work["model_target_is_realized_strategy_pnl"] = False
    work["model_target_surface_measure"] = work["trade_family"].map(
        {family: spec.surface_field for family, spec in CLASSIC_SURFACE_TARGETS.items()}
    )
    work["gross_vega_surface_multiplier"] = work["trade_family"].map(
        {family: spec.gross_vega_multiplier for family, spec in CLASSIC_SURFACE_TARGETS.items()}
    )

    entry_values = np.full(len(work), np.nan, dtype=float)
    exit_values = np.full(len(work), np.nan, dtype=float)
    for family, spec in CLASSIC_SURFACE_TARGETS.items():
        selected = work["trade_family"].eq(family).to_numpy()
        entry_values[selected] = pd.to_numeric(
            work.loc[selected, f"surface_entry__{spec.surface_field}"], errors="coerce"
        ).to_numpy(dtype=float)
        exit_values[selected] = pd.to_numeric(
            work.loc[selected, f"surface_exit__{spec.surface_field}"], errors="coerce"
        ).to_numpy(dtype=float)
    work["surface_entry_value"] = entry_values
    work["surface_exit_value"] = exit_values
    work["surface_target_available"] = np.isfinite(entry_values) & np.isfinite(exit_values)
    change_vol_points = (exit_values - entry_values) * 100.0
    work["surface_repricing_change_vol_points"] = change_vol_points
    target = change_vol_points * work["gross_vega_surface_multiplier"].to_numpy(dtype=float)
    target[~work["surface_target_available"].to_numpy()] = np.nan
    work[TARGET_COLUMN] = target

    cost = pd.to_numeric(work["cost_per_gross_vega"], errors="coerce").to_numpy(dtype=float)
    work["long_net_pnl_per_gross_vega"] = target - cost
    work["short_net_pnl_per_gross_vega"] = -target - cost
    work["target_value"] = target
    return work.drop(
        columns=[
            *(f"surface_entry__{field}" for field in fields),
            *(f"surface_exit__{field}" for field in fields),
        ]
    )
