"""Small, economically predeclared feature sets for each classic trade family."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import pandas as pd
from pandas.api.types import is_numeric_dtype


@dataclass(frozen=True, slots=True)
class ClassicTradeFeatureSet:
    surface_state: tuple[str, ...]
    structural_controls: tuple[str, ...]
    contextual_features: tuple[str, ...]

    @property
    def surface_model(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.surface_state, *self.structural_controls)))

    @property
    def full_model(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.surface_model, *self.contextual_features)))


_CONTROLS = ("asset_is_gas", "tenor_30", "tenor_60")

FAMILY_FEATURE_SETS: Final[Mapping[str, ClassicTradeFeatureSet]] = MappingProxyType(
    {
        "atm_straddle": ClassicTradeFeatureSet(
            surface_state=(
                "atm_iv",
                "atm_iv_change_3",
                "atm_theta_per_vega",
            ),
            structural_controls=_CONTROLS,
            contextual_features=(
                "realized_vol_5",
                "iv_minus_rv_20",
                "jump_proxy_20",
            ),
        ),
        "risk_reversal_25d": ClassicTradeFeatureSet(
            surface_state=(
                "downside_skew",
                "rr25_change_3",
                "risk_reversal_vanna_per_gross_vega",
            ),
            structural_controls=_CONTROLS,
            contextual_features=(
                "futures_log_return",
                "realized_skew_20",
                "downside_semivariance_20",
            ),
        ),
        "butterfly_25d": ClassicTradeFeatureSet(
            surface_state=(
                "bf25",
                "bf25_change_3",
                "butterfly_volga_per_gross_vega",
            ),
            structural_controls=_CONTROLS,
            contextual_features=(
                "realized_kurtosis_20",
                "jump_proxy_20",
            ),
        ),
        "put_wing_10d_25d": ClassicTradeFeatureSet(
            surface_state=(
                "put_wing",
                "put_wing_change_3",
                "put_wing_skew_vega_per_gross_vega",
            ),
            structural_controls=_CONTROLS,
            contextual_features=(
                "downside_semivariance_20",
                "jump_proxy_20",
                "realized_skew_20",
            ),
        ),
        "atm_calendar_30x90": ClassicTradeFeatureSet(
            surface_state=(
                "atm_iv_30",
                "atm_iv_90",
                "tv_slope_30_90_change_3",
            ),
            structural_controls=("asset_is_gas",),
            contextual_features=(
                "front_curve_slope",
                "realized_vol_5",
                "eia_day",
            ),
        ),
    }
)


def validate_family_feature_sets(panel: pd.DataFrame) -> None:
    """Fail clearly if a frozen feature definition cannot be reproduced."""

    required = {
        feature
        for specification in FAMILY_FEATURE_SETS.values()
        for feature in specification.full_model
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"family feature panel is missing frozen inputs: {missing}")
    non_numeric = sorted(feature for feature in required if not is_numeric_dtype(panel[feature]))
    if non_numeric:
        raise ValueError(f"family feature inputs must be numeric: {non_numeric}")


def feature_role_map() -> dict[str, str]:
    roles: dict[str, str] = {}
    for specification in FAMILY_FEATURE_SETS.values():
        roles.update({feature: "surface" for feature in specification.surface_state})
        roles.update(
            {feature: "structural_control" for feature in specification.structural_controls}
        )
        roles.update(
            {feature: "non_surface" for feature in specification.contextual_features}
        )
    return roles
