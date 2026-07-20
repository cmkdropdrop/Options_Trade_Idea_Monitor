from __future__ import annotations

import pandas as pd
import pytest

from energy_rv.trade_idea_feature_sets import (
    FAMILY_FEATURE_SETS,
    feature_role_map,
    validate_family_feature_sets,
)


def test_every_family_model_starts_with_surface_and_adds_context() -> None:
    assert set(FAMILY_FEATURE_SETS) == {
        "atm_straddle",
        "risk_reversal_25d",
        "butterfly_25d",
        "put_wing_10d_25d",
        "atm_calendar_30x90",
    }
    for specification in FAMILY_FEATURE_SETS.values():
        assert set(specification.surface_model) < set(specification.full_model)
        assert set(specification.surface_state).isdisjoint(specification.contextual_features)

    roles = feature_role_map()
    assert roles["atm_iv"] == "surface"
    assert roles["realized_vol_5"] == "non_surface"
    assert roles["asset_is_gas"] == "structural_control"


def test_frozen_family_feature_contract_matches_the_readme_story() -> None:
    expected = {
        "atm_straddle": (
            ("atm_iv", "atm_iv_change_3", "atm_theta_per_vega"),
            ("asset_is_gas", "tenor_30", "tenor_60"),
            ("realized_vol_5", "iv_minus_rv_20", "jump_proxy_20"),
        ),
        "risk_reversal_25d": (
            ("downside_skew", "rr25_change_3", "risk_reversal_vanna_per_gross_vega"),
            ("asset_is_gas", "tenor_30", "tenor_60"),
            ("futures_log_return", "realized_skew_20", "downside_semivariance_20"),
        ),
        "butterfly_25d": (
            ("bf25", "bf25_change_3", "butterfly_volga_per_gross_vega"),
            ("asset_is_gas", "tenor_30", "tenor_60"),
            ("realized_kurtosis_20", "jump_proxy_20"),
        ),
        "put_wing_10d_25d": (
            ("put_wing", "put_wing_change_3", "put_wing_skew_vega_per_gross_vega"),
            ("asset_is_gas", "tenor_30", "tenor_60"),
            ("downside_semivariance_20", "jump_proxy_20", "realized_skew_20"),
        ),
        "atm_calendar_30x90": (
            ("atm_iv_30", "atm_iv_90", "tv_slope_30_90_change_3"),
            ("asset_is_gas",),
            ("front_curve_slope", "realized_vol_5", "eia_day"),
        ),
    }
    actual = {
        family: (
            specification.surface_state,
            specification.structural_controls,
            specification.contextual_features,
        )
        for family, specification in FAMILY_FEATURE_SETS.items()
    }
    assert actual == expected


def test_feature_set_validation_rejects_missing_and_non_numeric_inputs() -> None:
    required = sorted(
        {
            feature
            for specification in FAMILY_FEATURE_SETS.values()
            for feature in specification.full_model
        }
    )
    panel = pd.DataFrame({feature: [1.0] for feature in required})
    validate_family_feature_sets(panel)

    with pytest.raises(ValueError, match="missing frozen inputs"):
        validate_family_feature_sets(panel.drop(columns=required[0]))

    panel[required[0]] = "bad"
    with pytest.raises(ValueError, match="must be numeric"):
        validate_family_feature_sets(panel)
