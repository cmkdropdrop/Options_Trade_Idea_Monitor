from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_rv.trade_idea_targets import (
    TARGET_KIND,
    build_classic_surface_repricing_labels,
)


def _panel() -> pd.DataFrame:
    rows = []
    for index, date in enumerate(pd.bdate_range("2026-01-02", periods=6)):
        for tenor in (30, 60, 90):
            rows.append(
                {
                    "analysis_date": date,
                    "asset": "LO",
                    "tenor_dte": tenor,
                    "atm_iv": 0.30 + 0.01 * index,
                    "downside_skew": 0.04 + 0.002 * index,
                    "bf25": 0.01 + 0.001 * index,
                    "put_wing": 0.02 + 0.004 * index,
                    "atm_iv_30": 0.28 + 0.002 * index,
                    "atm_iv_90": 0.32 + 0.006 * index,
                    "quality_score": 0.90,
                }
            )
    return pd.DataFrame(rows)


def _labels() -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-02", periods=6)
    families = [
        "atm_straddle",
        "risk_reversal_25d",
        "butterfly_25d",
        "put_wing_10d_25d",
        "atm_calendar_30x90",
    ]
    return pd.DataFrame(
        {
            "label_id": [f"label-{family}" for family in families],
            "trade_family": families,
            "asset": "LO",
            "tenor_dte": [30, 30, 30, 30, 60],
            "horizon_sessions": 3,
            "signal_date": dates[0],
            "entry_date": dates[1],
            "exit_date": dates[4],
            "executable": True,
            "gross_repricing_per_gross_vega": 99.0,
            "cost_per_gross_vega": 0.25,
            "long_net_pnl_per_gross_vega": 98.75,
            "short_net_pnl_per_gross_vega": -99.25,
        }
    )


def test_targets_follow_each_classic_surface_quantity_and_gross_vega_scaling() -> None:
    result = build_classic_surface_repricing_labels(_labels(), _panel()).set_index(
        "trade_family"
    )

    assert result.loc["atm_straddle", "gross_repricing_per_gross_vega"] == pytest.approx(3.0)
    assert result.loc["risk_reversal_25d", "gross_repricing_per_gross_vega"] == pytest.approx(0.3)
    assert result.loc["butterfly_25d", "gross_repricing_per_gross_vega"] == pytest.approx(0.15)
    assert result.loc["put_wing_10d_25d", "gross_repricing_per_gross_vega"] == pytest.approx(0.6)
    assert result.loc["atm_calendar_30x90", "gross_repricing_per_gross_vega"] == pytest.approx(0.6)
    assert result["model_target_kind"].eq(TARGET_KIND).all()
    assert ~result["model_target_is_realized_strategy_pnl"].any()


def test_fixed_leg_pnl_is_preserved_only_as_a_separate_audit_measure() -> None:
    result = build_classic_surface_repricing_labels(_labels(), _panel())

    assert result["measured_delta_hedged_gross_repricing_per_gross_vega"].eq(99.0).all()
    np.testing.assert_allclose(
        result["long_net_pnl_per_gross_vega"],
        result["gross_repricing_per_gross_vega"] - 0.25,
    )
    np.testing.assert_allclose(
        result["short_net_pnl_per_gross_vega"],
        -result["gross_repricing_per_gross_vega"] - 0.25,
    )


def test_missing_exit_surface_is_explicit_and_not_silently_backfilled() -> None:
    labels = _labels().iloc[[0]].copy()
    labels["exit_date"] = pd.Timestamp("2026-02-02")
    result = build_classic_surface_repricing_labels(labels, _panel()).iloc[0]

    assert not bool(result["surface_target_available"])
    assert np.isnan(result["gross_repricing_per_gross_vega"])


def test_non_chronological_target_dates_fail() -> None:
    labels = _labels()
    labels["entry_date"] = labels["signal_date"]
    with pytest.raises(ValueError, match="signal_date < entry_date < exit_date"):
        build_classic_surface_repricing_labels(labels, _panel())
