from __future__ import annotations

import numpy as np
import pandas as pd

from energy_rv.economic_benchmarks import (
    _point_in_time_level_means,
    audit_economic_benchmarks,
)


def test_level_mean_uses_only_strictly_earlier_observations() -> None:
    dates = pd.date_range("2026-01-01", periods=4, freq="D")
    targets = pd.DataFrame(
        {
            "analysis_date": dates,
            "asset": "LO",
            "tenor_dte": 60,
            "target": "deep_tail_80_share_repricing",
            "current_value": [0.10, 0.20, 0.30, 0.40],
        }
    )

    means = _point_in_time_level_means(targets).to_numpy()

    assert np.isnan(means[0])
    np.testing.assert_allclose(means[1:], [0.10, 0.15, 0.20])


def test_residual_benchmark_audit_requires_positive_ci_in_both_periods() -> None:
    dates = pd.date_range("2026-01-01", periods=8, freq="D")
    predictions = pd.DataFrame(
        {
            "analysis_date": dates,
            "asset": "LO",
            "tenor_dte": 60,
            "target": "residual_skew_repricing",
            "horizon": 2,
            "model": "trader_ridge",
            "current_value": 1.0,
            "actual": -0.5,
            "prediction": -0.5,
            "is_final_holdout": [False] * 4 + [True] * 4,
        }
    )
    targets = predictions[["analysis_date", "asset", "tenor_dte", "target", "current_value"]].copy()
    decision = pd.DataFrame(
        {
            "target": ["residual_skew_repricing"],
            "horizon": [2],
            "champion_model": ["trader_ridge"],
            "decision_model_eligible": [True],
        }
    )

    audit = audit_economic_benchmarks(
        predictions,
        targets,
        decision,
        block_days=2,
        replicates=100,
        project_seed=42,
    )

    assert set(audit["period"]) == {"development", "fixed_confirmation"}
    assert audit["positive_ci"].all()
    assert audit["natural_benchmark_sensitivity_pass"].all()
    np.testing.assert_allclose(audit["date_equal_mae_edge"], 0.5)
