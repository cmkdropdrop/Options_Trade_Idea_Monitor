from __future__ import annotations

import numpy as np
import pandas as pd

from energy_rv.config import MonitorConfig, Paths
from energy_rv.decision import (
    StandardizedPreprocessor,
    _decision_forecast_status,
    _natural_benchmark_records,
    _render_decision_report,
    broad_linear_feature_names,
    fit_linear_fold,
    summarize_linear_lofo,
    trader_feature_names,
)


def _config(tmp_path) -> MonitorConfig:
    return MonitorConfig(
        raw={
            "project": {"random_seed": 42},
            "forecast": {
                "benchmark_ridge_alphas": [0.1, 1.0, 10.0],
                "benchmark_elasticnet_alphas": [0.01],
                "benchmark_elasticnet_l1_ratios": [0.5],
                "benchmark_linear_max_iter": 2_000,
                "decision_bootstrap_replicates": 100,
                "decision_bootstrap_block_days": 5,
                "loco_fdr_q": 0.10,
            },
        },
        paths=Paths.from_root(tmp_path),
    )


def test_trader_features_are_target_specific_and_parsimonious() -> None:
    features = [
        "target_current_value",
        "atm_total_variance_curvature_change_3",
        "residual_skew_robust_z",
        "asset_is_gas",
        "tenor_30",
        "tenor_60",
        "momentum_20",
    ]
    sample = pd.DataFrame({feature: [1.0, 2.0] for feature in features})

    selected = trader_feature_names("atm_curvature_repricing", features, sample)

    assert selected == [
        "target_current_value",
        "atm_total_variance_curvature_change_3",
        "asset_is_gas",
        "tenor_30",
        "tenor_60",
    ]
    assert "momentum_20" not in selected
    assert "residual_skew_robust_z" not in selected


def test_broad_linear_features_remove_exact_current_target_alias() -> None:
    features = [
        "target_current_value",
        "deep_tail_variance_share_80",
        "deep_tail_variance_share_80_change_1",
        "momentum_20",
    ]

    selected = broad_linear_feature_names("deep_tail_80_share_repricing", features)

    assert "target_current_value" in selected
    assert "deep_tail_variance_share_80" not in selected
    assert "deep_tail_variance_share_80_change_1" in selected
    assert broad_linear_feature_names("total_variance_risk_premium", features) == [
        "deep_tail_variance_share_80",
        "deep_tail_variance_share_80_change_1",
        "momentum_20",
    ]


def test_natural_benchmark_gate_is_complete_and_fail_closed() -> None:
    audit = pd.DataFrame(
        [
            {
                "target": "deep_tail_80_share_repricing",
                "horizon": 1,
                "period": period,
                "economic_benchmark": "pit_asset_tenor_level_mean",
                "configured_decision_eligible": True,
                "ci_low": 0.001,
                "natural_benchmark_sensitivity_pass": True,
            }
            for period in ("development", "fixed_confirmation")
        ]
    )

    record = _natural_benchmark_records(audit)[("deep_tail_80_share_repricing", 1)]
    assert record["audit_complete"]
    assert record["natural_benchmark_sensitivity_pass"]
    incomplete = _natural_benchmark_records(audit.head(1))[("deep_tail_80_share_repricing", 1)]
    assert not incomplete["audit_complete"]
    assert not incomplete["natural_benchmark_sensitivity_pass"]
    duplicate = _natural_benchmark_records(pd.concat([audit, audit.head(1)], ignore_index=True))[
        ("deep_tail_80_share_repricing", 1)
    ]
    assert not duplicate["audit_complete"]
    assert not duplicate["natural_benchmark_sensitivity_pass"]
    assert _natural_benchmark_records(audit.drop(columns="ci_low")) == {}
    assert (
        _decision_forecast_status(
            decision_eligible=True,
            benchmark_available=True,
            benchmark_pass=True,
            driver_eligible=True,
            staleness=0,
            maximum_staleness=1,
            trigger=True,
        )
        == "LIVE_WATCH"
    )
    assert (
        _decision_forecast_status(
            decision_eligible=True,
            benchmark_available=False,
            benchmark_pass=False,
            driver_eligible=True,
            staleness=0,
            maximum_staleness=1,
            trigger=True,
        )
        == "RESEARCH_ONLY_NATURAL_BENCHMARK_UNAVAILABLE"
    )
    assert (
        _decision_forecast_status(
            decision_eligible=True,
            benchmark_available=True,
            benchmark_pass=False,
            driver_eligible=True,
            staleness=0,
            maximum_staleness=1,
            trigger=True,
        )
        == "RESEARCH_ONLY_NATURAL_BENCHMARK_FAILED"
    )


def test_linear_shap_exactly_reconstructs_prediction(tmp_path) -> None:
    dates = pd.bdate_range("2025-01-02", periods=140)
    x1 = np.linspace(-2.0, 2.0, len(dates))
    x2 = np.sin(np.arange(len(dates)) / 8.0)
    train = pd.DataFrame(
        {
            "analysis_date": dates,
            "future_date": dates + pd.offsets.BDay(1),
            "x1": x1,
            "x2": x2,
            "target_value": 0.4 - 0.7 * x1 + 0.2 * x2,
        }
    )
    fitted = fit_linear_fold(train, ["x1", "x2"], "trader_ridge", _config(tmp_path))
    test = train.tail(12)

    transformed, values, base = fitted.additive_values(test)
    prediction = fitted.predict(test)

    assert transformed.shape == (12, 2)
    assert np.allclose(base + values.sum(axis=1), prediction, atol=1e-12)


def test_standardization_is_fit_only_on_supplied_training_rows() -> None:
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    future = pd.DataFrame({"x": [1_000.0]})

    fitted = StandardizedPreprocessor.fit(train, ["x"])
    transformed = fitted.transform(future)

    assert np.isclose(fitted.means["x"], 1.5)
    assert fitted.numeric.upper["x"] < 3.0
    assert transformed["x"].iloc[0] < 2.0


def test_lofo_distinguishes_replication_from_holdout_significance(tmp_path) -> None:
    development_dates = pd.bdate_range("2025-01-02", periods=30)
    holdout_dates = pd.bdate_range("2025-03-03", periods=20)
    rows = []
    for period, dates, effect in (
        ("development", development_dates, 1.0),
        ("final_holdout", holdout_dates, 0.0),
    ):
        for index, date in enumerate(dates):
            rows.append(
                {
                    "target": "atm_curvature_repricing",
                    "horizon": 3,
                    "model": "trader_ridge",
                    "period": period,
                    "feature": "target_current_value",
                    "target_row_id": index + (0 if period == "development" else 100),
                    "analysis_date": date,
                    "fold": "wf_01" if period == "development" else "final_holdout",
                    "loss_difference": (
                        effect if period == "development" else (-1.0 if index % 2 == 0 else 1.02)
                    ),
                }
            )
    raw = pd.DataFrame(rows)

    result = summarize_linear_lofo(
        raw,
        {"target_current_value": "target_history"},
        _config(tmp_path),
    )
    development = result[result["period"].eq("development")].iloc[0]

    assert bool(development["development_promoted"])
    assert bool(development["replicated_feature_confirmation"])
    assert not bool(development["strong_feature_confirmation"])


def test_decision_report_preserves_post_hoc_and_provisional_caveats() -> None:
    decision = pd.DataFrame(
        [
            {
                "target": "deep_tail_80_share_repricing",
                "horizon": 1,
                "champion_model": "trader_ridge",
                "development_oos_r2": 0.1,
                "development_rank_ic": 0.2,
                "development_incremental_ci_low": 0.01,
                "holdout_oos_r2": 0.1,
                "holdout_rank_ic": 0.2,
                "holdout_incremental_ci_low": 0.01,
                "development_positive_assets": 2,
                "development_positive_tenors": 3,
                "holdout_positive_assets": 2,
                "holdout_positive_tenors": 3,
                "decision_model_eligible": True,
            }
        ]
    )
    latest = pd.DataFrame(
        [
            {
                "forecast_id": "forecast-1",
                "analysis_date": pd.Timestamp("2026-07-14"),
                "asset": "LO",
                "tenor_dte": 90,
                "display_name": "sub-80% forward tail-variance share",
                "horizon": 1,
                "champion_model": "trader_ridge",
                "forecast_direction": "UP",
                "expected_change": 0.01,
                "probability_direction": 0.7,
                "forecast_status": "STALE_DECISION_SIGNAL",
                "decision_model_eligible": True,
                "live_driver_eligible": True,
                "confidence_score": 0.8,
            }
        ]
    )
    latest_drivers = pd.DataFrame(
        [
            {
                "forecast_id": "forecast-1",
                "feature": "target_current_value",
                "feature_usable_for_live": True,
                "feature_state_robust_z": -1.0,
                "shap_contribution": 0.01,
            }
        ]
    )
    linear_features = pd.DataFrame(
        [
            {
                "target": "deep_tail_80_share_repricing",
                "horizon": 1,
                "model": "trader_ridge",
                "feature": "target_current_value",
                "feature_group": "target_history",
                "importance_share": 0.2,
                "sign_stability": 1.0,
                "holdout_importance_share": 0.2,
                "median_standardized_coefficient": -0.01,
                "lofo_date_equal_delta_mae": 0.001,
                "lofo_delta_mae_ci_low": 0.0001,
                "lofo_holdout_delta_mae_ci_low": -0.0001,
                "strong_feature_confirmation": False,
                "usable_for_decision": True,
            }
        ]
    )
    economic_benchmark_audit = pd.DataFrame(
        [
            {
                "target": "deep_tail_80_share_repricing",
                "horizon": 1,
                "champion_model": "trader_ridge",
                "configured_decision_eligible": True,
                "economic_benchmark": "pit_asset_tenor_level_mean",
                "period": period,
                "ci_low": 0.001,
                "natural_benchmark_sensitivity_pass": True,
            }
            for period in ("development", "fixed_confirmation")
        ]
    )
    summary = {
        "decision_model_eligible": 9,
        "decision_specifications": 105,
        "champion_models": {"trader_ridge": 105},
        "broad_feature_set_justified": 0,
        "eligible_champion_models": {"trader_ridge": 9},
        "usable_linear_features": 1,
        "strong_holdout_significant_linear_features": 0,
        "natural_benchmark_sensitivity_passes": 1,
        "natural_benchmark_sensitivity_failures": 0,
        "natural_benchmark_unavailable": 0,
    }

    report = _render_decision_report(
        decision,
        pd.DataFrame(),
        pd.DataFrame(),
        linear_features,
        latest,
        latest_drivers,
        economic_benchmark_audit,
        summary,
    )

    assert "## Post-hoc natural-benchmark sensitivity" in report
    assert "invalidation-only" in report
    assert "1 configured specifications remain" in report
    assert "pit_asset_tenor_level_mean" in report
    assert "only the five tail-share specifications survive" not in report
    assert "Showing the top `1` of `1` specifications" in report
    assert "provisional feature-backed status" in report
    assert "provisional drivers (Development-screened; positive holdout point effect)" in report
    assert "BH-adjusted exploratory Development LOFO screening" in report
    assert "BH-adjusted bootstrap sign-frequency rule" in report
    assert "globally FDR-controlled" not in report
    assert "Every `strong_feature_confirmation` value is false" in report
