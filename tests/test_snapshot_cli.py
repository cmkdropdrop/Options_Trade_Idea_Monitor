import json
from pathlib import Path

from energy_rv.cli import _compact_review_snapshot, _parser, _run
from energy_rv.config import load_config
from energy_rv.reporting import load_review_snapshot

ROOT = Path(__file__).resolve().parents[1]


def test_snapshot_cli_is_compact_by_default_and_supports_full_details() -> None:
    compact_args = _parser().parse_args(["snapshot"])
    full_args = _parser().parse_args(["snapshot", "--full"])

    assert compact_args.full is False
    assert full_args.full is True

    full = load_review_snapshot(load_config())
    coverage = json.loads(
        (ROOT / "outputs" / "coverage_sensitivity_audit.json").read_text(encoding="utf-8")
    )
    worked = json.loads(
        (ROOT / "outputs" / "historical_worked_case.json").read_text(encoding="utf-8")
    )
    compact = _compact_review_snapshot(full, coverage, worked)
    assert compact["research_verdict"] == "NO_TRADE"
    assert compact["predictive_evidence"]["configured_passes"] == 9
    assert compact["current_candidate_cards"]["cards"] == 3
    primary = compact["primary_feature_led_candidate"]
    assert primary["origin"] == "DAILY_ML_FORECAST"
    assert primary["forecast_id"] == (
        "deep_tail_80_share_repricing_3D_LO_90D_trader_ridge"
    )
    assert primary["selection_rank"] == 1
    assert primary["weekly_rv_zscore_used_for_selection"] is False
    assert primary["target"] == "deep_tail_80_share_repricing"
    assert primary["horizon_sessions"] == 3
    assert primary["assessment_status"] == "NO_TRADE"
    assert primary["first_failed_gate"] == "measurement_coverage_sensitivity"
    assert compact["archived_chronology_audit"]["chronology_failures"] == 24
    assert compact["coverage_sensitivity"]["evidence_status"] == ("PROVISIONAL_COVERAGE_SENSITIVE")
    assert compact["coverage_sensitivity"]["robustness_claim"] is False
    stable = compact["coverage_sensitivity"]["stable_coverage_fixed_confirmation"]
    assert stable == {
        "positive_point_edge": "4/5",
        "positive_95pct_interval": "1/5",
        "edge_sign_reversals": 1,
    }
    worked_compact = compact["historical_worked_case"]
    assert worked_compact["case_role"] == "INDEPENDENT_EXECUTION_MECHANICS_DRILL"
    assert worked_compact["selected_by_daily_ml_forecast"] is False
    assert worked_compact["feature_importance_used"] is False
    assert worked_compact["assessment_status"] == "REVIEW_CANDIDATE"
    assert worked_compact["first_failed_gate"] == "NONE"
    assert worked_compact["chronology_and_event"] == {
        "case_id": "WTI_BUTTERFLY_RV_PUBLIC_001",
        "event_date": "2026-01-14",
        "signal_date": "2026-01-14",
        "quote_review_date": "2026-01-21",
        "signal_age_business_days": 5,
    }
    assert worked_compact["structure_and_size"]["listed_option_legs"] == 8
    assert worked_compact["structure_and_size"]["option_contracts"] == 24
    assert worked_compact["structure_and_size"][
        "listed_package_normal_butterfly_feature_units"
    ] == 2.0
    assert worked_compact["structure_and_size"]["relative_fly_definition"] == (
        "R=F_target-beta*F_benchmark"
    )
    assert worked_compact["hedge_beta_diagnostics"] == {
        "historical_regression_beta": 0.5638,
        "executed_integer_package_shape_beta": 0.6719,
        "executed_minus_historical_beta": 0.1082,
    }
    assert worked_compact["estimated_total_execution_cost_usd"] == 456.0
    assert worked_compact["cost_breakeven_relative_fly_vol_points"] == 0.86
    assert worked_compact["cost_breakeven_unit"] == (
        "NORMAL_25_DELTA_BUTTERFLY_RESIDUAL_VOL_POINTS"
    )
    assert worked_compact["expected_risk_reward"]["status"] == "NOT_EVALUATED"
    assert "expected move distribution" in worked_compact["expected_risk_reward"][
        "reason"
    ]
    assert worked_compact["scenario_value_changes_after_estimated_costs_usd"] == {
        "one_normal_residual_vol_min_norm": 77.06,
        "two_normal_residual_vol_min_norm": 610.14,
        "adverse_one_normal_residual_vol_min_norm": -989.06,
    }
    compact_text = json.dumps(compact)
    assert "raw_symbol" not in compact_text
    assert "instrument_id" not in compact_text
    assert "LOJ6 P5600" not in compact_text
    assert "candidate_assessment" not in compact
    assert "--full" in compact["full_details"]


def test_receiver_snapshot_leads_with_surface_and_classic_trade_generator() -> None:
    snapshot = _run(_parser().parse_args(["snapshot"]), load_config())

    assert snapshot["research_verdict"] == "NO_TRADE"
    assert snapshot["product_role"] == (
        "SURFACE_MONITOR_AND_CLASSIC_TRADE_IDEA_GENERATOR_NOT_ORDER_SYSTEM"
    )
    assert snapshot["forecast_target"]["realized_strategy_pnl"] is False
    assert snapshot["surface_monitor"] == {
        "nodes": 6,
        "measures": 26,
        "unusual_states": 6,
        "historical_zscore_used_as_trade_selector": False,
        "role": "CURRENT_SURFACE_DESCRIPTION_NOT_TRADE_SELECTOR",
        "listed_smile_fit_diagnostics": {
            "as_of": "2026-07-14",
            "listed_smiles": 7,
            "fit_observations": 201,
            "weighted_rmse_vol_points": 0.8568,
            "approximate_loo_rmse_vol_points": 1.1732,
            "fit_inside_iv_band_fraction": 0.5721,
            "listed_quote_shape_violations": 1,
            "role": "CALIBRATION_DIAGNOSTIC_NOT_FORECAST_VALIDATION",
        },
    }
    generator = snapshot["classic_trade_generator"]
    assert generator["public_horizon_sessions"] == 3
    assert generator["candidate_cards"] == generator["no_trade"] == 26
    assert generator["review_candidates"] == 0
    assert generator["first_failed_gate_counts"] == {"model_validation": 26}
    assert len(generator["research_queue"]) == 26
    assert [row["rank"] for row in generator["research_queue"]] == list(range(1, 27))
    leader = generator["research_queue"][0]
    assert leader["candidate_id"] == "LO-30D-RISK_REVERSAL_25D-3S"
    assert leader["ranking_universe_size"] == 26
    assert round(leader["feature_importance_score"], 2) == 92.85
    assert round(leader["risk_reward_score"], 2) == 23.80
    assert round(leader["overall_score"], 2) == 37.89
    assert leader["feature_evidence_badge"] == "ATTRIBUTION_ONLY"
    evidence = snapshot["feature_evidence"]
    assert evidence["model_specifications"] == 10
    assert evidence["development_predictive_passes"] == 2
    assert evidence["fixed_holdout_passes"] == 4
    assert evidence["fully_validated_specifications"] == 0
    assert evidence["non_surface_incremental_passes"] == 0
    assert evidence["supported_predeclared_interactions"] == 0
    assert evidence["trade_specific_lofo_tests"] == 116
    assert evidence["development_promoted_features"] == 0
    assert evidence["replicated_features"] == 0
    assert evidence["strong_features"] == 0
    assert snapshot["data_and_claim_boundary"]["databento_requests"] == 0
    assert "Independent historical appendices" in snapshot["appendices"]["relationship"]
