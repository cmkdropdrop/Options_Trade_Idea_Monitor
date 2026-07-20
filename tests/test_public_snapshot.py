from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from energy_rv.trade_idea_feature_sets import FAMILY_FEATURE_SETS

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PUBLIC_JSONS = (
    "summary.json",
    "candidate_feasibility_summary.json",
    "validation.json",
    "forecast_validation.json",
    "ml_decision_summary.json",
    "ml_forecast_summary.json",
    "economic_benchmark_audit.json",
    "coverage_sensitivity_audit.json",
    "trade_cards.json",
    "surface_build_manifest.json",
    "signal_build_manifest.json",
    "historical_worked_case.json",
    "classic_trade_ideas.json",
    "current_surface_monitor.json",
    "trade_idea_validation.json",
)
ABSOLUTE_LOCAL_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|/(?:Users|home|var|tmp)/)")
PROHIBITED_ROW_LEVEL_KEYS = {
    "instrument_id",
    "raw_symbol",
    "strike_price",
    "bid",
    "ask",
    "mid",
    "quote_touch_price",
    "displayed_touch_size",
    "quote_snapshot_time",
    "underlying_bid",
    "underlying_ask",
    "underlying_mid",
    "signal_available_at",
    "quote_window_start",
    "quote_window_end",
}


def _strict_json(path: Path) -> Any:
    def reject_non_finite(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_non_finite)


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _keys(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def _check_by_name(validation: dict[str, Any], name: str) -> dict[str, Any]:
    return next(check for check in validation["checks"] if check["name"] == name)


def test_public_jsons_are_strict_and_do_not_expose_local_paths() -> None:
    for name in PUBLIC_JSONS:
        path = OUTPUTS / name
        assert path.is_file(), f"missing public snapshot artifact: {name}"
        payload = _strict_json(path)
        exposed = [value for value in _strings(payload) if ABSOLUTE_LOCAL_PATH.match(value)]
        assert exposed == [], f"{name} exposes absolute local paths: {exposed}"
        row_fields = sorted(set(_keys(payload)).intersection(PROHIBITED_ROW_LEVEL_KEYS))
        assert row_fields == [], f"{name} exposes row-level market fields: {row_fields}"


def test_public_snapshot_metrics_reconcile() -> None:
    summary = _strict_json(OUTPUTS / "summary.json")
    audit = _strict_json(OUTPUTS / "candidate_feasibility_summary.json")
    validation = _strict_json(OUTPUTS / "validation.json")
    forecast_validation = _strict_json(OUTPUTS / "forecast_validation.json")
    decision = _strict_json(OUTPUTS / "ml_decision_summary.json")
    forecast = _strict_json(OUTPUTS / "ml_forecast_summary.json")
    benchmark = _strict_json(OUTPUTS / "economic_benchmark_audit.json")
    coverage = _strict_json(OUTPUTS / "coverage_sensitivity_audit.json")
    cards = _strict_json(OUTPUTS / "trade_cards.json")
    worked = _strict_json(OUTPUTS / "historical_worked_case.json")
    trade_ideas = _strict_json(OUTPUTS / "classic_trade_ideas.json")
    surface_monitor = _strict_json(OUTPUTS / "current_surface_monitor.json")
    trade_validation = _strict_json(OUTPUTS / "trade_idea_validation.json")

    assert validation["passed"] and all(check["passed"] for check in validation["checks"])
    assert forecast_validation["passed"] and all(
        check["passed"] for check in forecast_validation["checks"]
    )

    assert summary["audit_assessment_status"] == audit["assessment_status"]
    assert summary["audit_candidates"] == audit["candidates"]
    assert summary["audit_review_candidates"] == audit["review_candidates"]
    assert summary["audit_no_trade"] == audit["no_trade"]
    assert summary["audit_chronology_failures"] == audit["chronology_failures"]
    assert summary["point_in_time_feature_events"] == 116
    assert summary["point_in_time_event_dates"] == 44
    assert summary["completed_one_week_diagnostics"] == 114
    assert summary["completed_one_week_diagnostic_dates"] == 43
    assert summary["trade_cards"] == len(cards)
    assert summary["review_candidate_cards"] == sum(
        card["assessment_status"] == "REVIEW_CANDIDATE" for card in cards
    )
    assert summary["no_trade_cards"] == sum(
        card["assessment_status"] == "NO_TRADE" for card in cards
    )
    assert audit["audit_scope"] == ("HISTORICAL_QUOTE_FEASIBILITY_NOT_STRATEGY_BACKTEST")
    assert audit["strategy_backtest"] is False
    assert audit["assessment_status"] in {"REVIEW_CANDIDATE", "NO_TRADE"}
    assert audit["audit_completed"] is True
    assert audit["chronology_failures"] == audit["candidates"] == 24
    prohibited_legacy_fields = {
        "performance_claim",
        "performance_fields_present",
        "research_status",
        "timing_invalidated",
        "hit_rate",
        "by_metric",
        "worst_five",
    }
    assert prohibited_legacy_fields.isdisjoint(audit)
    assert all(
        card["assessment_scope"] == "FEATURE_BASED_TRADE_CANDIDATE_NOT_STRATEGY_BACKTEST"
        for card in cards
    )
    assert all(card["lens_origin"] == "DAILY_ML_FORECAST" for card in cards)
    assert {card["assessment_status"] for card in cards} <= {
        "REVIEW_CANDIDATE",
        "NO_TRADE",
    }
    assert all("status" not in card for card in cards)
    for card in cards:
        selection = card["selection_evidence"]
        assert selection["origin"] == "DAILY_ML_FORECAST"
        assert selection["selection_rank"] >= 1
        assert selection["weekly_rv_zscore_used_for_selection"] is False
        assert selection["historical_execution_drill_used_for_selection"] is False
        assert "natural_benchmark_pass" in selection["ranking_inputs"]
        assert card["causality_assessment"]["status"] == "NOT_ESTABLISHED"
        assert card["independent_rv_context"]["evaluation_status"] == "NOT_EVALUATED"
        assert card["forecast_evidence"]["natural_benchmark_sensitivity"] == "PASS"
        assert card["rejected_alternatives"]
        gates = card["gate_assessment"]
        failure_index = next(index for index, gate in enumerate(gates) if gate["status"] == "FAIL")
        assert card["first_failed_gate"] == gates[failure_index]["gate"]
        assert all(gate["status"] == "PASS" for gate in gates[:failure_index])
        assert all(gate["status"] == "NOT_EVALUATED" for gate in gates[failure_index + 1 :])
        for field in (
            "listed_structure",
            "contract_conventions",
            "quotes_and_liquidity",
            "costs",
            "greeks",
            "scenarios",
            "limits",
        ):
            assert card[field]["evaluation_status"] == "NOT_EVALUATED"
        reconciliation = card["feature_evidence"]["prediction_reconciliation"]
        reconstructed = (
            reconciliation["displayed_feature_attribution_sum"]
            + reconciliation["base_and_unshown_feature_remainder"]
        )
        assert abs(reconstructed - card["forecast_evidence"]["expected_change"]) < 1e-12
        assert abs(reconciliation["reconstructed_expected_change"] - reconstructed) < 1e-12

    feasibility_check = _check_by_name(
        validation, "candidate_feasibility_has_no_strategy_performance_fields"
    )
    assert feasibility_check["detail"]["prohibited_performance_columns"] == []
    assert feasibility_check["detail"]["invalid_statuses"] == []
    assert feasibility_check["detail"]["semantic_violations"] == []
    card_check = _check_by_name(validation, "trade_cards_fail_closed_contract")
    assert card_check["detail"]["semantic_violations"] == []

    decision_check = _check_by_name(
        forecast_validation, "forecast_decision_benchmarks_clusters_and_lofo"
    )
    target_check = _check_by_name(
        forecast_validation, "forecast_targets_are_observed_strict_future_labels"
    )
    chronology_check = _check_by_name(forecast_validation, "forecast_purged_oos_chronology")
    assert decision["decision_model_eligible"] == decision_check["detail"]["decision_eligible"]
    assert target_check["detail"]["target_generation"] == "CURRENT_21_TARGET_GENERATION"
    assert target_check["detail"]["target_quantities"] == 21
    assert forecast["target_specifications"] == target_check["detail"]["specifications"]
    assert forecast["target_specifications"] == decision["decision_specifications"] == 105
    assert forecast["oos_predictions"] == chronology_check["detail"]["predictions"]
    assert forecast["pfi_source_fallbacks"] > 0
    assert benchmark["configured_decision_eligible_audited"] == decision["decision_model_eligible"]
    assert (
        benchmark["natural_benchmark_sensitivity_passes"]
        + benchmark["natural_benchmark_sensitivity_failures"]
        == benchmark["configured_decision_eligible_audited"]
    )
    assert coverage["evidence_status"] == "PROVISIONAL_COVERAGE_SENSITIVE"
    assert coverage["robustness_claim"] is False
    assert coverage["licensed_row_level_data_included"] is False
    assert coverage["audited_specifications"] == 5
    assert (
        coverage["headline_findings"]["fixed_confirmation_edge_sign_flips_after_stable_filter"] >= 1
    )
    assert worked["artifact_scope"] == "HISTORICAL_POINT_IN_TIME_WORKED_CASE_NOT_BACKTEST"
    assert worked["case_role"] == "INDEPENDENT_EXECUTION_MECHANICS_DRILL"
    lineage = worked["signal_lineage"]
    assert lineage["selection_basis"] == (
        "RV_RESIDUAL_ZSCORE_PLUS_COMPLETE_QUOTE_COVERAGE"
    )
    assert lineage["selected_by_daily_ml_forecast"] is False
    assert lineage["feature_importance_used_for_selection_or_confirmation"] is False
    assert lineage["relationship_to_current_ml_cards"] == "NONE"
    assert worked["distribution_scope"] == (
        "DERIVED_AGGREGATES_WITHOUT_ROW_LEVEL_MARKET_DATA"
    )
    assert worked["data_boundary"] == {
        "row_level_market_data_included": False,
        "contract_identifiers_included": False,
        "prices_sizes_and_market_timestamps_included": False,
        "description": (
            "Only non-reconstructable derived aggregates and generic leg roles are "
            "published. Locally licensed contract identifiers, BBO prices, sizes and "
            "market-data timestamps are intentionally withheld."
        ),
    }
    assert worked["assessment_status"] == "REVIEW_CANDIDATE"
    assert worked["first_failed_gate"] == "NONE"
    assert worked["selection"]["uses_future_return_markout_or_realized_performance"] is False
    assert len(worked["structure"]["listed_legs"]) == 8
    assert worked["structure"]["normal_butterfly_definition"] == (
        "F=0.5*(put25_iv+call25_iv)-0.5*(atm_put_iv+atm_call_iv)"
    )
    assert worked["structure"]["listed_integer_package_coefficients"] == [1, 1, -1, -1]
    assert worked["structure"]["listed_package_normal_butterfly_feature_units"] == 2.0
    assert worked["structure"]["relative_fly_definition"] == (
        "R=F_target-beta*F_benchmark"
    )
    assert {
        leg["feature_definition_coefficient"]
        for leg in worked["structure"]["listed_legs"]
    } == {-0.5, 0.5}
    assert worked["risk"]["costs"]["option_contracts"] == 24
    assert round(worked["risk"]["costs"]["estimated_total_cost_usd"], 2) == 456.00
    assert (
        round(
            worked["risk"]["relative_fly_cost_breakeven"][
                "approximate_breakeven_relative_fly_vol_points"
            ],
            2,
        )
        == 0.86
    )
    worked_scenarios = {
        row["scenario"]: row
        for row in worked["risk"]["scenario_value_changes"]
    }
    assert (
        round(
            worked_scenarios["fly_rv_thesis_relative_2vol_min_norm"][
                "candidate_value_change_usd_after_estimated_costs"
            ],
            2,
        )
        == 610.14
    )
    assert (
        round(
            worked_scenarios["fly_rv_adverse_relative_1vol_min_norm"][
                "candidate_value_change_usd_after_estimated_costs"
            ],
            2,
        )
        == -989.06
    )
    for scenario_name, expected_move in (
        ("fly_rv_thesis_relative_1vol_min_norm", 1.0),
        ("fly_rv_thesis_relative_2vol_min_norm", 2.0),
        ("fly_rv_adverse_relative_1vol_min_norm", -1.0),
    ):
        scenario = worked_scenarios[scenario_name]
        assert scenario["relative_fly_move_vol_points"] == expected_move
        assert scenario["reconstructed_relative_fly_move_vol_points"] == expected_move
        assert len(scenario["generic_leg_iv_shifts"]) == 8
    hedge_diagnostics = worked["risk"]["relative_fly_hedge_diagnostics"]
    assert round(hedge_diagnostics["historical_target_on_benchmark_beta"], 4) == 0.5638
    assert round(hedge_diagnostics["executed_shape_beta"], 4) == 0.6719
    assert (
        round(hedge_diagnostics["executed_shape_beta_minus_historical_beta"], 4)
        == 0.1082
    )
    assert worked["realized_performance"]["evaluation_status"] == "NOT_EVALUATED_BY_DESIGN"
    assert worked["risk"]["limits"]["thesis_cost_recovery"]["status"] == "PASS"
    assert worked["risk"]["limits"]["expected_risk_reward"]["status"] == (
        "NOT_EVALUATED"
    )

    assert trade_ideas["product_role"] == (
        "SURFACE_MONITOR_AND_CLASSIC_TRADE_IDEA_GENERATOR_NOT_ORDER_SYSTEM"
    )
    assert trade_ideas["as_of"] == surface_monitor["as_of"] == trade_validation["as_of"]
    assert trade_ideas["data_boundary"]["row_level_market_data_included"] is False
    assert surface_monitor["role"] == "CURRENT_SURFACE_DESCRIPTION_NOT_TRADE_SELECTOR"
    assert all(
        measure["used_as_trade_selector"] is False
        for node in surface_monitor["nodes"]
        for measure in node["measures"]
    )
    assert len(trade_ideas["candidates"]) == trade_validation["published_candidates"]
    assert trade_validation["fully_validated_model_specifications"] == 0
    assert trade_validation["databento_requests"] == 0
    assert trade_validation["local_research_validation_passed"] is True
    assert {candidate["decision_status"] for candidate in trade_ideas["candidates"]} == {
        "NO_TRADE"
    }


def test_public_surface_fit_diagnostics_reconcile_and_are_finite() -> None:
    surface_monitor = _strict_json(OUTPUTS / "current_surface_monitor.json")
    trade_ideas = _strict_json(OUTPUTS / "classic_trade_ideas.json")
    diagnostics = surface_monitor["fit_diagnostics"]

    assert diagnostics["as_of"] == surface_monitor["as_of"] == trade_ideas["as_of"]
    assert diagnostics["scope"] == "CURRENT_LISTED_EXPIRY_SMILE_CALIBRATION_DIAGNOSTIC"
    assert diagnostics["data_boundary"] == {
        "individual_option_rows_included": False,
        "observations_are_binned_aggregates": True,
        "symbols_strikes_quotes_sizes_or_timestamps_included": False,
    }

    aggregate = diagnostics["aggregate"]
    smiles = diagnostics["smiles"]
    assert aggregate["listed_smiles"] == len(smiles) == 7
    assert aggregate["fit_observations"] == 201
    assert sum(smile["n_observations"] for smile in smiles) == 201
    assert sum(
        row["observations"]
        for smile in smiles
        for row in smile["binned_observations"]
    ) == 201
    assert [(smile["market"], smile["dte_days"]) for smile in smiles] == sorted(
        ((smile["market"], smile["dte_days"]) for smile in smiles),
        key=lambda item: ({"WTI": 0, "Henry Hub": 1}[item[0]], item[1]),
    )

    for field in (
        "weighted_rmse_vol_points",
        "approximate_loo_rmse_vol_points",
    ):
        assert math.isfinite(float(aggregate[field]))
        assert 0.0 <= float(aggregate[field]) < 100.0
    assert 0.0 <= float(aggregate["fit_inside_iv_band_fraction"]) <= 1.0
    assert int(aggregate["listed_quote_shape_violations"]) >= 0

    shape_violations = 0
    for smile in smiles:
        assert smile["n_observations"] == sum(
            row["observations"] for row in smile["binned_observations"]
        )
        assert smile["n_observations"] >= smile["n_strikes"] >= 1
        assert float(smile["dte_days"]) > 0.0
        assert float(smile["log_moneyness_coverage"]) > 0.0
        assert 0.0 <= float(smile["fit_inside_iv_band_fraction"]) <= 1.0
        assert 0.0 <= float(smile["composite_data_quality_score"]) <= 1.0
        for field in (
            "weighted_rmse_vol_points",
            "approximate_loo_rmse_vol_points",
            "robust_residual_scale_vol_points",
            "median_absolute_residual_vol_points",
            "p90_absolute_residual_vol_points",
            "median_iv_band_width_vol_points",
        ):
            assert math.isfinite(float(smile[field]))
            assert 0.0 <= float(smile[field]) < 100.0

        shape_violations += int(smile["listed_quote_monotonicity_violations"])
        shape_violations += int(smile["listed_quote_convexity_violations"])
        for row in smile["binned_observations"]:
            assert row["option_side"] in {"PUT", "CALL"}
            assert int(row["observations"]) >= 1
            assert 0.0 <= float(row["fit_inside_iv_band_fraction"]) <= 1.0
            for field in (
                "log_moneyness",
                "observed_iv_vol_points",
                "fitted_iv_vol_points",
                "residual_vol_points",
            ):
                assert math.isfinite(float(row[field]))
            assert float(row["residual_vol_points"]) == pytest.approx(
                float(row["observed_iv_vol_points"])
                - float(row["fitted_iv_vol_points"]),
                abs=2e-4,
            )

        curve_x = [float(row["log_moneyness"]) for row in smile["fit_curve"]]
        assert len(curve_x) >= 3
        assert all(math.isfinite(value) for value in curve_x)
        assert all(
            right > left for left, right in zip(curve_x, curve_x[1:], strict=False)
        )
        assert all(
            math.isfinite(float(row["fitted_iv_vol_points"]))
            and 0.0 < float(row["fitted_iv_vol_points"]) <= 300.0
            for row in smile["fit_curve"]
        )

    assert shape_violations == aggregate["listed_quote_shape_violations"]


def test_public_manifests_contain_hashes_but_no_embedded_data() -> None:
    for name, stage in (
        ("surface_build_manifest.json", "surface"),
        ("signal_build_manifest.json", "signals"),
    ):
        manifest = _strict_json(OUTPUTS / name)
        assert manifest["stage"] == stage
        for artifact in [*manifest["inputs"], *manifest["outputs"]]:
            path = artifact["path"]
            assert not ABSOLUTE_LOCAL_PATH.match(path)
            assert len(artifact["sha256"]) == 64
            assert artifact["bytes"] > 0


def test_publish_and_docker_allowlists_cover_only_small_snapshot_files() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    for name in PUBLIC_JSONS:
        allowlist_entry = f"!outputs/{name}"
        assert allowlist_entry in gitignore
        assert allowlist_entry in dockerignore
        assert f"outputs/{name}" in dockerfile

    for name in ("classic_trade_ideas.csv",):
        allowlist_entry = f"!outputs/{name}"
        assert allowlist_entry in gitignore
        assert allowlist_entry in dockerignore
        assert f"outputs/{name}" in dockerfile

    for name in (
        "volatility_surface_fit.png",
        "feature_importance_summary.png",
        "trade_idea_ranking.png",
        "dashboard_reviewer_path.png",
    ):
        allowlist_entry = f"!docs/figures/{name}"
        assert allowlist_entry in gitignore
        assert allowlist_entry in dockerignore
    assert "COPY docs/figures ./docs/figures" in dockerfile

    assert "COPY pyproject.toml README.md requirements-lock.txt ./" in dockerfile
    assert "pip install --no-cache-dir -r requirements-lock.txt" in dockerfile
    assert "pip install --no-cache-dir --no-deps ." in dockerfile

    assert not any(line.startswith("!") and line.endswith(".parquet") for line in gitignore)
    assert not any(line.startswith("!") and line.endswith(".parquet") for line in dockerignore)


def test_readme_is_the_only_current_markdown_and_covers_the_four_part_story() -> None:
    markdowns = sorted(
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*.md")
        if "old" not in path.relative_to(ROOT).parts
        and "clean" not in path.relative_to(ROOT).parts
        and ".pytest_cache" not in path.relative_to(ROOT).parts
    )
    assert markdowns == ["README.md"]

    clean_root = ROOT / "clean"
    if clean_root.is_dir():
        clean_markdowns = sorted(
            path.relative_to(clean_root).as_posix()
            for path in clean_root.rglob("*")
            if path.is_file() and path.suffix.casefold() == ".md"
        )
        assert clean_markdowns == ["README.md"]

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme.index("## 3-minute reviewer path") < readme.index("## Technical appendix")
    for heading in (
        "### 1. Surface fit",
        "### 2. Classic trades and today's surface",
        "### 3. Feature Importance",
        "### 4. Trade-idea scoring",
    ):
        assert heading in readme
    for figure in (
        "docs/figures/dashboard_reviewer_path.png",
        "docs/figures/volatility_surface_fit.png",
        "docs/figures/feature_importance_summary.png",
        "docs/figures/trade_idea_ranking.png",
    ):
        assert figure in readme
    assert "outputs/classic_trade_ideas.csv" in readme
    assert "outputs/classic_trade_ideas.json" in readme
    assert "outputs/historical_worked_case.json" in readme
    assert "not a\nbacktest" in readme
    for structure in (
        "ATM straddle",
        "25D downside risk reversal",
        "25D butterfly",
        "10D/25D put wing",
        "30x90 ATM calendar",
    ):
        assert structure in readme[: readme.index("## Technical appendix")]
    assert "TRADE_IDEA_MONITOR.md" not in readme
    assert "Feature Importance itself is **not cost-adjusted**" in readme
    assert "Risk/Reward Point Score = 100 × Reward / (Reward + Risk)" in readme
    assert "1,000 circular" in readme
    assert "10th percentile" in readme
    assert "`exit_date <= as_of`" in readme
    assert "same 18:05 UTC" in readme
    assert "`available_at` timestamp" in readme
    for specification in FAMILY_FEATURE_SETS.values():
        for feature in specification.full_model:
            assert f"`{feature}`" in readme

    trade_ideas = json.loads(
        (OUTPUTS / "classic_trade_ideas.json").read_text(encoding="utf-8")
    )
    candidate_ids = {
        str(candidate["candidate_id"]) for candidate in trade_ideas["candidates"]
    }
    assert all(candidate_id not in readme for candidate_id in candidate_ids)
