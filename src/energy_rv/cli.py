from __future__ import annotations

import argparse
import json
import logging
from typing import Any

from .config import MonitorConfig, load_config
from .coverage_audit import CoverageSensitivityAudit
from .data import (
    DatabentoDataBuilder,
    build_cached_definition_union,
    rebuild_cached_universes,
)
from .decision import DecisionPipeline
from .economic_benchmarks import EconomicBenchmarkAudit
from .forecast import ForecastPipeline, LocalForecastDataBuilder
from .reporting import ReportBuilder, load_review_snapshot
from .signals import SignalPipeline
from .surface import SurfacePipeline
from .trade_idea_pipeline import ClassicTradeIdeaPipeline
from .trades import CandidateFeasibilityAuditEngine, TradeCardEngine
from .validation import ProjectValidator


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Energy Options Feature-Based Trade Candidate Monitor"
    )
    parser.add_argument("--config", default=None, help="Path to YAML configuration")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--start", default=None, help="Override sample start date")
    parser.add_argument("--end", default=None, help="Override sample end date")
    parser.add_argument("--workers", type=int, default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight", help="Check access, range and request costs")
    download = subparsers.add_parser("download", help="Download and cache market data")
    download.add_argument("--refresh", action="store_true")
    download.add_argument("--skip-preflight", action="store_true")
    subparsers.add_parser("surfaces", help="Build listed and constant-maturity surfaces")
    subparsers.add_parser("signals", help="Fit rolling factor model and markouts")
    subparsers.add_parser(
        "forecast-import",
        help="Copy existing local daily forecast artifacts; never calls Databento",
    )
    subparsers.add_parser(
        "forecast",
        help="Run the local-only 1-5 day probabilistic ML forecast monitor",
    )
    subparsers.add_parser(
        "forecast-validate",
        help="Validate only local forecast lineage, leakage controls and outputs",
    )
    subparsers.add_parser(
        "forecast-refresh-evidence",
        help="Rebuild deterministic LOCO/SHAP/latest summaries from a completed forecast run",
    )
    subparsers.add_parser(
        "forecast-decision",
        help="Compare decision models and rebuild benchmark/cluster evidence from local outputs",
    )
    subparsers.add_parser(
        "forecast-benchmark-audit",
        help="Run post-hoc target-specific economic benchmark sensitivity checks",
    )
    coverage = subparsers.add_parser(
        "forecast-coverage-audit",
        help=("Audit tail metrics against observed-strike coverage using local artifacts only"),
    )
    coverage.add_argument(
        "--snapshot-only",
        action="store_true",
        help="Read the license-safe stored aggregate; do not require local Parquet files",
    )
    subparsers.add_parser(
        "trade-ideas",
        help=(
            "Build the surface monitor and classic trade-idea cards from existing local "
            "artifacts; never calls Databento"
        ),
    )
    cards = subparsers.add_parser(
        "cards", help="Assess feature-ranked trade candidates through quote and risk gates"
    )
    cards.add_argument("--refresh-bbo", action="store_true")
    cards.add_argument("--max-cards", type=int, default=3)
    audit = subparsers.add_parser(
        "feasibility-audit",
        help=(
            "Audit historical candidate chronology, quotes and risk gates; "
            "candidate feasibility only"
        ),
    )
    audit.add_argument("--max-events", type=int, default=None)
    subparsers.add_parser("report", help="Build the interactive HTML report")
    snapshot = subparsers.add_parser(
        "snapshot",
        help="Show the committed, license-safe result snapshot; never calls Databento",
    )
    snapshot.add_argument(
        "--full",
        action="store_true",
        help="Print the full candidate-card payload instead of the reviewer summary",
    )
    subparsers.add_parser(
        "repair-local-universe",
        help="Rebuild PIT definition/universe caches without any network request",
    )
    subparsers.add_parser("validate", help="Validate data lineage and generated outputs")
    rebuild = subparsers.add_parser(
        "rebuild-local",
        help="Rebuild the core monitor from cached local market data; never downloads",
    )
    rebuild.add_argument("--max-cards", type=int, default=3)
    run = subparsers.add_parser("run", help="Run the complete real-data pipeline")
    run.add_argument("--refresh", action="store_true")
    run.add_argument("--skip-preflight", action="store_true")
    run.add_argument("--refresh-bbo", action="store_true")
    run.add_argument("--max-cards", type=int, default=3)
    return parser


def _configure(args: argparse.Namespace) -> MonitorConfig:
    config = load_config(args.config)
    if args.start:
        config.data["start"] = args.start
    if args.end:
        config.data["end"] = args.end
    if args.workers:
        config.data["max_workers"] = args.workers
    return config


def _compact_review_snapshot(
    snapshot: dict[str, Any],
    coverage_audit: dict[str, Any] | None = None,
    historical_worked_case: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reduce the full audit object to the facts a receiver needs on first review."""
    ml = snapshot.get("primary_ml_forecast")
    ml = ml if isinstance(ml, dict) else {}
    rv = snapshot.get("companion_rv_signal_study")
    rv = rv if isinstance(rv, dict) else {}
    assessment = snapshot.get("candidate_assessment")
    assessment = assessment if isinstance(assessment, dict) else {}
    candidates = assessment.get("candidates")
    candidates = candidates if isinstance(candidates, list) else []
    primary_candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    primary_forecast = primary_candidate.get("forecast_evidence")
    primary_forecast = primary_forecast if isinstance(primary_forecast, dict) else {}
    primary_selection = primary_candidate.get("selection_evidence")
    primary_selection = primary_selection if isinstance(primary_selection, dict) else {}
    archive = snapshot.get("candidate_feasibility_audit")
    archive = archive if isinstance(archive, dict) else {}
    validation = snapshot.get("validation")
    validation = validation if isinstance(validation, dict) else {}
    latest = snapshot.get("latest_screen")
    latest = latest if isinstance(latest, dict) else {}
    coverage = coverage_audit if isinstance(coverage_audit, dict) else {}
    coverage_findings = coverage.get("headline_findings")
    coverage_findings = coverage_findings if isinstance(coverage_findings, dict) else {}
    audited_specifications = coverage.get("audited_specifications", 0)
    worked = historical_worked_case if isinstance(historical_worked_case, dict) else {}
    worked_lineage = worked.get("signal_lineage")
    worked_lineage = worked_lineage if isinstance(worked_lineage, dict) else {}
    chronology = worked.get("chronology")
    chronology = chronology if isinstance(chronology, dict) else {}
    signal = worked.get("signal")
    signal = signal if isinstance(signal, dict) else {}
    structure = worked.get("structure")
    structure = structure if isinstance(structure, dict) else {}
    listed_legs = structure.get("listed_legs")
    listed_legs = listed_legs if isinstance(listed_legs, list) else []
    risk = worked.get("risk")
    risk = risk if isinstance(risk, dict) else {}
    costs = risk.get("costs")
    costs = costs if isinstance(costs, dict) else {}
    breakeven = risk.get("relative_fly_cost_breakeven")
    breakeven = breakeven if isinstance(breakeven, dict) else {}
    hedge_diagnostics = risk.get("relative_fly_hedge_diagnostics")
    hedge_diagnostics = hedge_diagnostics if isinstance(hedge_diagnostics, dict) else {}
    worked_limits = risk.get("limits")
    worked_limits = worked_limits if isinstance(worked_limits, dict) else {}
    expected_risk_reward = worked_limits.get("expected_risk_reward")
    expected_risk_reward = expected_risk_reward if isinstance(expected_risk_reward, dict) else {}
    scenario_rows = risk.get("scenario_value_changes")
    scenario_rows = scenario_rows if isinstance(scenario_rows, list) else []
    scenarios = {
        row.get("scenario"): row.get("candidate_value_change_usd_after_estimated_costs")
        for row in scenario_rows
        if isinstance(row, dict) and isinstance(row.get("scenario"), str)
    }

    def rounded(value: Any, digits: int = 2) -> float | str:
        try:
            return round(float(value), digits)
        except (TypeError, ValueError):
            return "NOT_EVALUATED"

    return {
        "scope": snapshot.get("scope", "license-safe committed result snapshot"),
        "research_verdict": snapshot.get("research_verdict", "NO_TRADE"),
        "as_of": {
            "analysis_date": ml.get("analysis_date", "NOT_EVALUATED"),
            "expected_latest_session_at_assessment": ml.get(
                "expected_latest_session_at_assessment", "NOT_EVALUATED"
            ),
            "staleness_business_days_at_assessment": ml.get(
                "staleness_business_days_at_assessment", "NOT_EVALUATED"
            ),
        },
        "predictive_evidence": {
            "target_horizon_specifications": ml.get("target_horizon_specifications", 0),
            "configured_passes": ml.get("decision_eligible_specifications", 0),
            "post_hoc_natural_benchmark_passes": ml.get("natural_benchmark_sensitivity_passes", 0),
            "provisional_driver_pairs": ml.get("provisional_dynamic_driver_pairs", 0),
            "strong_fixed_period_driver_pairs": ml.get("strong_holdout_driver_pairs", 0),
            "live_watch_rows": ml.get("live_watch_rows", 0),
        },
        "coverage_sensitivity": {
            "evidence_status": coverage.get("evidence_status", "NOT_EVALUATED"),
            "robustness_claim": bool(coverage.get("robustness_claim", False)),
            "stable_coverage_fixed_confirmation": {
                "positive_point_edge": (
                    f"{coverage_findings.get('fixed_confirmation_stable_positive_edge_specifications', 0)}"
                    f"/{audited_specifications}"
                ),
                "positive_95pct_interval": (
                    f"{coverage_findings.get('fixed_confirmation_stable_positive_ci_specifications', 0)}"
                    f"/{audited_specifications}"
                ),
                "edge_sign_reversals": coverage_findings.get(
                    "fixed_confirmation_edge_sign_flips_after_stable_filter", 0
                ),
            },
            "interpretation": coverage_findings.get(
                "interpretation", "Coverage sensitivity was not evaluated."
            ),
        },
        "current_candidate_cards": {
            "cards": latest.get("cards", assessment.get("assessed_candidates", 0)),
            "review_candidates": latest.get(
                "review_candidates", assessment.get("review_candidates", 0)
            ),
            "no_trade": latest.get("no_trade", assessment.get("no_trade_candidates", 0)),
            "first_failed_gate_counts": latest.get("first_failed_gate_counts", {}),
        },
        "primary_feature_led_candidate": {
            "origin": primary_selection.get("origin", "NOT_EVALUATED"),
            "forecast_id": primary_candidate.get("forecast_id", "NOT_EVALUATED"),
            "selection_rank": primary_selection.get("selection_rank", "NOT_EVALUATED"),
            "weekly_rv_zscore_used_for_selection": primary_selection.get(
                "weekly_rv_zscore_used_for_selection", "NOT_EVALUATED"
            ),
            "target": primary_forecast.get("target", "NOT_EVALUATED"),
            "asset": primary_forecast.get("asset", "NOT_EVALUATED"),
            "tenor_dte": primary_forecast.get("tenor_dte", "NOT_EVALUATED"),
            "horizon_sessions": primary_forecast.get("horizon_sessions", "NOT_EVALUATED"),
            "expected_change": rounded(primary_forecast.get("expected_change"), 6),
            "assessment_status": primary_candidate.get("assessment_status", "NOT_EVALUATED"),
            "first_failed_gate": primary_candidate.get("first_failed_gate", "NOT_EVALUATED"),
        },
        "historical_worked_case": {
            "case_role": worked.get("case_role", "NOT_EVALUATED"),
            "selection_basis": worked_lineage.get("selection_basis", "NOT_EVALUATED"),
            "selected_by_daily_ml_forecast": worked_lineage.get(
                "selected_by_daily_ml_forecast", "NOT_EVALUATED"
            ),
            "feature_importance_used": worked_lineage.get(
                "feature_importance_used_for_selection_or_confirmation",
                "NOT_EVALUATED",
            ),
            "assessment_status": worked.get("assessment_status", "NOT_EVALUATED"),
            "first_failed_gate": worked.get("first_failed_gate", "NOT_EVALUATED"),
            "chronology_and_event": {
                "case_id": signal.get("case_id", "NOT_EVALUATED"),
                "event_date": signal.get("event_date", "NOT_EVALUATED"),
                "signal_date": chronology.get("signal_date", "NOT_EVALUATED"),
                "quote_review_date": chronology.get("quote_review_date", "NOT_EVALUATED"),
                "signal_age_business_days": chronology.get(
                    "signal_age_business_days", "NOT_EVALUATED"
                ),
            },
            "structure_and_size": {
                "expression": structure.get("expression", "NOT_EVALUATED"),
                "benchmark_feature": structure.get("benchmark_feature", "NOT_EVALUATED"),
                "normal_butterfly_definition": structure.get(
                    "normal_butterfly_definition", "NOT_EVALUATED"
                ),
                "listed_package_normal_butterfly_feature_units": rounded(
                    structure.get("listed_package_normal_butterfly_feature_units")
                ),
                "relative_fly_definition": structure.get(
                    "relative_fly_definition", "NOT_EVALUATED"
                ),
                "listed_option_legs": len(listed_legs),
                "option_contracts": costs.get("option_contracts", "NOT_EVALUATED"),
            },
            "hedge_beta_diagnostics": {
                "historical_regression_beta": rounded(
                    hedge_diagnostics.get("historical_target_on_benchmark_beta"), 4
                ),
                "executed_integer_package_shape_beta": rounded(
                    hedge_diagnostics.get("executed_shape_beta"), 4
                ),
                "executed_minus_historical_beta": rounded(
                    hedge_diagnostics.get("executed_shape_beta_minus_historical_beta"), 4
                ),
            },
            "estimated_total_execution_cost_usd": rounded(costs.get("estimated_total_cost_usd")),
            "cost_breakeven_relative_fly_vol_points": rounded(
                breakeven.get("approximate_breakeven_relative_fly_vol_points")
            ),
            "cost_breakeven_unit": breakeven.get("unit", "NOT_EVALUATED"),
            "expected_risk_reward": {
                "status": expected_risk_reward.get("status", "NOT_EVALUATED"),
                "reason": expected_risk_reward.get("reason", "NOT_EVALUATED"),
            },
            "scenario_value_changes_after_estimated_costs_usd": {
                "one_normal_residual_vol_min_norm": rounded(
                    scenarios.get("fly_rv_thesis_relative_1vol_min_norm")
                ),
                "two_normal_residual_vol_min_norm": rounded(
                    scenarios.get("fly_rv_thesis_relative_2vol_min_norm")
                ),
                "adverse_one_normal_residual_vol_min_norm": rounded(
                    scenarios.get("fly_rv_adverse_relative_1vol_min_norm")
                ),
            },
            "decision": worked.get("decision", "NOT_EVALUATED"),
            "next_action": worked.get("next_action", "NOT_EVALUATED"),
            "boundary": (
                "Worked decision audit only: no fill, exit, markout, future return, "
                "or row-level market data is included in this compact snapshot."
            ),
        },
        "weekly_rv_context": {
            "point_in_time_feature_events": rv.get("point_in_time_feature_events", 0),
            "event_dates": rv.get("point_in_time_event_dates", 0),
            "completed_one_week_diagnostics": rv.get("completed_one_week_diagnostics", 0),
            "direction_response_rate": rv.get("one_week_direction_response_rate", "NOT_EVALUATED"),
            "mean_direction_adjusted_response_vol_points": rv.get(
                "one_week_mean_response_vol_points", "NOT_EVALUATED"
            ),
        },
        "archived_chronology_audit": {
            "candidates": archive.get("candidates", 0),
            "no_trade": archive.get("no_trade", 0),
            "chronology_failures": archive.get("chronology_failures", 0),
        },
        "validation_passed": validation.get("passed", False),
        "important_boundary": snapshot.get("important_boundary", "NOT_EVALUATED"),
        "full_details": "Run `python -m energy_rv snapshot --full`.",
    }


def _compact_trade_idea_snapshot(
    trade_ideas: dict[str, Any],
    surface_monitor: dict[str, Any],
    trade_validation: dict[str, Any],
    *,
    legacy_appendix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lead the receiver snapshot with the integrated surface/trade product."""

    candidates = trade_ideas.get("candidates")
    candidates = (
        [row for row in candidates if isinstance(row, dict)]
        if isinstance(candidates, list)
        else []
    )
    review_count = sum(
        row.get("decision_status") == "REVIEW_CANDIDATE" for row in candidates
    )
    failures: dict[str, int] = {}
    queue: list[dict[str, Any]] = []
    for candidate in candidates:
        gate = str(candidate.get("first_failed_gate", "INVALID_OR_INCOMPLETE_ARTIFACT"))
        if candidate.get("decision_status") != "REVIEW_CANDIDATE":
            failures[gate] = failures.get(gate, 0) + 1
        market = candidate.get("market")
        market = market if isinstance(market, dict) else {}
        trade = candidate.get("trade")
        trade = trade if isinstance(trade, dict) else {}
        surface = candidate.get("current_surface")
        surface = surface if isinstance(surface, dict) else {}
        forecast = candidate.get("forecast_after_cost")
        forecast = forecast if isinstance(forecast, dict) else {}
        ranking = candidate.get("ranking")
        ranking = ranking if isinstance(ranking, dict) else {}
        feature_ranking = ranking.get("feature_importance")
        feature_ranking = feature_ranking if isinstance(feature_ranking, dict) else {}
        queue.append(
            {
                "candidate_id": candidate.get("candidate_id", "NOT_EVALUATED"),
                "rank": ranking.get("rank", "NOT_EVALUATED"),
                "ranking_universe_size": ranking.get(
                    "universe_size", "NOT_EVALUATED"
                ),
                "overall_score": ranking.get("overall_score", "NOT_EVALUATED"),
                "feature_importance_score": ranking.get(
                    "feature_importance_score", "NOT_EVALUATED"
                ),
                "feature_evidence_badge": feature_ranking.get(
                    "evidence_badge", "NOT_EVALUATED"
                ),
                "risk_reward_score": ranking.get(
                    "risk_reward_score", "NOT_EVALUATED"
                ),
                "market": f"{market.get('asset', 'NOT_EVALUATED')} "
                f"{market.get('tenor_bucket', 'NOT_EVALUATED')}",
                "horizon_sessions": market.get("horizon_sessions", "NOT_EVALUATED"),
                "surface_measure": surface.get("metric", "NOT_EVALUATED"),
                "surface_state": surface.get("state_label", "NOT_EVALUATED"),
                "research_direction": f"{trade.get('side', 'NOT_EVALUATED')} "
                f"{trade.get('display_name', 'NOT_EVALUATED')}",
                "gross_forecast": forecast.get("gross_forecast", "NOT_EVALUATED"),
                "estimated_cost": forecast.get("estimated_cost", "NOT_EVALUATED"),
                "net_edge": forecast.get("net_edge", "NOT_EVALUATED"),
                "unit": forecast.get("unit", "NOT_EVALUATED"),
                "decision_status": candidate.get("decision_status", "NO_TRADE"),
                "first_failed_gate": gate,
            }
        )

    nodes = surface_monitor.get("nodes")
    nodes = [node for node in nodes if isinstance(node, dict)] if isinstance(nodes, list) else []
    measures = [
        measure
        for node in nodes
        for measure in (
            node.get("measures") if isinstance(node.get("measures"), list) else []
        )
        if isinstance(measure, dict)
    ]
    unusual = sum(
        measure.get("state_label") == "UNUSUAL_SURFACE_STATE" for measure in measures
    )
    surface_fit = surface_monitor.get("fit_diagnostics")
    surface_fit = surface_fit if isinstance(surface_fit, dict) else {}
    surface_fit_aggregate = surface_fit.get("aggregate")
    surface_fit_aggregate = (
        surface_fit_aggregate if isinstance(surface_fit_aggregate, dict) else {}
    )
    ranking_validation = trade_validation.get("ranking")
    ranking_validation = (
        ranking_validation if isinstance(ranking_validation, dict) else {}
    )
    legacy = legacy_appendix if isinstance(legacy_appendix, dict) else {}
    legacy_worked = legacy.get("historical_worked_case")
    legacy_worked = legacy_worked if isinstance(legacy_worked, dict) else {}
    legacy_weekly = legacy.get("weekly_rv_context")
    legacy_weekly = legacy_weekly if isinstance(legacy_weekly, dict) else {}
    return {
        "scope": "license-safe Surface Monitor + Classic Trade Idea Generator snapshot",
        "product_role": trade_ideas.get(
            "product_role",
            "SURFACE_MONITOR_AND_CLASSIC_TRADE_IDEA_GENERATOR_NOT_ORDER_SYSTEM",
        ),
        "research_verdict": "REVIEW_CANDIDATE" if review_count else "NO_TRADE",
        "as_of": trade_ideas.get("as_of", surface_monitor.get("as_of", "NOT_EVALUATED")),
        "forecast_target": trade_ideas.get("forecast_target", {}),
        "surface_monitor": {
            "nodes": len(nodes),
            "measures": len(measures),
            "unusual_states": unusual,
            "historical_zscore_used_as_trade_selector": any(
                measure.get("used_as_trade_selector") is True for measure in measures
            ),
            "role": surface_monitor.get("role", "NOT_EVALUATED"),
            "listed_smile_fit_diagnostics": {
                "as_of": surface_fit.get("as_of", "NOT_EVALUATED"),
                "listed_smiles": surface_fit_aggregate.get(
                    "listed_smiles", "NOT_EVALUATED"
                ),
                "fit_observations": surface_fit_aggregate.get(
                    "fit_observations", "NOT_EVALUATED"
                ),
                "weighted_rmse_vol_points": surface_fit_aggregate.get(
                    "weighted_rmse_vol_points", "NOT_EVALUATED"
                ),
                "approximate_loo_rmse_vol_points": surface_fit_aggregate.get(
                    "approximate_loo_rmse_vol_points", "NOT_EVALUATED"
                ),
                "fit_inside_iv_band_fraction": surface_fit_aggregate.get(
                    "fit_inside_iv_band_fraction", "NOT_EVALUATED"
                ),
                "listed_quote_shape_violations": surface_fit_aggregate.get(
                    "listed_quote_shape_violations", "NOT_EVALUATED"
                ),
                "role": "CALIBRATION_DIAGNOSTIC_NOT_FORECAST_VALIDATION",
            },
        },
        "classic_trade_generator": {
            "public_horizon_sessions": trade_validation.get(
                "primary_horizon_sessions", "NOT_EVALUATED"
            ),
            "candidate_cards": len(candidates),
            "review_candidates": review_count,
            "no_trade": len(candidates) - review_count,
            "first_failed_gate_counts": failures,
            "research_queue": queue,
        },
        "feature_evidence": {
            "model_specifications": trade_validation.get("model_specifications", 0),
            "development_predictive_passes": trade_validation.get(
                "development_predictive_passes", 0
            ),
            "fixed_holdout_passes": trade_validation.get(
                "holdout_confirmation_passes", 0
            ),
            "fully_validated_specifications": trade_validation.get(
                "fully_validated_model_specifications", 0
            ),
            "non_surface_incremental_passes": trade_validation.get(
                "non_surface_incremental_passes", 0
            ),
            "predeclared_interaction_tests": trade_validation.get(
                "predeclared_interaction_tests", 0
            ),
            "supported_predeclared_interactions": trade_validation.get(
                "supported_predeclared_interactions", 0
            ),
            "trade_specific_lofo_tests": ranking_validation.get(
                "trade_specific_lofo_tests", 0
            ),
            "development_promoted_features": ranking_validation.get(
                "development_promoted_features", 0
            ),
            "replicated_features": ranking_validation.get(
                "replicated_features", 0
            ),
            "strong_features": ranking_validation.get("strong_features", 0),
        },
        "data_and_claim_boundary": {
            "databento_requests": trade_validation.get("databento_requests", "NOT_EVALUATED"),
            "local_research_validation_passed": trade_validation.get(
                "local_research_validation_passed", False
            ),
            "strategy_backtest": False,
            "realized_pnl_claim": False,
            "row_level_market_data_included": False,
            "order_system": False,
        },
        "next_action": (
            "Keep the family specifications frozen and collect new completed outcomes; "
            "do not promote a z-score, attribution or favorable point forecast on its own."
        ),
        "appendices": {
            "legacy_broad_ml_study": legacy.get("predictive_evidence", {}),
            "independent_execution_drill": {
                "case_role": legacy_worked.get("case_role", "NOT_EVALUATED"),
                "selection_basis": legacy_worked.get("selection_basis", "NOT_EVALUATED"),
                "feature_importance_used": legacy_worked.get(
                    "feature_importance_used", "NOT_EVALUATED"
                ),
                "assessment_status": legacy_worked.get(
                    "assessment_status", "NOT_EVALUATED"
                ),
                "expected_risk_reward": legacy_worked.get(
                    "expected_risk_reward", {"status": "NOT_EVALUATED"}
                ),
            },
            "weekly_rv_context": {
                "point_in_time_feature_events": legacy_weekly.get(
                    "point_in_time_feature_events", 0
                ),
                "completed_one_week_diagnostics": legacy_weekly.get(
                    "completed_one_week_diagnostics", 0
                ),
                "direction_response_rate": legacy_weekly.get(
                    "direction_response_rate", "NOT_EVALUATED"
                ),
                "mean_direction_adjusted_response_vol_points": legacy_weekly.get(
                    "mean_direction_adjusted_response_vol_points", "NOT_EVALUATED"
                ),
            },
            "relationship": (
                "Independent historical appendices; they do not select, validate or rescue "
                "the current classic trade cards."
            ),
        },
        "details": {
            "human_report": "README.md",
            "sortable_candidate_table": "outputs/classic_trade_ideas.csv",
            "aggregate_evidence": "outputs/trade_idea_validation.json",
            "full_snapshot": "Run `python -m energy_rv snapshot --full`.",
        },
    }


def _run(args: argparse.Namespace, config: MonitorConfig) -> dict[str, Any]:
    databento_allowed = bool(config.data.get("allow_databento_requests", False))
    databento_operations = {"preflight", "download", "run"}
    if args.command in databento_operations and not databento_allowed:
        raise RuntimeError(
            f"'{args.command}' is disabled because data.allow_databento_requests=false. "
            "Use the local-only forecast commands for this work sample."
        )
    if args.command == "cards" and args.refresh_bbo and not databento_allowed:
        raise RuntimeError("--refresh-bbo is disabled because data.allow_databento_requests=false.")
    if args.command == "preflight":
        return DatabentoDataBuilder(config).preflight()
    if args.command == "download":
        return DatabentoDataBuilder(config, refresh=args.refresh).run(
            skip_preflight=args.skip_preflight
        )
    if args.command == "surfaces":
        return SurfacePipeline(config).run()
    if args.command == "signals":
        return SignalPipeline(config).run()
    if args.command == "forecast-import":
        return LocalForecastDataBuilder(config).run()
    if args.command == "forecast":
        feature_discovery = ForecastPipeline(config).run()
        decision_layer = DecisionPipeline(config).run()
        return {
            "feature_discovery": feature_discovery,
            "decision_layer": decision_layer,
            "economic_benchmark_audit": EconomicBenchmarkAudit(config).run(),
        }
    if args.command == "forecast-validate":
        return ProjectValidator(config).run_forecast()
    if args.command == "forecast-refresh-evidence":
        feature_discovery = ForecastPipeline(config).refresh_evidence()
        decision_layer = DecisionPipeline(config).refresh_evidence()
        return {
            "feature_discovery": feature_discovery,
            "decision_layer": decision_layer,
            "economic_benchmark_audit": EconomicBenchmarkAudit(config).run(),
        }
    if args.command == "forecast-decision":
        decision_layer = DecisionPipeline(config).run()
        return {
            "decision_layer": decision_layer,
            "economic_benchmark_audit": EconomicBenchmarkAudit(config).run(),
        }
    if args.command == "forecast-benchmark-audit":
        return EconomicBenchmarkAudit(config).run()
    if args.command == "forecast-coverage-audit":
        audit = CoverageSensitivityAudit(config)
        return audit.load_snapshot() if args.snapshot_only else audit.run()
    if args.command == "trade-ideas":
        result = ClassicTradeIdeaPipeline(config).run()
        summary = dict(result.summary)
        if summary.get("databento_requests") != 0:
            raise RuntimeError(
                "The local-only trade-ideas command did not prove zero Databento requests."
            )
        compact = {
            key: value
            for key, value in summary.items()
            if key
            not in {
                "model_evidence",
                "interaction_evidence",
                "frozen_feature_sets",
            }
        }
        return {
            **compact,
            "execution_mode": "LOCAL_ONLY_NO_DATABENTO_REQUEST_PATH",
            "databento_requests": 0,
            "detailed_evidence": "outputs/trade_idea_validation.json",
        }
    if args.command == "cards":
        return TradeCardEngine(config, refresh_bbo=args.refresh_bbo).run(max_cards=args.max_cards)
    if args.command == "feasibility-audit":
        return CandidateFeasibilityAuditEngine(config).run(max_events=args.max_events)
    if args.command == "report":
        return ReportBuilder(config).run()
    if args.command == "snapshot":
        snapshot = load_review_snapshot(config)
        coverage_path = config.paths.outputs / CoverageSensitivityAudit.JSON_FILENAME
        coverage_audit = (
            json.loads(coverage_path.read_text(encoding="utf-8")) if coverage_path.is_file() else {}
        )
        worked_case_path = config.paths.outputs / "historical_worked_case.json"
        historical_worked_case = (
            json.loads(worked_case_path.read_text(encoding="utf-8"))
            if worked_case_path.is_file()
            else {}
        )
        legacy_compact = _compact_review_snapshot(
            snapshot, coverage_audit, historical_worked_case
        )
        public_files = {
            name: config.paths.outputs / filename
            for name, filename in {
                "trade_ideas": "classic_trade_ideas.json",
                "surface_monitor": "current_surface_monitor.json",
                "trade_validation": "trade_idea_validation.json",
            }.items()
        }
        loaded = {
            name: json.loads(path.read_text(encoding="utf-8"))
            if path.is_file()
            else {}
            for name, path in public_files.items()
        }
        primary = _compact_trade_idea_snapshot(
            loaded["trade_ideas"],
            loaded["surface_monitor"],
            loaded["trade_validation"],
            legacy_appendix=legacy_compact,
        )
        if getattr(args, "full", False):
            return {
                "primary_surface_trade_idea_product": primary,
                "legacy_research_appendix": snapshot,
            }
        return primary
    if args.command == "repair-local-universe":
        definitions = build_cached_definition_union(config)
        return rebuild_cached_universes(config, definitions)
    if args.command == "validate":
        return ProjectValidator(config).run()
    if args.command == "rebuild-local":
        definitions = build_cached_definition_union(config)
        universe_repair = rebuild_cached_universes(config, definitions)
        return {
            "universe_repair": universe_repair,
            "surfaces": SurfacePipeline(config).run(),
            "signals": SignalPipeline(config).run(),
            "feasibility_audit": CandidateFeasibilityAuditEngine(config).run(),
            "cards": TradeCardEngine(config).run(max_cards=args.max_cards),
            "report": ReportBuilder(config).run(),
            "validation": ProjectValidator(config).run(),
        }
    if args.command == "run":
        return {
            "download": DatabentoDataBuilder(config, refresh=args.refresh).run(
                skip_preflight=args.skip_preflight
            ),
            "surfaces": SurfacePipeline(config).run(),
            "signals": SignalPipeline(config).run(),
            "feasibility_audit": CandidateFeasibilityAuditEngine(config).run(),
            "cards": TradeCardEngine(config, refresh_bbo=args.refresh_bbo).run(
                max_cards=args.max_cards
            ),
            "report": ReportBuilder(config).run(),
            "validation": ProjectValidator(config).run(),
        }
    raise AssertionError(args.command)


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    result = _run(args, _configure(args))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
