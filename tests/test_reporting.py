from typing import Any

from energy_rv.config import load_config
from energy_rv.reporting import (
    REQUIRED_CURRENT_GATES,
    _candidate_assessment,
    load_review_snapshot,
)


def _walk(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)


def test_candidate_assessment_fails_closed_for_incomplete_review_card() -> None:
    assessment = _candidate_assessment(
        [
            {
                "card_id": "ML-test",
                "lens_origin": "DAILY_ML_FORECAST",
                "assessment_status": "REVIEW_CANDIDATE",
                "gate_assessment": [
                    {"gate": "configured_decision_evidence", "status": "PASS"},
                    {"gate": "forecast_freshness", "status": "NOT_EVALUATED"},
                ],
            }
        ]
    )

    assert assessment["decision"] == "NO_TRADE"
    assert assessment["review_candidates"] == 0
    assert assessment["no_trade_candidates"] == 1
    candidate = assessment["candidates"][0]
    assert candidate["assessment_status"] == "NO_TRADE"
    assert candidate["first_failed_gate"] == "INVALID_OR_INCOMPLETE_ARTIFACT"
    assert set(candidate["downstream_evaluation"]) == {
        "listed_structure",
        "contract_conventions",
        "quotes_and_liquidity",
        "costs",
        "greeks",
        "scenarios",
        "limits",
    }
    assert all(
        item["evaluation_status"] == "NOT_EVALUATED"
        for item in candidate["downstream_evaluation"].values()
    )


def test_candidate_assessment_requires_connected_downstream_evaluations() -> None:
    assessment = _candidate_assessment(
        [
            {
                "card_id": "ML-all-gates-but-no-downstream",
                "lens_origin": "DAILY_ML_FORECAST",
                "assessment_status": "REVIEW_CANDIDATE",
                "gate_assessment": [
                    {"gate": gate, "status": "PASS"} for gate in sorted(REQUIRED_CURRENT_GATES)
                ],
            }
        ]
    )

    assert assessment["decision"] == "NO_TRADE"
    assert assessment["review_candidates"] == 0
    assert assessment["candidates"][0]["first_failed_gate"] == ("INVALID_OR_INCOMPLETE_ARTIFACT")


def test_review_snapshot_separates_current_cards_rv_and_archive_audit() -> None:
    snapshot = load_review_snapshot(load_config())

    assert snapshot["research_verdict"] == "NO_TRADE"
    assert snapshot["validation"]["passed"] is True

    ml = snapshot["primary_ml_forecast"]
    assert ml["decision_eligible_specifications"] == 9
    assert ml["natural_benchmark_sensitivity_passes"] == 5
    assert ml["natural_benchmark_sensitivity_failures"] == 4
    assert ml["provisional_dynamic_driver_pairs"] == 6
    assert ml["strong_holdout_driver_pairs"] == 0
    assert ml["live_watch_rows"] == 0
    assert "not causality" in ml["interpretation"]
    assert ml["analysis_date"] == "2026-07-14"
    assert ml["expected_latest_session_at_assessment"] != "NOT_EVALUATED"
    assert ml["staleness_business_days_at_assessment"] >= 0

    rv = snapshot["companion_rv_signal_study"]
    assert rv["point_in_time_feature_events"] == 116
    assert rv["point_in_time_event_dates"] == 44
    assert rv["completed_one_week_diagnostics"] == 114
    assert rv["completed_one_week_diagnostic_dates"] == 43
    assert rv["one_week_mean_response_vol_points"] < 0
    assert 0 <= rv["one_week_direction_response_rate"] <= 1
    assert "not combined" in rv["interpretation"]

    assessment = snapshot["candidate_assessment"]
    assert assessment["purpose"] == "daily_ml_feature_candidate_assessment"
    assert assessment["strategy_backtest"] is False
    assert assessment["decision"] == "NO_TRADE"
    assert assessment["assessed_candidates"] == 3
    assert assessment["review_candidates"] == 0
    assert assessment["no_trade_candidates"] == 3
    for candidate in assessment["candidates"]:
        assert candidate["lens_origin"] == "DAILY_ML_FORECAST"
        assert candidate["selection_evidence"]["origin"] == "DAILY_ML_FORECAST"
        assert (
            candidate["selection_evidence"]["weekly_rv_zscore_used_for_selection"] is False
        )
        assert candidate["assessment_status"] == "NO_TRADE"
        assert candidate["forecast_evidence"]["natural_benchmark_sensitivity"] == "PASS"
        assert candidate["feature_evidence"]["attributions"]
        assert all(
            attribution["causal_interpretation"] is False
            for attribution in candidate["feature_evidence"]["attributions"]
        )
        assert candidate["independent_rv_context"]["evaluation_status"] == "NOT_EVALUATED"
        assert candidate["causality_assessment"]["status"] == "NOT_ESTABLISHED"
        assert candidate["staleness_business_days_at_assessment"] >= 0
        assert candidate["rejected_alternatives"]
        assert candidate["next_action"] != "NOT_EVALUATED"

        gates = candidate["gate_assessment"]
        assert gates
        assert {gate["status"] for gate in gates} <= {
            "PASS",
            "FAIL",
            "NOT_EVALUATED",
        }
        failure_index = next(index for index, gate in enumerate(gates) if gate["status"] == "FAIL")
        assert all(gate["status"] == "NOT_EVALUATED" for gate in gates[failure_index + 1 :])
        assert candidate["first_failed_gate"] == gates[failure_index]["gate"]
        assert all(
            value["evaluation_status"] == "NOT_EVALUATED"
            for value in candidate["downstream_evaluation"].values()
        )

    audit = snapshot["candidate_feasibility_audit"]
    assert audit["assessment_scope"] == ("HISTORICAL_QUOTE_FEASIBILITY_NOT_STRATEGY_BACKTEST")
    assert audit["assessment_status"] == "NO_TRADE"
    assert audit["strategy_backtest"] is False
    assert audit["audit_completed"] is True
    assert audit["chronology_failures"] == audit["candidates"] == 24
    assert audit["review_candidates"] == 0
    assert audit["no_trade"] == 24

    latest = snapshot["latest_screen"]
    assert latest["assessment_status"] == "NO_TRADE"
    assert latest["review_candidates"] == 0
    assert latest["no_trade"] == 3
    assert latest["first_failed_gate_counts"]
    assert "independent objects" in snapshot["important_boundary"]

    assert all(item is not None for _, item in _walk(snapshot))
    forbidden = {
        "performance_claim",
        "research_status",
        "entry_date",
        "exit_date",
        "holding_days",
        "hit_rate",
    }
    assert not forbidden.intersection(key for key, _ in _walk(snapshot))
