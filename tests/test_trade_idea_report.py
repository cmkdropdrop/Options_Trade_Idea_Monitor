from __future__ import annotations

import copy
import json
import math
import re

import pytest

from energy_rv.trade_idea_report import (
    TradeIdeaReportError,
    build_classic_trade_ideas_payload,
    write_trade_idea_report,
)


def _candidate() -> dict[str, object]:
    return {
        "candidate_id": "WTI-90D-BFLY-001",
        "as_of": "2026-07-14",
        "asset": "WTI",
        "tenor_dte": 90,
        "horizon_sessions": 3,
        "trade": {
            "family": "butterfly_25d",
            "side": "LONG",
            "trader_question": ("Will both 25-delta wings richen versus the WTI 90-day ATM body?"),
        },
        "ranking": {
            "rank": 1,
            "universe_size": 1,
            "overall_score": 50.90909090909091,
            "feature_importance_score": 70.0,
            "risk_reward_score": 40.0,
            "feature_importance": {
                "status": "EVALUATED",
                "score": 70.0,
                "activation_percentile": 0.80,
                "feature_agreement": 0.875,
                "supporting_importance_share": 0.90,
                "opposing_importance_share": 0.10,
                "surface_importance_share": 0.65,
                "context_importance_share": 0.35,
                "features_scored": 3,
                "evidence_badge": "REPLICATED",
                "weights": {"bf25": 0.65, "jump_proxy_20": 0.35},
                "method_version": "OOS_LOFO_X_LOCAL_CONTRIBUTION_V1",
            },
            "risk_reward": {
                "status": "EVALUATED",
                "score": 40.0,
                "point_score": 45.0,
                "score_interval_low": 40.0,
                "score_interval_high": 52.0,
                "observations": 120,
                "minimum_observations": 30,
                "reward_component": 0.45,
                "risk_component": 0.55,
                "reward_to_risk_ratio": 0.818181818,
                "positive_outcome_rate": 0.47,
                "average_gain_when_positive": 0.96,
                "average_loss_when_negative": 1.04,
                "mean_net_markout": -0.10,
                "p10_net_markout": -1.5,
                "median_net_markout": -0.05,
                "p90_net_markout": 1.3,
                "unit": "vol points per gross entry vega",
                "side_fixed_before_outcome_analysis": True,
                "model_or_feature_inputs_used": False,
                "method_version": "COMPLETED_FIXED_LEG_MARKOUT_BALANCE_V1",
            },
            "balanced_score_method": "harmonic_mean",
            "ranking_does_not_override_gates": True,
            "method_version": "TWO_SCORE_CLASSIC_TRADES_V1",
        },
        "current_surface": {
            "metric": "25-delta butterfly",
            "value": 1.85,
            "unit": "vol points",
            "state_label": "cheap versus its recent distribution",
            "quality_status": "PASS",
        },
        "forecast": {
            "gross_forecast": 1.14,
            "estimated_cost": 0.25,
            "net_edge": 0.89,
            "net_interval_low": -0.40,
            "net_interval_high": 2.10,
            "directional_probability": 0.816,
            "surface_only_forecast": 0.80,
            "model_uplift": 0.34,
            "unit": "vol points",
        },
        "feature_effects": [
            {
                "label": "Current butterfly level",
                "observed_state": "unusually cheap",
                "effect": 0.75,
                "role": "SUPPORTS",
                "evidence_status": "PROVISIONAL",
            },
            {
                "label": "One-session butterfly change",
                "observed_state": "fell 0.6 vol points",
                "effect": 0.21,
                "role": "SUPPORTS",
                "evidence_status": "PROVISIONAL",
            },
            {
                "label": "Front-tenor surface context",
                "observed_state": "slightly rich",
                "effect": -0.05,
                "role": "OPPOSES",
                "evidence_status": "ATTRIBUTION_ONLY",
            },
        ],
        "interaction": {
            "label": "cheap butterfly × recent decline",
            "predeclared": True,
            "observed_state": "both conditions active",
            "effect": 0.10,
            "interpretation": "Tests whether a low level matters more after a fresh decline.",
            "evidence_status": "PROVISIONAL",
        },
        "evidence_status": "PROVISIONAL",
        "model_validation": {
            "unit": "MAE edge",
            "development": {
                "full_model_edge": 0.18,
                "surface_only_edge": 0.12,
                "uplift": 0.06,
                "status": "PASS",
            },
            "holdout": {
                "full_model_edge": 0.08,
                "surface_only_edge": 0.06,
                "uplift": 0.02,
                "status": "PASS",
            },
        },
        "gates": [
            {
                "gate": "configured_decision_evidence",
                "status": "PASS",
                "evidence": "Temporal development and holdout checks pass.",
            },
            {
                "gate": "natural_economic_benchmark",
                "status": "PASS",
                "evidence": "Full model beats the declared surface-only comparator.",
            },
            {
                "gate": "measurement_coverage_sensitivity",
                "status": "FAIL",
                "evidence": "The edge changes sign on stable observed-strike support.",
            },
            {
                "gate": "fees_and_cost_limits",
                "status": "NOT_EVALUATED",
                "evidence": "Stopped after measurement coverage failed.",
            },
        ],
        "freshness": {
            "status": "STALE",
            "expected_latest_session": "2026-07-17",
            "business_day_lag": 3,
            "evidence": "The frozen receiver snapshot is three business sessions behind.",
        },
        "next_action": (
            "Refit on a frozen common-support panel, then record one fresh shadow forecast."
        ),
    }


def _keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def test_fail_closed_card_reconciles_features_and_uses_role_only_classic_legs() -> None:
    candidate = _candidate()
    candidate["decision_status"] = "REVIEW_CANDIDATE"  # ignored; status is gate-derived

    payload = build_classic_trade_ideas_payload([candidate])
    card = payload["candidates"][0]

    assert payload["product_role"] == (
        "SURFACE_MONITOR_AND_CLASSIC_TRADE_IDEA_GENERATOR_NOT_ORDER_SYSTEM"
    )
    assert payload["forecast_target"]["realized_strategy_pnl"] is False
    assert payload["as_of"] == "2026-07-14"
    assert payload["data_boundary"]["row_level_market_data_included"] is False
    assert card["decision_status"] == "NO_TRADE"
    assert card["decision_message"] == "NO_TRADE — measurement coverage unstable"
    assert card["first_failed_gate"] == "measurement_coverage_sensitivity"
    assert card["forecast_after_cost"]["net_edge"] == pytest.approx(0.89)
    assert card["forecast_after_cost"]["model_uplift"] == pytest.approx(0.34)
    assert card["ranking"]["rank"] == 1
    assert card["ranking"]["overall_score"] == pytest.approx(50.9090909)
    assert card["ranking"]["risk_reward"]["model_or_feature_inputs_used"] is False

    reconciliation = card["why_model_thinks"]["reconciliation"]
    assert reconciliation["displayed_local_effect_sum"] == pytest.approx(0.91)
    interaction = card["why_model_thinks"]["predeclared_interaction"]
    assert interaction["diagnostic_local_effect"] == pytest.approx(0.10)
    assert interaction["included_in_main_forecast"] is False
    assert reconciliation["base_and_unshown_remainder"] == pytest.approx(0.23)
    assert reconciliation["displayed_local_effect_sum"] + reconciliation[
        "base_and_unshown_remainder"
    ] == pytest.approx(
        reconciliation["gross_forecast"]
    )

    legs = card["trade"]["classic_legs"]
    assert len(legs) == 4
    assert [leg["action"] for leg in legs] == ["BUY", "BUY", "SELL", "SELL"]
    assert {leg["option_role"] for leg in legs} == {
        "25-delta put wing",
        "25-delta call wing",
        "ATM put",
        "ATM call",
    }
    assert all(set(leg) == {"action", "expiry_role", "tenor_bucket", "option_role"} for leg in legs)

    prohibited = {
        "raw_symbol",
        "symbol",
        "strike",
        "strike_price",
        "bid",
        "ask",
        "mid",
        "quantity",
        "quote_snapshot_time",
    }
    assert prohibited.isdisjoint(set(_keys(payload)))
    assert not any(
        re.match(r"^(?:[A-Za-z]:[\\/]|/(?:Users|home|tmp)/)", value) for value in _strings(payload)
    )


def test_all_pass_candidate_reaches_review_and_short_side_reverses_leg_actions() -> None:
    candidate = _candidate()
    candidate["candidate_id"] = "WTI-90D-RR-002"
    candidate["trade"] = {
        "family": "risk_reversal_25d",
        "side": "SHORT",
        "trader_question": "Will downside skew cheapen versus the upside wing?",
    }
    candidate["gates"] = [
        {"gate": "model_validation", "status": "PASS", "evidence": "Pass."},
        {"gate": "fees_and_cost_limits", "status": "PASS", "evidence": "Pass."},
        {"gate": "scenario_loss_limit", "status": "PASS", "evidence": "Pass."},
    ]
    candidate["freshness"] = {
        "status": "FRESH",
        "expected_latest_session": "2026-07-14",
        "business_day_lag": 0,
        "evidence": "Current date-level snapshot.",
    }

    card = build_classic_trade_ideas_payload([candidate])["candidates"][0]

    assert card["decision_status"] == "REVIEW_CANDIDATE"
    assert card["first_failed_gate"] == "NONE"
    assert card["decision_message"] == ("REVIEW_CANDIDATE — human review required, never an order")
    assert [leg["action"] for leg in card["trade"]["classic_legs"]] == ["SELL", "BUY"]


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda row: row["forecast"].update({"net_edge": 0.25}),
            "gross_forecast - estimated_cost = net_edge",
        ),
        (
            lambda row: row["interaction"].update({"predeclared": False}),
            "predeclared must be true",
        ),
        (
            lambda row: row["gates"].append(
                {"gate": "scenario_loss_limit", "status": "PASS", "evidence": "Pass."}
            ),
            "NOT_EVALUATED after its first failure",
        ),
        (
            lambda row: row.update({"raw_symbol": "licensed contract"}),
            "prohibited row-level field",
        ),
        (
            lambda row: row.update({"next_action": "C:\\Users\\analyst\\private.txt"}),
            "absolute local path",
        ),
        (
            lambda row: row["ranking"]["feature_importance"].update({"score": 71.0}),
            "must match feature_importance_score",
        ),
        (
            lambda row: row["ranking"]["risk_reward"].update({"point_score": 46.0}),
            "point score must reconcile reward and risk",
        ),
    ],
)
def test_schema_rejects_inconsistent_or_non_public_candidates(mutator, message: str) -> None:
    candidate = _candidate()
    mutator(candidate)

    with pytest.raises(TradeIdeaReportError, match=message):
        build_classic_trade_ideas_payload([candidate])


def test_schema_rejects_incomplete_or_duplicate_horizon_ranks() -> None:
    first = _candidate()
    second = copy.deepcopy(first)
    second["candidate_id"] = "WTI-60D-BFLY-002"
    for candidate in (first, second):
        candidate["ranking"]["universe_size"] = 2
        candidate["ranking"]["rank"] = 1

    with pytest.raises(TradeIdeaReportError, match="ranks must be unique and contiguous"):
        build_classic_trade_ideas_payload([first, second])


def test_writer_emits_the_two_data_artifacts_and_no_second_markdown(tmp_path) -> None:
    json_path, csv_path = write_trade_idea_report([_candidate()], tmp_path)

    assert json_path.name == "classic_trade_ideas.json"
    assert csv_path.name == "classic_trade_ideas.csv"
    payload = json.loads(
        json_path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    assert payload["candidates"][0]["decision_status"] == "NO_TRADE"
    assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert not list(tmp_path.glob("*.md"))
    assert not any(
        isinstance(value, float) and not math.isfinite(value) for value in payload.values()
    )
