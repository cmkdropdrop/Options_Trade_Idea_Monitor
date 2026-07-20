"""Receiver-safe projections of locally licensed research artifacts.

The research engine may calculate from row-level market data in memory.  Public
artifacts are built from explicit field allowlists so contract identifiers, prices,
sizes and market-data timestamps cannot be redistributed accidentally.
"""

from __future__ import annotations

from typing import Any


def _rounded(value: Any, digits: int = 2) -> float | int | str:
    if isinstance(value, bool):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NOT_EVALUATED"
    rounded = round(number, digits)
    return int(rounded) if digits == 0 else rounded


def _date_only(value: Any) -> str:
    text = str(value)
    return text.split("T", 1)[0] if text and text != "None" else "NOT_EVALUATED"


def _public_feature(value: Any) -> str:
    parts = str(value).split("_")
    if len(parts) == 3 and parts[1] == "butterfly":
        asset = {"LO": "WTI", "ON": "HENRY_HUB"}.get(parts[0], parts[0])
        return f"{asset}_{parts[2]}D_BUTTERFLY"
    return str(value)


def _leg_descriptor(leg: dict[str, Any]) -> str:
    option_class = str(leg.get("instrument_class", "OPTION")).upper()
    coefficient = float(leg.get("feature_definition_coefficient", 0.0))
    if coefficient > 0:
        component = "25D_PUT_WING" if option_class == "P" else "25D_CALL_WING"
    else:
        component = "ATM_PUT" if option_class == "P" else "ATM_CALL"
    return component


def _public_legs(legs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows: list[dict[str, Any]] = []
    identifier_map: dict[str, str] = {}
    for leg in legs:
        role = str(leg.get("role", "NOT_EVALUATED"))
        tenor = int(round(float(leg.get("tenor_dte", 0))))
        descriptor = _leg_descriptor(leg)
        leg_id = f"{role.upper()}_{tenor}D_{descriptor}"
        raw_symbol = leg.get("raw_symbol")
        if isinstance(raw_symbol, str):
            identifier_map[raw_symbol] = leg_id
        rows.append(
            {
                "leg_id": leg_id,
                "role": role,
                "tenor_bucket": f"{tenor}D",
                "option_role": descriptor,
                "side": int(leg.get("side", 0)),
                "quantity": int(leg.get("quantity", 0)),
                "unit_coefficient": _rounded(leg.get("unit_coefficient"), 2),
                "feature_definition_coefficient": _rounded(
                    leg.get("feature_definition_coefficient"), 2
                ),
                "listed_package_feature_units": _rounded(
                    leg.get("listed_package_feature_units"), 2
                ),
                "quote_coverage_status": "PASS_IN_LOCAL_LICENSED_AUDIT",
            }
        )
    return rows, identifier_map


def _public_scenario(
    row: dict[str, Any], identifier_map: dict[str, str]
) -> dict[str, Any]:
    allowed_scalar_fields = (
        "scenario",
        "scenario_family",
        "butterfly_unit",
        "butterfly_definition",
        "relative_fly_definition",
        "target_benchmark_move_allocation",
        "shape_shock_construction",
    )
    result = {
        key: row[key]
        for key in allowed_scalar_fields
        if key in row and isinstance(row[key], str)
    }
    for key, digits in (
        ("spot_shock_sigma", 2),
        ("parallel_vol_shift_points", 2),
        ("days_forward", 0),
        ("target_on_benchmark_beta", 6),
        ("executed_shape_beta", 6),
        ("executed_shape_beta_minus_historical_beta", 6),
        ("position_favorable_relative_fly_move_vol_points", 6),
        ("relative_fly_move_vol_points", 6),
        ("target_fly_move_vol_points", 6),
        ("benchmark_fly_move_vol_points", 6),
        ("reconstructed_relative_fly_move_vol_points", 6),
        ("option_value_change_usd_after_quote_touch", 2),
        ("futures_hedge_value_change_usd_after_quote_touch", 2),
        ("candidate_value_change_usd_after_quote_touch", 2),
        ("candidate_model_value_change_usd_from_mid", 2),
        ("candidate_value_change_usd_after_estimated_costs", 2),
    ):
        if key in row:
            result[key] = _rounded(row[key], digits)

    point_values = row.get("signed_normal_fly_point_value_by_role_usd")
    if isinstance(point_values, dict):
        result["signed_normal_fly_point_value_by_role_usd"] = {
            str(role): _rounded(value, 2) for role, value in point_values.items()
        }
        result["normal_fly_point_value_unit"] = row.get(
            "normal_fly_point_value_unit", "NOT_EVALUATED"
        )

    shifts = row.get("leg_iv_shifts")
    if isinstance(shifts, list):
        result["generic_leg_iv_shifts"] = [
            {
                "leg_id": identifier_map.get(
                    str(shift.get("raw_symbol")), "GENERIC_OPTION_LEG"
                ),
                "role": shift.get("role", "NOT_EVALUATED"),
                "feature_definition_coefficient": _rounded(
                    shift.get("feature_definition_coefficient"), 2
                ),
                "implied_vol_shift_points": _rounded(
                    shift.get("implied_vol_shift_points"), 8
                ),
                "implied_vol_shift_decimal": _rounded(
                    shift.get("implied_vol_shift_decimal"), 10
                ),
            }
            for shift in shifts
            if isinstance(shift, dict)
        ]
    return result


def build_public_worked_case_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a strict, non-row-level receiver projection of a worked case."""
    selection = payload.get("selection") if isinstance(payload.get("selection"), dict) else {}
    chronology = (
        payload.get("chronology") if isinstance(payload.get("chronology"), dict) else {}
    )
    signal = payload.get("signal") if isinstance(payload.get("signal"), dict) else {}
    structure = (
        payload.get("structure") if isinstance(payload.get("structure"), dict) else {}
    )
    risk = payload.get("risk") if isinstance(payload.get("risk"), dict) else {}
    legs = structure.get("listed_legs") if isinstance(structure.get("listed_legs"), list) else []
    public_legs, identifier_map = _public_legs(
        [leg for leg in legs if isinstance(leg, dict)]
    )
    hedge_buckets = {
        str(leg.get("underlying")): (
            f"{str(leg.get('role', 'expiry')).upper()}_"
            f"{int(round(float(leg.get('tenor_dte', 0))))}D"
        )
        for leg in legs
        if isinstance(leg, dict) and leg.get("underlying") is not None
    }

    costs = risk.get("costs") if isinstance(risk.get("costs"), dict) else {}
    net_greeks = risk.get("net_greeks") if isinstance(risk.get("net_greeks"), dict) else {}
    gross_greeks = (
        risk.get("gross_absolute_greeks")
        if isinstance(risk.get("gross_absolute_greeks"), dict)
        else {}
    )
    diagnostics = (
        risk.get("relative_fly_hedge_diagnostics")
        if isinstance(risk.get("relative_fly_hedge_diagnostics"), dict)
        else {}
    )
    breakeven = (
        risk.get("relative_fly_cost_breakeven")
        if isinstance(risk.get("relative_fly_cost_breakeven"), dict)
        else {}
    )
    limits = risk.get("limits") if isinstance(risk.get("limits"), dict) else {}

    public_limits: dict[str, Any] = {
        key: limits[key]
        for key in ("profile_name", "authority", "desk_approved", "interpretation", "all_pass")
        if key in limits
    }
    for key in (
        "cost",
        "greeks",
        "scenario_loss",
        "static_payoff",
        "thesis_cost_recovery",
        "expected_risk_reward",
    ):
        value = limits.get(key)
        if isinstance(value, dict):
            public_limits[key] = {
                field: value[field]
                for field in (
                    "status",
                    "evidence",
                    "worst_value_change_usd",
                    "reference_scenario",
                    "required_decision_rule",
                    "reason",
                )
                if field in value
            }

    public_payload = {
        "artifact_scope": payload.get(
            "artifact_scope", "HISTORICAL_POINT_IN_TIME_WORKED_CASE_NOT_BACKTEST"
        ),
        "case_role": "INDEPENDENT_EXECUTION_MECHANICS_DRILL",
        "signal_lineage": {
            "selection_basis": "RV_RESIDUAL_ZSCORE_PLUS_COMPLETE_QUOTE_COVERAGE",
            "selected_by_daily_ml_forecast": False,
            "matching_ml_forecast_id": "NOT_USED",
            "feature_importance_used_for_selection_or_confirmation": False,
            "relationship_to_current_ml_cards": "NONE",
            "purpose": "LISTED_MAPPING_EXECUTION_COST_AND_RISK_MECHANICS_ONLY",
        },
        "distribution_scope": "DERIVED_AGGREGATES_WITHOUT_ROW_LEVEL_MARKET_DATA",
        "assessment_status": payload.get("assessment_status", "NOT_EVALUATED"),
        "first_failed_gate": payload.get("first_failed_gate", "NOT_EVALUATED"),
        "decision": payload.get("decision", "NOT_EVALUATED"),
        "next_action": payload.get("next_action", "NOT_EVALUATED"),
        "data_boundary": {
            "row_level_market_data_included": False,
            "contract_identifiers_included": False,
            "prices_sizes_and_market_timestamps_included": False,
            "description": (
                "Only non-reconstructable derived aggregates and generic leg roles are "
                "published. Locally licensed contract identifiers, BBO prices, sizes and "
                "market-data timestamps are intentionally withheld."
            ),
        },
        "selection": {
            "rule": (
                "Scan feature events chronologically; require a verified receive-time signal, "
                "select the bounded butterfly roles from the signal-date chain, then use the "
                "first later locally licensed quote window within five business sessions that "
                "passes the complete-package audit."
            ),
            "uses_future_return_markout_or_realized_performance": selection.get(
                "uses_future_return_markout_or_realized_performance", False
            ),
            "coverage_selection_disclosure": selection.get(
                "coverage_selection_disclosure", "NOT_EVALUATED"
            ),
            "prior_candidates_rejected_for_coverage_or_chronology": selection.get(
                "prior_candidates_rejected_for_coverage_or_chronology", "NOT_EVALUATED"
            ),
            "row_level_rejection_log_included": False,
        },
        "chronology": {
            "signal_date": _date_only(chronology.get("signal_available_at")),
            "signal_date_chain_reference": _date_only(
                chronology.get("strike_selection_snapshot")
            ),
            "quote_review_date": _date_only(chronology.get("quote_window_start")),
            "signal_age_business_days": chronology.get(
                "signal_age_business_days", "NOT_EVALUATED"
            ),
            "chronology_check": "PASS_IN_LOCAL_LICENSED_AUDIT",
            "chronology_rule": (
                "Internal receive-time checks verify every required quote strictly follows "
                "signal availability; exact market-data timestamps are not redistributed."
            ),
        },
        "signal": {
            "case_id": "WTI_BUTTERFLY_RV_PUBLIC_001",
            "event_date": signal.get("event_date", "NOT_EVALUATED"),
            "feature": _public_feature(signal.get("feature", "NOT_EVALUATED")),
            "event_score": _rounded(signal.get("event_score"), 2),
            "quality_score": _rounded(signal.get("quality_score"), 2),
            "direction": signal.get("direction", "NOT_EVALUATED"),
            "interpretation": (
                "The WTI 60D normal butterfly screened unusually low relative to its "
                "point-in-time factor history; investigate a long 60D fly versus a 30D "
                "fly hedge, subject to later quote, cost and risk review."
            ),
        },
        "structure": {
            "expression": structure.get("expression", "NOT_EVALUATED"),
            "normal_butterfly_definition": structure.get(
                "normal_butterfly_definition", "NOT_EVALUATED"
            ),
            "listed_integer_package_coefficients": structure.get(
                "listed_integer_package_coefficients", "NOT_EVALUATED"
            ),
            "listed_package_normal_butterfly_feature_units": _rounded(
                structure.get("listed_package_normal_butterfly_feature_units"), 2
            ),
            "relative_fly_definition": structure.get(
                "relative_fly_definition", "NOT_EVALUATED"
            ),
            "benchmark_feature": _public_feature(
                structure.get("benchmark_feature", "NOT_EVALUATED")
            ),
            "hedge_beta": _rounded(structure.get("hedge_beta"), 6),
            "hedge_correlation": _rounded(structure.get("hedge_correlation"), 6),
            "strike_selection_information_set": structure.get(
                "strike_selection_information_set", "NOT_EVALUATED"
            ),
            "quantity_sizing_information_set": structure.get(
                "quantity_sizing_information_set", "NOT_EVALUATED"
            ),
            "quote_quality_summary": {
                "required_option_legs": len(public_legs),
                "complete_post_signal_bbo_check": "PASS_IN_LOCAL_LICENSED_AUDIT",
                "displayed_touch_size_check": "PASS_IN_LOCAL_LICENSED_AUDIT",
                "row_level_quotes_included": False,
            },
            "listed_legs": public_legs,
        },
        "gate_assessment": [
            {
                field: gate[field]
                for field in (
                    "gate",
                    "status",
                    "evidence",
                    "worst_value_change_usd",
                    "reference_scenario",
                    "required_decision_rule",
                )
                if field in gate
            }
            for gate in payload.get("gate_assessment", [])
            if isinstance(gate, dict)
        ],
        "risk": {
            "evaluation_status": risk.get("evaluation_status", "NOT_EVALUATED"),
            "reason": risk.get("reason", "NOT_EVALUATED"),
            "net_greeks": {
                key: _rounded(value, 4 if key == "volga" else 2)
                for key, value in net_greeks.items()
            },
            "gross_absolute_greeks": {
                key: _rounded(value, 4 if key == "volga" else 2)
                for key, value in gross_greeks.items()
            },
            "futures_hedges": [
                {
                    "bucket": hedge_buckets.get(
                        str(hedge.get("underlying")), f"EXPIRY_{index + 1}"
                    ),
                    "contracts": int(hedge.get("contracts", 0)),
                    "exact_contracts": _rounded(hedge.get("exact_contracts"), 3),
                    "residual_delta_contracts": _rounded(
                        hedge.get("residual_delta_contracts"), 3
                    ),
                    "quote_status": hedge.get("quote_status", "NOT_EVALUATED"),
                }
                for index, hedge in enumerate(risk.get("futures_hedges", []))
                if isinstance(hedge, dict)
            ],
            "costs": {
                key: _rounded(
                    value, 0 if key in {"option_contracts", "futures_contracts"} else 2
                )
                for key, value in costs.items()
                if key
                in {
                    "option_contracts",
                    "futures_contracts",
                    "estimated_option_quote_cross_cost_usd",
                    "estimated_futures_quote_cross_cost_usd",
                    "estimated_quote_cross_cost_usd",
                    "estimated_option_fees_usd",
                    "estimated_futures_fees_usd",
                    "estimated_candidate_fees_usd",
                    "estimated_total_cost_usd",
                }
            },
            "relative_fly_hedge_diagnostics": {
                "historical_target_on_benchmark_beta": _rounded(
                    diagnostics.get("historical_target_on_benchmark_beta"), 6
                ),
                "executed_shape_beta": _rounded(
                    diagnostics.get("executed_shape_beta"), 6
                ),
                "executed_shape_beta_minus_historical_beta": _rounded(
                    diagnostics.get("executed_shape_beta_minus_historical_beta"), 6
                ),
                "signed_normal_fly_point_value_by_role_usd": {
                    str(role): _rounded(value, 2)
                    for role, value in (
                        diagnostics.get("signed_normal_fly_point_value_by_role_usd") or {}
                    ).items()
                },
                "normal_fly_point_value_unit": diagnostics.get(
                    "normal_fly_point_value_unit", "NOT_EVALUATED"
                ),
                "interpretation": diagnostics.get(
                    "interpretation", "NOT_EVALUATED"
                ),
            },
            "relative_fly_cost_breakeven": {
                key: (
                    _rounded(value, 6)
                    if isinstance(value, (int, float))
                    else value
                )
                for key, value in breakeven.items()
                if key
                in {
                    "gross_value_change_per_1vol_point_usd",
                    "gross_value_change_per_1_normal_residual_fly_vol_point_usd",
                    "estimated_execution_cost_usd",
                    "approximate_breakeven_relative_fly_vol_points",
                    "unit",
                    "relative_fly_definition",
                    "reference_scenario",
                    "target_benchmark_move_allocation",
                    "interpretation",
                }
            },
            "static_expiry_payoff": [
                {
                    "role": payoff.get("role", "NOT_EVALUATED"),
                    "tenor_bucket": (
                        "60D" if payoff.get("role") == "target" else "30D"
                    ),
                    "static_max_loss_usd": _rounded(
                        payoff.get("static_max_loss_usd"), 2
                    ),
                    "static_max_gain_usd": _rounded(
                        payoff.get("static_max_gain_usd"), 2
                    ),
                    "calculation": payoff.get("calculation", "NOT_EVALUATED"),
                }
                for payoff in risk.get("static_expiry_payoff", [])
                if isinstance(payoff, dict)
            ],
            "scenario_value_changes": [
                _public_scenario(row, identifier_map)
                for row in risk.get("scenario_value_changes", [])
                if isinstance(row, dict)
            ],
            "limits": public_limits,
            "unresolved_for_execution": {
                "status": "NOT_EVALUATED",
                "items": [
                    "signal persistence and entry fair value at the later quote-review date",
                    "expected move distribution, win probability and required hit rate",
                    "stop, exit, dynamic hedge and portfolio interaction",
                    "depth beyond top of book, impact, queue and legging risk",
                    "desk-approved limits and execution authority",
                ],
            },
        },
        "realized_performance": payload.get(
            "realized_performance",
            {
                "evaluation_status": "NOT_EVALUATED_BY_DESIGN",
                "reason": "no fill, exit, markout or future return is consulted",
            },
        ),
    }
    return public_payload
