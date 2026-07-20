"""Public-safe schema and reviewer artifacts for classical option-trade ideas.

The input is a list of machine-readable candidate dictionaries. A sortable CSV holds one
detailed row per candidate, while JSON preserves nested audit structure. The sole
reviewer-facing narrative is the repository README. None of these paths accepts listed
contract identifiers, strikes, quotes, sizes or row-level market timestamps. Classical
leg roles are rebuilt from the predefined templates in
:mod:`energy_rv.classic_trades`, so a model cannot invent a package.

All forecast, cost and edge values must already use the same market-facing unit.  The
schema reconciles ``gross_forecast - estimated_cost = net_edge`` and
``gross_forecast - surface_only_forecast = model_uplift`` before anything is rendered.
Candidate status and the first failed gate are derived from the ordered gate list;
callers cannot supply or override them.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final

from energy_rv.classic_trades import ClassicTradeLeg, get_classic_trade_template
from energy_rv.trade_idea_targets import TARGET_KIND, TARGET_UNIT

SCHEMA_VERSION: Final = "2.0"
PRODUCT_ROLE: Final = "SURFACE_MONITOR_AND_CLASSIC_TRADE_IDEA_GENERATOR_NOT_ORDER_SYSTEM"

DECISION_STATUSES: Final = {"REVIEW_CANDIDATE", "NO_TRADE"}
GATE_STATUSES: Final = {"PASS", "FAIL", "NOT_EVALUATED"}
FEATURE_ROLES: Final = {"SUPPORTS", "OPPOSES", "CONTEXT_ONLY"}
EVIDENCE_STATUSES: Final = {
    "STRONG",
    "PROVISIONAL",
    "ATTRIBUTION_ONLY",
    "FAILED",
}
FRESHNESS_STATUSES: Final = {"FRESH", "STALE", "NOT_EVALUATED"}
RANKING_EVIDENCE_BADGES: Final = {
    "STRONG",
    "REPLICATED",
    "DEVELOPMENT_ONLY",
    "ATTRIBUTION_ONLY",
}

TRADE_IDEA_CSV_COLUMNS: Final = (
    "rank",
    "universe_size",
    "candidate_id",
    "as_of",
    "asset",
    "tenor_bucket",
    "horizon_sessions",
    "trade_family",
    "trade_name",
    "side",
    "decision_status",
    "first_failed_gate",
    "evidence_status",
    "freshness_status",
    "surface_metric",
    "surface_observed_value",
    "surface_unit",
    "surface_state",
    "surface_quality_status",
    "feature_importance_score",
    "risk_reward_score",
    "overall_score",
    "feature_evidence_badge",
    "feature_activation_percentile",
    "feature_agreement",
    "supporting_importance_share",
    "opposing_importance_share",
    "surface_importance_share",
    "context_importance_share",
    "risk_reward_point_score",
    "risk_reward_interval_low",
    "risk_reward_interval_high",
    "risk_reward_observations",
    "reward_component",
    "risk_component",
    "reward_to_risk_ratio",
    "positive_outcome_rate",
    "average_gain_when_positive",
    "average_loss_when_negative",
    "mean_net_markout",
    "p10_net_markout",
    "median_net_markout",
    "p90_net_markout",
    "risk_reward_unit",
    "gross_forecast",
    "estimated_cost",
    "net_edge",
    "net_interval_low",
    "net_interval_high",
    "directional_probability",
    "surface_only_forecast",
    "model_uplift",
    "forecast_unit",
    "development_status",
    "development_full_model_edge",
    "development_surface_only_edge",
    "development_uplift",
    "holdout_status",
    "holdout_full_model_edge",
    "holdout_surface_only_edge",
    "holdout_uplift",
    "freshness_expected_latest_session",
    "freshness_business_day_lag",
    "trader_question",
    "decision_message",
    "next_action",
    "classic_legs_json",
    "feature_effects_json",
    "interaction_json",
    "gates_json",
)
RANKING_EVALUATION_STATUSES: Final = {"EVALUATED", "NOT_EVALUATED"}

_ABSOLUTE_LOCAL_PATH = re.compile(
    r"^(?:[A-Za-z]:[\\/]|\\\\|/|file://)",
    flags=re.IGNORECASE,
)
_PROHIBITED_KEYS: Final = {
    "ask",
    "bid",
    "contract_id",
    "displayed_size",
    "displayed_touch_size",
    "instrument_id",
    "market_data_timestamp",
    "mid",
    "option_symbol",
    "quantity",
    "quote_snapshot_time",
    "quote_touch_price",
    "quote_window_end",
    "quote_window_start",
    "raw_symbol",
    "security_id",
    "signal_available_at",
    "size",
    "strike",
    "strike_price",
    "symbol",
    "ts_event",
    "ts_recv",
    "underlying_ask",
    "underlying_bid",
    "underlying_mid",
}
_PROHIBITED_KEY_SUFFIXES: Final = (
    "_ask",
    "_bid",
    "_contract_id",
    "_instrument_id",
    "_market_timestamp",
    "_mid",
    "_quote_timestamp",
    "_raw_symbol",
    "_security_id",
    "_strike_price",
    "_symbol",
)

_GATE_FAILURE_MESSAGES: Final = {
    "configured_decision_evidence": "configured model evidence insufficient",
    "natural_economic_benchmark": "natural economic benchmark not beaten",
    "provisional_feature_evidence": "feature evidence insufficient",
    "input_quality": "input quality insufficient",
    "measurement_coverage_sensitivity": "measurement coverage unstable",
    "model_validation": "development or holdout validation insufficient",
    "forecast_freshness": "forecast stale",
    "signal_publication_timestamp": "publication chronology unresolved",
    "listed_contract_mapping": "listed contract mapping unavailable",
    "post_signal_quotes_and_liquidity": "quotes or liquidity insufficient",
    "fees_and_cost_limits": "forecast edge does not clear execution cost",
    "greek_limits": "Greek limits failed",
    "static_expiry_payoff_cap": "static payoff limit failed",
    "scenario_loss_limit": "scenario loss limit failed",
}


class TradeIdeaReportError(ValueError):
    """Raised when a candidate violates the public report contract."""


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TradeIdeaReportError(f"{field} must be an object")
    return value


def _sequence(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TradeIdeaReportError(f"{field} must be a list")
    return value


def _required(mapping: Mapping[str, Any], key: str, field: str) -> Any:
    if key not in mapping:
        raise TradeIdeaReportError(f"{field}.{key} is required")
    return mapping[key]


def _text(value: Any, field: str, *, max_length: int = 500) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TradeIdeaReportError(f"{field} must be non-empty text")
    result = " ".join(value.split())
    if len(result) > max_length:
        raise TradeIdeaReportError(f"{field} exceeds {max_length} characters")
    if _ABSOLUTE_LOCAL_PATH.match(result):
        raise TradeIdeaReportError(f"{field} exposes an absolute local path")
    return result


def _enum(value: Any, allowed: set[str], field: str) -> str:
    result = _text(value, field, max_length=80).upper()
    if result not in allowed:
        choices = ", ".join(sorted(allowed))
        raise TradeIdeaReportError(f"{field} must be one of: {choices}")
    return result


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise TradeIdeaReportError(f"{field} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TradeIdeaReportError(f"{field} must be a finite number") from exc
    if not math.isfinite(result):
        raise TradeIdeaReportError(f"{field} must be a finite number")
    return result


def _score(value: Any, field: str) -> float:
    result = _number(value, field)
    if not 0.0 <= result <= 100.0:
        raise TradeIdeaReportError(f"{field} must be inside [0, 100]")
    return result


def _unit_interval(value: Any, field: str) -> float:
    result = _number(value, field)
    if not 0.0 <= result <= 1.0:
        raise TradeIdeaReportError(f"{field} must be inside [0, 1]")
    return result


def _positive_int(value: Any, field: str) -> int:
    number = _number(value, field)
    result = int(number)
    if number != result or result <= 0:
        raise TradeIdeaReportError(f"{field} must be a positive integer")
    return result


def _nonnegative_int(value: Any, field: str) -> int:
    number = _number(value, field)
    result = int(number)
    if number != result or result < 0:
        raise TradeIdeaReportError(f"{field} must be a non-negative integer")
    return result


def _date_only(value: Any, field: str) -> str:
    if isinstance(value, date) and not hasattr(value, "hour"):
        return value.isoformat()
    result = _text(value, field, max_length=10)
    try:
        parsed = date.fromisoformat(result)
    except ValueError as exc:
        raise TradeIdeaReportError(f"{field} must be an ISO date without a timestamp") from exc
    if parsed.isoformat() != result:
        raise TradeIdeaReportError(f"{field} must be an ISO date without a timestamp")
    return result


def _assert_safe_input(value: Any, field: str = "candidate") -> None:
    """Reject licensed row fields, paths and non-finite values before projection."""

    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key).casefold()
            if key in _PROHIBITED_KEYS or key.endswith(_PROHIBITED_KEY_SUFFIXES):
                raise TradeIdeaReportError(f"{field}.{raw_key} is a prohibited row-level field")
            _assert_safe_input(item, f"{field}.{raw_key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            _assert_safe_input(item, f"{field}[{index}]")
        return
    if isinstance(value, str) and _ABSOLUTE_LOCAL_PATH.match(value.strip()):
        raise TradeIdeaReportError(f"{field} exposes an absolute local path")
    if isinstance(value, float) and not math.isfinite(value):
        raise TradeIdeaReportError(f"{field} contains a non-finite number")


def _close(left: float, right: float) -> bool:
    tolerance = max(1e-10, 1e-8 * max(abs(left), abs(right), 1.0))
    return abs(left - right) <= tolerance


def _option_role(leg: ClassicTradeLeg) -> str:
    option = "put" if leg.option_kind == "P" else "call"
    if leg.target_abs_delta is None:
        return f"ATM {option}"
    delta = int(round(leg.target_abs_delta * 100))
    suffix = " wing" if delta <= 25 else ""
    return f"{delta}-delta {option}{suffix}"


def _public_legs(family: str, side: str, target_tenor: int) -> list[dict[str, str]]:
    template = get_classic_trade_template(family)
    direction = 1 if side == "LONG" else -1
    legs: list[dict[str, str]] = []
    for leg in template.legs:
        signed = leg.package_coefficient * direction
        tenor = target_tenor if leg.tenor_dte is None else leg.tenor_dte
        legs.append(
            {
                "action": "BUY" if signed > 0 else "SELL",
                "expiry_role": leg.expiry_role.upper(),
                "tenor_bucket": f"{tenor}D",
                "option_role": _option_role(leg),
            }
        )
    return legs


def _project_surface(value: Any, field: str) -> dict[str, Any]:
    surface = _mapping(value, field)
    quality = _enum(
        _required(surface, "quality_status", field), GATE_STATUSES, f"{field}.quality_status"
    )
    return {
        "metric": _text(_required(surface, "metric", field), f"{field}.metric", max_length=120),
        "observed_value": _number(_required(surface, "value", field), f"{field}.value"),
        "unit": _text(_required(surface, "unit", field), f"{field}.unit", max_length=40),
        "state_label": _text(
            _required(surface, "state_label", field),
            f"{field}.state_label",
            max_length=160,
        ),
        "quality_status": quality,
    }


def _project_forecast(value: Any, field: str) -> dict[str, Any]:
    forecast = _mapping(value, field)
    numbers = {
        key: _number(_required(forecast, key, field), f"{field}.{key}")
        for key in (
            "gross_forecast",
            "estimated_cost",
            "net_edge",
            "net_interval_low",
            "net_interval_high",
            "directional_probability",
            "surface_only_forecast",
            "model_uplift",
        )
    }
    if numbers["gross_forecast"] < 0.0:
        raise TradeIdeaReportError(
            f"{field}.gross_forecast must be non-negative in the selected trade direction"
        )
    if numbers["estimated_cost"] < 0.0:
        raise TradeIdeaReportError(f"{field}.estimated_cost cannot be negative")
    if not _close(numbers["gross_forecast"] - numbers["estimated_cost"], numbers["net_edge"]):
        raise TradeIdeaReportError(
            f"{field} must reconcile gross_forecast - estimated_cost = net_edge"
        )
    if not _close(
        numbers["gross_forecast"] - numbers["surface_only_forecast"],
        numbers["model_uplift"],
    ):
        raise TradeIdeaReportError(
            f"{field} must reconcile gross_forecast - surface_only_forecast = model_uplift"
        )
    if not numbers["net_interval_low"] <= numbers["net_edge"] <= numbers["net_interval_high"]:
        raise TradeIdeaReportError(f"{field}.net_edge must lie inside its interval")
    if not 0.0 <= numbers["directional_probability"] <= 1.0:
        raise TradeIdeaReportError(f"{field}.directional_probability must be in [0, 1]")
    interval_low = numbers.pop("net_interval_low")
    interval_high = numbers.pop("net_interval_high")
    return {
        **numbers,
        "net_interval": {"low": interval_low, "high": interval_high},
        "unit": _text(_required(forecast, "unit", field), f"{field}.unit", max_length=40),
        "probability_interpretation": (
            "Empirical probability of the forecasted trade direction, not probability of profit."
        ),
    }


def _project_feature_effects(
    value: Any, field: str, *, gross_forecast: float
) -> dict[str, Any]:
    rows = _sequence(value, field)
    if not 1 <= len(rows) <= 8:
        raise TradeIdeaReportError(f"{field} must contain one to eight local effects")
    projected: list[dict[str, Any]] = []
    for index, raw in enumerate(rows):
        row_field = f"{field}[{index}]"
        row = _mapping(raw, row_field)
        role = _enum(_required(row, "role", row_field), FEATURE_ROLES, f"{row_field}.role")
        effect = _number(_required(row, "effect", row_field), f"{row_field}.effect")
        if role == "SUPPORTS" and effect <= 0.0:
            raise TradeIdeaReportError(f"{row_field}.SUPPORTS requires a positive effect")
        if role == "OPPOSES" and effect >= 0.0:
            raise TradeIdeaReportError(f"{row_field}.OPPOSES requires a negative effect")
        observed = _required(row, "observed_state", row_field)
        if isinstance(observed, (int, float)) and not isinstance(observed, bool):
            observed_state: str | float = _number(observed, f"{row_field}.observed_state")
        else:
            observed_state = _text(observed, f"{row_field}.observed_state", max_length=120)
        projected.append(
            {
                "market_input": _text(
                    _required(row, "label", row_field),
                    f"{row_field}.label",
                    max_length=100,
                ),
                "observed_state": observed_state,
                "forecast_effect": effect,
                "role": role,
                "evidence_status": _enum(
                    _required(row, "evidence_status", row_field),
                    EVIDENCE_STATUSES,
                    f"{row_field}.evidence_status",
                ),
                "importance_weight": _number(
                    row.get("importance_weight", 0.0), f"{row_field}.importance_weight"
                ),
                "lofo_development_edge": _number(
                    row.get("lofo_development_edge", 0.0),
                    f"{row_field}.lofo_development_edge",
                ),
                "fold_sign_stability": _number(
                    row.get("fold_sign_stability", 0.0),
                    f"{row_field}.fold_sign_stability",
                ),
            }
        )
    displayed_sum = sum(row["forecast_effect"] for row in projected)
    return {
        "local_effects": projected,
        "reconciliation": {
            "displayed_local_effect_sum": displayed_sum,
            "base_and_unshown_remainder": gross_forecast - displayed_sum,
            "gross_forecast": gross_forecast,
        },
    }


def _project_interaction(value: Any, field: str) -> dict[str, Any]:
    interaction = _mapping(value, field)
    if _required(interaction, "predeclared", field) is not True:
        raise TradeIdeaReportError(f"{field}.predeclared must be true")
    return {
        "label": _text(_required(interaction, "label", field), f"{field}.label", max_length=120),
        "predeclared": True,
        "observed_state": _text(
            _required(interaction, "observed_state", field),
            f"{field}.observed_state",
            max_length=160,
        ),
        "diagnostic_local_effect": _number(
            _required(interaction, "effect", field), f"{field}.effect"
        ),
        "included_in_main_forecast": False,
        "interpretation": _text(
            _required(interaction, "interpretation", field),
            f"{field}.interpretation",
            max_length=300,
        ),
        "evidence_status": _enum(
            _required(interaction, "evidence_status", field),
            EVIDENCE_STATUSES,
            f"{field}.evidence_status",
        ),
    }


def _project_validation_split(value: Any, field: str) -> dict[str, Any]:
    split = _mapping(value, field)
    full = _number(_required(split, "full_model_edge", field), f"{field}.full_model_edge")
    surface = _number(_required(split, "surface_only_edge", field), f"{field}.surface_only_edge")
    uplift = _number(_required(split, "uplift", field), f"{field}.uplift")
    if not _close(full - surface, uplift):
        raise TradeIdeaReportError(
            f"{field} must reconcile full_model_edge - surface_only_edge = uplift"
        )
    return {
        "full_model_edge": full,
        "surface_only_edge": surface,
        "uplift": uplift,
        "status": _enum(_required(split, "status", field), GATE_STATUSES, f"{field}.status"),
    }


def _project_model_validation(value: Any, field: str) -> dict[str, Any]:
    validation = _mapping(value, field)
    return {
        "unit": _text(_required(validation, "unit", field), f"{field}.unit", max_length=40),
        "development": _project_validation_split(
            _required(validation, "development", field), f"{field}.development"
        ),
        "holdout": _project_validation_split(
            _required(validation, "holdout", field), f"{field}.holdout"
        ),
    }


def _project_ranking(value: Any, field: str) -> dict[str, Any]:
    ranking = _mapping(value, field)
    feature = _mapping(_required(ranking, "feature_importance", field), f"{field}.feature_importance")
    risk = _mapping(_required(ranking, "risk_reward", field), f"{field}.risk_reward")
    feature_score = _score(
        _required(ranking, "feature_importance_score", field),
        f"{field}.feature_importance_score",
    )
    risk_score = _score(
        _required(ranking, "risk_reward_score", field), f"{field}.risk_reward_score"
    )
    overall = _score(_required(ranking, "overall_score", field), f"{field}.overall_score")
    expected = (
        2.0 * feature_score * risk_score / (feature_score + risk_score)
        if feature_score > 0.0 and risk_score > 0.0
        else 0.0
    )
    if not _close(overall, expected):
        raise TradeIdeaReportError(
            f"{field}.overall_score must be the harmonic mean of both component scores"
        )
    if _required(ranking, "ranking_does_not_override_gates", field) is not True:
        raise TradeIdeaReportError(f"{field} must not override sequential trade gates")

    feature_status = _enum(
        _required(feature, "status", f"{field}.feature_importance"),
        RANKING_EVALUATION_STATUSES,
        f"{field}.feature_importance.status",
    )
    risk_status = _enum(
        _required(risk, "status", f"{field}.risk_reward"),
        RANKING_EVALUATION_STATUSES,
        f"{field}.risk_reward.status",
    )
    projected_feature = {
        "status": feature_status,
        "score": _score(_required(feature, "score", f"{field}.feature_importance"), f"{field}.feature_importance.score"),
        "activation_percentile": _unit_interval(
            _required(feature, "activation_percentile", f"{field}.feature_importance"),
            f"{field}.feature_importance.activation_percentile",
        ),
        "feature_agreement": _unit_interval(
            _required(feature, "feature_agreement", f"{field}.feature_importance"),
            f"{field}.feature_importance.feature_agreement",
        ),
        "supporting_importance_share": _unit_interval(
            _required(feature, "supporting_importance_share", f"{field}.feature_importance"),
            f"{field}.feature_importance.supporting_importance_share",
        ),
        "opposing_importance_share": _unit_interval(
            _required(feature, "opposing_importance_share", f"{field}.feature_importance"),
            f"{field}.feature_importance.opposing_importance_share",
        ),
        "surface_importance_share": _unit_interval(
            _required(feature, "surface_importance_share", f"{field}.feature_importance"),
            f"{field}.feature_importance.surface_importance_share",
        ),
        "context_importance_share": _unit_interval(
            _required(feature, "context_importance_share", f"{field}.feature_importance"),
            f"{field}.feature_importance.context_importance_share",
        ),
        "features_scored": _nonnegative_int(
            _required(feature, "features_scored", f"{field}.feature_importance"),
            f"{field}.feature_importance.features_scored",
        ),
        "evidence_badge": _enum(
            _required(feature, "evidence_badge", f"{field}.feature_importance"),
            RANKING_EVIDENCE_BADGES,
            f"{field}.feature_importance.evidence_badge",
        ),
        "method_version": _text(
            _required(feature, "method_version", f"{field}.feature_importance"),
            f"{field}.feature_importance.method_version",
            max_length=100,
        ),
    }
    projected_risk = {
        "status": risk_status,
        "score": _score(_required(risk, "score", f"{field}.risk_reward"), f"{field}.risk_reward.score"),
        "point_score": _score(
            _required(risk, "point_score", f"{field}.risk_reward"),
            f"{field}.risk_reward.point_score",
        ),
        "score_interval": {
            "low": _score(
                _required(risk, "score_interval_low", f"{field}.risk_reward"),
                f"{field}.risk_reward.score_interval_low",
            ),
            "high": _score(
                _required(risk, "score_interval_high", f"{field}.risk_reward"),
                f"{field}.risk_reward.score_interval_high",
            ),
        },
        "observations": _nonnegative_int(
            _required(risk, "observations", f"{field}.risk_reward"),
            f"{field}.risk_reward.observations",
        ),
        "minimum_observations": _positive_int(
            _required(risk, "minimum_observations", f"{field}.risk_reward"),
            f"{field}.risk_reward.minimum_observations",
        ),
        "reward_component": _number(
            _required(risk, "reward_component", f"{field}.risk_reward"),
            f"{field}.risk_reward.reward_component",
        ),
        "risk_component": _number(
            _required(risk, "risk_component", f"{field}.risk_reward"),
            f"{field}.risk_reward.risk_component",
        ),
        "reward_to_risk_ratio": _number(
            _required(risk, "reward_to_risk_ratio", f"{field}.risk_reward"),
            f"{field}.risk_reward.reward_to_risk_ratio",
        ),
        "positive_outcome_rate": _unit_interval(
            _required(risk, "positive_outcome_rate", f"{field}.risk_reward"),
            f"{field}.risk_reward.positive_outcome_rate",
        ),
        "average_gain_when_positive": _number(
            _required(risk, "average_gain_when_positive", f"{field}.risk_reward"),
            f"{field}.risk_reward.average_gain_when_positive",
        ),
        "average_loss_when_negative": _number(
            _required(risk, "average_loss_when_negative", f"{field}.risk_reward"),
            f"{field}.risk_reward.average_loss_when_negative",
        ),
        "mean_net_markout": _number(
            _required(risk, "mean_net_markout", f"{field}.risk_reward"),
            f"{field}.risk_reward.mean_net_markout",
        ),
        "p10_net_markout": _number(
            _required(risk, "p10_net_markout", f"{field}.risk_reward"),
            f"{field}.risk_reward.p10_net_markout",
        ),
        "median_net_markout": _number(
            _required(risk, "median_net_markout", f"{field}.risk_reward"),
            f"{field}.risk_reward.median_net_markout",
        ),
        "p90_net_markout": _number(
            _required(risk, "p90_net_markout", f"{field}.risk_reward"),
            f"{field}.risk_reward.p90_net_markout",
        ),
        "unit": _text(
            _required(risk, "unit", f"{field}.risk_reward"),
            f"{field}.risk_reward.unit",
            max_length=60,
        ),
        "side_fixed_before_outcome_analysis": (
            _required(risk, "side_fixed_before_outcome_analysis", f"{field}.risk_reward")
            is True
        ),
        "model_or_feature_inputs_used": bool(
            _required(risk, "model_or_feature_inputs_used", f"{field}.risk_reward")
        ),
        "method_version": _text(
            _required(risk, "method_version", f"{field}.risk_reward"),
            f"{field}.risk_reward.method_version",
            max_length=100,
        ),
    }
    if not projected_risk["side_fixed_before_outcome_analysis"]:
        raise TradeIdeaReportError(f"{field}.risk_reward must fix the side before outcome analysis")
    if projected_risk["model_or_feature_inputs_used"]:
        raise TradeIdeaReportError(f"{field}.risk_reward must be model-independent")
    if not _close(projected_feature["score"], feature_score):
        raise TradeIdeaReportError(
            f"{field}.feature_importance score must match feature_importance_score"
        )
    expected_feature_score = (
        100.0
        * projected_feature["activation_percentile"]
        * projected_feature["feature_agreement"]
    )
    if not _close(projected_feature["score"], expected_feature_score):
        raise TradeIdeaReportError(
            f"{field}.feature_importance score must reconcile activation and agreement"
        )
    if not _close(projected_risk["score"], risk_score):
        raise TradeIdeaReportError(
            f"{field}.risk_reward score must match risk_reward_score"
        )
    if projected_risk["score_interval"]["low"] > projected_risk["score_interval"]["high"]:
        raise TradeIdeaReportError(f"{field}.risk_reward score interval is reversed")
    if not _close(projected_risk["score"], projected_risk["score_interval"]["low"]):
        raise TradeIdeaReportError(
            f"{field}.risk_reward score must equal the conservative interval low"
        )
    if projected_risk["reward_component"] < 0.0 or projected_risk["risk_component"] < 0.0:
        raise TradeIdeaReportError(f"{field}.risk_reward components must be non-negative")
    reward_total = projected_risk["reward_component"] + projected_risk["risk_component"]
    expected_point_score = (
        100.0 * projected_risk["reward_component"] / reward_total
        if reward_total > 0.0
        else 0.0
    )
    if not _close(projected_risk["point_score"], expected_point_score):
        raise TradeIdeaReportError(
            f"{field}.risk_reward point score must reconcile reward and risk"
        )
    if (
        risk_status == "EVALUATED"
        and projected_risk["observations"] < projected_risk["minimum_observations"]
    ):
        raise TradeIdeaReportError(
            f"{field}.risk_reward evaluated status requires minimum observations"
        )
    balanced_method = _text(
        _required(ranking, "balanced_score_method", field),
        f"{field}.balanced_score_method",
        max_length=40,
    )
    if balanced_method != "harmonic_mean":
        raise TradeIdeaReportError(f"{field}.balanced_score_method must be harmonic_mean")
    rank = _positive_int(_required(ranking, "rank", field), f"{field}.rank")
    universe_size = _positive_int(
        _required(ranking, "universe_size", field), f"{field}.universe_size"
    )
    if rank > universe_size:
        raise TradeIdeaReportError(f"{field}.rank cannot exceed universe_size")
    return {
        "rank": rank,
        "universe_size": universe_size,
        "overall_score": overall,
        "feature_importance_score": feature_score,
        "risk_reward_score": risk_score,
        "feature_importance": projected_feature,
        "risk_reward": projected_risk,
        "balanced_score_method": balanced_method,
        "ranking_does_not_override_gates": True,
        "method_version": _text(
            _required(ranking, "method_version", field), f"{field}.method_version", max_length=100
        ),
    }


def _project_gates(value: Any, field: str) -> tuple[list[dict[str, str]], str, str, str]:
    rows = _sequence(value, field)
    if not rows:
        raise TradeIdeaReportError(f"{field} must contain at least one gate")
    projected: list[dict[str, str]] = []
    names: set[str] = set()
    for index, raw in enumerate(rows):
        row_field = f"{field}[{index}]"
        row = _mapping(raw, row_field)
        name = _text(_required(row, "gate", row_field), f"{row_field}.gate", max_length=80)
        if name in names:
            raise TradeIdeaReportError(f"{field} contains duplicate gate {name!r}")
        names.add(name)
        projected.append(
            {
                "gate": name,
                "status": _enum(
                    _required(row, "status", row_field), GATE_STATUSES, f"{row_field}.status"
                ),
                "evidence": _text(
                    _required(row, "evidence", row_field),
                    f"{row_field}.evidence",
                    max_length=300,
                ),
            }
        )

    failures = [index for index, gate in enumerate(projected) if gate["status"] == "FAIL"]
    if len(failures) > 1:
        raise TradeIdeaReportError(f"{field} may contain only the first failed gate")
    if failures:
        failure_index = failures[0]
        if any(gate["status"] != "PASS" for gate in projected[:failure_index]):
            raise TradeIdeaReportError(f"{field} must be PASS before its first failure")
        if any(gate["status"] != "NOT_EVALUATED" for gate in projected[failure_index + 1 :]):
            raise TradeIdeaReportError(f"{field} must be NOT_EVALUATED after its first failure")
        first_failed_gate = projected[failure_index]["gate"]
        reason = _GATE_FAILURE_MESSAGES.get(
            first_failed_gate, f"{first_failed_gate.replace('_', ' ')} failed"
        )
        return projected, "NO_TRADE", first_failed_gate, f"NO_TRADE — {reason}"

    if any(gate["status"] != "PASS" for gate in projected):
        raise TradeIdeaReportError(f"{field} without a failure must be all PASS")
    return (
        projected,
        "REVIEW_CANDIDATE",
        "NONE",
        "REVIEW_CANDIDATE — human review required, never an order",
    )


def _project_freshness(value: Any, field: str) -> dict[str, Any]:
    freshness = _mapping(value, field)
    status = _enum(_required(freshness, "status", field), FRESHNESS_STATUSES, f"{field}.status")
    lag = _nonnegative_int(
        _required(freshness, "business_day_lag", field), f"{field}.business_day_lag"
    )
    if status == "STALE" and lag == 0:
        raise TradeIdeaReportError(f"{field}.STALE requires a positive business-day lag")
    return {
        "status": status,
        "expected_latest_session": _date_only(
            _required(freshness, "expected_latest_session", field),
            f"{field}.expected_latest_session",
        ),
        "business_day_lag": lag,
        "evidence": _text(
            _required(freshness, "evidence", field), f"{field}.evidence", max_length=200
        ),
    }


def _project_candidate(value: Any, index: int) -> dict[str, Any]:
    field = f"candidates[{index}]"
    _assert_safe_input(value, field)
    candidate = _mapping(value, field)
    candidate_id = _text(
        _required(candidate, "candidate_id", field), f"{field}.candidate_id", max_length=80
    )
    as_of = _date_only(_required(candidate, "as_of", field), f"{field}.as_of")
    asset = _text(_required(candidate, "asset", field), f"{field}.asset", max_length=40)
    tenor = _positive_int(_required(candidate, "tenor_dte", field), f"{field}.tenor_dte")
    horizon = _positive_int(
        _required(candidate, "horizon_sessions", field), f"{field}.horizon_sessions"
    )

    trade = _mapping(_required(candidate, "trade", field), f"{field}.trade")
    family = _text(
        _required(trade, "family", f"{field}.trade"),
        f"{field}.trade.family",
        max_length=80,
    )
    try:
        template = get_classic_trade_template(family)
    except KeyError as exc:
        raise TradeIdeaReportError(str(exc)) from exc
    side = _enum(
        _required(trade, "side", f"{field}.trade"), {"LONG", "SHORT"}, f"{field}.trade.side"
    )

    surface = _project_surface(
        _required(candidate, "current_surface", field), f"{field}.current_surface"
    )
    forecast = _project_forecast(_required(candidate, "forecast", field), f"{field}.forecast")
    ranking = _project_ranking(_required(candidate, "ranking", field), f"{field}.ranking")
    interaction = _project_interaction(
        _required(candidate, "interaction", field), f"{field}.interaction"
    )
    feature_evidence = _project_feature_effects(
        _required(candidate, "feature_effects", field),
        f"{field}.feature_effects",
        gross_forecast=forecast["gross_forecast"],
    )
    gates, status, first_failed_gate, status_message = _project_gates(
        _required(candidate, "gates", field), f"{field}.gates"
    )
    evidence_status = _enum(
        _required(candidate, "evidence_status", field),
        EVIDENCE_STATUSES,
        f"{field}.evidence_status",
    )
    model_validation = _project_model_validation(
        _required(candidate, "model_validation", field), f"{field}.model_validation"
    )
    freshness = _project_freshness(_required(candidate, "freshness", field), f"{field}.freshness")

    validation_statuses = {
        model_validation["development"]["status"],
        model_validation["holdout"]["status"],
    }
    if evidence_status == "STRONG" and validation_statuses != {"PASS"}:
        raise TradeIdeaReportError(
            f"{field}.STRONG evidence requires PASS in development and holdout"
        )
    gate_by_name = {gate["gate"]: gate for gate in gates}
    validation_gate = gate_by_name.get("model_validation")
    if validation_gate is not None:
        if validation_gate["status"] == "PASS" and validation_statuses != {"PASS"}:
            raise TradeIdeaReportError(
                f"{field}.model_validation gate cannot PASS unless both periods PASS"
            )
        if validation_gate["status"] == "FAIL" and "FAIL" not in validation_statuses:
            raise TradeIdeaReportError(
                f"{field}.model_validation gate cannot FAIL without a failed period"
            )
    freshness_gate = gate_by_name.get("forecast_freshness")
    if freshness_gate is not None:
        if freshness_gate["status"] == "PASS" and freshness["status"] != "FRESH":
            raise TradeIdeaReportError(
                f"{field}.forecast_freshness gate cannot PASS unless freshness is FRESH"
            )
        if freshness_gate["status"] == "FAIL" and freshness["status"] != "STALE":
            raise TradeIdeaReportError(
                f"{field}.forecast_freshness gate cannot FAIL unless freshness is STALE"
            )
    cost_gate = gate_by_name.get("fees_and_cost_limits")
    if cost_gate is not None and cost_gate["status"] == "PASS" and forecast["net_edge"] <= 0.0:
        raise TradeIdeaReportError(
            f"{field}.fees_and_cost_limits cannot PASS with a non-positive net edge"
        )
    if status == "REVIEW_CANDIDATE":
        if surface["quality_status"] != "PASS":
            raise TradeIdeaReportError(f"{field}.REVIEW_CANDIDATE requires PASS surface quality")
        if evidence_status in {"ATTRIBUTION_ONLY", "FAILED"}:
            raise TradeIdeaReportError(
                f"{field}.REVIEW_CANDIDATE requires incremental feature evidence"
            )
        if validation_statuses != {"PASS"}:
            raise TradeIdeaReportError(
                f"{field}.REVIEW_CANDIDATE requires PASS development and holdout validation"
            )
        if freshness["status"] != "FRESH":
            raise TradeIdeaReportError(f"{field}.REVIEW_CANDIDATE requires a fresh forecast")

    return {
        "candidate_id": candidate_id,
        "as_of": as_of,
        "market": {
            "asset": asset,
            "tenor_bucket": f"{tenor}D",
            "horizon_sessions": horizon,
        },
        "trade": {
            "family": family,
            "display_name": template.display_name,
            "side": side,
            "trader_question": _text(
                _required(trade, "trader_question", f"{field}.trade"),
                f"{field}.trade.trader_question",
                max_length=240,
            ),
            "template_source": template.source_label,
            "classic_legs": _public_legs(family, side, tenor),
            "leg_boundary": (
                "Role-only classical mapping; no symbols, strikes, quotes, sizes or order quantities."
            ),
        },
        "ranking": ranking,
        "decision_status": status,
        "decision_message": status_message,
        "first_failed_gate": first_failed_gate,
        "next_action": _text(
            _required(candidate, "next_action", field),
            f"{field}.next_action",
            max_length=300,
        ),
        "current_surface": surface,
        "forecast_after_cost": forecast,
        "why_model_thinks": {
            **feature_evidence,
            "predeclared_interaction": interaction,
            "interpretation": (
                "Local effects explain this fitted forecast; evidence status determines whether "
                "an input added later forecast value. Neither establishes causality or profit."
            ),
        },
        "evidence_status": evidence_status,
        "model_validation": model_validation,
        "freshness": freshness,
        "gates": gates,
    }


def build_classic_trade_ideas_payload(
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate candidates and return the receiver-safe JSON payload."""

    rows = _sequence(candidates, "candidates")
    if not rows:
        raise TradeIdeaReportError("candidates must contain at least one candidate")
    projected = [_project_candidate(candidate, index) for index, candidate in enumerate(rows)]
    ids = [candidate["candidate_id"] for candidate in projected]
    if len(ids) != len(set(ids)):
        raise TradeIdeaReportError("candidate_id values must be unique")

    horizon_groups: dict[int, list[dict[str, Any]]] = {}
    for candidate in projected:
        horizon_groups.setdefault(candidate["market"]["horizon_sessions"], []).append(candidate)
    for horizon, group in horizon_groups.items():
        universe_size = len(group)
        declared_sizes = {candidate["ranking"]["universe_size"] for candidate in group}
        ranks = sorted(candidate["ranking"]["rank"] for candidate in group)
        if declared_sizes != {universe_size}:
            raise TradeIdeaReportError(
                f"horizon {horizon} ranking universe_size must include every published candidate"
            )
        if ranks != list(range(1, universe_size + 1)):
            raise TradeIdeaReportError(
                f"horizon {horizon} ranks must be unique and contiguous from 1"
            )

    projected.sort(
        key=lambda row: (
            row["market"]["horizon_sessions"],
            row["ranking"]["rank"],
            row["candidate_id"],
        )
    )
    as_of = max(candidate["as_of"] for candidate in projected)
    current_surface_monitor = [
        {
            "candidate_id": candidate["candidate_id"],
            "as_of": candidate["as_of"],
            "asset": candidate["market"]["asset"],
            "tenor_bucket": candidate["market"]["tenor_bucket"],
            **candidate["current_surface"],
            "used_in_candidate": True,
            "decision_status": candidate["decision_status"],
        }
        for candidate in projected
    ]
    data_boundary = {
        "row_level_market_data_included": False,
        "contract_identifiers_included": False,
        "strikes_quotes_sizes_or_market_timestamps_included": False,
        "absolute_local_paths_included": False,
        "description": (
            "Only date-level surface states, normalized forecast aggregates, feature effects, "
            "aggregate fixed-leg markout diagnostics, gate evidence and generic classical leg "
            "roles are published."
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "product_role": PRODUCT_ROLE,
        "as_of": as_of,
        "forecast_target": {
            "kind": TARGET_KIND,
            "unit": TARGET_UNIT,
            "definition": (
                "Delayed-entry to exit change in the quoted surface quantity that defines "
                "the classic package, converted to a first-order gross-vega equivalent."
            ),
            "realized_strategy_pnl": False,
            "cost_role": (
                "Fixed signal-date legs and later BBO paths estimate availability and a "
                "conservative execution-cost hurdle; they are not the forecast target."
            ),
        },
        "current_surface_monitor": current_surface_monitor,
        "ranking_methodology": {
            "universe": (
                "Every predefined classic package for the primary horizon: all markets and "
                "all supported tenors; no best-tenor filtering."
            ),
            "feature_importance_score": (
                "Development LOFO relevance weights exact current Ridge contributions. "
                "Fold sign stability, current activation and feature agreement determine 0-100."
            ),
            "risk_reward_score": (
                "Lower 10% block-bootstrap estimate of historical reward balance for the "
                "already selected side, using completed fixed-leg delta-hedged net markouts only."
            ),
            "overall_score": "Harmonic mean of both 0-100 component scores.",
            "independence_rule": (
                "The historical markout distribution never selects LONG versus SHORT and uses "
                "no forecast or feature input."
            ),
            "decision_rule": (
                "Ranking prioritizes research review. It never overrides model, quality, cost, "
                "freshness or execution gates."
            ),
        },
        "candidates": projected,
        "methodology_boundary": {
            "strategy_backtest": False,
            "order_instruction": False,
            "realized_or_backtested_pnl_claim": False,
            "historical_markout_diagnostic": (
                "Unconditional fixed-template, delayed-entry and delta-hedged net markouts are "
                "summarized only to compare package economics; they are not expected P&L."
            ),
            "feature_effect_interpretation": (
                "Prediction decomposition and incremental evidence, not causality."
            ),
            "classic_trade_mapping": (
                "Predefined role-only template; the model does not invent listed legs."
            ),
            "review_candidate_interpretation": (
                "Human-review boundary only; never an order or capital approval."
            ),
        },
        "data_boundary": data_boundary,
    }


def _csv_safe_text(value: Any) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    if text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def _canonical_csv_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def build_classic_trade_ideas_csv_rows(
    payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Flatten a validated public payload to one sortable row per candidate."""

    if payload.get("product_role") != PRODUCT_ROLE:
        raise TradeIdeaReportError("payload is not a classic trade idea monitor projection")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise TradeIdeaReportError("payload has no projected candidates")

    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise TradeIdeaReportError("payload candidates must be objects")
        market = candidate["market"]
        trade = candidate["trade"]
        ranking = candidate["ranking"]
        feature = ranking["feature_importance"]
        risk_reward = ranking["risk_reward"]
        surface = candidate["current_surface"]
        forecast = candidate["forecast_after_cost"]
        validation = candidate["model_validation"]
        development = validation["development"]
        holdout = validation["holdout"]
        freshness = candidate["freshness"]
        why = candidate["why_model_thinks"]
        rows.append(
            {
                "rank": ranking["rank"],
                "universe_size": ranking["universe_size"],
                "candidate_id": _csv_safe_text(candidate["candidate_id"]),
                "as_of": _csv_safe_text(candidate["as_of"]),
                "asset": _csv_safe_text(market["asset"]),
                "tenor_bucket": _csv_safe_text(market["tenor_bucket"]),
                "horizon_sessions": market["horizon_sessions"],
                "trade_family": _csv_safe_text(trade["family"]),
                "trade_name": _csv_safe_text(trade["display_name"]),
                "side": _csv_safe_text(trade["side"]),
                "decision_status": _csv_safe_text(candidate["decision_status"]),
                "first_failed_gate": _csv_safe_text(candidate["first_failed_gate"]),
                "evidence_status": _csv_safe_text(candidate["evidence_status"]),
                "freshness_status": _csv_safe_text(freshness["status"]),
                "surface_metric": _csv_safe_text(surface["metric"]),
                "surface_observed_value": surface["observed_value"],
                "surface_unit": _csv_safe_text(surface["unit"]),
                "surface_state": _csv_safe_text(surface["state_label"]),
                "surface_quality_status": _csv_safe_text(surface["quality_status"]),
                "feature_importance_score": ranking["feature_importance_score"],
                "risk_reward_score": ranking["risk_reward_score"],
                "overall_score": ranking["overall_score"],
                "feature_evidence_badge": _csv_safe_text(feature["evidence_badge"]),
                "feature_activation_percentile": feature["activation_percentile"],
                "feature_agreement": feature["feature_agreement"],
                "supporting_importance_share": feature["supporting_importance_share"],
                "opposing_importance_share": feature["opposing_importance_share"],
                "surface_importance_share": feature["surface_importance_share"],
                "context_importance_share": feature["context_importance_share"],
                "risk_reward_point_score": risk_reward["point_score"],
                "risk_reward_interval_low": risk_reward["score_interval"]["low"],
                "risk_reward_interval_high": risk_reward["score_interval"]["high"],
                "risk_reward_observations": risk_reward["observations"],
                "reward_component": risk_reward["reward_component"],
                "risk_component": risk_reward["risk_component"],
                "reward_to_risk_ratio": risk_reward["reward_to_risk_ratio"],
                "positive_outcome_rate": risk_reward["positive_outcome_rate"],
                "average_gain_when_positive": risk_reward["average_gain_when_positive"],
                "average_loss_when_negative": risk_reward["average_loss_when_negative"],
                "mean_net_markout": risk_reward["mean_net_markout"],
                "p10_net_markout": risk_reward["p10_net_markout"],
                "median_net_markout": risk_reward["median_net_markout"],
                "p90_net_markout": risk_reward["p90_net_markout"],
                "risk_reward_unit": _csv_safe_text(risk_reward["unit"]),
                "gross_forecast": forecast["gross_forecast"],
                "estimated_cost": forecast["estimated_cost"],
                "net_edge": forecast["net_edge"],
                "net_interval_low": forecast["net_interval"]["low"],
                "net_interval_high": forecast["net_interval"]["high"],
                "directional_probability": forecast["directional_probability"],
                "surface_only_forecast": forecast["surface_only_forecast"],
                "model_uplift": forecast["model_uplift"],
                "forecast_unit": _csv_safe_text(forecast["unit"]),
                "development_status": _csv_safe_text(development["status"]),
                "development_full_model_edge": development["full_model_edge"],
                "development_surface_only_edge": development["surface_only_edge"],
                "development_uplift": development["uplift"],
                "holdout_status": _csv_safe_text(holdout["status"]),
                "holdout_full_model_edge": holdout["full_model_edge"],
                "holdout_surface_only_edge": holdout["surface_only_edge"],
                "holdout_uplift": holdout["uplift"],
                "freshness_expected_latest_session": _csv_safe_text(
                    freshness["expected_latest_session"]
                ),
                "freshness_business_day_lag": freshness["business_day_lag"],
                "trader_question": _csv_safe_text(trade["trader_question"]),
                "decision_message": _csv_safe_text(candidate["decision_message"]),
                "next_action": _csv_safe_text(candidate["next_action"]),
                "classic_legs_json": _canonical_csv_json(trade["classic_legs"]),
                "feature_effects_json": _canonical_csv_json(why["local_effects"]),
                "interaction_json": _canonical_csv_json(
                    why["predeclared_interaction"]
                ),
                "gates_json": _canonical_csv_json(candidate["gates"]),
            }
        )
    rows.sort(
        key=lambda row: (
            int(row["horizon_sessions"]),
            int(row["rank"]),
            str(row["candidate_id"]),
        )
    )
    return rows


def write_classic_trade_ideas_csv(
    payload: Mapping[str, Any], output_path: str | Path
) -> Path:
    """Write the receiver-safe candidate detail table as Excel-friendly UTF-8 CSV."""

    rows = build_classic_trade_ideas_csv_rows(payload)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(TRADE_IDEA_CSV_COLUMNS),
        extrasaction="raise",
        lineterminator="\r\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(
        buffer.getvalue(), encoding="utf-8-sig", newline=""
    )
    temporary.replace(target)
    return target




def write_trade_idea_report(
    candidates: Sequence[Mapping[str, Any]], output_directory: str | Path
) -> tuple[Path, Path]:
    """Write public nested JSON and the sortable one-row-per-candidate CSV."""

    payload = build_classic_trade_ideas_payload(candidates)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "classic_trade_ideas.json"
    csv_path = output / "classic_trade_ideas.csv"
    json_temp = output / ".classic_trade_ideas.json.tmp"
    json_temp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_classic_trade_ideas_csv(payload, csv_path)
    json_temp.replace(json_path)
    return json_path, csv_path
