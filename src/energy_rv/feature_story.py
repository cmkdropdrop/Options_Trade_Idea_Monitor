from __future__ import annotations

import math
from typing import Any

from .presentation import feature_label, format_market_value


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _effective_status(card: dict[str, Any]) -> str:
    gates = card.get("gate_assessment")
    gates = gates if isinstance(gates, list) else []
    return (
        "REVIEW_CANDIDATE"
        if gates
        and str(card.get("assessment_status")) == "REVIEW_CANDIDATE"
        and all(isinstance(row, dict) and row.get("status") == "PASS" for row in gates)
        else "NO_TRADE"
    )


def _first_failed_gate(card: dict[str, Any]) -> str:
    gates = card.get("gate_assessment")
    gates = gates if isinstance(gates, list) else []
    for row in gates:
        if isinstance(row, dict) and row.get("status") == "FAIL":
            return str(row.get("gate", "NOT_EVALUATED"))
    return str(card.get("first_failed_gate", "NOT_EVALUATED"))


def render_feature_led_decision_markdown(
    card: dict[str, Any], coverage: dict[str, Any]
) -> str:
    """Render the actual feature-to-decision lineage without borrowing the RV z-score case."""
    forecast = card.get("forecast_evidence")
    forecast = forecast if isinstance(forecast, dict) else {}
    feature = card.get("feature_evidence")
    feature = feature if isinstance(feature, dict) else {}
    selection = card.get("selection_evidence")
    selection = selection if isinstance(selection, dict) else {}
    attributions = feature.get("attributions")
    attributions = attributions if isinstance(attributions, list) else []
    reconciliation = feature.get("prediction_reconciliation")
    reconciliation = reconciliation if isinstance(reconciliation, dict) else {}
    target = str(forecast.get("target", "NOT_EVALUATED"))
    horizon = int(forecast.get("horizon_sessions", 0) or 0)
    asset = {"LO": "WTI", "ON": "Henry Hub"}.get(
        str(forecast.get("asset", "")), str(forecast.get("asset", "NOT_EVALUATED"))
    )
    target_unit = str(
        forecast.get("target_unit", "share" if "share" in target else "target units")
    )

    attribution_rows: list[str] = []
    for row in attributions:
        if not isinstance(row, dict):
            continue
        name = str(row.get("feature", "NOT_EVALUATED"))
        raw_value = _number(row.get("feature_value"))
        if raw_value is None:
            state = "NOT_EVALUATED"
        elif name == "target_current_value" and target_unit == "share":
            state = f"{raw_value * 100:.2f}%"
        elif "change_" in name and target_unit == "share":
            state = f"{raw_value * 100:+.2f} pp"
        else:
            state = f"{raw_value:.4f}"
        robust_z = _number(row.get("feature_state_robust_z"))
        z_text = f"{robust_z:+.2f}" if robust_z is not None else "control"
        role = (
            "market-state input"
            if str(row.get("feature_group")) != "contract_context"
            else "market/tenor control"
        )
        incremental = (
            str(row.get("incremental_evidence", "NOT_EVALUATED"))
            .replace("_", " ")
            .title()
        )
        attribution_rows.append(
            f"| {feature_label(name)} | {role} | {state} | {z_text} | "
            f"{format_market_value(row.get('attribution'), target_unit, change=True)} | "
            f"{incremental} |"
        )
    attribution_table = "\n".join(attribution_rows) or (
        "| NOT_EVALUATED | NOT_EVALUATED | NOT_EVALUATED | NOT_EVALUATED | "
        "NOT_EVALUATED | NOT_EVALUATED |"
    )

    sensitivity = coverage.get("oos_performance_sensitivity")
    sensitivity = sensitivity if isinstance(sensitivity, list) else []
    matching = [
        row
        for row in sensitivity
        if isinstance(row, dict)
        and str(row.get("target")) == target
        and int(row.get("horizon", -1)) == horizon
        and str(row.get("period")) == "fixed_confirmation"
    ]
    stable = next(
        (row for row in matching if str(row.get("sample")) == "stable_coverage"), {}
    )
    all_oos = next((row for row in matching if str(row.get("sample")) == "all_oos"), {})
    scale = 100.0 if target_unit == "share" else 1.0

    def scaled(value: Any, digits: int = 4) -> str:
        number = _number(value)
        return f"{number * scale:+.{digits}f} pp" if number is not None else "NOT_EVALUATED"

    stable_low = _number(stable.get("mae_edge_ci_low"))
    stable_high = _number(stable.get("mae_edge_ci_high"))
    stable_interval = (
        f"[{stable_low * scale:+.4f}, {stable_high * scale:+.4f}] pp"
        if stable_low is not None and stable_high is not None
        else "NOT_EVALUATED"
    )
    probability = _number(forecast.get("directional_probability"))
    probability_text = f"{probability:.1%}" if probability is not None else "NOT_EVALUATED"
    gates = card.get("gate_assessment")
    gates = gates if isinstance(gates, list) else []
    gate_rows = "\n".join(
        f"| {str(row.get('gate', 'NOT_EVALUATED')).replace('_', ' ').title()} | "
        f"{row.get('status', 'NOT_EVALUATED')} | {row.get('evidence', 'NOT_EVALUATED')} |"
        for row in gates
        if isinstance(row, dict)
    )
    ranking_inputs = selection.get("ranking_inputs")
    ranking_inputs = ranking_inputs if isinstance(ranking_inputs, dict) else {}
    status = _effective_status(card)

    return f"""# Feature-led current decision

**{status} — {asset} {int(forecast.get('tenor_dte', 0) or 0)}D {forecast.get('display_name', target)}, {horizon} sessions**

This is the primary decision path in the work sample. It begins with a persisted daily
model forecast and ends at the first failed gate. The weekly RV residual z-score and the
historical execution drill are not used to select, rank or confirm this candidate.

## 1. Signal lineage

| Field | Stored value |
|---|---|
| Forecast ID | `{card.get('forecast_id', 'NOT_EVALUATED')}` |
| Origin | `{selection.get('origin', 'NOT_EVALUATED')}` |
| Selection rank | {selection.get('selection_rank', 'NOT_EVALUATED')} |
| Selection rule | {selection.get('selection_rule', 'NOT_EVALUATED')} |
| Natural-benchmark rank input | `{ranking_inputs.get('natural_benchmark_pass', 'NOT_EVALUATED')}` |
| Provisional-driver rank input | `{ranking_inputs.get('live_driver_eligible', 'NOT_EVALUATED')}` |
| Current-trigger rank input | `{ranking_inputs.get('current_trigger', 'NOT_EVALUATED')}` |
| Weekly RV z-score used | `{str(bool(selection.get('weekly_rv_zscore_used_for_selection', False))).lower()}` |
| Historical execution drill used | `{str(bool(selection.get('historical_execution_drill_used_for_selection', False))).lower()}` |

Correct interpretation: **features feed the forecast; SHAP explains this fitted forecast;
LOFO tests whether a feature added out-of-sample forecast value. Feature importance is
not itself an opportunity trigger and does not establish causality.**

## 2. What the model says

- Current observed target: **{format_market_value(forecast.get('current_value'), target_unit)}**.
- Forecast change over {horizon} sessions: **{format_market_value(forecast.get('expected_change'), target_unit, change=True)}**.
- Empirical 80% target-change interval: **{format_market_value(forecast.get('interval_low'), target_unit, change=True)} to {format_market_value(forecast.get('interval_high'), target_unit, change=True)}**.
- Empirical target-direction frequency: **{probability_text}** — not probability of profit.
- Economic read: {card.get('market_hypothesis', 'NOT_EVALUATED')}

## 3. Why the model says it

| Input | Role | Observed state | Robust state z | Contribution to forecast | Incremental evidence |
|---|---|---:|---:|---:|---|
{attribution_table}

Displayed contributions sum to **{format_market_value(reconciliation.get('displayed_feature_attribution_sum'), target_unit, change=True)}**.
The model base plus any unshown contribution is **{format_market_value(reconciliation.get('base_and_unshown_feature_remainder'), target_unit, change=True)}**,
reconciling to **{format_market_value(reconciliation.get('reconstructed_expected_change'), target_unit, change=True)}**.
The current-level and recent-change inputs carry the mean-reversion story; categorical
market/tenor controls adjust the pooled model but are not trading signals.

## 4. Trader translation

**Question:** {card.get('candidate_question', 'NOT_EVALUATED')}

**Expression to investigate only after evidence promotion:**
{card.get('structure_hypothesis', 'NOT_EVALUATED')}

The target is a relative share of an observed, truncated variance strip. Before choosing
listed strikes, a trader must establish whether the far-put numerator is repricing or the
body denominator is moving. The forecast alone does not determine a package or dollar edge.

## 5. Why the answer is NO_TRADE

The broad fixed-confirmation sample shows an MAE edge of **{scaled(all_oos.get('date_equal_mae_edge'))}**.
After requiring stable observed-strike coverage, only {stable.get('observations', 'NOT_EVALUATED')}
of {all_oos.get('observations', 'NOT_EVALUATED')} observations remain and the edge is
**{scaled(stable.get('date_equal_mae_edge'))}**, with block interval **{stable_interval}**.
This exact candidate horizon therefore loses its positive edge under the measurement
sensitivity. The audit was added post hoc and can only downgrade the claim.

| Sequential gate | Status | Evidence |
|---|---|---|
{gate_rows}

Everything after `{_first_failed_gate(card)}` remains `NOT_EVALUATED`: no listed
structure, quotes, costs, Greeks, scenario loss, expected return or order claim is made.

## 6. What happens next

{card.get('next_action', 'NOT_EVALUATED')} The promotion test is a frozen common-support
definition, model refit and prospective shadow forecasts without changing the rules.

## Separate practical proof

The independent z-score execution mechanics drill in `historical_worked_case.json` shows
listed-leg mapping, BBO chronology, cost, Greeks and stresses. Its source is a historical
RV residual z-score, not this feature model; there is deliberately no arrow between the
two artifacts.
"""
