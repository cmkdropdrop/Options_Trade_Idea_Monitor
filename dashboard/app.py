from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from energy_rv.presentation import feature_label, rank_current_decisions, target_playbook

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "docs" / "figures"
ASSET_LABELS = {"LO": "WTI", "ON": "Henry Hub"}
GATE_STATUSES = {"PASS", "FAIL", "NOT_EVALUATED"}
PUBLIC_SNAPSHOT_UNAVAILABLE = "NOT_AVAILABLE_IN_PUBLIC_SNAPSHOT"
BENCHMARK_LABELS = {
    "pit_asset_tenor_level_mean": (
        "Expanding historical mean for this market and tenor (point-in-time)"
    ),
    "zero_residual_level": "Zero residual level",
    "zero_change": "No-change forecast",
    "historical_mean": "Historical mean change",
}
INCREMENTAL_EVIDENCE_LABELS = {
    "PROVISIONAL_LOFO_WITH_FIXED_PERIOD_POINT_REPLICATION": (
        "Provisional: adds Development forecast value and has a positive fixed-period point effect"
    ),
    "ATTRIBUTION_ONLY": "Attribution only; no isolated incremental evidence",
}
FORECAST_STATUS_LABELS = {
    "STALE_DECISION_SIGNAL": "Stale decision signal",
    "STALE_DECISION_MODEL": "Stale decision model",
}
GATE_LABELS = {
    "configured_decision_evidence": "Configured predictive evidence",
    "natural_economic_benchmark": "Natural economic benchmark",
    "provisional_feature_evidence": "Provisional feature evidence",
    "input_quality": "Input quality",
    "measurement_coverage_sensitivity": "Measurement coverage sensitivity",
    "forecast_freshness": "Forecast freshness",
    "signal_publication_timestamp": "Signal publication timestamp",
    "listed_contract_mapping": "Listed-contract mapping",
    "post_signal_quotes_and_liquidity": "Post-signal quotes and liquidity",
    "fees_and_cost_limits": "Fees and cost limits",
    "greek_limits": "Greek limits",
    "static_expiry_payoff_cap": "Static expiry-payoff cap",
    "scenario_loss_limit": "Scenario-loss limit",
}
WORKED_GATE_LABELS = {
    "point_in_time_signal_and_strike_selection": "Point-in-time signal and strike selection",
    "later_post_signal_bbo_and_displayed_size": "Later executable quotes and displayed size",
    "illustrative_execution_cost_limit": "Illustrative execution-cost limit",
    "illustrative_greek_limits": "Illustrative Greek limits",
    "illustrative_static_payoff_cap": "Illustrative static-payoff cap",
    "illustrative_static_scenario_limit": "Illustrative static-scenario limit",
    "illustrative_thesis_cost_recovery": "Illustrative thesis cost recovery",
}
WORKED_SCENARIO_LABELS = {
    "underlying_down_1sigma": "Underlying down 1 sigma",
    "underlying_up_1sigma": "Underlying up 1 sigma",
    "parallel_vol_down_5pt": "Parallel volatility down 5 points",
    "parallel_vol_up_5pt": "Parallel volatility up 5 points",
    "one_day_carry": "One-day carry",
    "five_day_carry": "Five-day carry",
    "downside_stress_2sigma_vol_up_10pt_5d": (
        "Downside stress: -2 sigma, volatility +10 points, five days"
    ),
    "upside_stress_2sigma_vol_down_5pt_5d": (
        "Upside stress: +2 sigma, volatility -5 points, five days"
    ),
    "downside_gap_3sigma_vol_up_15pt_1d": (
        "Downside gap: -3 sigma, volatility +15 points, one day"
    ),
    "fly_rv_thesis_relative_1vol_min_norm": ("Relative fly: +1 residual point (minimum norm)"),
    "fly_rv_thesis_relative_2vol_min_norm": ("Relative fly: +2 residual points (minimum norm)"),
    "fly_rv_adverse_relative_1vol_min_norm": ("Relative fly: -1 residual point (minimum norm)"),
}
REQUIRED_CURRENT_GATES = {
    "configured_decision_evidence",
    "natural_economic_benchmark",
    "provisional_feature_evidence",
    "input_quality",
    "measurement_coverage_sensitivity",
    "forecast_freshness",
    "signal_publication_timestamp",
    "listed_contract_mapping",
    "post_signal_quotes_and_liquidity",
    "fees_and_cost_limits",
    "greek_limits",
    "static_expiry_payoff_cap",
    "scenario_loss_limit",
}
REQUIRED_DOWNSTREAM_FIELDS = {
    "listed_structure",
    "contract_conventions",
    "quotes_and_liquidity",
    "costs",
    "greeks",
    "scenarios",
    "limits",
}


st.set_page_config(
    page_title="Energy Options Feature-Based Trade Candidate Monitor",
    page_icon="⚡",
    layout="wide",
)
st.title("Energy Options Surface Monitor + Classic Trade Idea Generator")
st.caption(
    "Feature-led forecast decisions · independent z-score execution drill · separate "
    "RV context and research audits"
)


def read_parquet(filename: str) -> pd.DataFrame:
    path = PROCESSED / filename
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def read_json(filename: str) -> dict[str, Any]:
    path = OUTPUTS / filename
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def read_cards() -> list[dict[str, Any]]:
    path = OUTPUTS / "trade_cards.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [card for card in payload if isinstance(card, dict)] if isinstance(payload, list) else []


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def max_date(frame: pd.DataFrame, column: str) -> str:
    if frame.empty or column not in frame:
        return "NOT_EVALUATED"
    values = pd.to_datetime(frame[column], errors="coerce", utc=True).dropna()
    return values.max().date().isoformat() if not values.empty else "NOT_EVALUATED"


def asset_label(asset: Any) -> str:
    value = str(asset)
    return ASSET_LABELS.get(value, value)


def format_target_value(value: Any, unit: Any, *, change: bool = False) -> str:
    number = safe_float(value)
    if not np.isfinite(number):
        return "NOT_EVALUATED"
    unit_text = str(unit or "")
    if unit_text == "share":
        return f"{number * 100:+.2f} pp" if change else f"{number * 100:.2f}%"
    if unit_text == "IV":
        return f"{number * 100:+.2f} vol pts" if change else f"{number * 100:.2f}% IV"
    sign = "+" if change else ""
    suffix = f" {unit_text}" if unit_text else ""
    return f"{number:{sign}.5f}{suffix}"


def forecast_target_unit(forecast: dict[str, Any]) -> str:
    """Return the market-facing unit even for older persisted cards without a unit field."""
    stored = str(forecast.get("target_unit", forecast.get("unit", ""))).strip()
    if stored:
        return stored
    target = str(forecast.get("target", "")).casefold()
    if "share" in target:
        return "share"
    if any(token in target for token in ("iv", "skew", "curvature", "butterfly")):
        return "IV"
    return ""


def benchmark_label(value: Any) -> str:
    token = str(value or "NOT_EVALUATED")
    return BENCHMARK_LABELS.get(token, token.replace("_", " "))


def forecast_status_label(value: Any) -> str:
    token = str(value or "NOT_EVALUATED")
    return FORECAST_STATUS_LABELS.get(token, token.replace("_", " ").title())


def card_group_key(card: dict[str, Any]) -> tuple[str, str, int, str]:
    forecast = card.get("forecast_evidence")
    forecast = forecast if isinstance(forecast, dict) else {}
    return (
        str(forecast.get("target", "NOT_EVALUATED")),
        str(forecast.get("asset", "NOT_EVALUATED")),
        safe_int(forecast.get("tenor_dte")),
        str(forecast.get("champion_model", "NOT_EVALUATED")),
    )


def group_current_cards(cards: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
    for card in cards:
        grouped.setdefault(card_group_key(card), []).append(card)
    for group in grouped.values():
        group.sort(
            key=lambda card: (
                safe_int(
                    (card.get("selection_evidence") or {}).get("selection_rank")
                    if isinstance(card.get("selection_evidence"), dict)
                    else 0
                )
                or 10_000,
                safe_int(
                    card["forecast_evidence"].get("horizon_sessions")
                    if isinstance(card.get("forecast_evidence"), dict)
                    else 0
                ),
            )
        )
    return list(grouped.values())


def card_group_label(group: list[dict[str, Any]]) -> str:
    first = group[0]
    forecast = first.get("forecast_evidence")
    forecast = forecast if isinstance(forecast, dict) else {}
    horizons = []
    for card in group:
        card_forecast = card.get("forecast_evidence")
        if isinstance(card_forecast, dict):
            horizons.append(safe_int(card_forecast.get("horizon_sessions")))
    horizons = sorted(set(horizons))
    horizon_label = "/".join(str(value) for value in horizons if value) or "n/a"
    target = forecast.get("display_name", forecast.get("target", "NOT_EVALUATED"))
    return (
        f"{asset_label(forecast.get('asset'))} {safe_int(forecast.get('tenor_dte'))}D · "
        f"{target} · {horizon_label}-session view"
    )


def multi_horizon_rows(group: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for card in group:
        forecast = card.get("forecast_evidence")
        forecast = forecast if isinstance(forecast, dict) else {}
        unit = forecast_target_unit(forecast)
        probability = safe_float(forecast.get("directional_probability"))
        rows.append(
            {
                "horizon": f"{safe_int(forecast.get('horizon_sessions'))} sessions",
                "current level": format_target_value(forecast.get("current_value"), unit),
                "forecast change": format_target_value(
                    forecast.get("expected_change"), unit, change=True
                ),
                "empirical 80% change interval": (
                    f"{format_target_value(forecast.get('interval_low'), unit, change=True)} to "
                    f"{format_target_value(forecast.get('interval_high'), unit, change=True)}"
                ),
                "target direction": str(forecast.get("forecast_direction", "NOT_EVALUATED")),
                "target-direction probability": (
                    f"{probability:.0%}" if np.isfinite(probability) else "NOT_EVALUATED"
                ),
                "assessment": effective_card_status(card),
                "first failed gate": GATE_LABELS.get(
                    first_failed_gate(card), first_failed_gate(card).replace("_", " ")
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("horizon", kind="stable")


def render_figure(filename: str, caption: str) -> None:
    path = FIGURES / filename
    if path.exists():
        st.image(str(path), use_container_width=True)
        st.caption(caption)


def canonical_gates(card: dict[str, Any]) -> list[dict[str, str]]:
    raw = card.get("gate_assessment")
    if not isinstance(raw, list):
        return []
    gates: list[dict[str, str]] = []
    for row in raw:
        if not isinstance(row, dict) or not str(row.get("gate", "")).strip():
            continue
        status = str(row.get("status", "NOT_EVALUATED"))
        if status not in GATE_STATUSES:
            status = "NOT_EVALUATED"
        gates.append(
            {
                "gate": str(row["gate"]),
                "status": status,
                "evidence": str(row.get("evidence", "evidence unavailable")),
            }
        )
    return gates


def effective_card_status(card: dict[str, Any]) -> str:
    gates = canonical_gates(card)
    gate_names = {gate["gate"] for gate in gates}
    downstream_complete = all(
        isinstance(card.get(field), dict) and card[field].get("evaluation_status") == "PASS"
        for field in REQUIRED_DOWNSTREAM_FIELDS
    )
    evidence_contract_complete = (
        isinstance(card.get("selection_evidence"), dict)
        and card["selection_evidence"].get("origin") == "DAILY_ML_FORECAST"
        and card["selection_evidence"].get("weekly_rv_zscore_used_for_selection") is False
        and card["selection_evidence"].get("historical_execution_drill_used_for_selection") is False
        and isinstance(card.get("forecast_evidence"), dict)
        and bool(card["forecast_evidence"])
        and isinstance(card.get("feature_evidence"), dict)
        and isinstance(card["feature_evidence"].get("prediction_reconciliation"), dict)
        and isinstance(card.get("causality_assessment"), dict)
        and bool(card["causality_assessment"].get("status"))
        and isinstance(card.get("independent_rv_context"), dict)
        and isinstance(card.get("rejected_alternatives"), list)
        and bool(str(card.get("next_action", "")).strip())
    )
    valid_review = (
        card.get("lens_origin") == "DAILY_ML_FORECAST"
        and card.get("assessment_status") == "REVIEW_CANDIDATE"
        and REQUIRED_CURRENT_GATES.issubset(gate_names)
        and all(gate["status"] == "PASS" for gate in gates)
        and downstream_complete
        and evidence_contract_complete
    )
    return "REVIEW_CANDIDATE" if valid_review else "NO_TRADE"


def first_failed_gate(card: dict[str, Any]) -> str:
    for gate in canonical_gates(card):
        if gate["status"] == "FAIL":
            return gate["gate"]
    stored = str(card.get("first_failed_gate", "")).strip()
    return (
        stored if stored not in {"", "None", "NOT_EVALUATED"} else "INVALID_OR_INCOMPLETE_ARTIFACT"
    )


def downstream_status(card: dict[str, Any], field: str) -> str:
    value = card.get(field)
    if not isinstance(value, dict):
        return "NOT_EVALUATED"
    status = str(value.get("evaluation_status", "NOT_EVALUATED"))
    return status if status in GATE_STATUSES else "NOT_EVALUATED"


def downstream_detail(card: dict[str, Any], field: str) -> str:
    value = card.get(field)
    if not isinstance(value, dict):
        return "no structured evaluation stored"
    reason = value.get("reason")
    if reason:
        return str(reason)
    return "structured evaluation stored"


def card_target_label(card: dict[str, Any]) -> str:
    forecast = card.get("forecast_evidence")
    if not isinstance(forecast, dict):
        return "NOT_EVALUATED"
    return str(forecast.get("display_name", forecast.get("target", "NOT_EVALUATED")))


def render_validation(report: dict[str, Any], label: str) -> None:
    if bool(report.get("passed")):
        st.success(f"{label}: all stored invariant checks passed.")
    else:
        st.warning(f"{label}: no passing public validation result is available.")
    checks = report.get("checks")
    if not isinstance(checks, list):
        return
    rows = []
    for check in checks:
        if not isinstance(check, dict):
            continue
        rows.append(
            {
                "check": str(check.get("name", "unknown")).replace("_", " "),
                "status": "PASS" if check.get("passed") else "FAIL",
                "detail": json.dumps(check.get("detail", {}), sort_keys=True, default=str),
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def format_trade_idea_value(value: Any, unit: Any, *, signed: bool = False) -> str:
    number = safe_float(value)
    if not np.isfinite(number):
        return "NOT_EVALUATED"
    sign = "+" if signed else ""
    suffix = f" {str(unit).strip()}" if str(unit).strip() else ""
    return f"{number:{sign}.2f}{suffix}"


def current_surface_rows(monitor: dict[str, Any]) -> pd.DataFrame:
    nodes = monitor.get("nodes")
    nodes = nodes if isinstance(nodes, list) else []
    rows: list[dict[str, Any]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        measures = node.get("measures")
        measures = measures if isinstance(measures, list) else []
        for measure in measures:
            if not isinstance(measure, dict):
                continue
            percentile = safe_float(measure.get("historical_percentile"))
            robust_z = safe_float(measure.get("robust_z_context_only"))
            rows.append(
                {
                    "market": str(node.get("asset", "NOT_EVALUATED")),
                    "tenor": f"{safe_int(node.get('tenor_dte'))}D",
                    "surface measure": str(measure.get("measure", "NOT_EVALUATED")),
                    "current value": format_trade_idea_value(
                        measure.get("value_vol_points"), "vol pts"
                    ),
                    "historical percentile": (
                        f"{percentile:.0%}" if np.isfinite(percentile) else "NOT_EVALUATED"
                    ),
                    "robust z (context only)": (
                        f"{robust_z:+.2f}" if np.isfinite(robust_z) else "NOT_EVALUATED"
                    ),
                    "state": str(measure.get("state_label", "NOT_EVALUATED"))
                    .replace("_", " ")
                    .title(),
                    "quality": f"{safe_float(node.get('quality_score')):.2f}",
                    "used as selector": (
                        "Yes" if measure.get("used_as_trade_selector") is True else "No"
                    ),
                    "candidate card": (
                        "Yes" if measure.get("used_in_published_candidate") is True else "No"
                    ),
                }
            )
    return pd.DataFrame(rows)


def surface_fit_diagnostic_rows(diagnostics: dict[str, Any]) -> pd.DataFrame:
    smiles = diagnostics.get("smiles")
    smiles = smiles if isinstance(smiles, list) else []
    rows: list[dict[str, Any]] = []
    for smile in smiles:
        if not isinstance(smile, dict):
            continue
        monotonicity = safe_int(smile.get("listed_quote_monotonicity_violations"))
        convexity = safe_int(smile.get("listed_quote_convexity_violations"))
        inside = safe_float(smile.get("fit_inside_iv_band_fraction"))
        rows.append(
            {
                "smile id": str(smile.get("smile_id", "NOT_EVALUATED")),
                "market": str(smile.get("market", "NOT_EVALUATED")),
                "DTE": safe_int(smile.get("dte_days")),
                "observations": safe_int(smile.get("n_observations")),
                "strikes": safe_int(smile.get("n_strikes")),
                "weighted RMSE (vol pts)": safe_float(
                    smile.get("weighted_rmse_vol_points")
                ),
                "approx. LOO RMSE (vol pts)": safe_float(
                    smile.get("approximate_loo_rmse_vol_points")
                ),
                "median |residual| (vol pts)": safe_float(
                    smile.get("median_absolute_residual_vol_points")
                ),
                "p90 |residual| (vol pts)": safe_float(
                    smile.get("p90_absolute_residual_vol_points")
                ),
                "inside IV band (%)": (
                    100.0 * inside if np.isfinite(inside) else float("nan")
                ),
                "log-moneyness coverage": safe_float(
                    smile.get("log_moneyness_coverage")
                ),
                "composite quality": safe_float(
                    smile.get("composite_data_quality_score")
                ),
                "shape violations": f"{monotonicity} monotonicity / {convexity} convexity",
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["market", "DTE", "smile id"], kind="stable"
    )


def _smile_label(smile: dict[str, Any]) -> str:
    return (
        f"{smile.get('market', 'NOT_EVALUATED')} · "
        f"{safe_int(smile.get('dte_days'))}D · "
        f"{smile.get('smile_id', 'NOT_EVALUATED')}"
    )


def listed_smile_fit_figure(smile: dict[str, Any]) -> Any | None:
    binned = smile.get("binned_observations")
    binned = [row for row in binned if isinstance(row, dict)] if isinstance(binned, list) else []
    curve = smile.get("fit_curve")
    curve = [row for row in curve if isinstance(row, dict)] if isinstance(curve, list) else []
    if not binned or not curve:
        return None

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.64, 0.36],
        subplot_titles=("Observed IV bins and stored fit", "Observed minus fitted residuals"),
    )
    side_styles = {
        "PUT": ("Observed puts", "Put residuals", "#277da1", "circle"),
        "CALL": ("Observed calls", "Call residuals", "#f8961e", "diamond"),
    }
    normalised_rows: list[dict[str, Any]] = []
    for row in binned:
        side_token = str(row.get("option_side", "")).strip().upper()
        side = "PUT" if side_token in {"P", "PUT", "PUTS"} else "CALL" if side_token in {
            "C",
            "CALL",
            "CALLS",
        } else side_token
        x = safe_float(row.get("log_moneyness"))
        observed = safe_float(row.get("observed_iv_vol_points"))
        fitted = safe_float(row.get("fitted_iv_vol_points"))
        residual = safe_float(row.get("residual_vol_points"))
        if not all(np.isfinite(value) for value in (x, observed, fitted, residual)):
            continue
        normalised_rows.append(
            {
                "side": side,
                "x": x,
                "observed": observed,
                "fitted": fitted,
                "residual": residual,
                "inside": safe_float(row.get("fit_inside_iv_band_fraction")),
                "observations": safe_int(row.get("observations")),
            }
        )
    if not normalised_rows:
        return None

    for side in ("PUT", "CALL"):
        side_rows = [row for row in normalised_rows if row["side"] == side]
        if not side_rows:
            continue
        observed_name, residual_name, color, symbol = side_styles[side]
        custom = np.asarray(
            [
                [row["fitted"], row["residual"], row["inside"], row["observations"]]
                for row in side_rows
            ],
            dtype=float,
        )
        figure.add_trace(
            go.Scatter(
                x=[row["x"] for row in side_rows],
                y=[row["observed"] for row in side_rows],
                mode="markers",
                name=observed_name,
                marker={"color": color, "symbol": symbol, "size": 10},
                customdata=custom,
                hovertemplate=(
                    "log(K/F)=%{x:.3f}<br>observed=%{y:.2f} vol pts"
                    "<br>fitted=%{customdata[0]:.2f} vol pts"
                    "<br>residual=%{customdata[1]:+.2f} vol pts"
                    "<br>inside band fraction=%{customdata[2]:.0%}"
                    "<br>bin observations=%{customdata[3]:.0f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Bar(
                x=[row["x"] for row in side_rows],
                y=[row["residual"] for row in side_rows],
                name=residual_name,
                marker_color=color,
                opacity=0.78,
                customdata=np.asarray(
                    [[row["observations"]] for row in side_rows], dtype=float
                ),
                hovertemplate=(
                    "log(K/F)=%{x:.3f}<br>residual=%{y:+.2f} vol pts"
                    "<br>bin observations=%{customdata[0]:.0f}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )

    curve_rows = []
    for row in curve:
        x = safe_float(row.get("log_moneyness"))
        fitted = safe_float(row.get("fitted_iv_vol_points"))
        if np.isfinite(x) and np.isfinite(fitted):
            curve_rows.append((x, fitted))
    if not curve_rows:
        return None
    curve_rows.sort(key=lambda row: row[0])
    figure.add_trace(
        go.Scatter(
            x=[row[0] for row in curve_rows],
            y=[row[1] for row in curve_rows],
            mode="lines",
            name="Stored fitted curve",
            line={"color": "#273444", "width": 2.5},
            hovertemplate="log(K/F)=%{x:.3f}<br>fitted=%{y:.2f} vol pts<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_hline(y=0.0, line_color="#273444", line_width=1, row=2, col=1)
    figure.update_yaxes(title_text="IV (vol points)", row=1, col=1)
    figure.update_yaxes(title_text="Residual (vol points)", zeroline=True, row=2, col=1)
    figure.update_xaxes(title_text="Log-moneyness log(K/F)", row=2, col=1)
    figure.update_layout(
        title=f"Listed-smile calibration and residual diagnostic · {_smile_label(smile)}",
        height=700,
        barmode="group",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
    )
    return figure


def render_surface_fit_diagnostics(diagnostics: Any) -> None:
    st.markdown("#### Listed-smile fit diagnostics")
    if not isinstance(diagnostics, dict):
        st.error(
            "Public listed-smile fit diagnostics are unavailable; calibration quality is "
            "NOT_EVALUATED."
        )
        return
    smiles = diagnostics.get("smiles")
    smiles = [row for row in smiles if isinstance(row, dict)] if isinstance(smiles, list) else []
    table = surface_fit_diagnostic_rows(diagnostics)
    if not smiles or table.empty:
        st.error(
            "No valid public listed-smile diagnostics are available; calibration quality is "
            "NOT_EVALUATED."
        )
        return

    st.info(
        "These are binned aggregates and an in-sample calibration view. Approximate LOO RMSE "
        "is a local stability diagnostic, not external validation. Composite data quality "
        "combines fit, quote-band, coverage and shape information; it is not pure fit quality. "
        "The stored parameterization is not an arbitrage-free SVI/SABR calibration; these "
        "diagnostics are not forecast validation."
    )
    st.caption(
        f"As of {diagnostics.get('as_of', 'NOT_EVALUATED')} · scope "
        f"{diagnostics.get('scope', 'NOT_EVALUATED')} · method "
        f"{diagnostics.get('method', 'NOT_EVALUATED')}. "
        f"{diagnostics.get('interpretation', '')} "
        f"Parameterization boundary: {diagnostics.get('parameterization_boundary', 'NOT_EVALUATED')} "
        f"Data boundary: {diagnostics.get('data_boundary', 'NOT_EVALUATED')}"
    )
    st.markdown("##### Complete listed-smile comparison — all stored smiles")
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption(
        "All stored listed smiles are shown before selection so the detailed chart cannot "
        "silently cherry-pick the best fit."
    )

    labels = [_smile_label(smile) for smile in smiles]
    selected_label = st.selectbox(
        "Listed smile fit diagnostic",
        labels,
        key="listed_smile_fit_diagnostic",
    )
    selected = smiles[labels.index(selected_label)]
    inside = safe_float(selected.get("fit_inside_iv_band_fraction"))
    f1, f2, f3, f4, f5, f6 = st.columns(6)
    f1.metric(
        "Fit observations / strikes",
        f"{safe_int(selected.get('n_observations'))} / {safe_int(selected.get('n_strikes'))}",
    )
    f2.metric(
        "Weighted fit RMSE",
        f"{safe_float(selected.get('weighted_rmse_vol_points')):.2f} vol pts",
    )
    f3.metric(
        "Approx. LOO RMSE",
        f"{safe_float(selected.get('approximate_loo_rmse_vol_points')):.2f} vol pts",
    )
    f4.metric(
        "Fit inside IV band",
        f"{inside:.0%}" if np.isfinite(inside) else "NOT_EVALUATED",
    )
    f5.metric(
        "Composite data quality",
        f"{safe_float(selected.get('composite_data_quality_score')):.2f} / 1",
    )
    monotonicity = safe_int(selected.get("listed_quote_monotonicity_violations"))
    convexity = safe_int(selected.get("listed_quote_convexity_violations"))
    f6.metric(
        "Listed-shape violations",
        f"{monotonicity} mono / {convexity} convex",
    )
    figure = listed_smile_fit_figure(selected)
    if figure is None:
        st.error(
            "The selected public smile lacks valid binned observations or a fit curve; "
            "fit visualization is NOT_EVALUATED."
        )
        return
    st.plotly_chart(figure, use_container_width=True)
    st.caption(
        "Observed PUT/CALL markers are binned IV aggregates; the line is the stored in-sample "
        "fit. Residual bars are observed minus fitted IV in vol points. This is calibration "
        "diagnostics only—not an arbitrage-free SVI/SABR surface and not forecast validation."
    )


def render_current_surface_monitor(monitor: dict[str, Any]) -> None:
    st.subheader("Current Surface Monitor")
    if not monitor:
        st.error(
            "The public current-surface artifact is unavailable. Surface state is NOT_EVALUATED."
        )
        return
    st.info(
        str(
            monitor.get(
                "interpretation",
                "Historical z-scores and percentiles describe the surface; they do not "
                "select trade candidates.",
            )
        )
    )
    frame = current_surface_rows(monitor)
    if frame.empty:
        st.error("No valid public surface nodes are available; the monitor fails closed.")
        return
    unusual = int(frame["state"].eq("Unusual Surface State").sum())
    linked = int(frame["candidate card"].eq("Yes").sum())
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Surface as of", str(monitor.get("as_of", "NOT_EVALUATED")))
    s2.metric("Surface nodes", len(frame[["market", "tenor"]].drop_duplicates()))
    s3.metric("Surface measures", len(frame))
    s4.metric("Unusual states", unusual)
    s5.metric("Candidate-linked measures", linked)
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.caption(
        "`candidate card = Yes` means that the measurement enters a persisted feature-model "
        "candidate. `used as selector` remains No: the historical z-score is display context, "
        "not the opportunity rule."
    )
    render_surface_fit_diagnostics(monitor.get("fit_diagnostics"))


def _bounded_score(value: Any) -> float:
    """Return a valid public 0-100 score without turning missing evidence into zero."""
    score = safe_float(value)
    return score if np.isfinite(score) and 0.0 <= score <= 100.0 else float("nan")


def _percent_value(value: Any) -> float:
    """Normalize persisted shares/rates for display while accepting 0-1 or 0-100 schemas."""
    number = safe_float(value)
    if not np.isfinite(number):
        return float("nan")
    return 100.0 * number if abs(number) <= 1.0 else number


def classic_trade_ranking_rows(candidates: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        market = candidate.get("market")
        market = market if isinstance(market, dict) else {}
        trade = candidate.get("trade")
        trade = trade if isinstance(trade, dict) else {}
        forecast = candidate.get("forecast_after_cost")
        forecast = forecast if isinstance(forecast, dict) else {}
        ranking = candidate.get("ranking")
        ranking = ranking if isinstance(ranking, dict) else {}
        feature = ranking.get("feature_importance")
        feature = feature if isinstance(feature, dict) else {}
        risk_reward = ranking.get("risk_reward")
        risk_reward = risk_reward if isinstance(risk_reward, dict) else {}
        rank = safe_int(ranking.get("rank"), default=0)
        universe = safe_int(ranking.get("universe_size"), default=0)
        candidate_id = str(candidate.get("candidate_id", "NOT_EVALUATED"))
        display_name = str(trade.get("display_name", "NOT_EVALUATED"))
        side = str(trade.get("side", "NOT_EVALUATED"))
        rows.append(
            {
                "rank": rank if rank > 0 else math.nan,
                "universe": universe if universe > 0 else math.nan,
                "candidate": candidate_id,
                "ranked trade": (
                    f"#{rank} {candidate_id}" if rank > 0 else candidate_id
                ),
                "trade": f"{side} {display_name}",
                "market": (
                    f"{market.get('asset', 'NOT_EVALUATED')} "
                    f"{market.get('tenor_bucket', 'NOT_EVALUATED')}"
                ),
                "asset": str(market.get("asset", "NOT_EVALUATED")),
                "family": display_name,
                "horizon": f"{safe_int(market.get('horizon_sessions'))} sessions",
                "overall score": _bounded_score(ranking.get("overall_score")),
                "feature score": _bounded_score(
                    ranking.get("feature_importance_score")
                ),
                "risk / reward score": _bounded_score(
                    ranking.get("risk_reward_score", risk_reward.get("point_score"))
                ),
                "reward / risk ratio": safe_float(
                    risk_reward.get("reward_to_risk_ratio")
                ),
                "positive outcomes (%)": _percent_value(
                    risk_reward.get("positive_outcome_rate")
                ),
                "feature evidence": str(
                    feature.get("evidence_badge", "NOT_EVALUATED")
                ),
                "decision": candidate.get("decision_status", "NO_TRADE"),
                "first failed gate": candidate.get(
                    "first_failed_gate", "INVALID_OR_INCOMPLETE_ARTIFACT"
                ),
                "net edge": format_trade_idea_value(
                    forecast.get("net_edge"), forecast.get("unit"), signed=True
                ),
                "evidence": candidate.get("evidence_status", "NOT_EVALUATED"),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["rank", "candidate"], ascending=[True, True], na_position="last", kind="stable"
    )


def classic_trade_queue(candidates: list[dict[str, Any]]) -> pd.DataFrame:
    """Return the human-facing ranked queue without private plotting helper columns."""
    frame = classic_trade_ranking_rows(candidates)
    columns = [
        "rank",
        "candidate",
        "trade",
        "market",
        "overall score",
        "feature score",
        "risk / reward score",
        "reward / risk ratio",
        "positive outcomes (%)",
        "feature evidence",
        "decision",
        "first failed gate",
    ]
    return frame[columns] if not frame.empty else pd.DataFrame(columns=columns)


def classic_trade_score_scatter(frame: pd.DataFrame) -> Any | None:
    required = {
        "risk / reward score",
        "feature score",
        "overall score",
        "rank",
        "ranked trade",
        "family",
        "asset",
    }
    if frame.empty or not required.issubset(frame.columns):
        return None
    plot = frame.dropna(
        subset=["risk / reward score", "feature score", "overall score", "rank"]
    ).copy()
    if plot.empty:
        return None
    plot["top rank"] = np.where(
        plot["rank"].le(5), "#" + plot["rank"].astype(int).astype(str), ""
    )
    figure = px.scatter(
        plot,
        x="risk / reward score",
        y="feature score",
        color="family",
        symbol="asset",
        text="top rank",
        hover_name="ranked trade",
        hover_data={
            "overall score": ":.1f",
            "risk / reward score": ":.1f",
            "feature score": ":.1f",
            "family": True,
            "asset": True,
            "top rank": False,
        },
        title="Current trade map — model-independent economics versus feature activation",
        labels={
            "risk / reward score": "Model-independent risk / reward score",
            "feature score": "Feature-importance activation score",
        },
    )
    figure.add_vline(x=50.0, line_dash="dash", line_color="#657786")
    figure.add_hline(y=50.0, line_dash="dash", line_color="#657786")
    figure.update_xaxes(range=[0.0, 100.0])
    figure.update_yaxes(range=[0.0, 100.0])
    figure.update_traces(marker={"size": 12, "line": {"width": 0.6, "color": "white"}})
    figure.update_layout(height=590, legend_title_text="Classic trade family")
    return figure


def classic_trade_subscore_bars(frame: pd.DataFrame) -> Any | None:
    required = {"ranked trade", "rank", "feature score", "risk / reward score"}
    if frame.empty or not required.issubset(frame.columns):
        return None
    plot = frame.dropna(subset=["rank", "feature score", "risk / reward score"]).copy()
    if plot.empty:
        return None
    plot = plot.sort_values(["rank", "candidate"], kind="stable")
    order = plot["ranked trade"].tolist()[::-1]
    long = plot.melt(
        id_vars=["ranked trade", "rank", "overall score"],
        value_vars=["feature score", "risk / reward score"],
        var_name="subscore",
        value_name="score",
    )
    long["subscore"] = long["subscore"].map(
        {
            "feature score": "Feature importance",
            "risk / reward score": "Model-independent risk / reward",
        }
    )
    figure = px.bar(
        long,
        x="score",
        y="ranked trade",
        color="subscore",
        orientation="h",
        barmode="group",
        category_orders={"ranked trade": order},
        hover_data={"overall score": ":.1f", "rank": True},
        color_discrete_map={
            "Feature importance": "#277da1",
            "Model-independent risk / reward": "#f8961e",
        },
        title="Two-score comparison for the complete current universe",
        labels={"score": "Score (0-100)", "ranked trade": "Trade", "subscore": "Subscore"},
    )
    figure.update_xaxes(range=[0.0, 100.0])
    figure.update_layout(
        height=max(560, 31 * len(plot)),
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
    )
    return figure


def render_classic_trade_ranking(candidates: list[dict[str, Any]]) -> None:
    ranking = classic_trade_ranking_rows(candidates)
    st.markdown("#### Ranked classic-trade universe")
    st.caption(
        "Overall rank balances two separate lenses: current feature-importance activation "
        "and model-independent, cost-aware historical structure economics. Ranking is a "
        "review order only; it never overrides a failed trade gate."
    )
    st.dataframe(classic_trade_queue(candidates), use_container_width=True, hide_index=True)

    scatter = classic_trade_score_scatter(ranking)
    st.markdown("#### Feature versus risk/reward map")
    if scatter is None:
        st.warning("Valid persisted 0-100 ranking scores are unavailable; score map not rendered.")
    else:
        st.plotly_chart(scatter, use_container_width=True)
        st.caption(
            "Dashed 50-lines are visual orientation guides, not decision thresholds or gates. "
            "Top-five points carry their stored rank; hover any point for both exact subscores."
        )

    bars = classic_trade_subscore_bars(ranking)
    st.markdown("#### Ranked subscore comparison")
    if bars is None:
        st.warning("Valid persisted subscores are unavailable; comparison bars not rendered.")
    else:
        st.plotly_chart(bars, use_container_width=True)


def render_classic_trade_idea_card(candidate: dict[str, Any]) -> None:
    market = candidate.get("market")
    market = market if isinstance(market, dict) else {}
    trade = candidate.get("trade")
    trade = trade if isinstance(trade, dict) else {}
    surface = candidate.get("current_surface")
    surface = surface if isinstance(surface, dict) else {}
    forecast = candidate.get("forecast_after_cost")
    forecast = forecast if isinstance(forecast, dict) else {}
    why = candidate.get("why_model_thinks")
    why = why if isinstance(why, dict) else {}
    freshness = candidate.get("freshness")
    freshness = freshness if isinstance(freshness, dict) else {}
    ranking = candidate.get("ranking")
    ranking = ranking if isinstance(ranking, dict) else {}
    feature_ranking = ranking.get("feature_importance")
    feature_ranking = feature_ranking if isinstance(feature_ranking, dict) else {}
    risk_reward = ranking.get("risk_reward")
    risk_reward = risk_reward if isinstance(risk_reward, dict) else {}
    status = str(candidate.get("decision_status", "NO_TRADE"))
    message = str(candidate.get("decision_message", "NO_TRADE — incomplete artifact"))

    st.markdown(
        f"### {candidate.get('candidate_id', 'INVALID CANDIDATE')} · {trade.get('display_name', 'NOT_EVALUATED')}"
    )
    if status == "REVIEW_CANDIDATE":
        st.success(message)
    else:
        st.error(message)
    st.markdown(
        f"**Trade:** `{trade.get('side', 'NOT_EVALUATED')}` "
        f"{trade.get('display_name', 'NOT_EVALUATED')} · "
        f"{market.get('asset', 'NOT_EVALUATED')} "
        f"{market.get('tenor_bucket', 'NOT_EVALUATED')} · "
        f"{safe_int(market.get('horizon_sessions'))} sessions  \n"
        f"**Trader question:** {trade.get('trader_question', 'NOT_EVALUATED')}"
    )
    st.warning(
        f"First failed gate: `{candidate.get('first_failed_gate', 'NOT_EVALUATED')}`. "
        f"Practical next action: {candidate.get('next_action', 'NOT_EVALUATED')}"
    )
    st.caption(
        f"As of {candidate.get('as_of', 'NOT_EVALUATED')} · evidence "
        f"{candidate.get('evidence_status', 'NOT_EVALUATED')} · freshness "
        f"{freshness.get('status', 'NOT_EVALUATED')} "
        f"({freshness.get('business_day_lag', 'NOT_EVALUATED')} business-day lag)."
    )

    st.markdown("#### Rank and two-score decomposition")
    rank = safe_int(ranking.get("rank"), default=0)
    universe = safe_int(ranking.get("universe_size"), default=0)
    overall_score = _bounded_score(ranking.get("overall_score"))
    feature_score = _bounded_score(ranking.get("feature_importance_score"))
    risk_reward_score = _bounded_score(
        ranking.get("risk_reward_score", risk_reward.get("point_score"))
    )
    r1, r2, r3, r4 = st.columns(4)
    r1.metric(
        "Current rank",
        f"#{rank} / {universe}" if rank > 0 and universe > 0 else "NOT_EVALUATED",
    )
    r2.metric(
        "Overall ranking score",
        f"{overall_score:.1f} / 100" if np.isfinite(overall_score) else "NOT_EVALUATED",
    )
    r3.metric(
        "Feature-importance score",
        f"{feature_score:.1f} / 100" if np.isfinite(feature_score) else "NOT_EVALUATED",
    )
    r4.metric(
        "Risk / reward score",
        f"{risk_reward_score:.1f} / 100"
        if np.isfinite(risk_reward_score)
        else "NOT_EVALUATED",
    )

    feature_detail = pd.DataFrame(
        [
            {
                "activation percentile": _percent_value(
                    feature_ranking.get("activation_percentile")
                ),
                "feature agreement (%)": _percent_value(
                    feature_ranking.get("feature_agreement")
                ),
                "supporting share (%)": _percent_value(
                    feature_ranking.get(
                        "supporting_share",
                        feature_ranking.get("supporting_importance_share"),
                    )
                ),
                "opposing share (%)": _percent_value(
                    feature_ranking.get(
                        "opposing_share",
                        feature_ranking.get("opposing_importance_share"),
                    )
                ),
                "surface share (%)": _percent_value(
                    feature_ranking.get(
                        "surface_share", feature_ranking.get("surface_importance_share")
                    )
                ),
                "context share (%)": _percent_value(
                    feature_ranking.get(
                        "context_share", feature_ranking.get("context_importance_share")
                    )
                ),
                "evidence badge": feature_ranking.get(
                    "evidence_badge", "NOT_EVALUATED"
                ),
            }
        ]
    )
    st.dataframe(feature_detail, use_container_width=True, hide_index=True)

    score_interval = risk_reward.get("score_interval")
    score_interval = score_interval if isinstance(score_interval, dict) else {}
    interval_low = _bounded_score(score_interval.get("low"))
    interval_high = _bounded_score(score_interval.get("high"))
    reward_ratio = safe_float(risk_reward.get("reward_to_risk_ratio"))
    positive_rate = _percent_value(risk_reward.get("positive_outcome_rate"))
    observations = safe_int(risk_reward.get("observations"), default=0)
    interval_text = (
        f"{interval_low:.1f}-{interval_high:.1f}"
        if np.isfinite(interval_low) and np.isfinite(interval_high)
        else "NOT_EVALUATED"
    )
    st.caption(f"Model-independent structure-history score interval: {interval_text}.")
    risk_rows = [
        {
            "observations": observations if observations > 0 else "NOT_EVALUATED",
            "reward / risk ratio": (
                f"{reward_ratio:.2f}" if np.isfinite(reward_ratio) else "NOT_EVALUATED"
            ),
            "positive outcomes": (
                f"{positive_rate:.1f}%" if np.isfinite(positive_rate) else "NOT_EVALUATED"
            ),
            "mean": format_trade_idea_value(
                risk_reward.get("mean", risk_reward.get("mean_net_markout")),
                "per gross vega",
                signed=True,
            ),
            "p10": format_trade_idea_value(
                risk_reward.get("p10", risk_reward.get("p10_net_markout")),
                "per gross vega",
                signed=True,
            ),
            "median": format_trade_idea_value(
                risk_reward.get("median", risk_reward.get("median_net_markout")),
                "per gross vega",
                signed=True,
            ),
            "p90": format_trade_idea_value(
                risk_reward.get("p90", risk_reward.get("p90_net_markout")),
                "per gross vega",
                signed=True,
            ),
        }
    ]
    st.dataframe(pd.DataFrame(risk_rows), use_container_width=True, hide_index=True)
    st.caption(
        "The package side was fixed by the current feature model before these outcomes "
        "were summarized. No forecast or feature value enters this historical score."
    )

    st.markdown("#### Current surface and cost-adjusted forecast")
    unit = forecast.get("unit", "")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Current surface measure",
        format_trade_idea_value(surface.get("observed_value"), surface.get("unit")),
    )
    c2.metric(
        "Gross forecast",
        format_trade_idea_value(forecast.get("gross_forecast"), unit, signed=True),
    )
    c3.metric(
        "Estimated cost",
        format_trade_idea_value(forecast.get("estimated_cost"), unit),
    )
    c4.metric(
        "Net edge",
        format_trade_idea_value(forecast.get("net_edge"), unit, signed=True),
    )
    probability = safe_float(forecast.get("directional_probability"))
    c5.metric(
        "Trade-direction estimate",
        f"{probability:.0%}" if np.isfinite(probability) else "NOT_EVALUATED",
    )
    interval = forecast.get("net_interval")
    interval = interval if isinstance(interval, dict) else {}
    st.markdown(
        "**Net empirical interval:** "
        f"{format_trade_idea_value(interval.get('low'), unit, signed=True)} to "
        f"{format_trade_idea_value(interval.get('high'), unit, signed=True)} · "
        "**Surface-only forecast:** "
        f"{format_trade_idea_value(forecast.get('surface_only_forecast'), unit, signed=True)} · "
        "**Non-surface model uplift:** "
        f"{format_trade_idea_value(forecast.get('model_uplift'), unit, signed=True)}"
    )
    st.caption(str(forecast.get("probability_interpretation", "Not probability of profit.")))
    st.info(
        f"Surface read: {surface.get('metric', 'NOT_EVALUATED')} is "
        f"{surface.get('state_label', 'NOT_EVALUATED')}. This state is an input, not a "
        "standalone z-score trade trigger."
    )

    st.markdown("#### Why the model leans this way")
    effects = why.get("local_effects")
    effects = effects if isinstance(effects, list) else []
    effect_rows = []
    for effect in effects:
        if not isinstance(effect, dict):
            continue
        observed = effect.get("observed_state", "NOT_EVALUATED")
        observed_number = safe_float(observed)
        effect_rows.append(
            {
                "market input": effect.get("market_input", "NOT_EVALUATED"),
                "observed state": (
                    f"{observed_number:.4g}" if np.isfinite(observed_number) else str(observed)
                ),
                "effect on forecast": format_trade_idea_value(
                    effect.get("forecast_effect"), unit, signed=True
                ),
                "role": effect.get("role", "NOT_EVALUATED"),
                "evidence": effect.get("evidence_status", "NOT_EVALUATED"),
            }
        )
    if effect_rows:
        numeric_effects = []
        for effect in effects:
            if not isinstance(effect, dict):
                continue
            value = safe_float(effect.get("forecast_effect"))
            if not np.isfinite(value):
                continue
            numeric_effects.append(
                {
                    "market input": effect.get("market_input", "NOT_EVALUATED"),
                    "forecast effect": value,
                    "role": effect.get("role", "NOT_EVALUATED"),
                }
            )
        if numeric_effects:
            contribution_frame = pd.DataFrame(numeric_effects).sort_values(
                "forecast effect", ascending=True, kind="stable"
            )
            contribution_figure = px.bar(
                contribution_frame,
                x="forecast effect",
                y="market input",
                color="role",
                orientation="h",
                color_discrete_map={
                    "SUPPORTS": "#2a9d8f",
                    "OPPOSES": "#e76f51",
                    "CONTEXT_ONLY": "#8d99ae",
                },
                title="Local feature contributions — support versus opposition",
                labels={
                    "forecast effect": f"Effect on forecast ({unit})",
                    "market input": "Market input",
                },
            )
            contribution_figure.add_vline(x=0.0, line_color="#273444", line_width=1)
            contribution_figure.update_layout(
                height=max(360, 48 * len(contribution_frame)),
                legend_title_text="Role",
            )
            st.plotly_chart(contribution_figure, use_container_width=True)
            st.caption(
                "Positive bars support the displayed trade direction; negative bars oppose it. "
                "These exact local effects drive the feature-importance subscore, while the "
                "evidence badge states how strongly that attribution is validated."
            )
        st.dataframe(pd.DataFrame(effect_rows), use_container_width=True, hide_index=True)
    else:
        st.error("No public local feature effects are available; explanation is incomplete.")
    interaction = why.get("predeclared_interaction")
    interaction = interaction if isinstance(interaction, dict) else {}
    st.markdown(
        f"**Separate interaction diagnostic:** {interaction.get('label', 'NOT_EVALUATED')} · "
        "local product-term effect "
        f"{format_trade_idea_value(interaction.get('diagnostic_local_effect'), unit, signed=True)} · "
        f"`{interaction.get('evidence_status', 'NOT_EVALUATED')}`. "
        f"{interaction.get('interpretation', 'NOT_EVALUATED')}"
    )
    reconciliation = why.get("reconciliation")
    reconciliation = reconciliation if isinstance(reconciliation, dict) else {}
    st.caption(
        "Prediction reconciliation: local effects "
        f"{format_trade_idea_value(reconciliation.get('displayed_local_effect_sum'), unit, signed=True)} "
        "+ base/unshown remainder "
        f"{format_trade_idea_value(reconciliation.get('base_and_unshown_remainder'), unit, signed=True)} "
        "= gross forecast "
        f"{format_trade_idea_value(reconciliation.get('gross_forecast'), unit, signed=True)}."
    )

    st.markdown("#### Classical legs — role-only investigation map")
    legs = trade.get("classic_legs")
    legs = legs if isinstance(legs, list) else []
    leg_rows = [
        {
            "action": leg.get("action", "NOT_EVALUATED"),
            "expiry role": str(leg.get("expiry_role", "NOT_EVALUATED")).title(),
            "tenor": leg.get("tenor_bucket", "NOT_EVALUATED"),
            "option role": leg.get("option_role", "NOT_EVALUATED"),
        }
        for leg in legs
        if isinstance(leg, dict)
    ]
    if leg_rows:
        st.dataframe(pd.DataFrame(leg_rows), use_container_width=True, hide_index=True)
    st.caption(str(trade.get("leg_boundary", "Role-only; no executable contracts stored.")))

    st.markdown("#### Full model versus surface-only validation")
    validation = candidate.get("model_validation")
    validation = validation if isinstance(validation, dict) else {}
    validation_unit = validation.get("unit", "")
    validation_rows = []
    for period in ("development", "holdout"):
        row = validation.get(period)
        row = row if isinstance(row, dict) else {}
        validation_rows.append(
            {
                "period": period.title(),
                "full-model edge": format_trade_idea_value(
                    row.get("full_model_edge"), validation_unit, signed=True
                ),
                "surface-only edge": format_trade_idea_value(
                    row.get("surface_only_edge"), validation_unit, signed=True
                ),
                "uplift": format_trade_idea_value(row.get("uplift"), validation_unit, signed=True),
                "status": row.get("status", "NOT_EVALUATED"),
            }
        )
    st.dataframe(pd.DataFrame(validation_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Sequential review gates")
    gates = candidate.get("gates")
    gates = gates if isinstance(gates, list) else []
    gate_rows = [
        {
            "Gate": str(gate.get("gate", "NOT_EVALUATED")).replace("_", " ").title(),
            "Status": gate.get("status", "NOT_EVALUATED"),
            "Evidence": gate.get("evidence", "NOT_EVALUATED"),
        }
        for gate in gates
        if isinstance(gate, dict)
    ]
    if gate_rows:
        st.dataframe(pd.DataFrame(gate_rows), use_container_width=True, hide_index=True)


def render_classic_trade_ideas(payload: dict[str, Any]) -> None:
    st.subheader("Classic Trade Idea Generator")
    candidates = payload.get("candidates")
    candidates = (
        [row for row in candidates if isinstance(row, dict)] if isinstance(candidates, list) else []
    )
    if not candidates:
        st.error(
            "The public classic-trade candidate artifact is unavailable. The generator "
            "fails closed to NO_TRADE."
        )
        return
    target = payload.get("forecast_target")
    target = target if isinstance(target, dict) else {}
    st.info(
        "These candidates come from cost-adjusted feature-model forecasts. The target is the "
        "delayed-entry change in each classic package's quoted surface quantity, not strategy "
        "P&L. Historical surface z-scores remain descriptive context only; classical legs come "
        "from predefined templates. Contextual features must beat the surface-only model OOS. "
        f"Stored target kind: `{target.get('kind', 'NOT_EVALUATED')}`."
    )
    review_count = sum(row.get("decision_status") == "REVIEW_CANDIDATE" for row in candidates)
    no_trade_count = len(candidates) - review_count
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Classic ideas as of", str(payload.get("as_of", "NOT_EVALUATED")))
    t2.metric("Classic candidate cards", len(candidates))
    t3.metric("Classic review candidates", review_count)
    t4.metric("Classic NO_TRADE", no_trade_count)
    render_classic_trade_ranking(candidates)

    labels = [
        (
            f"#{safe_int((row.get('ranking') if isinstance(row.get('ranking'), dict) else {}).get('rank'))} · "
            f"{row.get('candidate_id', 'INVALID')} · "
            f"{(row.get('trade') if isinstance(row.get('trade'), dict) else {}).get('display_name', 'NOT_EVALUATED')} · "
            f"{row.get('decision_status', 'NO_TRADE')}"
        )
        for row in candidates
    ]
    selected = st.selectbox("Classic trade candidate", labels, key="classic_trade_candidate")
    render_classic_trade_idea_card(candidates[labels.index(selected)])


def render_current_card(card: dict[str, Any]) -> None:
    status = effective_card_status(card)
    forecast = card.get("forecast_evidence")
    forecast = forecast if isinstance(forecast, dict) else {}
    feature = card.get("feature_evidence")
    feature = feature if isinstance(feature, dict) else {}
    target = forecast.get("display_name", forecast.get("target", "NOT_EVALUATED"))

    st.markdown(f"### {card.get('card_id', 'INVALID CARD')} · {target}")
    if status == "REVIEW_CANDIDATE":
        st.success("REVIEW_CANDIDATE — eligible for human review; never an order.")
    else:
        st.error(f"NO_TRADE — first failed gate: {first_failed_gate(card)}")
    st.caption(
        f"Lens: `{card.get('lens_origin', 'NOT_EVALUATED')}` · as of "
        f"`{card.get('analysis_date', 'NOT_EVALUATED')}` · expected "
        f"`{card.get('expected_latest_session', 'NOT_EVALUATED')}` · staleness at "
        f"assessment `{card.get('staleness_business_days_at_assessment', 'NOT_EVALUATED')}` "
        "business sessions"
    )

    selection = card.get("selection_evidence")
    selection = selection if isinstance(selection, dict) else {}
    ranking_inputs = selection.get("ranking_inputs")
    ranking_inputs = ranking_inputs if isinstance(ranking_inputs, dict) else {}
    st.markdown("#### Signal lineage")
    st.info(
        f"This candidate entered through `{selection.get('origin', 'NOT_EVALUATED')}` "
        f"at stored rank {selection.get('selection_rank', 'NOT_EVALUATED')}. "
        "The weekly RV z-score and the historical execution drill were not used to "
        "select, rank or confirm it."
    )
    lineage_rows = pd.DataFrame(
        [
            {"field": "Forecast ID", "stored value": card.get("forecast_id", "NOT_EVALUATED")},
            {
                "field": "Selection rule",
                "stored value": selection.get("selection_rule", "NOT_EVALUATED"),
            },
            {
                "field": "Natural benchmark pass",
                "stored value": ranking_inputs.get("natural_benchmark_pass", "NOT_EVALUATED"),
            },
            {
                "field": "Provisional driver eligible",
                "stored value": ranking_inputs.get("live_driver_eligible", "NOT_EVALUATED"),
            },
            {
                "field": "Current trigger",
                "stored value": ranking_inputs.get("current_trigger", "NOT_EVALUATED"),
            },
            {
                "field": "Weekly RV z-score used",
                "stored value": selection.get("weekly_rv_zscore_used_for_selection", False),
            },
        ]
    )
    st.dataframe(lineage_rows, use_container_width=True, hide_index=True)

    st.markdown("#### Forecast evidence")
    unit = forecast_target_unit(forecast)
    f1, f2, f3, f4, f5, f6 = st.columns(6)
    f1.metric(
        "Asset / tenor",
        f"{asset_label(forecast.get('asset'))} {safe_int(forecast.get('tenor_dte'))}D",
    )
    f2.metric("Horizon", f"{safe_int(forecast.get('horizon_sessions'))} sessions")
    f3.metric("Current level", format_target_value(forecast.get("current_value"), unit))
    f4.metric("Direction", str(forecast.get("forecast_direction", "NOT_EVALUATED")))
    f5.metric(
        "Expected change",
        format_target_value(forecast.get("expected_change"), unit, change=True),
    )
    probability = safe_float(forecast.get("directional_probability"))
    f6.metric(
        "Directional probability",
        f"{probability:.0%}" if np.isfinite(probability) else "NOT_EVALUATED",
    )
    st.markdown(
        "**Empirical 80% forecast interval for the target change:** "
        f"{format_target_value(forecast.get('interval_low'), unit, change=True)} to "
        f"{format_target_value(forecast.get('interval_high'), unit, change=True)}"
    )
    st.caption(str(forecast.get("probability_interpretation", "Target probability only.")))
    st.markdown(
        f"**Natural benchmark:** {benchmark_label(forecast.get('natural_benchmark'))} · "
        f"**Sensitivity status:** {forecast.get('natural_benchmark_sensitivity', 'NOT_EVALUATED')} · "
        f"**Forecast status:** {forecast_status_label(forecast.get('forecast_status'))}"
    )

    rationale_left, rationale_right = st.columns(2)
    with rationale_left:
        st.markdown("#### Economic question and hypothesis")
        st.markdown(
            f"**Trader question**  \n{card.get('candidate_question', 'NOT_EVALUATED')}\n\n"
            f"**Market hypothesis**  \n{card.get('market_hypothesis', 'NOT_EVALUATED')}"
        )
    with rationale_right:
        st.markdown("#### Listed expression to investigate")
        st.write(card.get("structure_hypothesis", "NOT_EVALUATED"))
        st.caption("This is a research hypothesis until all downstream gates pass.")

    st.markdown("#### Why this forecast: feature attribution and incremental evidence")
    attributions = feature.get("attributions")
    attributions = attributions if isinstance(attributions, list) else []
    if attributions:
        table = pd.DataFrame([row for row in attributions if isinstance(row, dict)])
        if {"feature", "feature_value"}.issubset(table):
            table["observed_state"] = [
                (
                    format_target_value(value, unit)
                    if name == "target_current_value"
                    else format_target_value(value, unit, change=True)
                    if "change_" in str(name)
                    else f"{safe_float(value):.2f}"
                )
                for name, value in zip(table["feature"], table["feature_value"], strict=False)
            ]
        if "attribution" in table:
            table["forecast_contribution"] = table["attribution"].map(
                lambda value: format_target_value(value, unit, change=True)
            )
        if "feature" in table:
            table["feature"] = table["feature"].map(feature_label)
        if "feature_group" in table:
            table["feature_group"] = table["feature_group"].str.replace("_", " ").str.title()
        if "incremental_evidence" in table:
            table["incremental_evidence"] = table["incremental_evidence"].map(
                lambda value: INCREMENTAL_EVIDENCE_LABELS.get(
                    str(value), str(value).replace("_", " ").title()
                )
            )
        if "causal_interpretation" in table:
            table["causal_interpretation"] = table["causal_interpretation"].map(
                {True: "Yes", False: "No"}
            )
        columns = [
            "feature",
            "feature_group",
            "observed_state",
            "feature_state_robust_z",
            "forecast_contribution",
            "incremental_evidence",
            "strong_holdout_interval",
            "causal_interpretation",
        ]
        st.dataframe(
            table[[column for column in columns if column in table]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("No valid attribution rows are stored.")
    st.caption(str(feature.get("interpretation", "Attribution evidence unavailable.")))

    reconciliation = feature.get("prediction_reconciliation")
    reconciliation = reconciliation if isinstance(reconciliation, dict) else {}
    if reconciliation:
        st.markdown(
            "**Forecast reconciliation:** displayed feature contributions "
            f"{format_target_value(reconciliation.get('displayed_feature_attribution_sum'), unit, change=True)} "
            "+ model base/unshown remainder "
            f"{format_target_value(reconciliation.get('base_and_unshown_feature_remainder'), unit, change=True)} "
            "= stored forecast "
            f"{format_target_value(reconciliation.get('reconstructed_expected_change'), unit, change=True)}."
        )
    st.caption(
        "SHAP explains this prediction; LOFO asks whether an input added later forecast "
        "value. Neither object is a standalone opportunity trigger."
    )

    st.markdown("#### Causality assessment")
    causality = card.get("causality_assessment")
    if isinstance(causality, dict):
        status = str(causality.get("status", "NOT_ESTABLISHED"))
        reason = str(causality.get("reason", "No causal evidence is stored."))
        st.markdown(f"**{status}** — {reason}")
    else:
        st.error("Causality assessment is missing; the card remains NO_TRADE.")

    st.markdown("#### Independent RV context")
    rv_context = card.get("independent_rv_context")
    if isinstance(rv_context, dict):
        status = str(rv_context.get("evaluation_status", "NOT_EVALUATED"))
        reason = str(rv_context.get("reason", "No independent RV assessment is stored."))
        st.markdown(f"**{status}** — {reason}")
    else:
        st.write("NOT_EVALUATED")

    st.markdown("#### Sequential candidate gates")
    gates = canonical_gates(card)
    if gates:
        gate_table = pd.DataFrame(gates)
        gate_table["gate"] = gate_table["gate"].map(
            lambda value: GATE_LABELS.get(str(value), str(value).replace("_", " ").title())
        )
        st.dataframe(gate_table, use_container_width=True, hide_index=True)
    else:
        st.error("No valid gate sequence is stored; this artifact fails closed to NO_TRADE.")

    st.markdown("#### Downstream evaluations")
    downstream_fields = (
        "listed_structure",
        "contract_conventions",
        "quotes_and_liquidity",
        "costs",
        "greeks",
        "scenarios",
        "limits",
    )
    downstream = pd.DataFrame(
        [
            {
                "field": field,
                "status": downstream_status(card, field),
                "detail": downstream_detail(card, field),
            }
            for field in downstream_fields
        ]
    )
    downstream["field"] = downstream["field"].str.replace("_", " ").str.title()
    st.dataframe(downstream, use_container_width=True, hide_index=True)

    st.markdown("#### Rejected alternatives")
    alternatives = card.get("rejected_alternatives")
    if isinstance(alternatives, list) and alternatives:
        st.dataframe(
            pd.DataFrame([row for row in alternatives if isinstance(row, dict)]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No alternative assessment is stored.")
    st.markdown(f"**Next action:** {card.get('next_action', 'NOT_EVALUATED')}")


def format_usd(value: Any) -> str:
    number = safe_float(value)
    if not np.isfinite(number):
        return "NOT_EVALUATED"
    return f"-${abs(number):,.2f}" if number < 0 else f"${number:,.2f}"


def worked_feature_label(value: Any) -> str:
    token = str(value)
    public_parts = token.split("_")
    if len(public_parts) == 3 and public_parts[1].endswith("D"):
        return (
            f"{public_parts[0].replace('HENRY', 'Henry').replace('HUB', 'Hub')} "
            f"{public_parts[1]} implied-volatility {public_parts[2].lower()}"
        )
    parts = token.split("_")
    if len(parts) == 3 and parts[1] == "butterfly":
        return f"{asset_label(parts[0])} {parts[2]}D implied-volatility butterfly"
    return feature_label(token)


def render_worked_case(worked_case: dict[str, Any]) -> None:
    st.subheader("Execution mechanics drill · RV-z-score selected · not ML-selected")
    if not worked_case:
        st.info("The historical worked-case artifact is " + PUBLIC_SNAPSHOT_UNAVAILABLE + ".")
        return

    chronology = worked_case.get("chronology")
    chronology = chronology if isinstance(chronology, dict) else {}
    selection = worked_case.get("selection")
    selection = selection if isinstance(selection, dict) else {}
    signal = worked_case.get("signal")
    signal = signal if isinstance(signal, dict) else {}
    structure = worked_case.get("structure")
    structure = structure if isinstance(structure, dict) else {}
    risk = worked_case.get("risk")
    risk = risk if isinstance(risk, dict) else {}
    realized = worked_case.get("realized_performance")
    realized = realized if isinstance(realized, dict) else {}

    lineage = worked_case.get("signal_lineage")
    lineage = lineage if isinstance(lineage, dict) else {}
    st.warning(
        "This case was selected by a historical RV residual z-score plus complete quote "
        "coverage. The daily ML model and feature importance did not select or confirm it. "
        "Its purpose is execution and risk mechanics only."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "field": "Case role",
                    "stored value": worked_case.get("case_role", "NOT_EVALUATED"),
                },
                {
                    "field": "Selection basis",
                    "stored value": lineage.get("selection_basis", "NOT_EVALUATED"),
                },
                {
                    "field": "Selected by daily ML",
                    "stored value": lineage.get("selected_by_daily_ml_forecast", "NOT_EVALUATED"),
                },
                {
                    "field": "Feature importance used",
                    "stored value": lineage.get(
                        "feature_importance_used_for_selection_or_confirmation", "NOT_EVALUATED"
                    ),
                },
                {"field": "Purpose", "stored value": lineage.get("purpose", "NOT_EVALUATED")},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "No fill, exit, realized return, backtest, expected return, or order is represented. "
        "Contract identifiers and row-level BBO prices, sizes and timestamps are withheld; "
        "the receiver view contains generic leg roles and derived aggregates only."
    )

    st.markdown("### 1. Chronology and information boundary")
    chronology_rows = [
        {
            "step": "Signal inputs available",
            "date / detail": str(chronology.get("signal_date", "NOT_EVALUATED")),
        },
        {
            "step": "Signal-date chain/reference date",
            "date / detail": str(chronology.get("signal_date_chain_reference", "NOT_EVALUATED")),
        },
        {
            "step": "Later quote-review date",
            "date / detail": str(chronology.get("quote_review_date", "NOT_EVALUATED")),
        },
        {
            "step": "Signal age at quote review",
            "date / detail": (
                f"{safe_int(chronology.get('signal_age_business_days'))} business sessions"
            ),
        },
    ]
    st.dataframe(pd.DataFrame(chronology_rows), use_container_width=True, hide_index=True)
    st.markdown(f"**Chronology rule:** {chronology.get('chronology_rule', 'NOT_EVALUATED')}")
    st.caption(
        f"Selection rule: {selection.get('rule', 'NOT_EVALUATED')} "
        f"{safe_int(selection.get('prior_candidates_rejected_for_coverage_or_chronology'))} "
        "earlier candidates were rejected for chronology or complete-quote coverage."
    )

    st.markdown("### 2. Signal and expression to investigate")
    score = safe_float(signal.get("event_score"))
    quality = safe_float(signal.get("quality_score"))
    hedge_beta = safe_float(structure.get("hedge_beta"))
    hedge_correlation = safe_float(structure.get("hedge_correlation"))
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Signal z-score", f"{score:.2f}" if np.isfinite(score) else "NOT_EVALUATED")
    s2.metric("Surface quality", f"{quality:.2f}" if np.isfinite(quality) else "NOT_EVALUATED")
    s3.metric(
        "Historical hedge beta",
        f"{hedge_beta:.3f}" if np.isfinite(hedge_beta) else "NOT_EVALUATED",
    )
    s4.metric(
        "Historical correlation",
        f"{hedge_correlation:.3f}" if np.isfinite(hedge_correlation) else "NOT_EVALUATED",
    )
    st.markdown(
        f"**Signal:** {worked_feature_label(signal.get('feature'))} | "
        f"{signal.get('direction', 'NOT_EVALUATED')} | event "
        f"{signal.get('event_date', 'NOT_EVALUATED')}"
    )
    st.write(str(signal.get("interpretation", "NOT_EVALUATED")))
    st.markdown(
        f"**Expression to review:** {structure.get('expression', 'NOT_EVALUATED')}. "
        f"Benchmark: {worked_feature_label(structure.get('benchmark_feature'))}."
    )
    st.caption(
        "Unit contract: the normal fly is F = 0.5 x (25-delta put IV + 25-delta "
        "call IV) - 0.5 x (ATM put IV + ATM call IV). The listed integer package "
        f"[+1, +1, -1, -1] represents "
        f"{safe_float(structure.get('listed_package_normal_butterfly_feature_units')):.0f} "
        "normal-fly units. Relative scenarios use "
        f"{structure.get('relative_fly_definition', 'R=F_target-beta*F_benchmark')}."
    )
    st.caption(
        f"Strikes use {structure.get('strike_selection_information_set', 'NOT_EVALUATED')}; "
        f"quantities use {structure.get('quantity_sizing_information_set', 'NOT_EVALUATED')}. "
        "The package is a hypothetical research expression, not an order."
    )

    listed_legs = structure.get("listed_legs")
    listed_legs = listed_legs if isinstance(listed_legs, list) else []
    st.markdown("#### Hypothetical listed legs")
    leg_rows = []
    for leg in listed_legs:
        if not isinstance(leg, dict):
            continue
        side = safe_int(leg.get("side"))
        leg_rows.append(
            {
                "role": str(leg.get("role", "NOT_EVALUATED")).title(),
                "tenor": leg.get("tenor_bucket", "NOT_EVALUATED"),
                "option role": str(leg.get("option_role", "NOT_EVALUATED"))
                .replace("_", " ")
                .title(),
                "side": "Buy" if side > 0 else "Sell" if side < 0 else "None",
                "contracts": abs(safe_int(leg.get("quantity"))),
                "execution coefficient": safe_float(leg.get("unit_coefficient")),
                "normal-fly feature weight": safe_float(leg.get("feature_definition_coefficient")),
                "quote audit": str(leg.get("quote_coverage_status", "NOT_EVALUATED")).replace(
                    "_", " "
                ),
            }
        )
    st.dataframe(pd.DataFrame(leg_rows), use_container_width=True, hide_index=True)
    st.caption(
        "The local calculation conservatively crossed archived touch prices and checked "
        "displayed size. Only its non-reconstructable aggregate cost is published; the check "
        "is neither a fill assumption nor simultaneous-package execution evidence."
    )

    st.markdown("### 3. Execution economics")
    costs = risk.get("costs")
    costs = costs if isinstance(costs, dict) else {}
    breakeven = risk.get("relative_fly_cost_breakeven")
    breakeven = breakeven if isinstance(breakeven, dict) else {}
    cross_cost = safe_float(costs.get("estimated_quote_cross_cost_usd"))
    fees = safe_float(costs.get("estimated_candidate_fees_usd"))
    total_cost = safe_float(costs.get("estimated_total_cost_usd"))
    break_even_vol = safe_float(breakeven.get("approximate_breakeven_relative_fly_vol_points"))
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Estimated quote crossing", format_usd(cross_cost))
    e2.metric("Estimated fees", format_usd(fees))
    e3.metric("Estimated total cost", format_usd(total_cost))
    e4.metric(
        "Cost breakeven",
        f"{break_even_vol:.2f} vol pts" if np.isfinite(break_even_vol) else "NOT_EVALUATED",
    )
    st.caption(str(breakeven.get("interpretation", "NOT_EVALUATED")))

    st.markdown("### 4. Greeks, hedges and static risk")
    net_greeks = risk.get("net_greeks")
    net_greeks = net_greeks if isinstance(net_greeks, dict) else {}
    gross_greeks = risk.get("gross_absolute_greeks")
    gross_greeks = gross_greeks if isinstance(gross_greeks, dict) else {}
    greek_order = ("delta", "gamma", "vega", "theta", "vanna", "volga")
    greek_rows = [
        {
            "Greek": name.title(),
            "net package exposure": f"{safe_float(net_greeks.get(name)):,.2f}",
            "gross absolute exposure": f"{safe_float(gross_greeks.get(name)):,.2f}",
        }
        for name in greek_order
    ]
    st.dataframe(pd.DataFrame(greek_rows), use_container_width=True, hide_index=True)
    st.caption(
        "Model Greeks are a local snapshot for the hypothetical package; they are not "
        "stable across spot, volatility and time."
    )

    hedge_diagnostics = risk.get("relative_fly_hedge_diagnostics")
    hedge_diagnostics = hedge_diagnostics if isinstance(hedge_diagnostics, dict) else {}
    historical_beta = safe_float(hedge_diagnostics.get("historical_target_on_benchmark_beta"))
    executed_beta = safe_float(hedge_diagnostics.get("executed_shape_beta"))
    beta_gap = safe_float(hedge_diagnostics.get("executed_shape_beta_minus_historical_beta"))
    st.markdown("#### Relative-fly hedge diagnostics")
    h1, h2, h3 = st.columns(3)
    h1.metric(
        "Historical regression beta",
        f"{historical_beta:.3f}" if np.isfinite(historical_beta) else "NOT_EVALUATED",
    )
    h2.metric(
        "Executed shape beta",
        f"{executed_beta:.3f}" if np.isfinite(executed_beta) else "NOT_EVALUATED",
    )
    h3.metric(
        "Integer-sizing beta gap",
        f"{beta_gap:+.3f}" if np.isfinite(beta_gap) else "NOT_EVALUATED",
    )
    st.caption(str(hedge_diagnostics.get("interpretation", "NOT_EVALUATED")))

    futures_hedges = risk.get("futures_hedges")
    futures_hedges = futures_hedges if isinstance(futures_hedges, list) else []
    hedge_rows = []
    for hedge in futures_hedges:
        if not isinstance(hedge, dict):
            continue
        hedge_rows.append(
            {
                "bucket": hedge.get("bucket", "NOT_EVALUATED"),
                "theoretical contracts": f"{safe_float(hedge.get('exact_contracts')):.3f}",
                "integer hedge": safe_int(hedge.get("contracts")),
                "residual delta (contracts)": (
                    f"{safe_float(hedge.get('residual_delta_contracts')):.3f}"
                ),
                "quote status": str(hedge.get("quote_status", "NOT_EVALUATED")).replace("_", " "),
            }
        )
    st.markdown("#### Futures hedge review")
    st.dataframe(pd.DataFrame(hedge_rows), use_container_width=True, hide_index=True)
    st.caption(
        "Each theoretical delta hedge rounds to zero whole futures contracts. The residual "
        "delta remains visible; no futures fill is assumed."
    )

    static_payoff = risk.get("static_expiry_payoff")
    static_payoff = static_payoff if isinstance(static_payoff, list) else []
    payoff_rows = []
    for payoff in static_payoff:
        if not isinstance(payoff, dict):
            continue
        payoff_rows.append(
            {
                "component": str(payoff.get("role", "NOT_EVALUATED")).title(),
                "tenor bucket": payoff.get("tenor_bucket", "NOT_EVALUATED"),
                "static max loss": format_usd(payoff.get("static_max_loss_usd")),
                "static max gain": format_usd(payoff.get("static_max_gain_usd")),
            }
        )
    st.markdown("#### Static expiry-component payoff")
    st.dataframe(pd.DataFrame(payoff_rows), use_container_width=True, hide_index=True)
    st.caption(
        "These are separate target- and benchmark-expiry component bounds with touch premium; "
        "they are not a combined path-dependent outcome."
    )

    scenarios = risk.get("scenario_value_changes")
    scenarios = scenarios if isinstance(scenarios, list) else []
    scenario_rows = []
    for scenario in scenarios:
        if not isinstance(scenario, dict):
            continue
        token = str(scenario.get("scenario", "NOT_EVALUATED"))
        scenario_rows.append(
            {
                "scenario": WORKED_SCENARIO_LABELS.get(token, token.replace("_", " ").title()),
                "spot shock (sigma)": scenario.get("spot_shock_sigma", "n/a"),
                "parallel vol shift (pts)": scenario.get("parallel_vol_shift_points", "n/a"),
                "days forward": scenario.get("days_forward", "n/a"),
                "target fly move (vol pts)": scenario.get("target_fly_move_vol_points", "n/a"),
                "benchmark fly move (vol pts)": scenario.get(
                    "benchmark_fly_move_vol_points", "n/a"
                ),
                "residual fly move (vol pts)": scenario.get("relative_fly_move_vol_points", "n/a"),
                "model change from mid": format_usd(
                    scenario.get("candidate_model_value_change_usd_from_mid")
                ),
                "after quote touch": format_usd(
                    scenario.get("candidate_value_change_usd_after_quote_touch")
                ),
                "after estimated costs": format_usd(
                    scenario.get("candidate_value_change_usd_after_estimated_costs")
                ),
            }
        )
    st.markdown("#### Static scenario repricing")
    st.dataframe(pd.DataFrame(scenario_rows), use_container_width=True, hide_index=True)
    st.caption(
        "Counterfactual repricing only. Scenario values are not probabilities, forecasts, "
        "future marks or realized returns."
    )

    st.markdown("### 5. Sequential gates and final decision")
    assessment = str(worked_case.get("assessment_status", "NO_TRADE"))
    raw_gates = worked_case.get("gate_assessment")
    raw_gates = raw_gates if isinstance(raw_gates, list) else []
    gate_rows = []
    for sequence, gate in enumerate(raw_gates, start=1):
        if not isinstance(gate, dict):
            continue
        gate_token = str(gate.get("gate", "NOT_EVALUATED"))
        status = str(gate.get("status", "NOT_EVALUATED"))
        gate_rows.append(
            {
                "sequence": sequence,
                "gate": WORKED_GATE_LABELS.get(gate_token, gate_token.replace("_", " ").title()),
                "status": status,
                "evidence": gate.get("evidence", "NOT_EVALUATED"),
                "decision effect": "Continue" if status == "PASS" else "STOP - NO_TRADE",
            }
        )
    if gate_rows and assessment == "REVIEW_CANDIDATE" and gate_rows[-1]["status"] == "PASS":
        gate_rows[-1]["decision effect"] = "Eligible for human review"
    st.dataframe(pd.DataFrame(gate_rows), use_container_width=True, hide_index=True)

    failed_gate = str(worked_case.get("first_failed_gate", "NOT_EVALUATED"))
    failed_label = (
        "None"
        if failed_gate == "NONE"
        else WORKED_GATE_LABELS.get(failed_gate, failed_gate.replace("_", " ").title())
    )
    final_message = (
        f"Final decision: {assessment}. First failed gate: {failed_label}. "
        f"{worked_case.get('decision', 'NOT_EVALUATED')}"
    )
    if assessment == "REVIEW_CANDIDATE":
        st.success(final_message)
    else:
        st.error(final_message)
    st.info(f"Next action: {worked_case.get('next_action', 'NOT_EVALUATED')}")
    unresolved = risk.get("unresolved_for_execution")
    unresolved = unresolved if isinstance(unresolved, dict) else {}
    unresolved_items = unresolved.get("items")
    unresolved_items = unresolved_items if isinstance(unresolved_items, list) else []
    if unresolved_items:
        st.warning(
            "Expected risk/reward remains NOT_EVALUATED. "
            + "; ".join(str(item) for item in unresolved_items)
            + "."
        )
    st.caption(
        f"Outcome evaluation: {realized.get('evaluation_status', 'NOT_EVALUATED')}. "
        f"{realized.get('reason', 'No future outcome was consulted.')}"
    )


latest = read_parquet("latest_decision_forecasts.parquet")
drivers = read_parquet("latest_decision_forecast_drivers.parquet")
decision_metrics = read_parquet("forecast_decision_metrics.parquet")
benchmark_rows = read_parquet("forecast_economic_benchmark_audit.parquet")
signals = read_parquet("signals.parquet")
feature_events = read_parquet("feature_events.parquet")
diagnostics = read_parquet("markouts.parquet")
diagnostic_summary = read_parquet("markout_summary.parquet")
constant_maturity = read_parquet("constant_maturity.parquet")
points = read_parquet("surface_points.parquet")
feasibility_audit = read_parquet("candidate_feasibility_audit.parquet")

summary = read_json("summary.json")
decision_summary = read_json("ml_decision_summary.json")
benchmark_summary = read_json("economic_benchmark_audit.json")
coverage_audit = read_json("coverage_sensitivity_audit.json")
audit_summary = read_json("candidate_feasibility_summary.json")
forecast_validation = read_json("forecast_validation.json")
pipeline_validation = read_json("validation.json")
worked_case = read_json("historical_worked_case.json")
classic_trade_ideas = read_json("classic_trade_ideas.json")
current_surface_monitor = read_json("current_surface_monitor.json")
cards = read_cards()

for frame, column in (
    (latest, "analysis_date"),
    (signals, "analysis_date"),
    (feature_events, "event_date"),
    (constant_maturity, "analysis_date"),
    (points, "analysis_date"),
):
    if not frame.empty and column in frame:
        frame[column] = pd.to_datetime(frame[column], errors="coerce")

decision_specifications = safe_int(decision_summary.get("decision_specifications"))
configured_eligible = safe_int(decision_summary.get("decision_model_eligible"))
if not decision_metrics.empty and "decision_model_eligible" in decision_metrics:
    decision_specifications = len(decision_metrics)
    configured_eligible = int(decision_metrics["decision_model_eligible"].fillna(False).sum())

post_hoc_benchmark_passes = safe_int(benchmark_summary.get("natural_benchmark_sensitivity_passes"))
if not benchmark_rows.empty and {
    "configured_decision_eligible",
    "target",
    "horizon",
    "natural_benchmark_sensitivity_pass",
}.issubset(benchmark_rows):
    eligible_benchmarks = benchmark_rows[
        benchmark_rows["configured_decision_eligible"].fillna(False)
    ]
    by_specification = eligible_benchmarks.groupby(["target", "horizon"])[
        "natural_benchmark_sensitivity_pass"
    ].all()
    post_hoc_benchmark_passes = int(by_specification.sum())

coverage_findings = coverage_audit.get("headline_findings")
coverage_findings = coverage_findings if isinstance(coverage_findings, dict) else {}
coverage_status = str(coverage_audit.get("evidence_status", "NOT_EVALUATED"))
coverage_specifications = safe_int(coverage_audit.get("audited_specifications"))
stable_positive_edge = safe_int(
    coverage_findings.get("fixed_confirmation_stable_positive_edge_specifications")
)
stable_positive_interval = safe_int(
    coverage_findings.get("fixed_confirmation_stable_positive_ci_specifications")
)
coverage_sign_reversals = safe_int(
    coverage_findings.get("fixed_confirmation_edge_sign_flips_after_stable_filter")
)

provisional_drivers = safe_int(decision_summary.get("usable_linear_features"))
strong_drivers = safe_int(decision_summary.get("strong_holdout_significant_linear_features"))
live_watches = safe_int(decision_summary.get("live_watch_rows"))

primary_cards = [card for card in cards if card.get("lens_origin") == "DAILY_ML_FORECAST"]
card_analysis_dates = pd.to_datetime(
    [card.get("analysis_date") for card in primary_cards], errors="coerce"
).dropna()
card_expected_sessions = pd.to_datetime(
    [card.get("expected_latest_session") for card in primary_cards], errors="coerce"
).dropna()
card_staleness = [
    safe_float(card.get("staleness_business_days_at_assessment")) for card in primary_cards
]
finite_card_staleness = [value for value in card_staleness if np.isfinite(value)]
ml_as_of = (
    card_analysis_dates.max().date().isoformat()
    if not card_analysis_dates.empty
    else "NOT_EVALUATED"
)
ml_expected = (
    card_expected_sessions.max().date().isoformat()
    if not card_expected_sessions.empty
    else "NOT_EVALUATED"
)
staleness_days = int(max(finite_card_staleness)) if finite_card_staleness else None
rv_as_of = max_date(signals, "analysis_date")

point_events = safe_int(summary.get("point_in_time_feature_events"))
point_event_dates = safe_int(summary.get("point_in_time_event_dates"))
if not feature_events.empty:
    point_events = (
        int(feature_events["event_id"].nunique())
        if "event_id" in feature_events
        else len(feature_events)
    )
    point_event_dates = int(feature_events["event_date"].dt.date.nunique())

completed_diagnostics = safe_int(summary.get("completed_one_week_diagnostics"))
completed_diagnostic_dates = safe_int(summary.get("completed_one_week_diagnostic_dates"))
response_rate = safe_float(summary.get("one_week_direction_response_rate"))
mean_response = safe_float(summary.get("one_week_mean_response_vol_points"))
one_week = pd.DataFrame()
if not diagnostics.empty and "horizon_observations" in diagnostics:
    one_week = diagnostics[diagnostics["horizon_observations"].eq(1)].copy()
    if not one_week.empty:
        completed_diagnostics = (
            int(one_week["event_id"].nunique()) if "event_id" in one_week else len(one_week)
        )
        completed_diagnostic_dates = (
            int(pd.to_datetime(one_week["event_date"], errors="coerce").dt.date.nunique())
            if "event_date" in one_week
            else 0
        )
        response_rate = (
            float(one_week["direction_consistent"].mean())
            if "direction_consistent" in one_week
            else float("nan")
        )
        mean_response = float(one_week["markout_vol_points"].mean())

current_rv_anomalies: int | None = None
if not signals.empty and "score" in signals:
    latest_rv = signals[signals["analysis_date"].eq(signals["analysis_date"].max())]
    current_rv_anomalies = int(latest_rv["score"].abs().ge(2.0).sum())

card_statuses = [effective_card_status(card) for card in cards]
current_review_candidates = card_statuses.count("REVIEW_CANDIDATE")
current_status = "REVIEW_CANDIDATE" if current_review_candidates else "NO_TRADE"
classic_candidates = classic_trade_ideas.get("candidates")
classic_candidates = (
    [row for row in classic_candidates if isinstance(row, dict)]
    if isinstance(classic_candidates, list)
    else []
)
classic_review_candidates = sum(
    row.get("decision_status") == "REVIEW_CANDIDATE" for row in classic_candidates
)
classic_failed_gate_counts = Counter(
    str(row.get("first_failed_gate", "INVALID_OR_INCOMPLETE_ARTIFACT"))
    for row in classic_candidates
    if row.get("decision_status") != "REVIEW_CANDIDATE"
)

audit_candidates = safe_int(audit_summary.get("candidates"), len(feasibility_audit))
audit_review_candidates = safe_int(audit_summary.get("review_candidates"))
audit_no_trade = safe_int(audit_summary.get("no_trade"))
chronology_failures = safe_int(audit_summary.get("chronology_failures"))
audit_status = str(audit_summary.get("assessment_status", "NO_TRADE"))
if audit_status not in {"REVIEW_CANDIDATE", "NO_TRADE"}:
    audit_status = "NO_TRADE"

worked_case_chronology = worked_case.get("chronology")
worked_case_chronology = worked_case_chronology if isinstance(worked_case_chronology, dict) else {}
worked_case_status = str(worked_case.get("assessment_status", PUBLIC_SNAPSHOT_UNAVAILABLE))
worked_case_as_of = str(worked_case_chronology.get("quote_review_date", "NOT_EVALUATED"))

if classic_review_candidates:
    st.success(
        f"CLASSIC TRADE REVIEW — {classic_review_candidates} current card(s) pass every "
        "stored gate and may reach human review; never an order."
    )
else:
    detail = ", ".join(
        f"{gate} ({count})" for gate, count in classic_failed_gate_counts.items()
    )
    st.error(
        "CLASSIC TRADE GENERATOR: NO_TRADE — no current surface/feature card passes every "
        f"stored gate. {detail or 'Artifact unavailable.'}"
    )

(
    surface_monitor_tab,
    classic_trade_tab,
    decision_tab,
    ml_tab,
    worked_case_tab,
    rv_tab,
    candidate_tab,
    audit_tab,
) = st.tabs(
    [
        "Surface Monitor",
        "Classic Trade Ideas",
        "Appendix · Legacy ML Decision",
        "Appendix · Legacy Feature Evidence",
        "Appendix · Execution Drill",
        "Appendix · RV Z-Score Context",
        "Appendix · Feasibility Audit",
        "Appendix · Research Controls",
    ]
)

with surface_monitor_tab:
    render_current_surface_monitor(current_surface_monitor)

with classic_trade_tab:
    render_classic_trade_ideas(classic_trade_ideas)

with decision_tab:
    st.subheader("Legacy broad-ML signal decision · independent appendix")
    st.info(
        "These persisted DAILY_ML_FORECAST cards were the former primary research path. "
        "They are retained only as an independent appendix and do not select, validate or "
        "rescue the Surface Monitor + Classic Trade Idea Generator."
    )
    st.markdown("### Former broad-ML candidate")
    if not cards:
        st.error("No candidate-card artifact is available; the decision fails closed to NO_TRADE.")
    else:
        card_groups = group_current_cards(cards)
        labels = [card_group_label(group) for group in card_groups]
        selected_label = st.selectbox("Current candidate idea", labels, key="current_card_group")
        selected_group = card_groups[labels.index(selected_label)]
        if len(selected_group) > 1:
            st.markdown("#### Multi-horizon view of one underlying idea")
            st.dataframe(
                multi_horizon_rows(selected_group), use_container_width=True, hide_index=True
            )
            horizon_labels = [
                f"{safe_int(card['forecast_evidence'].get('horizon_sessions'))} sessions"
                for card in selected_group
                if isinstance(card.get("forecast_evidence"), dict)
            ]
            selected_horizon = st.selectbox(
                "Detail horizon", horizon_labels, key="current_card_horizon"
            )
            selected_card = selected_group[horizon_labels.index(selected_horizon)]
        else:
            selected_card = selected_group[0]
        render_current_card(selected_card)

    st.markdown("### Study-level context")
    lens_rows = pd.DataFrame(
        [
            {
                "lens": "Feature-led daily ML cards",
                "as_of": ml_as_of,
                "status": current_status,
                "role": "legacy broad-ML candidate decision",
            },
            {
                "lens": "Z-score execution mechanics drill",
                "as_of": worked_case_as_of,
                "status": worked_case_status,
                "role": "not ML-selected; listed execution/risk process only",
            },
            {
                "lens": "Weekly RV z-score context",
                "as_of": rv_as_of,
                "status": "NOT_EVALUATED",
                "role": "independent settlement diagnostic",
            },
            {
                "lens": "Archived candidate feasibility",
                "as_of": "ARCHIVE_SAMPLE",
                "status": audit_status,
                "role": "separate chronology, quote and risk audit",
            },
        ]
    )
    st.dataframe(lens_rows, use_container_width=True, hide_index=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Configured model evidence", f"{configured_eligible} / {decision_specifications}")
    m2.metric(
        "Post-hoc benchmark passes",
        f"{post_hoc_benchmark_passes} / {configured_eligible}",
    )
    m3.metric("Provisional driver pairs", provisional_drivers)
    m4.metric("Strong holdout intervals", f"{strong_drivers} / {provisional_drivers}")
    m5.metric("Current ML watches", live_watches)
    st.caption(
        "The benchmark count is post-hoc, invalidation-only evidence. Attribution and "
        "incremental evidence remain non-causal."
    )
    if coverage_audit:
        st.warning(
            f"Coverage sensitivity: {coverage_status}. Requiring stable observed-strike "
            f"coverage leaves a positive fixed-confirmation point edge in "
            f"{stable_positive_edge}/{coverage_specifications} specifications; only "
            f"{stable_positive_interval}/{coverage_specifications} has a 95% interval wholly "
            f"above zero, and {coverage_sign_reversals} specification reverses edge sign."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Stable-coverage positive edge",
            f"{stable_positive_edge} / {coverage_specifications}",
        )
        c2.metric(
            "Stable-coverage 95% CI > 0",
            f"{stable_positive_interval} / {coverage_specifications}",
        )
        c3.metric("Edge sign reversals", coverage_sign_reversals)

with worked_case_tab:
    render_worked_case(worked_case)

with ml_tab:
    st.subheader("Feature evidence behind the forecast")
    st.caption(
        "Directional probability concerns the forecast target. SHAP attribution and LOFO "
        "incremental evidence describe predictive relationships, not causality."
    )
    if staleness_days is None:
        st.error(
            "Current freshness assessment is absent from the persisted legacy cards; "
            "the decision remains NO_TRADE."
        )
    elif staleness_days > 1:
        st.error(
            f"STALE RESEARCH SNAPSHOT — {ml_as_of} is {staleness_days} business sessions "
            f"behind the expected session {ml_expected}."
        )
    if latest.empty:
        st.info("Row-level forecast evidence is unavailable; aggregate artifacts remain visible.")
    else:
        working = latest.copy()
        if "display_name" in working:
            labels = sorted(working["display_name"].dropna().astype(str).unique())
            selected_target = st.selectbox("Forecast target", labels, key="forecast_target")
            working = working[working["display_name"].eq(selected_target)].copy()
        if {"asset", "tenor_dte", "horizon", "probability_direction"}.issubset(working):
            working["node"] = (
                working["asset"].map(ASSET_LABELS).fillna(working["asset"].astype(str))
                + " "
                + working["tenor_dte"].astype(int).astype(str)
                + "D"
            )
            grid = working.pivot_table(
                index="node", columns="horizon", values="probability_direction"
            )
            figure = px.imshow(
                grid,
                text_auto=".0%",
                aspect="auto",
                zmin=0,
                zmax=1,
                color_continuous_scale="Blues",
                labels={"color": "target direction probability"},
                title="Target-direction probability by node and horizon",
            )
            st.plotly_chart(figure, use_container_width=True)

        ranked = rank_current_decisions(latest)
        if ranked.empty:
            ranked = latest.copy()
        if not ranked.empty and {"target", "asset", "tenor_dte", "horizon"}.issubset(ranked):
            ranked["row_label"] = (
                ranked["target"].astype(str)
                + " · "
                + ranked["asset"].astype(str)
                + " "
                + ranked["tenor_dte"].astype(int).astype(str)
                + "D · "
                + ranked["horizon"].astype(int).astype(str)
                + " sessions"
            )
            row_label = st.selectbox(
                "Research row", ranked["row_label"].tolist(), key="research_row"
            )
            row = ranked[ranked["row_label"].eq(row_label)].iloc[0]
            playbook = target_playbook(str(row.get("target", "")))
            st.markdown("### Economic translation — hypothesis only")
            left, right = st.columns(2)
            left.markdown(
                f"**Question**  \n{playbook.question}\n\n**Market read**  \n{playbook.market_read}"
            )
            right.markdown(f"**Expression to investigate**  \n{playbook.expression_to_investigate}")
            row_drivers = (
                drivers[drivers["forecast_id"].eq(row.get("forecast_id"))].copy()
                if not drivers.empty and "forecast_id" in drivers
                else pd.DataFrame()
            )
            if not row_drivers.empty:
                columns = [
                    "feature",
                    "feature_group",
                    "feature_state_robust_z",
                    "shap_contribution",
                    "feature_usable_for_live",
                ]
                st.dataframe(
                    row_drivers[[column for column in columns if column in row_drivers]],
                    use_container_width=True,
                    hide_index=True,
                )

    st.markdown("### Natural economic-benchmark sensitivity")
    if benchmark_rows.empty:
        st.warning("Row-level benchmark evidence is unavailable.")
    else:
        columns = [
            "target",
            "horizon",
            "economic_benchmark",
            "period",
            "natural_benchmark_sensitivity_pass",
        ]
        st.dataframe(
            benchmark_rows[[column for column in columns if column in benchmark_rows]],
            use_container_width=True,
            hide_index=True,
        )
    figure_left, figure_right = st.columns(2)
    with figure_left:
        render_figure(
            "evidence_overview.png",
            "Configured evidence, post-hoc downgrades and current readiness are separate stages.",
        )
    with figure_right:
        render_figure(
            "feature_importance_lofo.png",
            "Model use and incremental predictive evidence answer different questions.",
        )

with rv_tab:
    st.subheader("Independent RV z-score context")
    st.warning(
        "An RV anomaly is an unusual rolling factor residual. Event selection and completed "
        "future-observation diagnostics are reported separately."
    )
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Point-in-time feature events", point_events)
    r2.metric("Event dates", point_event_dates)
    r3.metric("Completed 1W diagnostics", completed_diagnostics)
    r4.metric("Completed diagnostic dates", completed_diagnostic_dates)
    r5.metric(
        "Direction response",
        f"{response_rate:.1%}" if np.isfinite(response_rate) else "NOT_EVALUATED",
    )
    st.caption(
        "The 116/44 point-in-time count can exceed the 114/43 completed count because the latest "
        "events do not yet have a future observation."
    )
    s1, s2 = st.columns(2)
    s1.metric(
        "Mean direction-adjusted response",
        f"{mean_response:+.2f} vol pts" if np.isfinite(mean_response) else "NOT_EVALUATED",
    )
    s2.metric(
        "Current RV anomalies",
        (
            str(current_rv_anomalies)
            if current_rv_anomalies is not None
            else PUBLIC_SNAPSHOT_UNAVAILABLE
        ),
    )
    if signals.empty:
        st.info(
            "Current row-level RV anomalies are NOT_AVAILABLE_IN_PUBLIC_SNAPSHOT. "
            "The historical aggregate diagnostics above remain available."
        )

    if not signals.empty and {"analysis_date", "asset", "metric", "tenor_dte", "score"}.issubset(
        signals
    ):
        selected_date = st.selectbox(
            "RV analysis date",
            sorted(signals["analysis_date"].dt.date.dropna().unique(), reverse=True),
            key="rv_date",
        )
        current = signals[signals["analysis_date"].dt.date.eq(selected_date)].copy()
        current["row"] = (
            current["asset"].map(ASSET_LABELS).fillna(current["asset"].astype(str))
            + " · "
            + current["metric"].str.replace("_", " ")
        )
        pivot = current.pivot_table(index="row", columns="tenor_dte", values="score")
        radar = px.imshow(
            pivot,
            color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0,
            zmin=-4,
            zmax=4,
            text_auto=".2f",
            aspect="auto",
            labels={"color": "robust z"},
            title=f"RV radar — {selected_date}",
        )
        st.plotly_chart(radar, use_container_width=True)

    if not diagnostic_summary.empty:
        plot = diagnostic_summary.copy()
        plot["node"] = (
            plot["asset"].map(ASSET_LABELS).fillna(plot["asset"].astype(str))
            + " "
            + plot["metric"].str.replace("_", " ")
            + " "
            + plot["tenor_dte"].astype(int).astype(str)
            + "D"
        )
        response_hover_columns = [
            column
            for column in (
                "signals",
                "direction_response_rate",
                "mean_ci_2_5",
                "mean_ci_97_5",
            )
            if column in plot
        ]
        response_figure = px.bar(
            plot,
            x="node",
            y="mean_markout_vol_points",
            color="horizon_observations",
            barmode="group",
            hover_data=response_hover_columns,
            labels={
                "mean_markout_vol_points": "mean direction-adjusted response (vol pts)",
                "horizon_observations": "future observations",
                "direction_response_rate": "direction response rate",
            },
            title="Event-to-future-observation response diagnostic",
        )
        response_figure.add_hline(y=0, line_color="#111827")
        st.plotly_chart(response_figure, use_container_width=True)

with candidate_tab:
    st.subheader("Candidate assessments and human-review gates")
    st.info(
        "Current ML cards and the archive audit are shown in separate sections. A current "
        "card reaches REVIEW_CANDIDATE only when every stored gate is PASS."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Current cards", len(cards))
    c2.metric("Current review cards", current_review_candidates)
    c3.metric("Current assessment", current_status)

    if cards:
        rows = []
        for card in cards:
            forecast = card.get("forecast_evidence")
            forecast = forecast if isinstance(forecast, dict) else {}
            rows.append(
                {
                    "card_id": card.get("card_id", "INVALID"),
                    "lens_origin": card.get("lens_origin", "NOT_EVALUATED"),
                    "target": forecast.get("display_name", forecast.get("target", "NOT_EVALUATED")),
                    "assessment_status": effective_card_status(card),
                    "first_failed_gate": first_failed_gate(card),
                    "natural_benchmark": forecast.get(
                        "natural_benchmark_sensitivity", "NOT_EVALUATED"
                    ),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.error("No current card artifact is available; current assessment is NO_TRADE.")

    st.markdown("### Separate archived candidate-feasibility audit")
    if audit_status == "REVIEW_CANDIDATE":
        st.success(
            f"REVIEW_CANDIDATE — {audit_review_candidates} of {audit_candidates} archived "
            "candidates reach the human-review boundary."
        )
    else:
        st.error(
            f"NO_TRADE — {audit_no_trade} of {audit_candidates} archived candidates are "
            f"NO_TRADE; {chronology_failures} fail chronology."
        )
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Archived candidates", audit_candidates)
    a2.metric("Chronology FAIL", chronology_failures)
    a3.metric("Archived review candidates", audit_review_candidates)
    a4.metric("Archive assessment", audit_status)

    if feasibility_audit.empty:
        st.info(
            "Archived row-level candidate details are NOT_AVAILABLE_IN_PUBLIC_SNAPSHOT. "
            "The license-safe aggregate counts above remain available."
        )
    else:
        columns = [
            "selection_order",
            "event_id",
            "candidate_date",
            "signal_available_at",
            "quote_window_end",
            "assessment_status",
            "first_failed_gate",
            "feature_gate",
            "quality_gate",
            "chronology_gate",
            "contract_gate",
            "quote_gate",
            "cost_gate",
            "greek_gate",
            "scenario_gate",
            "risk_evaluation",
        ]
        st.dataframe(
            feasibility_audit[[column for column in columns if column in feasibility_audit]],
            use_container_width=True,
            hide_index=True,
        )
        if "selection_order" in feasibility_audit:
            selected_order = st.selectbox(
                "Archived candidate row",
                feasibility_audit["selection_order"].tolist(),
                key="archive_row",
            )
            selected = feasibility_audit[
                feasibility_audit["selection_order"].eq(selected_order)
            ].iloc[0]
            gate_columns = [
                ("feature_dislocation", "feature_gate"),
                ("surface_quality", "quality_gate"),
                ("signal_before_quote_window_end", "chronology_gate"),
                ("listed_contracts_and_conventions", "contract_gate"),
                ("post_signal_quotes_and_liquidity", "quote_gate"),
                ("fees_and_cost_limit", "cost_gate"),
                ("greek_limits", "greek_gate"),
                ("scenario_loss_limit", "scenario_gate"),
            ]
            selected_gates = pd.DataFrame(
                [
                    {
                        "gate": label,
                        "status": (
                            str(selected.get(column))
                            if str(selected.get(column)) in GATE_STATUSES
                            else "NOT_EVALUATED"
                        ),
                    }
                    for label, column in gate_columns
                ]
            )
            st.dataframe(selected_gates, use_container_width=True, hide_index=True)

with audit_tab:
    st.subheader("Research audit and claim boundary")
    st.markdown(
        "The monitor treats negative findings as results: a stale forecast is not current; "
        "post-hoc benchmark evidence can only downgrade; feature attribution is not causality; "
        "and downstream gates remain NOT_EVALUATED after the first FAIL."
    )
    render_validation(forecast_validation, "ML forecast validation")
    render_validation(pipeline_validation, "Surface / RV / candidate validation")

    st.markdown("### Research sequence")
    left, right = st.columns(2)
    with left:
        render_figure(
            "research_pipeline.png",
            "Explanatory claims sit downstream of predictive, benchmark and chronology evidence.",
        )
    with right:
        render_figure(
            "curvature_diagnostics.png",
            "A visually interesting result does not override failed evidence gates.",
        )

    st.markdown("### Explicit boundaries")
    st.markdown(
        "- Current decision: persisted `DAILY_ML_FORECAST` cards only.\n"
        "- Weekly RV: independent event-to-future-observation context.\n"
        "- Candidate feasibility: separate archived gate audit.\n"
        "- Status vocabulary: `PASS`, `FAIL`, `NOT_EVALUATED`, "
        "`REVIEW_CANDIDATE`, `NO_TRADE`.\n"
        "- `REVIEW_CANDIDATE` is never an order."
    )
