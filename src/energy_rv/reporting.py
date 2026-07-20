from __future__ import annotations

import html
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from .config import MonitorConfig
from .presentation import benchmark_label, feature_label, format_market_value

GATE_STATUSES = {"PASS", "FAIL", "NOT_EVALUATED"}
ASSESSMENT_STATUSES = {"REVIEW_CANDIDATE", "NO_TRADE"}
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


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _clean_public_value(value: Any) -> Any:
    """Replace absent and non-finite public values with an explicit status token."""
    if value is None:
        return "NOT_EVALUATED"
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and not math.isfinite(value):
        return "NOT_EVALUATED"
    if isinstance(value, dict):
        return {str(key): _clean_public_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_public_value(item) for item in value]
    return value


def _canonical_gates(card: dict[str, Any]) -> list[dict[str, str]]:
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


def _effective_card_status(card: dict[str, Any]) -> str:
    """Only a complete DAILY_ML_FORECAST card with all gates PASS can reach review."""
    gates = _canonical_gates(card)
    declared = str(card.get("assessment_status", ""))
    gate_names = {gate["gate"] for gate in gates}
    downstream_complete = all(
        isinstance(card.get(field), dict) and card[field].get("evaluation_status") == "PASS"
        for field in REQUIRED_DOWNSTREAM_FIELDS
    )
    evidence_contract_complete = (
        isinstance(card.get("selection_evidence"), dict)
        and card["selection_evidence"].get("origin") == "DAILY_ML_FORECAST"
        and card["selection_evidence"].get("weekly_rv_zscore_used_for_selection") is False
        and card["selection_evidence"].get("historical_execution_drill_used_for_selection")
        is False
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
        and declared == "REVIEW_CANDIDATE"
        and REQUIRED_CURRENT_GATES.issubset(gate_names)
        and all(gate["status"] == "PASS" for gate in gates)
        and downstream_complete
        and evidence_contract_complete
    )
    return "REVIEW_CANDIDATE" if valid_review else "NO_TRADE"


def _first_failed_gate(card: dict[str, Any]) -> str:
    for gate in _canonical_gates(card):
        if gate["status"] == "FAIL":
            return gate["gate"]
    stored = str(card.get("first_failed_gate", "")).strip()
    return (
        stored if stored not in {"", "None", "NOT_EVALUATED"} else "INVALID_OR_INCOMPLETE_ARTIFACT"
    )


def _candidate_assessment(cards: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise the persisted primary ML cards with a fail-closed decision rule."""
    candidates: list[dict[str, Any]] = []
    for card in cards:
        gates = _canonical_gates(card)
        status = _effective_card_status(card)
        blockers = card.get("blockers")
        if not isinstance(blockers, list):
            blockers = []
        if status == "NO_TRADE" and not blockers:
            blockers = [
                f"{gate['gate']}: {gate['evidence']}" for gate in gates if gate["status"] == "FAIL"
            ]
        if status == "NO_TRADE" and not blockers:
            blockers = ["invalid or incomplete candidate artifact"]

        downstream = {
            name: _clean_public_value(
                card.get(
                    name,
                    {
                        "evaluation_status": "NOT_EVALUATED",
                        "reason": "field absent from candidate artifact",
                    },
                )
            )
            for name in (
                "listed_structure",
                "contract_conventions",
                "quotes_and_liquidity",
                "costs",
                "greeks",
                "scenarios",
                "limits",
            )
        }
        candidates.append(
            _clean_public_value(
                {
                    "card_id": card.get("card_id"),
                    "forecast_id": card.get("forecast_id"),
                    "lens_origin": card.get("lens_origin"),
                    "analysis_date": card.get("analysis_date"),
                    "expected_latest_session": card.get("expected_latest_session"),
                    "stored_expected_latest_session": card.get("stored_expected_latest_session"),
                    "staleness_business_days_at_assessment": card.get(
                        "staleness_business_days_at_assessment"
                    ),
                    "assessment_scope": card.get("assessment_scope"),
                    "selection_evidence": card.get("selection_evidence"),
                    "assessment_status": status,
                    "first_failed_gate": _first_failed_gate(card),
                    "candidate_question": card.get("candidate_question"),
                    "market_hypothesis": card.get("market_hypothesis"),
                    "structure_hypothesis": card.get("structure_hypothesis"),
                    "forecast_evidence": card.get("forecast_evidence"),
                    "feature_evidence": card.get("feature_evidence"),
                    "causality_assessment": card.get("causality_assessment"),
                    "independent_rv_context": card.get("independent_rv_context"),
                    "gate_assessment": gates,
                    "blockers": blockers,
                    "downstream_evaluation": downstream,
                    "rejected_alternatives": card.get("rejected_alternatives", []),
                    "next_action": card.get("next_action"),
                }
            )
        )

    review_count = sum(
        candidate["assessment_status"] == "REVIEW_CANDIDATE" for candidate in candidates
    )
    return {
        "purpose": "daily_ml_feature_candidate_assessment",
        "strategy_backtest": False,
        "decision": "REVIEW_CANDIDATE" if review_count else "NO_TRADE",
        "assessed_candidates": len(candidates),
        "review_candidates": review_count,
        "no_trade_candidates": len(candidates) - review_count,
        "candidates": candidates,
        "decision_rule": (
            "REVIEW_CANDIDATE requires every stored gate to be PASS. Missing, unknown, "
            "failed or not-evaluated gates produce NO_TRADE."
        ),
    }


def load_review_snapshot(config: MonitorConfig) -> dict[str, Any]:
    """Return the distributable review snapshot without licensed market rows."""
    paths = {
        "summary": config.paths.outputs / "summary.json",
        "audit": config.paths.outputs / "candidate_feasibility_summary.json",
        "validation": config.paths.outputs / "validation.json",
        "decision": config.paths.outputs / "ml_decision_summary.json",
        "forecast": config.paths.outputs / "ml_forecast_summary.json",
        "forecast_validation": config.paths.outputs / "forecast_validation.json",
        "benchmark": config.paths.outputs / "economic_benchmark_audit.json",
        "cards": config.paths.outputs / "trade_cards.json",
    }
    missing = [path.name for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("The review snapshot is incomplete; missing " + ", ".join(missing))

    summary = _read_json(paths["summary"])
    audit = _read_json(paths["audit"])
    validation = _read_json(paths["validation"])
    decision = _read_json(paths["decision"])
    forecast = _read_json(paths["forecast"])
    forecast_validation = _read_json(paths["forecast_validation"])
    benchmark = _read_json(paths["benchmark"])
    card_payload = json.loads(paths["cards"].read_text(encoding="utf-8"))
    cards = (
        [card for card in card_payload if isinstance(card, dict)]
        if isinstance(card_payload, list)
        else []
    )
    candidate_assessment = _candidate_assessment(cards)
    current_status = str(candidate_assessment["decision"])
    audit_status = str(audit.get("assessment_status", "NO_TRADE"))
    if audit_status not in ASSESSMENT_STATUSES:
        audit_status = "NO_TRADE"

    result = {
        "scope": "license-safe committed result snapshot",
        "research_verdict": current_status,
        "primary_ml_forecast": {
            "sample_start": forecast.get("source_start", "NOT_EVALUATED"),
            "sample_end": forecast.get("source_end", "NOT_EVALUATED"),
            "analysis_date": summary.get("ml_analysis_date", "NOT_EVALUATED"),
            "expected_latest_session_at_assessment": summary.get(
                "ml_expected_latest_session_at_assessment", "NOT_EVALUATED"
            ),
            "staleness_business_days_at_assessment": summary.get(
                "ml_staleness_business_days_at_assessment", "NOT_EVALUATED"
            ),
            "products": ["WTI LO/CL", "Henry Hub ON/NG"],
            "surface_tenors_days": [30, 60, 90],
            "target_horizon_specifications": int(decision.get("decision_specifications", 0)),
            "decision_eligible_specifications": int(decision.get("decision_model_eligible", 0)),
            "natural_benchmark_sensitivity_passes": int(
                benchmark.get("natural_benchmark_sensitivity_passes", 0)
            ),
            "natural_benchmark_sensitivity_failures": int(
                benchmark.get("natural_benchmark_sensitivity_failures", 0)
            ),
            "economic_benchmark_audit": benchmark.get("audit_kind", "NOT_EVALUATED"),
            "eligible_champion_models": decision.get("eligible_champion_models", {}),
            "provisional_dynamic_driver_pairs": int(decision.get("usable_linear_features", 0)),
            "strong_holdout_driver_pairs": int(
                decision.get("strong_holdout_significant_linear_features", 0)
            ),
            "live_watch_rows": int(decision.get("live_watch_rows", 0)),
            "stale_signal_rows": int(decision.get("stale_signal_rows", 0)),
            "interpretation": (
                "The natural-benchmark sensitivity is post-hoc and invalidation-only. "
                "Attribution is predictive evidence, not causality, and directional "
                "probability concerns the target rather than a listed structure."
            ),
        },
        "companion_rv_signal_study": {
            "sample_start": summary.get("data_start", "NOT_EVALUATED"),
            "sample_end": summary.get("data_end", "NOT_EVALUATED"),
            "point_in_time_feature_events": int(summary.get("point_in_time_feature_events", 0)),
            "point_in_time_event_dates": int(summary.get("point_in_time_event_dates", 0)),
            "completed_one_week_diagnostics": int(summary.get("completed_one_week_diagnostics", 0)),
            "completed_one_week_diagnostic_dates": int(
                summary.get("completed_one_week_diagnostic_dates", 0)
            ),
            "one_week_direction_response_rate": summary.get(
                "one_week_direction_response_rate", "NOT_EVALUATED"
            ),
            "one_week_mean_response_vol_points": summary.get(
                "one_week_mean_response_vol_points", "NOT_EVALUATED"
            ),
            "one_week_median_response_vol_points": summary.get(
                "one_week_median_response_vol_points", "NOT_EVALUATED"
            ),
            "interpretation": (
                "Causal event selection is distinct from completed future-observation "
                "diagnostics. The RV lens is settlement-based context and is not combined "
                "with the daily ML decision."
            ),
        },
        "candidate_assessment": candidate_assessment,
        "candidate_feasibility_audit": {
            "assessment_scope": audit.get(
                "audit_scope", "HISTORICAL_QUOTE_FEASIBILITY_NOT_STRATEGY_BACKTEST"
            ),
            "assessment_status": audit_status,
            "strategy_backtest": bool(audit.get("strategy_backtest", False)),
            "audit_completed": bool(audit.get("audit_completed", False)),
            "decision_use": audit.get("decision_use", "NOT_EVALUATED"),
            "selection_rule": audit.get("selection_rule", "NOT_EVALUATED"),
            "candidates": int(audit.get("candidates", 0)),
            "review_candidates": int(audit.get("review_candidates", 0)),
            "no_trade": int(audit.get("no_trade", 0)),
            "chronology_failures": int(audit.get("chronology_failures", 0)),
            "first_failed_gate_counts": audit.get("first_failed_gate_counts", {}),
            "interpretation": (
                "This separate archive audit asks whether candidates could reach "
                "contemporaneous quote and risk review."
            ),
        },
        "latest_screen": {
            "assessment_status": current_status,
            "cards": candidate_assessment["assessed_candidates"],
            "review_candidates": candidate_assessment["review_candidates"],
            "no_trade": candidate_assessment["no_trade_candidates"],
            "first_failed_gate_counts": dict(
                Counter(
                    _first_failed_gate(card)
                    for card in cards
                    if _effective_card_status(card) == "NO_TRADE"
                )
            ),
        },
        "validation": {
            "passed": bool(validation.get("passed", False))
            and bool(forecast_validation.get("passed", False)),
            "market_pipeline_checks": len(validation.get("checks", [])),
            "forecast_checks": len(forecast_validation.get("checks", [])),
        },
        "important_boundary": (
            "The primary DAILY_ML_FORECAST cards, weekly RV z-score context, independent "
            "z-score execution mechanics drill and historical feasibility audit are separate, "
            "independent objects. Feature importance does not select the execution drill. "
            "REVIEW_CANDIDATE is a human-review boundary, never an order."
        ),
    }
    return _clean_public_value(result)


def _figure_html(figure: go.Figure, *, first: bool = False) -> str:
    return pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=True if first else False,
        config={"displaylogo": False, "responsive": True},
    )


def _display_number(value: Any, digits: int = 2, suffix: str = "") -> str:
    number = _safe_float(value)
    return f"{number:+.{digits}f}{suffix}" if number is not None else "NOT_EVALUATED"


def _display_rate(value: Any) -> str:
    number = _safe_float(value)
    return f"{number:.1%}" if number is not None else "NOT_EVALUATED"


def _display_currency(value: Any) -> str:
    number = _safe_float(value)
    if number is None:
        return "NOT_EVALUATED"
    sign = "-" if number < 0 else ""
    return f"{sign}${abs(number):,.2f}"


class ReportBuilder:
    def __init__(self, config: MonitorConfig) -> None:
        self.config = config

    def _load_cards(self) -> list[dict[str, Any]]:
        path = self.config.paths.outputs / "trade_cards.json"
        if not path.exists():
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        return (
            [card for card in payload if isinstance(card, dict)]
            if isinstance(payload, list)
            else []
        )

    def _summary(
        self,
        expiry: pd.DataFrame,
        constant: pd.DataFrame,
        signals: pd.DataFrame,
        feature_events: pd.DataFrame,
        diagnostics: pd.DataFrame,
        cards: list[dict[str, Any]],
        audit_rows: pd.DataFrame,
        audit_summary: dict[str, Any],
    ) -> dict[str, Any]:
        latest_date = None
        if not signals.empty:
            latest_date = str(pd.to_datetime(signals["analysis_date"]).max().date())
        elif not constant.empty:
            latest_date = str(pd.to_datetime(constant["analysis_date"]).max().date())

        threshold = float(self.config.signals["event_threshold_z"])
        threshold_rows = (
            signals[signals["score"].abs().ge(threshold)] if not signals.empty else signals
        )
        one_week = (
            diagnostics[diagnostics["horizon_observations"].eq(1)].copy()
            if not diagnostics.empty
            else diagnostics
        )
        event_dates = (
            pd.to_datetime(feature_events["event_date"], errors="coerce").dt.date
            if not feature_events.empty
            else pd.Series(dtype=object)
        )
        diagnostic_dates = (
            pd.to_datetime(one_week["event_date"], errors="coerce").dt.date
            if not one_week.empty
            else pd.Series(dtype=object)
        )
        statuses = [_effective_card_status(card) for card in cards]
        return {
            "data_start": (
                str(pd.to_datetime(constant["analysis_date"]).min().date())
                if not constant.empty
                else "NOT_EVALUATED"
            ),
            "data_end": (
                str(pd.to_datetime(constant["analysis_date"]).max().date())
                if not constant.empty
                else "NOT_EVALUATED"
            ),
            "latest_signal_date": latest_date or "NOT_EVALUATED",
            "listed_expiry_surfaces": len(expiry),
            "constant_maturity_nodes": len(constant),
            "out_of_sample_scores": len(signals),
            "threshold_scores": len(threshold_rows),
            "point_in_time_feature_events": (
                int(feature_events["event_id"].nunique())
                if not feature_events.empty and "event_id" in feature_events
                else len(feature_events)
            ),
            "point_in_time_event_dates": int(event_dates.nunique()),
            "maximum_events_on_one_date": int(event_dates.value_counts().max())
            if not event_dates.empty
            else 0,
            "completed_one_week_diagnostics": (
                int(one_week["event_id"].nunique())
                if not one_week.empty and "event_id" in one_week
                else len(one_week)
            ),
            "completed_one_week_diagnostic_dates": int(diagnostic_dates.nunique()),
            "one_week_direction_response_rate": (
                _safe_float(one_week["direction_consistent"].mean())
                if not one_week.empty and "direction_consistent" in one_week
                else None
            ),
            "one_week_mean_response_vol_points": (
                _safe_float(one_week["markout_vol_points"].mean()) if not one_week.empty else None
            ),
            "one_week_median_response_vol_points": (
                _safe_float(one_week["markout_vol_points"].median()) if not one_week.empty else None
            ),
            "trade_cards": len(cards),
            "review_candidate_cards": statuses.count("REVIEW_CANDIDATE"),
            "no_trade_cards": statuses.count("NO_TRADE"),
            "current_assessment_status": (
                "REVIEW_CANDIDATE" if "REVIEW_CANDIDATE" in statuses else "NO_TRADE"
            ),
            "audit_candidates": int(audit_summary.get("candidates", len(audit_rows))),
            "audit_review_candidates": int(audit_summary.get("review_candidates", 0)),
            "audit_no_trade": int(audit_summary.get("no_trade", 0)),
            "audit_chronology_failures": int(audit_summary.get("chronology_failures", 0)),
            "audit_assessment_status": (
                audit_summary.get("assessment_status")
                if audit_summary.get("assessment_status") in ASSESSMENT_STATUSES
                else "NO_TRADE"
            ),
            "audit_assessment_scope": audit_summary.get(
                "audit_scope", "HISTORICAL_QUOTE_FEASIBILITY_NOT_STRATEGY_BACKTEST"
            ),
            "audit_strategy_backtest": False,
        }

    def _radar(self, signals: pd.DataFrame) -> go.Figure:
        if signals.empty:
            return go.Figure().update_layout(title="RV radar — no signal rows")
        latest = pd.to_datetime(signals["analysis_date"]).max()
        frame = signals[pd.to_datetime(signals["analysis_date"]).eq(latest)].copy()
        frame["row"] = frame["asset"] + " · " + frame["metric"].str.replace("_", " ")
        pivot = frame.pivot_table(index="row", columns="tenor_dte", values="score")
        custom = frame.pivot_table(
            index="row", columns="tenor_dte", values="quality_score"
        ).reindex(index=pivot.index, columns=pivot.columns)
        figure = go.Figure(
            go.Heatmap(
                z=pivot.to_numpy(),
                x=[f"{int(value)}D" for value in pivot.columns],
                y=pivot.index,
                customdata=custom.to_numpy(),
                text=np.round(pivot.to_numpy(), 2),
                texttemplate="%{text:.2f}",
                zmid=0,
                zmin=-4,
                zmax=4,
                colorscale="RdBu_r",
                colorbar={"title": "robust z"},
                hovertemplate="%{y} %{x}<br>z=%{z:.2f}<br>quality=%{customdata:.2f}<extra></extra>",
            )
        )
        figure.update_layout(title=f"RV radar — {latest.date()}", height=430)
        return figure

    def _surface(self, points: pd.DataFrame) -> go.Figure:
        if points.empty:
            return go.Figure().update_layout(title="Surface inspector — no fitted points")
        latest = pd.to_datetime(points["analysis_date"]).max()
        frame = points[pd.to_datetime(points["analysis_date"]).eq(latest)].copy()
        frame["expiry"] = pd.to_datetime(frame["expiration"]).dt.strftime("%Y-%m-%d")
        frame["series"] = frame["asset"] + " " + frame["expiry"]
        figure = px.scatter(
            frame,
            x="log_moneyness",
            y="implied_vol",
            color="series",
            size="liquidity_weight",
            hover_data=["raw_symbol", "open_interest", "volume", "iv_source"],
            title=f"Surface inspector — American option IVs ({latest.date()})",
        )
        for series, group in frame.groupby("series"):
            ordered = group.sort_values("log_moneyness")
            figure.add_trace(
                go.Scatter(
                    x=ordered["log_moneyness"],
                    y=ordered["fitted_iv"],
                    mode="lines",
                    name=f"{series} fit",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        figure.update_layout(height=520)
        return figure

    def _response_diagnostics(self, summary: pd.DataFrame) -> go.Figure:
        if summary.empty:
            return go.Figure().update_layout(title="Feature-response diagnostic — unavailable")
        frame = summary.copy()
        frame["bucket"] = (
            frame["asset"]
            + " "
            + frame["metric"].str.replace("_", " ")
            + " "
            + frame["tenor_dte"].astype(str)
            + "D"
        )
        hover_columns = [
            column
            for column in (
                "signals",
                "direction_response_rate",
                "mean_ci_2_5",
                "mean_ci_97_5",
            )
            if column in frame
        ]
        figure = px.bar(
            frame,
            x="bucket",
            y="mean_markout_vol_points",
            color="horizon_observations",
            barmode="group",
            hover_data=hover_columns,
            labels={
                "mean_markout_vol_points": "Mean direction-adjusted response (vol pts)",
                "horizon_observations": "future observations",
                "direction_response_rate": "direction response rate",
            },
            title="Historical feature-response diagnostic — event to future observation",
        )
        figure.add_hline(y=0, line_color="#333")
        figure.update_layout(height=500, xaxis_tickangle=-35)
        return figure

    def _candidate_feasibility(self, audit: pd.DataFrame) -> go.Figure:
        if audit.empty or "assessment_status" not in audit:
            return go.Figure().update_layout(title="Candidate-feasibility audit — unavailable")
        frame = (
            audit.assign(
                assessment_outcome=audit["assessment_status"].where(
                    audit["assessment_status"].isin(ASSESSMENT_STATUSES), "NO_TRADE"
                )
            )
            .groupby("assessment_outcome", as_index=False)
            .size()
            .rename(columns={"size": "candidates"})
        )
        figure = px.bar(
            frame,
            x="assessment_outcome",
            y="candidates",
            color="assessment_outcome",
            text="candidates",
            title="Historical candidate-feasibility outcomes",
        )
        figure.update_layout(height=320, showlegend=False)
        return figure

    def _candidate_log_html(self, cards: list[dict[str, Any]]) -> str:
        if not cards:
            return "<p><strong>NO_TRADE.</strong> No valid current card artifact is available.</p>"
        rows = []
        for card in cards:
            evidence = card.get("forecast_evidence")
            evidence = evidence if isinstance(evidence, dict) else {}
            target = evidence.get("display_name", evidence.get("target", "NOT_EVALUATED"))
            rows.append(
                "<tr>"
                f"<td>{html.escape(str(card.get('card_id', 'NOT_EVALUATED')))}</td>"
                f"<td>{html.escape(str(target))}</td>"
                f"<td>{html.escape(str(evidence.get('asset', 'NOT_EVALUATED')))}</td>"
                f"<td>{html.escape(str(evidence.get('horizon_sessions', 'NOT_EVALUATED')))}</td>"
                f"<td><strong>{_effective_card_status(card)}</strong></td>"
                f"<td>{html.escape(_first_failed_gate(card))}</td>"
                "</tr>"
            )
        return (
            "<table><thead><tr><th>Card</th><th>Forecast target</th><th>Asset</th>"
            "<th>Horizon</th><th>Assessment</th><th>First failed gate</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )

    def _cards_html(self, cards: list[dict[str, Any]]) -> str:
        if not cards:
            return "<p>No current DAILY_ML_FORECAST cards were generated.</p>"
        groups = {
            (
                str((card.get("forecast_evidence") or {}).get("target")),
                str((card.get("forecast_evidence") or {}).get("asset")),
                str((card.get("forecast_evidence") or {}).get("tenor_dte")),
            )
            for card in cards
            if isinstance(card.get("forecast_evidence"), dict)
        }
        same_hypothesis = len(cards) > 1 and len(groups) == 1
        cards_to_render = cards[:1] if same_hypothesis else cards
        blocks: list[str] = []
        if same_hypothesis:
            horizons = sorted(
                {
                    int((card.get("forecast_evidence") or {}).get("horizon_sessions"))
                    for card in cards
                    if str((card.get("forecast_evidence") or {}).get("horizon_sessions", "")).isdigit()
                }
            )
            blocks.append(
                "<p class='note'><strong>One hypothesis, several horizons.</strong> "
                f"The {len(cards)} persisted cards are the same market/tenor idea at "
                f"{html.escape('/'.join(str(value) for value in horizons))}-session horizons, "
                "not independent trade ideas. The representative detail below is the highest-ranked "
                "card; the table above and JSON retain every horizon.</p>"
            )
        for card in cards_to_render:
            forecast = card.get("forecast_evidence")
            forecast = forecast if isinstance(forecast, dict) else {}
            target_name = str(forecast.get("target", ""))
            target_unit = str(
                forecast.get("target_unit", "share" if "share" in target_name else "target units")
            )
            feature = card.get("feature_evidence")
            feature = feature if isinstance(feature, dict) else {}
            selection = card.get("selection_evidence")
            selection = selection if isinstance(selection, dict) else {}
            causality = card.get("causality_assessment")
            causality = causality if isinstance(causality, dict) else {}
            rv_context = card.get("independent_rv_context")
            rv_context = rv_context if isinstance(rv_context, dict) else {}
            attributions = feature.get("attributions")
            attributions = attributions if isinstance(attributions, list) else []
            alternatives = card.get("rejected_alternatives")
            alternatives = alternatives if isinstance(alternatives, list) else []
            gates = _canonical_gates(card)
            gate_rows = (
                "".join(
                    "<tr>"
                    f"<td>{html.escape(gate['gate'].replace('_', ' ').title())}</td>"
                    f"<td>{gate['status']}</td>"
                    f"<td>{html.escape(gate['evidence'])}</td>"
                    "</tr>"
                    for gate in gates
                )
                or "<tr><td colspan='3'>No valid gates stored; card fails closed.</td></tr>"
            )
            attribution_rows = (
                "".join(
                    "<tr>"
                    f"<td>{html.escape(feature_label(str(row.get('feature', 'NOT_EVALUATED'))))}</td>"
                    f"<td>{html.escape(format_market_value(row.get('attribution'), target_unit, change=True))}</td>"
                    f"<td>{html.escape({'PROVISIONAL_LOFO_WITH_FIXED_PERIOD_POINT_REPLICATION': 'Provisional LOFO + positive fixed-period point effect', 'ATTRIBUTION_ONLY': 'Attribution only'}.get(str(row.get('incremental_evidence')), str(row.get('incremental_evidence', 'Not evaluated')).replace('_', ' ').title()))}</td>"
                    f"<td>{'No' if not row.get('causal_interpretation', False) else 'Yes'}</td>"
                    "</tr>"
                    for row in attributions
                    if isinstance(row, dict)
                )
                or "<tr><td colspan='4'>Attribution unavailable.</td></tr>"
            )
            alternative_rows = (
                "".join(
                    "<tr>"
                    f"<td>{html.escape(str(row.get('alternative', 'NOT_EVALUATED')))}</td>"
                    f"<td>{html.escape(str(row.get('assessment_status', 'NO_TRADE')))}</td>"
                    f"<td>{html.escape(str(row.get('first_failed_gate', 'NOT_EVALUATED')))}</td>"
                    f"<td>{html.escape(str(row.get('reason', 'evidence unavailable')))}</td>"
                    "</tr>"
                    for row in alternatives
                    if isinstance(row, dict)
                )
                or "<tr><td colspan='4'>No alternative assessment stored.</td></tr>"
            )
            downstream_rows = []
            for name in (
                "listed_structure",
                "contract_conventions",
                "quotes_and_liquidity",
                "costs",
                "greeks",
                "scenarios",
                "limits",
            ):
                evaluation = card.get(name)
                evaluation = evaluation if isinstance(evaluation, dict) else {}
                evaluation_status = str(evaluation.get("evaluation_status", "NOT_EVALUATED"))
                if evaluation_status not in GATE_STATUSES:
                    evaluation_status = "NOT_EVALUATED"
                downstream_rows.append(
                    f"<li><strong>{html.escape(name.replace('_', ' '))}:</strong> "
                    f"{evaluation_status} — "
                    f"{html.escape(str(evaluation.get('reason', 'evidence unavailable')))}</li>"
                )
            downstream = "".join(downstream_rows)
            target = forecast.get("display_name", forecast.get("target", "NOT_EVALUATED"))
            current_value_text = format_market_value(
                forecast.get("current_value"), target_unit, change=False
            )
            expected_change_text = format_market_value(
                forecast.get("expected_change"), target_unit, change=True
            )
            interval_text = (
                f"{format_market_value(forecast.get('interval_low'), target_unit, change=True)} to "
                f"{format_market_value(forecast.get('interval_high'), target_unit, change=True)}"
            )
            probability = _safe_float(forecast.get("directional_probability"))
            probability_text = f"{probability:.1%}" if probability is not None else "NOT_EVALUATED"
            blocks.append(
                "<article class='card'>"
                f"<div class='eyebrow'>DAILY_ML_FORECAST · {html.escape(str(card.get('analysis_date', 'NOT_EVALUATED')))}</div>"
                f"<h3>{html.escape(str(card.get('card_id', 'NOT_EVALUATED')))} · "
                f"{html.escape(str(target))} — {_effective_card_status(card)}</h3>"
                f"<p><strong>Signal lineage:</strong> {html.escape(str(selection.get('origin', 'NOT_EVALUATED')))}, "
                f"rank {html.escape(str(selection.get('selection_rank', 'NOT_EVALUATED')))}. "
                "Weekly RV z-score used for selection: <strong>No</strong>; historical "
                "execution drill used: <strong>No</strong>.</p>"
                f"<p><strong>Question:</strong> {html.escape(str(card.get('candidate_question', 'NOT_EVALUATED')))}</p>"
                f"<p><strong>Hypothesis:</strong> {html.escape(str(card.get('market_hypothesis', 'NOT_EVALUATED')))}</p>"
                f"<p><strong>Expression to investigate:</strong> {html.escape(str(card.get('structure_hypothesis', 'NOT_EVALUATED')))}</p>"
                "<h4>Forecast evidence</h4>"
                f"<p>Current level: <strong>{html.escape(current_value_text)}</strong>; "
                f"expected change: <strong>{html.escape(expected_change_text)}</strong>; "
                f"empirical 80% change interval: {html.escape(interval_text)}; "
                f"target-direction frequency: {probability_text} (not probability of profit); "
                f"natural benchmark: {html.escape(benchmark_label(str(forecast.get('natural_benchmark', 'NOT_EVALUATED'))))} "
                f"[{html.escape(str(forecast.get('natural_benchmark_sensitivity', 'NOT_EVALUATED')))}].</p>"
                "<h4>Why this forecast: attribution and incremental evidence</h4>"
                "<table><thead><tr><th>Feature</th><th>Attribution</th><th>Incremental evidence</th><th>Causal</th></tr></thead>"
                f"<tbody>{attribution_rows}</tbody></table>"
                f"<p class='note'>{html.escape(str(feature.get('interpretation', 'Attribution unavailable.')))}</p>"
                "<h4>Causality assessment</h4>"
                f"<p><strong>{html.escape(str(causality.get('status', 'NOT_EVALUATED')))}</strong> — "
                f"{html.escape(str(causality.get('reason', 'evidence unavailable')))}</p>"
                "<h4>Independent RV lens</h4>"
                f"<p><strong>{html.escape(str(rv_context.get('evaluation_status', 'NOT_EVALUATED')))}</strong> — "
                f"{html.escape(str(rv_context.get('reason', 'evidence unavailable')))}</p>"
                "<h4>Sequential gates</h4>"
                "<table><thead><tr><th>Gate</th><th>Status</th><th>Evidence</th></tr></thead>"
                f"<tbody>{gate_rows}</tbody></table>"
                "<h4>Downstream evaluations</h4>"
                f"<ul>{downstream}</ul>"
                "<h4>Rejected alternatives</h4>"
                "<table><thead><tr><th>Alternative</th><th>Status</th><th>First failed gate</th><th>Reason</th></tr></thead>"
                f"<tbody>{alternative_rows}</tbody></table>"
                f"<p><strong>Next action:</strong> {html.escape(str(card.get('next_action', 'NOT_EVALUATED')))}</p>"
                "</article>"
            )
        return "\n".join(blocks)

    def run(self) -> dict[str, Any]:
        processed = self.config.paths.processed
        outputs = self.config.paths.outputs
        expiry = _read_parquet(processed / "expiry_surfaces.parquet")
        constant = _read_parquet(processed / "constant_maturity.parquet")
        points = _read_parquet(processed / "surface_points.parquet")
        signals = _read_parquet(processed / "signals.parquet")
        feature_events = _read_parquet(processed / "feature_events.parquet")
        diagnostics = _read_parquet(processed / "markouts.parquet")
        diagnostic_summary = _read_parquet(processed / "markout_summary.parquet")
        audit = _read_parquet(processed / "candidate_feasibility_audit.parquet")
        audit_summary = _read_json(outputs / "candidate_feasibility_summary.json")
        decision_summary = _read_json(outputs / "ml_decision_summary.json")
        forecast_summary = _read_json(outputs / "ml_forecast_summary.json")
        benchmark = _read_json(outputs / "economic_benchmark_audit.json")
        worked_case = _read_json(outputs / "historical_worked_case.json")
        cards = self._load_cards()

        summary = self._summary(
            expiry,
            constant,
            signals,
            feature_events,
            diagnostics,
            cards,
            audit,
            audit_summary,
        )
        primary_cards = [card for card in cards if card.get("lens_origin") == "DAILY_ML_FORECAST"]
        analysis_dates = pd.to_datetime(
            [card.get("analysis_date") for card in primary_cards], errors="coerce"
        ).dropna()
        expected_sessions = pd.to_datetime(
            [card.get("expected_latest_session") for card in primary_cards],
            errors="coerce",
        ).dropna()
        persisted_staleness = [
            _safe_float(card.get("staleness_business_days_at_assessment")) for card in primary_cards
        ]
        finite_staleness = [value for value in persisted_staleness if value is not None]
        ml_analysis_date = (
            str(analysis_dates.max().date()) if not analysis_dates.empty else "NOT_EVALUATED"
        )
        expected_latest_session = (
            str(expected_sessions.max().date()) if not expected_sessions.empty else "NOT_EVALUATED"
        )
        staleness_business_days: int | str = (
            int(max(finite_staleness)) if finite_staleness else "NOT_EVALUATED"
        )
        summary.update(
            {
                "ml_source_start": forecast_summary.get("source_start", "NOT_EVALUATED"),
                "ml_source_end": forecast_summary.get("source_end", "NOT_EVALUATED"),
                "ml_analysis_date": ml_analysis_date,
                "ml_expected_latest_session_at_assessment": expected_latest_session,
                "ml_staleness_business_days_at_assessment": staleness_business_days,
                "ml_stored_target_specifications": int(
                    decision_summary.get("decision_specifications", 0)
                ),
                "ml_configured_decision_eligible": int(
                    decision_summary.get("decision_model_eligible", 0)
                ),
                "ml_natural_benchmark_sensitivity_passes": int(
                    benchmark.get("natural_benchmark_sensitivity_passes", 0)
                ),
                "ml_natural_benchmark_sensitivity_failures": int(
                    benchmark.get("natural_benchmark_sensitivity_failures", 0)
                ),
                "ml_provisional_dynamic_driver_pairs": int(
                    decision_summary.get("usable_linear_features", 0)
                ),
                "ml_strong_holdout_driver_pairs": int(
                    decision_summary.get("strong_holdout_significant_linear_features", 0)
                ),
                "ml_live_watch_rows": int(decision_summary.get("live_watch_rows", 0)),
            }
        )
        clean_summary = _clean_public_value(summary)
        (outputs / "summary.json").write_text(
            json.dumps(clean_summary, indent=2, allow_nan=False), encoding="utf-8"
        )

        current_status = str(summary["current_assessment_status"])
        failed_counts = Counter(
            _first_failed_gate(card) for card in cards if _effective_card_status(card) == "NO_TRADE"
        )
        current_detail = (
            f"{summary['review_candidate_cards']} card(s) pass every stored gate and may reach human review."
            if current_status == "REVIEW_CANDIDATE"
            else "No current card passes every stored gate. First failures: "
            + (
                ", ".join(f"{gate} ({count})" for gate, count in failed_counts.items())
                or "artifact unavailable"
            )
            + "."
        )
        audit_status = str(summary["audit_assessment_status"])
        audit_detail = (
            f"{summary['audit_review_candidates']} of {summary['audit_candidates']} archived candidates reach review."
            if audit_status == "REVIEW_CANDIDATE"
            else f"{summary['audit_no_trade']} of {summary['audit_candidates']} archived candidates are NO_TRADE; "
            f"{summary['audit_chronology_failures']} fail chronology."
        )

        benchmark_rows = (
            "".join(
                "<tr>"
                f"<td>{html.escape(str(row.get('target', '')).replace('_repricing', '').replace('_', ' '))}</td>"
                f"<td>{int(row.get('horizon', 0))} session(s)</td>"
                f"<td>{html.escape(str(row.get('economic_benchmark', '')).replace('_', ' '))}</td>"
                f"<td>{'PASS' if row.get('natural_benchmark_sensitivity_pass') else 'FAIL'}</td>"
                "</tr>"
                for row in benchmark.get("configured_eligible_results", [])
            )
            or "<tr><td colspan='4'>Economic benchmark audit unavailable.</td></tr>"
        )

        worked_risk = worked_case.get("risk")
        worked_risk = worked_risk if isinstance(worked_risk, dict) else {}
        worked_structure = worked_case.get("structure")
        worked_structure = worked_structure if isinstance(worked_structure, dict) else {}
        worked_costs = worked_risk.get("costs")
        worked_costs = worked_costs if isinstance(worked_costs, dict) else {}
        worked_breakeven = worked_risk.get("relative_fly_cost_breakeven")
        worked_breakeven = worked_breakeven if isinstance(worked_breakeven, dict) else {}
        worked_hedge = worked_risk.get("relative_fly_hedge_diagnostics")
        worked_hedge = worked_hedge if isinstance(worked_hedge, dict) else {}
        worked_signal = worked_case.get("signal")
        worked_signal = worked_signal if isinstance(worked_signal, dict) else {}
        worked_chronology = worked_case.get("chronology")
        worked_chronology = worked_chronology if isinstance(worked_chronology, dict) else {}
        worked_gates = worked_case.get("gate_assessment")
        worked_gates = worked_gates if isinstance(worked_gates, list) else []
        worked_gate_rows = "".join(
            "<tr>"
            f"<td>{html.escape(str(gate.get('gate', 'NOT_EVALUATED')).replace('_', ' '))}</td>"
            f"<td>{html.escape(str(gate.get('status', 'NOT_EVALUATED')))}</td>"
            f"<td>{html.escape(str(gate.get('evidence', 'NOT_EVALUATED')))}</td>"
            "</tr>"
            for gate in worked_gates
            if isinstance(gate, dict)
        ) or "<tr><td colspan='3'>Worked-case gates unavailable.</td></tr>"
        worked_html = (
            "<section class='panel'><div class='eyebrow'>Independent execution mechanics drill</div>"
            "<h2>RV-z-score selected; not ML-selected</h2>"
            f"<div class='verdict'><strong>{html.escape(str(worked_case.get('assessment_status', 'NO_TRADE')))}.</strong> "
            f"{html.escape(str(worked_case.get('decision', 'Artifact unavailable.')))}</div>"
            f"<p>Case {html.escape(str(worked_signal.get('case_id', 'NOT_EVALUATED')))} "
            f"on {html.escape(str(worked_signal.get('event_date', 'NOT_EVALUATED')))}; first complete later "
            f"quote-review date {html.escape(str(worked_chronology.get('quote_review_date', 'NOT_EVALUATED')))}. "
            f"The eight listed legs use {int(worked_costs.get('option_contracts', 0))} option contracts, "
            f"with estimated crossing and fees of ${float(worked_costs.get('estimated_total_cost_usd', 0.0)):,.0f}. "
            f"Approximate normal residual-fly cost break-even: {float(worked_breakeven.get('approximate_breakeven_relative_fly_vol_points', 0.0)):.2f} vol points.</p>"
            f"<p><strong>Unit contract:</strong> {html.escape(str(worked_structure.get('normal_butterfly_definition', 'NOT_EVALUATED')))}. "
            f"One listed [+1,+1,-1,-1] package represents {float(worked_structure.get('listed_package_normal_butterfly_feature_units', 0.0)):.0f} normal-fly units; "
            f"relative scenarios use {html.escape(str(worked_structure.get('relative_fly_definition', 'NOT_EVALUATED')))} and a disclosed minimum-norm move allocation. "
            f"Historical beta {float(worked_hedge.get('historical_target_on_benchmark_beta', 0.0)):.3f}; "
            f"executed integer-package shape beta {float(worked_hedge.get('executed_shape_beta', 0.0)):.3f} "
            f"(gap {float(worked_hedge.get('executed_shape_beta_minus_historical_beta', 0.0)):+.3f}).</p>"
            "<table><thead><tr><th>Gate</th><th>Status</th><th>Evidence</th></tr></thead>"
            f"<tbody>{worked_gate_rows}</tbody></table>"
            f"<p><strong>Next action:</strong> {html.escape(str(worked_case.get('next_action', 'NOT_EVALUATED')))}</p>"
            "<p class='note'>Feature importance and the daily ML cards did not select or confirm this case. "
            "It is a point-in-time feasibility calculation using locally licensed archived BBOs, "
            "not an order, fill, backtest, expected-return estimate or future-return observation. "
            "Contract identifiers and row-level quotes are withheld; limits are illustrative and not desk-approved.</p>"
            "</section>"
            if worked_case
            else ""
        )

        radar_html = _figure_html(self._radar(signals), first=True)
        surface_html = _figure_html(self._surface(points))
        response_html = _figure_html(self._response_diagnostics(diagnostic_summary))
        audit_html = _figure_html(self._candidate_feasibility(audit))
        report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Energy Options Feature-Based Trade Candidate Monitor</title>
<style>
body{{font-family:Inter,Segoe UI,Arial,sans-serif;max-width:1320px;margin:0 auto;padding:28px;color:#17202a;background:#f6f7f9}}
h1,h2,h3,h4{{color:#102a43}} .hero,.card,.panel{{background:white;border:1px solid #d9e2ec;border-radius:10px;padding:22px;margin:18px 0;box-shadow:0 2px 8px #102a4312}}
.eyebrow{{font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:#486581;font-weight:700}} .lede{{font-size:1.08rem;max-width:980px;line-height:1.55}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}} .kpi{{background:#eaf2f8;padding:14px;border-radius:8px}} .kpi b{{font-size:1.35rem;display:block;margin-top:5px}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}} img{{width:100%;height:auto;border:1px solid #d9e2ec;border-radius:8px}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}} th,td{{padding:8px;border-bottom:1px solid #d9e2ec;text-align:left;vertical-align:top}} th{{background:#f4f7fa}} ul{{line-height:1.55}}
.note{{font-size:.9rem;color:#52606d;line-height:1.5}} .verdict{{background:#fff4e5;border-left:5px solid #d97706;padding:16px 18px;margin-top:16px;border-radius:6px}} a{{color:#155a8a}}
</style></head><body>
<section class="hero"><div class="eyebrow">Energy options trader work sample</div><h1>Energy Options Feature-Based Trade Candidate Monitor</h1>
<p class="lede">The primary path is features to forecast to evidence gates to decision. The weekly RV diagnostic and the z-score execution drill remain separate lenses with no synthetic link.</p>
<div class="verdict"><strong>{current_status}.</strong> {html.escape(current_detail)}</div>
<div class="kpis"><div class="kpi"><span>Natural-benchmark PASS</span><b>{summary["ml_natural_benchmark_sensitivity_passes"]} / {summary["ml_configured_decision_eligible"]}</b></div><div class="kpi"><span>Provisional driver pairs</span><b>{summary["ml_provisional_dynamic_driver_pairs"]}</b><small>{summary["ml_strong_holdout_driver_pairs"]} strong holdout intervals</small></div><div class="kpi"><span>Current ML watches</span><b>{summary["ml_live_watch_rows"]}</b></div><div class="kpi"><span>Review cards</span><b>{summary["review_candidate_cards"]} / {summary["trade_cards"]}</b></div></div></section>

<section class="panel"><div class="eyebrow">Current decision</div><h2>Persisted daily ML candidate cards</h2>
<p>As of {summary["ml_analysis_date"]}; expected session at assessment {summary["ml_expected_latest_session_at_assessment"]}. A directional probability is about the forecast target, not a listed structure. Unknown or incomplete gates fail closed.</p>
{self._candidate_log_html(cards)}
{self._cards_html(cards)}</section>

{worked_html}

<section class="panel"><div class="eyebrow">Predictive evidence</div><h2>ML forecast, natural benchmark and attribution</h2>
<div class="two"><div><img src="../docs/figures/evidence_overview.png" alt="Sequential evidence funnel"><p class="note">Configured evidence, post-hoc sensitivity and current readiness are distinct stages.</p></div><div><img src="../docs/figures/feature_importance_lofo.png" alt="LOFO feature evidence"><p class="note">LOFO and SHAP describe predictive associations; the stored evidence does not establish causality.</p></div></div>
<h3>Natural economic-benchmark sensitivity</h3><p>This post-hoc audit is invalidation-only: FAIL downgrades a claim; PASS cannot newly promote one.</p>
<table><thead><tr><th>Target</th><th>Horizon</th><th>Natural benchmark</th><th>Status</th></tr></thead><tbody>{benchmark_rows}</tbody></table></section>

<section class="panel"><div class="eyebrow">Independent companion lens</div><h2>Weekly RV feature context</h2>
<p>{summary["point_in_time_feature_events"]} events across {summary["point_in_time_event_dates"]} event dates were selected without looking ahead. Of these, {summary["completed_one_week_diagnostics"]} events across {summary["completed_one_week_diagnostic_dates"]} dates have a completed one-observation diagnostic. The two counts differ because the latest causal events do not yet have a future observation.</p>
<div class="kpis"><div class="kpi"><span>Causal events</span><b>{summary["point_in_time_feature_events"]}</b><small>{summary["point_in_time_event_dates"]} event dates</small></div><div class="kpi"><span>Completed 1W diagnostics</span><b>{summary["completed_one_week_diagnostics"]}</b><small>{summary["completed_one_week_diagnostic_dates"]} event dates</small></div><div class="kpi"><span>Direction response</span><b>{_display_rate(summary["one_week_direction_response_rate"])}</b></div><div class="kpi"><span>Median response</span><b>{_display_number(summary["one_week_median_response_vol_points"], suffix=" vol pts")}</b></div><div class="kpi"><span>Mean response</span><b>{_display_number(summary["one_week_mean_response_vol_points"], suffix=" vol pts")}</b></div></div>
<p class="note">Event date and future-observation date are explicit. The negative mean alongside a positive median records severity asymmetry in this feature diagnostic.</p>
{radar_html}{surface_html}{response_html}</section>

<section class="panel"><div class="eyebrow">Separate archive audit</div><h2>Candidate feasibility and human-review boundary</h2>
<div class="verdict"><strong>{audit_status}.</strong> {html.escape(audit_detail)}</div>
<p>This historical audit is not used to override or confirm the current ML cards. Gate statuses are limited to PASS, FAIL and NOT_EVALUATED, and later gates remain NOT_EVALUATED after the first FAIL.</p>
{audit_html}</section>

<section class="panel"><div class="eyebrow">Research controls</div><h2>Validated claims and bounded interpretation</h2>
<ul><li>The current cards, independent RV context and archived feasibility audit are not merged into a synthetic score.</li><li>The post-hoc natural benchmark can only downgrade.</li><li>Attribution and incremental predictive evidence do not establish causality.</li><li>Missing or unknown candidate fields resolve to NO_TRADE.</li><li>REVIEW_CANDIDATE is a human-review boundary, never an order.</li></ul>
<p><a href="validation.json">Market validation</a> · <a href="forecast_validation.json">Forecast validation</a> · <a href="economic_benchmark_audit.json">Economic benchmark audit</a> · <a href="candidate_feasibility_summary.json">Candidate-feasibility summary</a> · <a href="surface_build_manifest.json">Surface provenance</a> · <a href="signal_build_manifest.json">Signal provenance</a></p></section>
</body></html>"""
        report_path = outputs / "report.html"
        report_path.write_text(report, encoding="utf-8")
        return {"summary": clean_summary, "report": str(report_path)}
