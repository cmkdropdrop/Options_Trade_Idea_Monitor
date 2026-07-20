"""End-to-end local Surface Monitor + Classic Trade Idea Generator."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import trade_labels as trade_labels_module
from .config import MonitorConfig
from .presentation import feature_label
from .trade_idea_data import TradeIdeaDataBundle, build_local_trade_idea_datasets
from .trade_idea_evidence import validate_trade_idea_models
from .trade_idea_feature_sets import (
    FAMILY_FEATURE_SETS,
    feature_role_map,
    validate_family_feature_sets,
)
from .trade_idea_interactions import (
    PREDECLARED_INTERACTIONS,
    benjamini_hochberg,
    current_interaction_effect,
    interaction_feature_name,
    interaction_input_features,
    run_predeclared_interaction_test,
)
from .trade_idea_model import (
    TradeIdeaModelResult,
    TradeIdeaModelSettings,
    fit_trade_idea_models,
    prepare_trade_idea_frame,
)
from .trade_idea_publication import write_trade_idea_research_artifacts
from .trade_idea_ranking import (
    RANKING_METHOD_VERSION,
    assign_horizon_ranks,
    harmonic_opportunity_score,
    lofo_weighted_feature_score,
    model_independent_risk_reward_score,
    run_trade_idea_lofo,
)
from .trade_idea_report import write_trade_idea_report
from .trade_idea_surface import (
    SURFACE_MEASURES,
    build_current_surface_monitor,
    candidate_surface_state,
    with_classic_surface_measures,
)
from .trade_idea_surface_fit import (
    build_current_surface_fit_diagnostics,
    write_surface_fit_diagnostic_figure,
)
from .trade_idea_targets import (
    TARGET_KIND,
    build_classic_surface_repricing_labels,
)
from .trade_labels import TradeLabelSettings

ASSET_LABELS = {"LO": "WTI", "ON": "Henry Hub"}
PUBLIC_UNIT = "vol points per gross vega"


@dataclass(slots=True)
class TradeIdeaPipelineResult:
    summary: dict[str, Any]
    model_result: TradeIdeaModelResult
    model_evidence: pd.DataFrame
    interaction_evidence: pd.DataFrame
    interaction_predictions: pd.DataFrame
    lofo_raw: pd.DataFrame
    lofo_summary: pd.DataFrame
    current_research: pd.DataFrame
    public_candidates: list[dict[str, Any]]
    surface_monitor: dict[str, Any]
    data_bundle: TradeIdeaDataBundle


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _label_cache_fingerprint(
    source: Path, settings: TradeLabelSettings
) -> tuple[str, dict[str, Any]]:
    files = {
        name: source / name
        for name in (
            "skew_ml_feature_panel.parquet",
            "option_snapshots.parquet",
            "futures_context.parquet",
        )
    }
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"label-cache sources are missing: {missing}")
    payload = {
        "cache_contract_version": 1,
        "sources": {name: _sha256(path) for name, path in files.items()},
        "trade_label_code_sha256": _sha256(Path(trade_labels_module.__file__)),
        "settings": asdict(settings),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest(), payload


def _json_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _model_settings(config: MonitorConfig) -> TradeIdeaModelSettings:
    raw = config.trade_ideas
    return TradeIdeaModelSettings(
        min_train_dates=int(raw["min_train_dates"]),
        min_train_rows=int(raw.get("min_train_rows", raw["min_train_dates"])),
        test_dates=int(raw["test_dates"]),
        embargo_dates=int(raw["embargo_days"]),
        ridge_alphas=tuple(float(value) for value in raw["ridge_alphas"]),
        inner_validation_fraction=float(raw["inner_validation_fraction"]),
        inner_min_validation_dates=int(raw["inner_min_validation_dates"]),
        inner_min_train_dates=int(raw["inner_min_train_dates"]),
        winsor_lower_quantile=float(raw["winsor_lower_quantile"]),
        winsor_upper_quantile=float(raw["winsor_upper_quantile"]),
        conservative_cost_quantile=float(raw["cost_quantile"]),
        min_cost_group_rows=20,
        final_holdout_start=str(raw["final_holdout_start"]),
    )


def _label_settings(config: MonitorConfig) -> TradeLabelSettings:
    raw = config.trade_ideas
    return TradeLabelSettings(
        horizons=tuple(int(value) for value in raw["horizons"]),
        families=tuple(str(value) for value in raw["families"]),
        tenors=tuple(int(value) for value in raw["tenors"]),
        option_fee_per_contract=float(raw["option_fee_per_contract"]),
        futures_fee_per_contract=float(raw["futures_fee_per_contract"]),
    )


def _quality_eligible_labels(
    labels: pd.DataFrame, panel: pd.DataFrame, minimum_quality: float
) -> tuple[pd.DataFrame, dict[str, int]]:
    quality = panel[["analysis_date", "asset", "tenor_dte", "quality_score"]].copy()
    quality["analysis_date"] = pd.to_datetime(quality["analysis_date"]).dt.normalize()
    work = labels.copy()
    work["signal_date"] = pd.to_datetime(work["signal_date"]).dt.normalize()
    joined = work.merge(
        quality,
        left_on=["signal_date", "asset", "tenor_dte"],
        right_on=["analysis_date", "asset", "tenor_dte"],
        how="left",
        validate="many_to_one",
    )
    missing_quality = int(joined["quality_score"].isna().sum())
    target_available = joined.get(
        "surface_target_available", pd.Series(True, index=joined.index)
    ).eq(True)  # noqa: E712
    entry_quality = pd.to_numeric(
        joined.get("surface_entry_quality", minimum_quality), errors="coerce"
    )
    exit_quality = pd.to_numeric(
        joined.get("surface_exit_quality", minimum_quality), errors="coerce"
    )
    eligible_mask = (
        joined["executable"].eq(True)  # noqa: E712
        & joined["quality_score"].ge(float(minimum_quality))
        & target_available
        & entry_quality.ge(float(minimum_quality))
        & exit_quality.ge(float(minimum_quality))
    )
    eligible = joined[eligible_mask].drop(columns=["analysis_date", "quality_score"])
    coverage = {
        "generated_rows": int(len(work)),
        "executable_rows": int(work["executable"].eq(True).sum()),  # noqa: E712
        "surface_target_available_rows": int(target_available.sum()),
        "surface_target_quality_rows": int(
            (target_available & entry_quality.ge(minimum_quality) & exit_quality.ge(minimum_quality)).sum()
        ),
        "quality_eligible_rows": int(len(eligible)),
        "missing_quality_rows": missing_quality,
    }
    return eligible.reset_index(drop=True), coverage


def _combine_model_results(results: list[TradeIdeaModelResult]) -> TradeIdeaModelResult:
    def concat(attribute: str) -> pd.DataFrame:
        frames = [getattr(result, attribute) for result in results]
        frames = [frame for frame in frames if not frame.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    models: dict[tuple[str, int, str], Any] = {}
    for result in results:
        overlap = set(models).intersection(result.final_models)
        if overlap:
            raise ValueError(f"duplicate final trade models: {sorted(overlap)}")
        models.update(result.final_models)
    return TradeIdeaModelResult(
        predictions=concat("predictions"),
        metrics=concat("metrics"),
        coefficients=concat("coefficients"),
        folds=concat("folds"),
        specifications=concat("specifications"),
        final_models=models,
    )


def _fit_family_models(
    labels: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    families: tuple[str, ...],
    settings: TradeIdeaModelSettings,
) -> TradeIdeaModelResult:
    results: list[TradeIdeaModelResult] = []
    for family in families:
        specification = FAMILY_FEATURE_SETS[family]
        family_labels = labels[labels["trade_family"].eq(family)].copy()
        results.append(
            fit_trade_idea_models(
                family_labels,
                panel,
                surface_features=specification.surface_model,
                full_features=specification.full_model,
                settings=settings,
            )
        )
    return _combine_model_results(results)


def _run_interactions(
    labels: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    settings: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    evidence_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    training_frames: dict[str, pd.DataFrame] = {}
    for family, specs in PREDECLARED_INTERACTIONS.items():
        specification = FAMILY_FEATURE_SETS[family]
        family_labels = labels[labels["trade_family"].eq(family)].copy()
        frame = prepare_trade_idea_frame(
            family_labels,
            panel,
            full_features=tuple(
                dict.fromkeys(
                    (
                        *specification.full_model,
                        *interaction_input_features(family),
                    )
                )
            ),
            surface_features=specification.surface_model,
        )
        training_frames[family] = frame
        for horizon in sorted(family_labels["horizon_sessions"].unique()):
            for spec in specs:
                result, predictions = run_predeclared_interaction_test(
                    frame,
                    family=family,
                    horizon=int(horizon),
                    spec=spec,
                    settings=settings,
                    ridge_alpha=float(
                        settings.get("predeclared_interaction_ridge_alpha", 10.0)
                    ),
                    seed=seed,
                )
                evidence_rows.append(result)
                if not predictions.empty:
                    predictions = predictions.copy()
                    predictions["trade_family"] = family
                    predictions["horizon_sessions"] = int(horizon)
                    predictions["interaction_id"] = spec.interaction_id
                    prediction_rows.append(predictions)
    evidence = pd.DataFrame(evidence_rows)
    if not evidence.empty:
        evidence["fdr_q_value"] = benjamini_hochberg(
            evidence["development_one_sided_p_value"]
        )
        evidence["evidence_status"] = np.where(
            evidence["development_edge_ci_low"].gt(0.0)
            & evidence["holdout_mae_edge"].gt(0.0)
            & evidence["fdr_q_value"].le(float(settings.get("fdr_q", 0.10))),
            "SUPPORTED",
            "NOT_SUPPORTED",
        )
    predictions = (
        pd.concat(prediction_rows, ignore_index=True)
        if prediction_rows
        else pd.DataFrame()
    )
    return evidence, predictions, training_frames


def _expected_latest_session(assessment_date: date | str | pd.Timestamp) -> pd.Timestamp:
    value = pd.Timestamp(assessment_date).normalize()
    while value.weekday() >= 5:
        value -= pd.Timedelta(days=1)
    return value


def _business_lag(latest: pd.Timestamp, expected: pd.Timestamp) -> int:
    if latest >= expected:
        return 0
    return int(np.busday_count(latest.date(), expected.date()))


def _surface_state_label(state: dict[str, Any]) -> str:
    percentile = _json_number(state.get("historical_percentile"))
    robust_z = _json_number(state.get("robust_z"))
    unusual = str(state["state_label"]) == "UNUSUAL_SURFACE_STATE"
    prefix = "unusual surface state" if unusual else "within historical range"
    percentile_text = f"{percentile:.0%} percentile" if percentile is not None else "percentile unavailable"
    z_text = f"robust z {robust_z:+.2f}" if robust_z is not None else "robust z unavailable"
    return f"{prefix}; {percentile_text}, {z_text}; descriptive context only"


def _validation_card(row: pd.Series) -> dict[str, Any]:
    def period(name: str, status: bool) -> dict[str, Any]:
        full = float(row[f"{name}_mean_date_equal_mae"] - row[f"{name}_date_equal_mae"])
        surface = float(
            row[f"{name}_mean_date_equal_mae"]
            - row[f"{name}_surface_date_equal_mae"]
        )
        return {
            "full_model_edge": full,
            "surface_only_edge": surface,
            "uplift": full - surface,
            "status": "PASS" if bool(status) else "FAIL",
        }

    return {
        "unit": "date-equal MAE improvement",
        "development": period("development", bool(row["development_predictive_gate"])),
        "holdout": period("holdout", bool(row["holdout_confirmation_gate"])),
    }


def _sequential_gates(raw: list[tuple[str, bool, str]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    stopped = False
    for name, passed, evidence in raw:
        if stopped:
            status = "NOT_EVALUATED"
            text = "Stopped after the first failed gate."
        elif passed:
            status = "PASS"
            text = evidence
        else:
            status = "FAIL"
            text = evidence
            stopped = True
        rows.append({"gate": name, "status": status, "evidence": text})
    return rows


def _candidate_question(family: str, side: str, asset: str, tenor: int) -> str:
    measure = SURFACE_MEASURES[family].display_name.lower()
    direction = "increase" if side == "LONG" else "decrease"
    if family == "atm_calendar_30x90":
        return f"Will {asset} 90D ATM volatility richen versus 30D over this horizon?" if side == "LONG" else f"Will {asset} 30D ATM volatility richen versus 90D over this horizon?"
    return f"Will {asset} {tenor}D {measure} {direction} enough to clear conservative cost?"


def _next_action(gates: list[dict[str, str]]) -> str:
    failure = next((row["gate"] for row in gates if row["status"] == "FAIL"), "NONE")
    actions = {
        "input_quality": "Refresh the surface and require the configured quality floor before review.",
        "model_validation": "Keep this family in research; add new completed outcomes before refitting.",
        "natural_economic_benchmark": "Do not promote the model until it beats zero and prior-mean references.",
        "provisional_feature_evidence": "Retain as surface context only; external features or their pair add no robust OOS value yet.",
        "fees_and_cost_limits": "Wait for a larger forecast or lower quoted cost; do not force an expression.",
        "forecast_freshness": "Refresh the local surface/features, rerun the same frozen specification, then review again.",
    }
    return actions.get(
        failure,
        "Map role-only legs to fresh listed quotes and complete human risk review; never auto-submit.",
    )


def _feature_group_map() -> dict[str, str]:
    groups = feature_role_map()
    for specs in PREDECLARED_INTERACTIONS.values():
        for spec in specs:
            groups[interaction_feature_name(spec)] = "predeclared_interaction"
    return groups


def _candidate_for_row(
    row: pd.Series,
    *,
    current: pd.DataFrame,
    model_result: TradeIdeaModelResult,
    evidence: pd.Series,
    interactions: pd.DataFrame,
    interaction_training: pd.DataFrame,
    lofo_raw: pd.DataFrame,
    lofo_summary: pd.DataFrame,
    historical_labels: pd.DataFrame,
    interaction_ridge_alpha: float,
    surface_monitor: dict[str, Any],
    feature_groups: dict[str, str],
    interval_lower: float,
    interval_upper: float,
    require_positive_net_interval: bool,
    max_staleness: int,
    expected_latest: pd.Timestamp,
    risk_reward_minimum_observations: int,
    risk_reward_bootstrap_replicates: int,
    risk_reward_bootstrap_block_observations: int,
    random_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    family = str(row["trade_family"])
    horizon = int(row["horizon_sessions"])
    asset = str(row["asset"])
    tenor = int(row["tenor_dte"])
    full = model_result.get_model(family, horizon, "full")
    surface = model_result.get_model(family, horizon, "surface_only")
    full_raw = float(full.predict(current)[0])
    surface_raw = float(surface.predict(current)[0])
    direction = 1.0 if full_raw >= 0.0 else -1.0
    side = "LONG" if direction > 0 else "SHORT"
    adjusted = full.cost_adjusted_predictions(current).iloc[0]
    cost = float(adjusted["conservative_cost_per_gross_vega"])
    gross = abs(full_raw)
    surface_oriented = direction * surface_raw
    net = gross - cost

    residuals = model_result.predictions[
        model_result.predictions["trade_family"].eq(family)
        & model_result.predictions["horizon_sessions"].eq(horizon)
        & model_result.predictions["asset"].eq(asset)
        & model_result.predictions["tenor_dte"].eq(tenor)
    ]["full_residual"].dropna()
    if len(residuals) < 30:
        residuals = model_result.predictions[
            model_result.predictions["trade_family"].eq(family)
            & model_result.predictions["horizon_sessions"].eq(horizon)
        ]["full_residual"].dropna()
    oriented_distribution = direction * (full_raw + residuals.to_numpy(dtype=float))
    net_distribution = oriented_distribution - cost
    lower = float(np.quantile(net_distribution, interval_lower))
    upper = float(np.quantile(net_distribution, interval_upper))
    lower = min(lower, net)
    upper = max(upper, net)
    directional_probability = float(np.mean(oriented_distribution > 0.0))

    contributions, _, reconstructed = full.additive_contributions(current)
    if not np.isclose(float(reconstructed[0]), full_raw, atol=1e-10, rtol=1e-10):
        raise AssertionError("current Ridge contributions do not reconstruct prediction")
    oriented_contributions = contributions.iloc[0].astype(float) * direction
    pair_rows = interactions[
        interactions["trade_family"].eq(family)
        & interactions["horizon_sessions"].eq(horizon)
    ].copy()
    pair_spec = PREDECLARED_INTERACTIONS[family][0]
    selected_pair = pair_rows[
        pair_rows["interaction_id"].eq(pair_spec.interaction_id)
    ].iloc[0]
    pair_training = interaction_training[
        interaction_training["horizon_sessions"].eq(horizon)
    ].copy()
    pair_diagnostic = current_interaction_effect(
        pair_training,
        current,
        spec=pair_spec,
        ridge_alpha=interaction_ridge_alpha,
    )
    interaction_effect = direction * float(
        pair_diagnostic["local_product_term_effect"]
    )
    pair_supported = str(selected_pair["evidence_status"]) == "SUPPORTED"

    non_pair = oriented_contributions[
        ~oriented_contributions.index.str.startswith("interaction__")
    ]
    absolute_order = list(non_pair.abs().sort_values(ascending=False).index)
    ordered = absolute_order[:4]
    contextual = [
        feature
        for feature in absolute_order
        if feature_groups.get(feature) == "non_surface"
    ][:3]
    for feature in contextual:
        if feature not in ordered:
            ordered.append(feature)
    primary_field = SURFACE_MEASURES[family].field
    primary_options = (
        ["atm_iv_90", "atm_iv_30"]
        if family == "atm_calendar_30x90"
        else [primary_field]
    )
    for feature in primary_options:
        if feature in non_pair and feature not in ordered:
            ordered.append(feature)
            break
    ordered = ordered[:8]
    coefficient_rows = model_result.coefficients[
        model_result.coefficients["trade_family"].eq(family)
        & model_result.coefficients["horizon_sessions"].eq(horizon)
        & model_result.coefficients["model"].eq("full_ridge")
        & ~model_result.coefficients["is_final_fit"]
    ]
    sign_stability = coefficient_rows.assign(
        _sign=np.sign(coefficient_rows["standardized_coefficient"])
    ).groupby("feature")["_sign"].mean().abs()
    candidate_lofo_raw = lofo_raw[
        lofo_raw["trade_family"].eq(family)
        & lofo_raw["horizon_sessions"].eq(horizon)
    ].copy()
    candidate_lofo_summary = lofo_summary[
        lofo_summary["trade_family"].eq(family)
        & lofo_summary["horizon_sessions"].eq(horizon)
    ].copy()
    feature_score = lofo_weighted_feature_score(
        oriented_contributions,
        candidate_lofo_raw,
        candidate_lofo_summary,
        feature_groups,
    )
    candidate_seed_payload = f"{random_seed}|{family}|{asset}|{tenor}|{horizon}|{side}".encode()
    candidate_seed = int.from_bytes(
        hashlib.sha256(candidate_seed_payload).digest()[:8], "little"
    ) % (2**32 - 1)
    risk_reward = model_independent_risk_reward_score(
        historical_labels,
        family=family,
        asset=asset,
        tenor_dte=tenor,
        horizon_sessions=horizon,
        side=side,
        as_of=surface_monitor["as_of"],
        minimum_observations=risk_reward_minimum_observations,
        bootstrap_replicates=risk_reward_bootstrap_replicates,
        bootstrap_block_observations=risk_reward_bootstrap_block_observations,
        seed=candidate_seed,
    )
    overall_score = harmonic_opportunity_score(
        float(feature_score["score"]), float(risk_reward["score"])
    )
    lofo_development = candidate_lofo_summary[
        candidate_lofo_summary["period"].eq("development")
    ].set_index("feature")
    feature_effects: list[dict[str, Any]] = []
    for feature in ordered:
        effect = float(non_pair[feature])
        stability = float(sign_stability.get(feature, 0.0))
        group = feature_groups.get(feature, "control")
        status = (
            "STRONG"
            if feature in lofo_development.index
            and bool(lofo_development.loc[feature, "strong_feature_confirmation"])
            else "PROVISIONAL"
            if feature in lofo_development.index
            and bool(lofo_development.loc[feature, "replicated_feature_confirmation"])
            else "ATTRIBUTION_ONLY"
        )
        role = "CONTEXT_ONLY" if abs(effect) < 1e-12 else "SUPPORTS" if effect > 0 else "OPPOSES"
        observed = current.iloc[0].get(feature)
        observed_state: float | str = (
            float(observed)
            if isinstance(observed, (int, float, np.integer, np.floating))
            and np.isfinite(float(observed))
            else "missing; training median used"
        )
        feature_effects.append(
            {
                "label": f"{feature_label(feature)} ({group.replace('_', ' ')})",
                "observed_state": observed_state,
                "effect": effect,
                "role": role,
                "evidence_status": status,
                "importance_weight": float(feature_score["weights"].get(feature, 0.0)),
                "lofo_development_edge": (
                    float(lofo_development.loc[feature, "date_equal_delta_mae"])
                    if feature in lofo_development.index
                    else 0.0
                ),
                "fold_sign_stability": stability,
            }
        )

    current_surface = candidate_surface_state(
        surface_monitor, asset=asset, tenor_dte=tenor, family=family
    )
    quality_pass = float(current_surface["quality_score"]) >= float(row["quality_floor"])
    validation = _validation_card(evidence)
    development_pass = bool(evidence["development_predictive_gate"])
    holdout_pass = bool(evidence["holdout_confirmation_gate"])
    benchmark_pass = (
        float(evidence["development_oos_r2_vs_zero"]) > 0.0
        and float(evidence["development_oos_r2_vs_expanding_mean"]) > 0.0
        and float(evidence["holdout_oos_r2_vs_zero"]) > 0.0
        and float(evidence["holdout_oos_r2_vs_expanding_mean"]) > 0.0
    )
    non_surface_pass = bool(evidence["non_surface_incremental_gate"])
    feature_pass = non_surface_pass
    edge_pass = (
        net > 0.0
        and (lower > 0.0 or not require_positive_net_interval)
        and directional_probability >= float(row["probability_threshold"])
    )
    latest = pd.Timestamp(surface_monitor["as_of"])
    lag = _business_lag(latest, expected_latest)
    freshness_pass = lag <= int(max_staleness)
    interval_coverage = 100.0 * (interval_upper - interval_lower)
    validation_evidence = (
        f"Development {'PASS' if development_pass else 'FAIL'}; fixed holdout "
        f"{'PASS' if holdout_pass else 'FAIL'} under the declared predictive gates."
    )
    benchmark_evidence = (
        "Positive OOS R-squared versus both zero repricing and the expanding prior mean "
        f"in Development and holdout: {'PASS' if benchmark_pass else 'FAIL'}."
    )
    feature_evidence = (
        f"Full-vs-surface Development MAE edge "
        f"{float(evidence['development_full_vs_surface_mae_edge']):+.4f} "
        f"(95% CI {float(evidence['development_full_vs_surface_edge_ci_low']):+.4f} to "
        f"{float(evidence['development_full_vs_surface_edge_ci_high']):+.4f}); "
        f"holdout edge {float(evidence['holdout_full_vs_surface_mae_edge']):+.4f}; "
        f"incremental feature gate {'PASS' if non_surface_pass else 'FAIL'}. "
        f"Separate pair test {selected_pair['interaction_id']} is "
        f"{selected_pair['evidence_status']} (q={float(selected_pair['fdr_q_value']):.3f})."
    )
    raw_gates = [
        (
            "input_quality",
            quality_pass,
            f"Current surface quality {float(current_surface['quality_score']):.3f}; floor {float(row['quality_floor']):.2f}.",
        ),
        (
            "model_validation",
            development_pass and holdout_pass,
            validation_evidence,
        ),
        (
            "natural_economic_benchmark",
            benchmark_pass,
            benchmark_evidence,
        ),
        (
            "provisional_feature_evidence",
            feature_pass,
            feature_evidence,
        ),
        (
            "fees_and_cost_limits",
            edge_pass,
            f"Gross {gross:+.3f} minus conservative cost {cost:.3f} = {net:+.3f}; "
            f"{interval_coverage:.0f}% net interval {lower:+.3f} to {upper:+.3f}.",
        ),
        (
            "forecast_freshness",
            freshness_pass,
            f"Surface date {latest.date().isoformat()}; expected session {expected_latest.date().isoformat()}; lag {lag} business day(s).",
        ),
        (
            "listed_contract_mapping",
            True,
            "Classical role-only legs are predefined; exact listed contracts still require human quote review.",
        ),
    ]
    gates = _sequential_gates(raw_gates)
    evidence_status = (
        "STRONG"
        if development_pass and holdout_pass and feature_pass and edge_pass
        else "PROVISIONAL"
        if development_pass and holdout_pass and non_surface_pass
        else "ATTRIBUTION_ONLY"
        if development_pass and holdout_pass
        else "FAILED"
    )
    state = _surface_state_label(current_surface)
    input_a = current.iloc[0].get(pair_spec.feature_a)
    input_b = current.iloc[0].get(pair_spec.feature_b)
    interaction_state = (
        f"{feature_label(pair_spec.feature_a)}={float(input_a):+.3g}; "
        f"{feature_label(pair_spec.feature_b)}={float(input_b):+.3g}"
        if np.isfinite(float(input_a)) and np.isfinite(float(input_b))
        else "one current input is missing; training-median treatment applies"
    )
    candidate_id = f"{asset}-{tenor}D-{family.upper()}-{horizon}S"
    candidate = {
        "candidate_id": candidate_id,
        "as_of": latest.date().isoformat(),
        "asset": ASSET_LABELS.get(asset, asset),
        "tenor_dte": tenor,
        "horizon_sessions": horizon,
        "trade": {
            "family": family,
            "side": side,
            "trader_question": _candidate_question(
                family, side, ASSET_LABELS.get(asset, asset), tenor
            ),
        },
        "ranking": {
            "rank": 0,
            "universe_size": 0,
            "overall_score": overall_score,
            "feature_importance_score": float(feature_score["score"]),
            "risk_reward_score": float(risk_reward["score"]),
            "feature_importance": feature_score,
            "risk_reward": risk_reward,
            "balanced_score_method": "harmonic_mean",
            "ranking_does_not_override_gates": True,
            "method_version": RANKING_METHOD_VERSION,
        },
        "current_surface": {
            "metric": str(current_surface["measure"]),
            "value": float(current_surface["value"]) * 100.0,
            "unit": "vol points",
            "state_label": state,
            "quality_status": "PASS" if quality_pass else "FAIL",
        },
        "forecast": {
            "gross_forecast": gross,
            "estimated_cost": cost,
            "net_edge": net,
            "net_interval_low": lower,
            "net_interval_high": upper,
            "directional_probability": directional_probability,
            "surface_only_forecast": surface_oriented,
            "model_uplift": gross - surface_oriented,
            "unit": PUBLIC_UNIT,
        },
        "feature_effects": feature_effects,
        "interaction": {
            "label": f"{feature_label(pair_spec.feature_a)} × {feature_label(pair_spec.feature_b)}",
            "predeclared": True,
            "observed_state": interaction_state,
            "effect": interaction_effect,
            "interpretation": (
                f"{pair_spec.market_hypothesis} This diagnostic product-term effect is "
                "from the separate pair model and is not included in the main forecast. "
                f"Separate OOS pair status: {selected_pair['evidence_status']}."
            ),
            "evidence_status": "PROVISIONAL" if pair_supported else "FAILED",
        },
        "evidence_status": evidence_status,
        "model_validation": validation,
        "gates": gates,
        "freshness": {
            "status": "FRESH" if freshness_pass else "STALE",
            "expected_latest_session": expected_latest.date().isoformat(),
            "business_day_lag": lag,
            "evidence": raw_gates[5][2],
        },
        "next_action": _next_action(gates),
    }
    flat = {
        "candidate_id": candidate_id,
        "analysis_date": latest,
        "trade_family": family,
        "asset": asset,
        "tenor_dte": tenor,
        "horizon_sessions": horizon,
        "preferred_side": side,
        "full_gross_prediction": full_raw,
        "surface_only_gross_prediction": surface_raw,
        "selected_direction_gross_prediction": gross,
        "conservative_cost_per_gross_vega": cost,
        "selected_net_prediction": net,
        "net_interval_low": lower,
        "net_interval_high": upper,
        "directional_probability": directional_probability,
        "current_surface_value": float(current_surface["value"]),
        "current_surface_quality": float(current_surface["quality_score"]),
        "model_evidence_gate": bool(evidence["model_evidence_gate"]),
        "non_surface_incremental_gate": non_surface_pass,
        "interaction_evidence_gate": pair_supported,
        "cost_adjusted_edge_gate": edge_pass,
        "freshness_gate": freshness_pass,
        "first_failed_gate": next(
            (gate["gate"] for gate in gates if gate["status"] == "FAIL"), "NONE"
        ),
        "feature_importance_score": float(feature_score["score"]),
        "risk_reward_score": float(risk_reward["score"]),
        "overall_score": overall_score,
        "risk_reward_observations": int(risk_reward["observations"]),
        "risk_reward_point_score": float(risk_reward["point_score"]),
        "feature_evidence_badge": str(feature_score["evidence_badge"]),
    }
    return candidate, flat


def _public_surface_monitor(
    monitor: dict[str, Any], selected_candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    selected_ids = {candidate["candidate_id"] for candidate in selected_candidates}
    nodes = []
    for node in monitor["nodes"]:
        nodes.append(
            {
                "asset": ASSET_LABELS.get(str(node["asset"]), str(node["asset"])),
                "tenor_dte": int(node["tenor_dte"]),
                "quality_score": float(node["quality_score"]),
                "measures": [
                    {
                        "trade_family": measure["trade_family"],
                        "measure": measure["measure"],
                        "value_vol_points": float(measure["value"]) * 100.0,
                        "historical_percentile": _json_number(
                            measure["historical_percentile"]
                        ),
                        "robust_z_context_only": _json_number(measure["robust_z"]),
                        "state_label": measure["state_label"],
                        "used_as_trade_selector": False,
                        "used_in_published_candidate": any(
                            candidate_id in selected_ids
                            and candidate_id.startswith(f"{node['asset']}-{node['tenor_dte']}D-")
                            and measure["trade_family"].upper() in candidate_id
                            for candidate_id in selected_ids
                        ),
                    }
                    for measure in node["measures"]
                ],
            }
        )
    fit_diagnostics = monitor.get("fit_diagnostics")
    if not isinstance(fit_diagnostics, dict):
        raise ValueError("current surface monitor is missing fit diagnostics")
    if fit_diagnostics.get("as_of") != monitor.get("as_of"):
        raise ValueError("surface fit diagnostics and surface monitor have different as_of dates")
    return {
        "as_of": monitor["as_of"],
        "role": "CURRENT_SURFACE_DESCRIPTION_NOT_TRADE_SELECTOR",
        "interpretation": monitor["interpretation"],
        "nodes": nodes,
        "fit_diagnostics": fit_diagnostics,
    }


class ClassicTradeIdeaPipeline:
    """Build all labels, models, pair tests, current candidates and public outputs locally."""

    def __init__(
        self,
        config: MonitorConfig,
        *,
        assessment_date: date | str | pd.Timestamp | None = None,
    ) -> None:
        self.config = config
        self.assessment_date = assessment_date or pd.Timestamp.now().date()

    def run(self) -> TradeIdeaPipelineResult:
        raw = self.config.trade_ideas
        families = tuple(str(value) for value in raw["families"])
        horizons = tuple(int(value) for value in raw["horizons"])
        interval_lower = float(raw["interval_lower"])
        interval_upper = float(raw["interval_upper"])
        if not 0.0 <= interval_lower < interval_upper <= 1.0:
            raise ValueError("trade_ideas interval quantiles must be ordered inside [0, 1]")
        source = Path(str(raw["local_source_dir"]))
        source = (
            source.resolve()
            if source.is_absolute()
            else (self.config.paths.root / source).resolve()
        )
        label_settings = _label_settings(self.config)
        cache_fingerprint, cache_inputs = _label_cache_fingerprint(
            source, label_settings
        )
        label_cache = self.config.paths.processed / "trade_idea_labels_cache.parquet"
        cache_metadata = self.config.paths.processed / "trade_idea_labels_cache.json"
        prebuilt_labels: pd.DataFrame | None = None
        if label_cache.is_file() and cache_metadata.is_file():
            stored = json.loads(cache_metadata.read_text(encoding="utf-8"))
            if stored.get("fingerprint") == cache_fingerprint:
                prebuilt_labels = pd.read_parquet(label_cache)
        bundle = build_local_trade_idea_datasets(
            families,
            horizons,
            feature_set="all",
            processed_root=source,
            label_settings=label_settings,
            label_output_path=(label_cache if prebuilt_labels is None else None),
            prebuilt_labels=prebuilt_labels,
        )
        if prebuilt_labels is None:
            _write_json(
                {
                    "fingerprint": cache_fingerprint,
                    "inputs": cache_inputs,
                    "rows": int(len(bundle.labels)),
                    "cache_file": label_cache.name,
                },
                cache_metadata,
            )
        feature_panel = with_classic_surface_measures(bundle.feature_panel)
        validate_family_feature_sets(feature_panel)
        surface_labels = build_classic_surface_repricing_labels(
            bundle.labels, feature_panel
        )
        eligible_labels, label_coverage = _quality_eligible_labels(
            surface_labels,
            feature_panel,
            float(raw["min_quality"]),
        )
        model_result = _fit_family_models(
            eligible_labels,
            feature_panel,
            families=families,
            settings=_model_settings(self.config),
        )
        evidence = validate_trade_idea_models(
            model_result.predictions,
            settings=raw,
            seed=int(self.config.raw["project"]["random_seed"]),
        )
        interactions, interaction_predictions, interaction_training = _run_interactions(
            eligible_labels,
            feature_panel,
            settings=raw,
            seed=int(self.config.raw["project"]["random_seed"]),
        )
        lofo_raw, lofo_summary = run_trade_idea_lofo(
            interaction_training,
            model_result,
            {
                family: FAMILY_FEATURE_SETS[family].full_model
                for family in families
            },
            _feature_group_map(),
            settings=_model_settings(self.config),
            bootstrap_block_days=int(raw.get("bootstrap_block_days", 10)),
            bootstrap_replicates=int(raw.get("bootstrap_replicates", 1_000)),
            fdr_q=float(raw.get("fdr_q", 0.10)),
            seed=int(self.config.raw["project"]["random_seed"]),
        )
        monitor = build_current_surface_monitor(feature_panel)
        fit_diagnostics = build_current_surface_fit_diagnostics(
            bundle.current_option_snapshots,
            as_of=monitor["as_of"],
            bins=int(raw.get("surface_fit_public_bins", 10)),
            curve_points=int(raw.get("surface_fit_curve_points", 81)),
        )
        monitor["fit_diagnostics"] = fit_diagnostics
        write_surface_fit_diagnostic_figure(
            fit_diagnostics,
            self.config.paths.root / "docs" / "figures" / "volatility_surface_fit.png",
        )
        latest = pd.Timestamp(monitor["as_of"])
        expected = _expected_latest_session(self.assessment_date)
        feature_groups = _feature_group_map()
        candidates: list[dict[str, Any]] = []
        flat_rows: list[dict[str, Any]] = []
        for family in families:
            current_panel = feature_panel
            current_rows = current_panel[
                pd.to_datetime(current_panel["analysis_date"]).dt.normalize().eq(latest)
            ].copy()
            if family == "atm_calendar_30x90":
                current_rows = current_rows[current_rows["tenor_dte"].eq(60)]
            for horizon in horizons:
                evidence_row = evidence[
                    evidence["trade_family"].eq(family)
                    & evidence["horizon_sessions"].eq(horizon)
                ].iloc[0]
                for _, current in current_rows.groupby(["asset", "tenor_dte"], sort=True):
                    current = current.head(1)
                    scaffold = pd.Series(
                        {
                            "trade_family": family,
                            "horizon_sessions": horizon,
                            "asset": current.iloc[0]["asset"],
                            "tenor_dte": current.iloc[0]["tenor_dte"],
                            "quality_floor": float(raw["min_quality"]),
                            "probability_threshold": float(
                                raw["current_min_direction_probability"]
                            ),
                        }
                    )
                    candidate, flat = _candidate_for_row(
                        scaffold,
                        current=current,
                        model_result=model_result,
                        evidence=evidence_row,
                        interactions=interactions,
                        interaction_training=interaction_training[family],
                        lofo_raw=lofo_raw,
                        lofo_summary=lofo_summary,
                        historical_labels=eligible_labels,
                        interaction_ridge_alpha=float(
                            raw["predeclared_interaction_ridge_alpha"]
                        ),
                        surface_monitor=monitor,
                        feature_groups=feature_groups,
                        interval_lower=interval_lower,
                        interval_upper=interval_upper,
                        require_positive_net_interval=bool(
                            raw["current_require_positive_net_interval"]
                        ),
                        max_staleness=int(raw["max_staleness_business_days"]),
                        expected_latest=expected,
                        risk_reward_minimum_observations=int(
                            raw.get("risk_reward_minimum_observations", 30)
                        ),
                        risk_reward_bootstrap_replicates=int(
                            raw.get("risk_reward_bootstrap_replicates", 1_000)
                        ),
                        risk_reward_bootstrap_block_observations=int(
                            raw.get("risk_reward_bootstrap_block_observations", 10)
                        ),
                        random_seed=int(self.config.raw["project"]["random_seed"]),
                    )
                    candidates.append(candidate)
                    flat_rows.append(flat)
        assign_horizon_ranks(candidates)
        ranking_by_id = {
            str(candidate["candidate_id"]): candidate["ranking"] for candidate in candidates
        }
        current_research = pd.DataFrame(flat_rows)
        current_research["rank"] = current_research["candidate_id"].map(
            lambda candidate_id: int(ranking_by_id[str(candidate_id)]["rank"])
        )
        current_research["ranking_universe_size"] = current_research["candidate_id"].map(
            lambda candidate_id: int(ranking_by_id[str(candidate_id)]["universe_size"])
        )
        current_research = current_research.sort_values(
            ["horizon_sessions", "rank", "candidate_id"],
            ascending=[True, True, True],
            kind="stable",
        )
        candidate_by_id = {candidate["candidate_id"]: candidate for candidate in candidates}
        primary_horizon = int(raw.get("primary_horizon_sessions", horizons[0]))
        if primary_horizon not in horizons:
            raise ValueError("primary_horizon_sessions must be one of trade_ideas.horizons")
        public_pool = current_research[
            current_research["horizon_sessions"].eq(primary_horizon)
        ]
        selected_ids = public_pool.sort_values(
            ["rank", "candidate_id"], ascending=[True, True], kind="stable"
        )["candidate_id"].tolist()
        public_candidates = [candidate_by_id[candidate_id] for candidate_id in selected_ids]
        write_trade_idea_report(public_candidates, self.config.paths.outputs)
        public_surface = _public_surface_monitor(monitor, public_candidates)
        _write_json(
            public_surface, self.config.paths.outputs / "current_surface_monitor.json"
        )

        processed = self.config.paths.processed
        publication = write_trade_idea_research_artifacts(
            processed,
            labels=surface_labels,
            oos_predictions=model_result.predictions,
            metrics_evidence=evidence,
            coefficients=model_result.coefficients,
            interactions=interactions,
            current_candidate_research_rows=current_research,
            source_provenance=bundle.provenance_manifest,
        )
        _atomic_parquet(
            model_result.folds, processed / "trade_idea_model_folds.parquet"
        )
        _atomic_parquet(
            interaction_predictions,
            processed / "trade_idea_interaction_predictions.parquet",
        )
        _atomic_parquet(lofo_raw, processed / "trade_idea_lofo_raw.parquet")
        _atomic_parquet(lofo_summary, processed / "trade_idea_lofo_summary.parquet")
        summary = {
            "product_role": "SURFACE_MONITOR_AND_CLASSIC_TRADE_IDEA_GENERATOR",
            "as_of": monitor["as_of"],
            "databento_requests": 0,
            "source_kind": "four_existing_local_artifacts",
            "model_target_kind": TARGET_KIND,
            "model_target_description": (
                "Delayed-entry change in the classic trade's quoted surface quantity; "
                "a linearized repricing measure, not realized strategy P&L."
            ),
            "trade_families": len(families),
            "horizons": list(horizons),
            "primary_horizon_sessions": primary_horizon,
            "diagnostic_horizons": [
                horizon for horizon in horizons if horizon != primary_horizon
            ],
            "model_specifications": int(len(evidence)),
            "development_predictive_passes": int(
                evidence["development_predictive_gate"].sum()
            ),
            "holdout_confirmation_passes": int(
                evidence["holdout_confirmation_gate"].sum()
            ),
            "non_surface_incremental_passes": int(
                evidence["non_surface_incremental_gate"].sum()
            ),
            "fully_validated_model_specifications": int(
                evidence["model_evidence_gate"].sum()
            ),
            "predeclared_interaction_tests": int(len(interactions)),
            "supported_predeclared_interactions": int(
                interactions["evidence_status"].eq("SUPPORTED").sum()
            ),
            "multiplicity_screen_boundary": (
                "Benjamini-Hochberg-adjusted uncentered bootstrap sign frequencies are "
                "exploratory multiplicity screens, not formal false-discovery-rate control."
            ),
            "model_evidence": [
                {
                    "trade_family": str(row.trade_family),
                    "horizon_sessions": int(row.horizon_sessions),
                    "development": {
                        "r2_vs_expanding_mean": _json_number(
                            row.development_oos_r2_vs_expanding_mean
                        ),
                        "r2_vs_zero": _json_number(row.development_oos_r2_vs_zero),
                        "rank_ic": _json_number(row.development_rank_ic),
                        "predictive_gate": bool(row.development_predictive_gate),
                    },
                    "fixed_holdout": {
                        "r2_vs_expanding_mean": _json_number(
                            row.holdout_oos_r2_vs_expanding_mean
                        ),
                        "r2_vs_zero": _json_number(row.holdout_oos_r2_vs_zero),
                        "rank_ic": _json_number(row.holdout_rank_ic),
                        "predictive_gate": bool(row.holdout_confirmation_gate),
                    },
                    "context_vs_surface": {
                        "development_mae_edge": _json_number(
                            row.development_full_vs_surface_mae_edge
                        ),
                        "development_95pct_ci_low": _json_number(
                            row.development_full_vs_surface_edge_ci_low
                        ),
                        "development_95pct_ci_high": _json_number(
                            row.development_full_vs_surface_edge_ci_high
                        ),
                        "holdout_mae_edge": _json_number(
                            row.holdout_full_vs_surface_mae_edge
                        ),
                        "incremental_gate": bool(row.non_surface_incremental_gate),
                    },
                    "all_model_gates": bool(row.model_evidence_gate),
                }
                for row in evidence.sort_values(
                    ["trade_family", "horizon_sessions"]
                ).itertuples(index=False)
            ],
            "interaction_evidence": [
                {
                    "trade_family": str(row.trade_family),
                    "horizon_sessions": int(row.horizon_sessions),
                    "interaction_id": str(row.interaction_id),
                    "development_mae_edge": _json_number(row.development_mae_edge),
                    "development_95pct_ci_low": _json_number(
                        row.development_edge_ci_low
                    ),
                    "development_95pct_ci_high": _json_number(
                        row.development_edge_ci_high
                    ),
                    "fdr_q_value": _json_number(row.fdr_q_value),
                    "holdout_mae_edge": _json_number(row.holdout_mae_edge),
                    "status": str(row.evidence_status),
                }
                for row in interactions.sort_values(
                    ["trade_family", "horizon_sessions", "interaction_id"]
                ).itertuples(index=False)
            ],
            "frozen_feature_sets": {
                family: {
                    "surface_and_structure": list(specification.surface_model),
                    "additional_context": list(specification.contextual_features),
                    "predeclared_pairs": [
                        [pair.feature_a, pair.feature_b]
                        for pair in PREDECLARED_INTERACTIONS[family]
                    ],
                }
                for family, specification in FAMILY_FEATURE_SETS.items()
            },
            "current_research_rows": int(len(current_research)),
            "published_candidates": int(len(public_candidates)),
            "surface_fit_diagnostics": {
                "as_of": fit_diagnostics["as_of"],
                "method_version": fit_diagnostics["method_version"],
                **fit_diagnostics["aggregate"],
                "role": (
                    "listed-expiry in-sample calibration and approximate LOO stability; "
                    "not forecast validation or an arbitrage-free-surface claim"
                ),
            },
            "ranking": {
                "method_version": RANKING_METHOD_VERSION,
                "primary_universe_size": int(len(public_candidates)),
                "trade_specific_lofo_tests": int(len(lofo_summary)),
                "development_promoted_features": int(
                    lofo_summary["development_promoted"].sum()
                ),
                "replicated_features": int(
                    lofo_summary["replicated_feature_confirmation"].sum()
                ),
                "strong_features": int(
                    lofo_summary["strong_feature_confirmation"].sum()
                ),
                "lofo_promotion_boundary": (
                    "Promotion uses an exploratory BH-adjusted bootstrap sign-frequency "
                    "screen plus interval and fold criteria; it is not a causal or formal "
                    "false-discovery-rate claim."
                ),
                "feature_score": (
                    "positive Development LOFO relevance times current exact Ridge "
                    "contribution, adjusted for fold sign stability, activation and agreement"
                ),
                "risk_reward_score": (
                    "conservative lower-decile bootstrap score from completed historical "
                    "fixed-leg delta-hedged markouts; no model or feature inputs"
                ),
                "overall_score": "harmonic mean of the two independent 0-100 component scores",
                "gate_role": "ranking prioritizes research review and never overrides NO_TRADE gates",
            },
            "label_coverage": label_coverage,
            "feature_counts": {
                "surface": len(
                    {
                        feature
                        for spec in FAMILY_FEATURE_SETS.values()
                        for feature in spec.surface_state
                    }
                ),
                "controls": len(
                    {
                        feature
                        for spec in FAMILY_FEATURE_SETS.values()
                        for feature in spec.structural_controls
                    }
                ),
                "non_surface": len(
                    {
                        feature
                        for spec in FAMILY_FEATURE_SETS.values()
                        for feature in spec.contextual_features
                    }
                ),
            },
            "selection_rule": (
                f"All {primary_horizon}-session classic candidates are published and ranked; "
                "other horizons are diagnostics. Feature evidence and unconditional package "
                "economics remain separate scores; historical outcomes never choose the side."
            ),
            "claim_boundary": (
                "Research candidate generator, not an order system and not a strategy backtest."
            ),
            "local_research_validation_passed": bool(
                publication.validation_payload["validation"]["passed"]
            ),
            "outputs": {
                "primary_report": "README.md",
                "candidate_table": "outputs/classic_trade_ideas.csv",
                "public_candidates": "outputs/classic_trade_ideas.json",
                "surface_monitor": "outputs/current_surface_monitor.json",
                "surface_fit_figure": "docs/figures/volatility_surface_fit.png",
            },
        }
        _write_json(summary, self.config.paths.outputs / "trade_idea_validation.json")
        return TradeIdeaPipelineResult(
            summary=summary,
            model_result=model_result,
            model_evidence=evidence,
            interaction_evidence=interactions,
            interaction_predictions=interaction_predictions,
            lofo_raw=lofo_raw,
            lofo_summary=lofo_summary,
            current_research=current_research,
            public_candidates=public_candidates,
            surface_monitor=public_surface,
            data_bundle=bundle,
        )


def run_trade_idea_pipeline(
    config: MonitorConfig,
    *,
    assessment_date: date | str | pd.Timestamp | None = None,
) -> TradeIdeaPipelineResult:
    """Convenience entry point for the local-only monitor and idea generator."""

    return ClassicTradeIdeaPipeline(
        config, assessment_date=assessment_date
    ).run()
