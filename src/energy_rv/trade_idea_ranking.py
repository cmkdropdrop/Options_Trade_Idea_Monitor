"""Transparent two-score ranking for classical option-trade research ideas.

The two component scores deliberately answer different questions:

``feature_importance_score``
    Do the current, locally important inputs consistently support the direction
    selected by the frozen feature model?  Exact linear contributions provide
    local importance and coefficient-sign recurrence across temporal folds
    provides a stability weight.  Static market and tenor controls are excluded.

``risk_reward_score``
    How has this same classical package and direction behaved in completed,
    delayed-entry fixed-leg markouts?  This calculation uses no feature or model
    forecast column.  It is an unconditional historical diagnostic, not an
    expected-return estimate and not a side-selection rule.

The overall score is the harmonic mean.  Consequently one strong component cannot
hide a weak one.  Scores rank research rows only; they never override the separate
validation and execution gates.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, Final, Literal

import numpy as np
import pandas as pd

from .trade_idea_interactions import benjamini_hochberg
from .trade_idea_model import (
    TARGET_COLUMN,
    TradeIdeaModelResult,
    TradeIdeaModelSettings,
    _fit_ridge,
    make_purged_expanding_folds,
)

RANKING_METHOD_VERSION: Final = "TWO_SCORE_CLASSIC_TRADES_V1"
FEATURE_SCORE_VERSION: Final = "OOS_LOFO_X_LOCAL_CONTRIBUTION_V1"
RISK_REWARD_SCORE_VERSION: Final = "COMPLETED_FIXED_LEG_MARKOUT_BALANCE_V1"

_STRUCTURAL_GROUPS: Final = frozenset({"structural_control", "contract_context", "control"})
_MEASURED_LONG = "measured_delta_hedged_long_net_pnl_per_gross_vega"
_MEASURED_SHORT = "measured_delta_hedged_short_net_pnl_per_gross_vega"


def _moving_block_ci(
    daily_values: pd.Series,
    *,
    block_days: int,
    replicates: int,
    seed: int,
) -> tuple[float, float, float]:
    clean = pd.to_numeric(daily_values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(clean) < 2:
        return float("nan"), float("nan"), float("nan")
    width = max(1, min(int(block_days), max(len(clean) // 2, 1)))
    rng = np.random.default_rng(seed)
    draws = np.empty(int(replicates), dtype=float)
    for index in range(int(replicates)):
        sampled: list[float] = []
        while len(sampled) < len(clean):
            start = int(rng.integers(0, len(clean)))
            sampled.extend(clean[(start + np.arange(width)) % len(clean)].tolist())
        draws[index] = float(np.mean(sampled[: len(clean)]))
    return (
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        float((np.count_nonzero(draws <= 0.0) + 1) / (len(draws) + 1)),
    )


def run_trade_idea_lofo(
    training_frames: Mapping[str, pd.DataFrame],
    model_result: TradeIdeaModelResult,
    feature_sets: Mapping[str, tuple[str, ...]],
    feature_groups: Mapping[str, str],
    *,
    settings: TradeIdeaModelSettings,
    bootstrap_block_days: int,
    bootstrap_replicates: int,
    fdr_q: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adapt the old linear LOFO audit to the classic-trade Ridge models.

    Each feature is removed and refitted inside the exact same purged outer fold,
    using the alpha selected for the full fold model.  The raw output also stores
    cross-fitted exact local contributions, which let the current feature impulse
    be compared with genuinely later observations.
    """

    if bootstrap_block_days < 1 or bootstrap_replicates < 1:
        raise ValueError("LOFO bootstrap settings must be positive")
    if not 0.0 < fdr_q <= 1.0:
        raise ValueError("LOFO fdr_q must be in (0, 1]")
    raw_rows: list[pd.DataFrame] = []
    coefficient_rows: list[dict[str, Any]] = []
    reference = model_result.predictions.copy()

    for family, frame in training_frames.items():
        features = tuple(feature_sets[family])
        score_features = tuple(
            feature
            for feature in features
            if str(feature_groups.get(feature, "unclassified")) not in _STRUCTURAL_GROUPS
        )
        for horizon, sample in frame.groupby("horizon_sessions", sort=True):
            sample = sample.sort_values(
                ["signal_date", "asset", "tenor_dte"], kind="stable"
            ).reset_index(drop=True)
            folds = make_purged_expanding_folds(sample, settings)
            spec_reference = reference[
                reference["trade_family"].eq(family)
                & reference["horizon_sessions"].eq(int(horizon))
            ]
            for fold in folds:
                train, test = fold.split(sample)
                stored = spec_reference[spec_reference["fold"].eq(fold.fold)].copy()
                if train.empty or test.empty or stored.empty:
                    continue
                stored = stored.set_index("label_id")
                test = test[test["label_id"].isin(stored.index)].copy()
                if test.empty:
                    continue
                stored = stored.loc[test["label_id"]]
                alpha_values = pd.to_numeric(stored["full_alpha"], errors="raise").unique()
                if len(alpha_values) != 1:
                    raise ValueError("one LOFO fold contains multiple full-model alphas")
                alpha = float(alpha_values[0])
                full_preprocessor, full_model = _fit_ridge(train, features, alpha, settings)
                transformed = full_preprocessor.transform(test)
                full_prediction = np.asarray(full_model.predict(transformed), dtype=float)
                stored_prediction = stored["full_prediction"].to_numpy(dtype=float)
                if not np.allclose(full_prediction, stored_prediction, atol=1e-10, rtol=1e-10):
                    raise AssertionError("LOFO full refit does not reproduce stored fold predictions")
                actual = test[TARGET_COLUMN].to_numpy(dtype=float)
                full_coefficients = dict(
                    zip(features, np.asarray(full_model.coef_, dtype=float), strict=True)
                )
                for feature in score_features:
                    keep = tuple(name for name in features if name != feature)
                    reduced_preprocessor, reduced_model = _fit_ridge(
                        train, keep, alpha, settings
                    )
                    reduced_prediction = np.asarray(
                        reduced_model.predict(reduced_preprocessor.transform(test)), dtype=float
                    )
                    local_contribution = (
                        transformed[feature].to_numpy(dtype=float)
                        * float(full_coefficients[feature])
                    )
                    block = test[
                        [
                            "label_id",
                            "signal_date",
                            "asset",
                            "tenor_dte",
                            "trade_family",
                            "horizon_sessions",
                        ]
                    ].copy()
                    block["fold"] = int(fold.fold)
                    block["period"] = fold.period
                    block["feature"] = feature
                    block["feature_group"] = str(
                        feature_groups.get(feature, "unclassified")
                    )
                    block["actual"] = actual
                    block["full_prediction"] = full_prediction
                    block["reduced_prediction"] = reduced_prediction
                    block["loss_difference"] = np.abs(actual - reduced_prediction) - np.abs(
                        actual - full_prediction
                    )
                    block["local_contribution"] = local_contribution
                    raw_rows.append(block)
                    coefficient_rows.append(
                        {
                            "trade_family": family,
                            "horizon_sessions": int(horizon),
                            "fold": int(fold.fold),
                            "period": fold.period,
                            "feature": feature,
                            "coefficient_sign": float(np.sign(full_coefficients[feature])),
                        }
                    )

    raw = pd.concat(raw_rows, ignore_index=True) if raw_rows else pd.DataFrame()
    if raw.empty:
        return raw, pd.DataFrame()
    coefficients = pd.DataFrame(coefficient_rows).drop_duplicates()
    summaries: list[dict[str, Any]] = []
    keys = ["trade_family", "horizon_sessions", "period", "feature", "feature_group"]
    for key, sample in raw.groupby(keys, sort=True):
        daily = sample.groupby("signal_date", sort=True)["loss_difference"].mean()
        seed_payload = "|".join([str(int(seed)), *(str(value) for value in key)]).encode()
        stable_seed = int.from_bytes(hashlib.sha256(seed_payload).digest()[:8], "little") % (
            2**32 - 1
        )
        ci_low, ci_high, p_value = _moving_block_ci(
            daily,
            block_days=bootstrap_block_days,
            replicates=bootstrap_replicates,
            seed=stable_seed,
        )
        fold_edge = sample.groupby("fold", sort=True)["loss_difference"].mean()
        coefficient_sample = coefficients[
            coefficients["trade_family"].eq(str(key[0]))
            & coefficients["horizon_sessions"].eq(int(key[1]))
            & coefficients["period"].eq(str(key[2]))
            & coefficients["feature"].eq(str(key[3]))
        ]["coefficient_sign"]
        sign_stability = (
            float(abs(coefficient_sample.mean())) if not coefficient_sample.empty else 0.0
        )
        summaries.append(
            {
                **dict(zip(keys, key, strict=True)),
                "observations": int(sample["label_id"].nunique()),
                "dates": int(sample["signal_date"].nunique()),
                "folds": int(sample["fold"].nunique()),
                "date_equal_delta_mae": float(daily.mean()),
                "delta_mae_ci_low": ci_low,
                "delta_mae_ci_high": ci_high,
                "positive_bootstrap_p_value": p_value,
                "positive_fold_fraction": float(fold_edge.gt(0.0).mean()),
                "coefficient_sign_stability": sign_stability,
            }
        )
    summary = pd.DataFrame(summaries)
    development = summary["period"].eq("development")
    summary["global_fdr_q_value"] = np.nan
    summary.loc[development, "global_fdr_q_value"] = benjamini_hochberg(
        summary.loc[development, "positive_bootstrap_p_value"]
    )
    summary["development_promoted"] = (
        development
        & summary["delta_mae_ci_low"].gt(0.0)
        & summary["positive_fold_fraction"].ge(0.60)
        & summary["global_fdr_q_value"].le(float(fdr_q))
    )
    holdout = summary[summary["period"].eq("final_holdout")][
        [
            "trade_family",
            "horizon_sessions",
            "feature",
            "date_equal_delta_mae",
            "delta_mae_ci_low",
            "delta_mae_ci_high",
        ]
    ].rename(
        columns={
            "date_equal_delta_mae": "holdout_date_equal_delta_mae",
            "delta_mae_ci_low": "holdout_delta_mae_ci_low",
            "delta_mae_ci_high": "holdout_delta_mae_ci_high",
        }
    )
    summary = summary.merge(
        holdout,
        on=["trade_family", "horizon_sessions", "feature"],
        how="left",
    )
    summary["strong_feature_confirmation"] = summary[
        "development_promoted"
    ] & summary["holdout_delta_mae_ci_low"].gt(0.0)
    summary["replicated_feature_confirmation"] = summary[
        "development_promoted"
    ] & summary["holdout_date_equal_delta_mae"].gt(0.0)
    return raw, summary.sort_values(
        ["trade_family", "horizon_sessions", "period", "date_equal_delta_mae"],
        ascending=[True, True, True, False],
        kind="stable",
    ).reset_index(drop=True)


def lofo_weighted_feature_score(
    oriented_current_contributions: pd.Series,
    lofo_raw: pd.DataFrame,
    lofo_summary: pd.DataFrame,
    feature_groups: Mapping[str, str],
) -> dict[str, Any]:
    """Combine global OOS relevance with the current exact local contributions."""

    development = lofo_summary[lofo_summary["period"].eq("development")].copy()
    if development.empty:
        return {
            "status": "NOT_EVALUATED",
            "score": 0.0,
            "activation_percentile": 0.0,
            "feature_agreement": 0.0,
            "supporting_importance_share": 0.0,
            "opposing_importance_share": 0.0,
            "surface_importance_share": 0.0,
            "context_importance_share": 0.0,
            "features_scored": 0,
            "evidence_badge": "ATTRIBUTION_ONLY",
            "weights": {},
            "method_version": FEATURE_SCORE_VERSION,
        }
    relevance = np.maximum(
        pd.to_numeric(development["date_equal_delta_mae"], errors="coerce").fillna(0.0),
        0.0,
    ) * pd.to_numeric(
        development["coefficient_sign_stability"], errors="coerce"
    ).fillna(0.0).clip(0.0, 1.0)
    development = development.assign(_relevance=relevance)
    positive = development[development["_relevance"].gt(0.0)].copy()
    if positive.empty:
        return {
            "status": "NOT_EVALUATED",
            "score": 0.0,
            "activation_percentile": 0.0,
            "feature_agreement": 0.0,
            "supporting_importance_share": 0.0,
            "opposing_importance_share": 0.0,
            "surface_importance_share": 0.0,
            "context_importance_share": 0.0,
            "features_scored": 0,
            "evidence_badge": "ATTRIBUTION_ONLY",
            "weights": {},
            "method_version": FEATURE_SCORE_VERSION,
        }
    positive["weight"] = positive["_relevance"] / positive["_relevance"].sum()
    weights = dict(zip(positive["feature"].astype(str), positive["weight"], strict=True))
    effects = pd.Series(
        {
            feature: float(oriented_current_contributions.get(feature, 0.0))
            for feature in weights
        },
        dtype=float,
    )
    weighted = effects * pd.Series(weights)
    impulse = float(weighted.sum())
    absolute_impulse = float((effects.abs() * pd.Series(weights)).sum())
    agreement = max(impulse, 0.0) / absolute_impulse if absolute_impulse > 1e-15 else 0.0

    historical = lofo_raw[
        lofo_raw["period"].eq("development")
        & lofo_raw["feature"].isin(weights)
    ].copy()
    historical["_weighted"] = historical["local_contribution"] * historical[
        "feature"
    ].map(weights)
    impulses = historical.groupby("label_id", sort=False)["_weighted"].sum().abs()
    activation = (
        float((1 + impulses.lt(abs(impulse)).sum()) / (len(impulses) + 1))
        if len(impulses)
        else 0.0
    )
    score = _bounded_score(100.0 * activation * agreement)
    absolute_weighted = weighted.abs()
    total = float(absolute_weighted.sum())
    group_series = pd.Series(
        {feature: str(feature_groups.get(feature, "unclassified")) for feature in weights}
    )
    if bool(positive["strong_feature_confirmation"].any()):
        badge = "STRONG"
    elif bool(positive["replicated_feature_confirmation"].any()):
        badge = "REPLICATED"
    elif bool(positive["development_promoted"].any()):
        badge = "DEVELOPMENT_ONLY"
    else:
        badge = "ATTRIBUTION_ONLY"
    return {
        "status": "EVALUATED",
        "score": score,
        "activation_percentile": activation,
        "feature_agreement": agreement,
        "supporting_importance_share": (
            float(absolute_weighted[weighted > 0.0].sum() / total) if total else 0.0
        ),
        "opposing_importance_share": (
            float(absolute_weighted[weighted < 0.0].sum() / total) if total else 0.0
        ),
        "surface_importance_share": (
            float(absolute_weighted[group_series == "surface"].sum() / total)
            if total
            else 0.0
        ),
        "context_importance_share": (
            float(absolute_weighted[group_series == "non_surface"].sum() / total)
            if total
            else 0.0
        ),
        "features_scored": len(weights),
        "evidence_badge": badge,
        "weights": {feature: float(weight) for feature, weight in weights.items()},
        "method_version": FEATURE_SCORE_VERSION,
    }


def _bounded_score(value: float) -> float:
    if not np.isfinite(value):
        raise ValueError("score must be finite")
    return float(np.clip(value, 0.0, 100.0))


def feature_importance_score(
    oriented_contributions: pd.Series,
    coefficient_sign_stability: pd.Series,
    feature_groups: Mapping[str, str],
    *,
    interaction_supported: bool = False,
    oriented_interaction_effect: float = 0.0,
) -> dict[str, Any]:
    """Score current feature support without treating controls as alpha.

    Contributions must already be oriented to the proposed trade side: positive
    supports the trade and negative opposes it.  The main-effect score is

    ``50 * (1 + sum(weight_i * sign(effect_i) * stability_i))``

    where ``weight_i`` is the feature's share of absolute local contribution.
    Thus 50 is mixed/unstable support, 100 is unanimous stable support and zero is
    unanimous stable opposition.  A predeclared interaction receives a 10% weight
    only when its separate out-of-sample test is supported; otherwise it is neutral.
    """

    if not isinstance(oriented_contributions, pd.Series):
        raise TypeError("oriented_contributions must be a pandas Series")
    if not isinstance(coefficient_sign_stability, pd.Series):
        raise TypeError("coefficient_sign_stability must be a pandas Series")

    rows: list[tuple[str, float, float, str]] = []
    for raw_feature, raw_effect in oriented_contributions.items():
        feature = str(raw_feature)
        group = str(feature_groups.get(feature, "unclassified"))
        if group in _STRUCTURAL_GROUPS or feature.startswith("interaction__"):
            continue
        try:
            effect = float(raw_effect)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(effect):
            continue
        stability = float(coefficient_sign_stability.get(feature, 0.0))
        stability = float(np.clip(stability, 0.0, 1.0)) if np.isfinite(stability) else 0.0
        rows.append((feature, effect, stability, group))

    if not rows:
        return {
            "status": "NOT_EVALUATED",
            "score": 0.0,
            "main_effect_score": 0.0,
            "interaction_component": 50.0,
            "supporting_importance_share": 0.0,
            "opposing_importance_share": 0.0,
            "stability_weighted_alignment": 0.0,
            "weighted_sign_stability": 0.0,
            "surface_importance_share": 0.0,
            "context_importance_share": 0.0,
            "features_scored": 0,
            "excluded_structural_controls": True,
            "method_version": FEATURE_SCORE_VERSION,
        }

    effects = np.asarray([row[1] for row in rows], dtype=float)
    absolute = np.abs(effects)
    total = float(absolute.sum())
    if total <= 1e-15:
        return {
            "status": "NOT_EVALUATED",
            "score": 0.0,
            "main_effect_score": 0.0,
            "interaction_component": 50.0,
            "supporting_importance_share": 0.0,
            "opposing_importance_share": 0.0,
            "stability_weighted_alignment": 0.0,
            "weighted_sign_stability": 0.0,
            "surface_importance_share": 0.0,
            "context_importance_share": 0.0,
            "features_scored": len(rows),
            "excluded_structural_controls": True,
            "method_version": FEATURE_SCORE_VERSION,
        }

    weights = absolute / total
    stabilities = np.asarray([row[2] for row in rows], dtype=float)
    alignment = float(np.sum(weights * np.sign(effects) * stabilities))
    main_score = _bounded_score(50.0 * (1.0 + alignment))
    interaction_component = 50.0
    if interaction_supported:
        if not np.isfinite(float(oriented_interaction_effect)):
            raise ValueError("supported interaction effect must be finite")
        interaction_component = (
            100.0
            if float(oriented_interaction_effect) > 0.0
            else 0.0
            if float(oriented_interaction_effect) < 0.0
            else 50.0
        )
    score = _bounded_score(0.90 * main_score + 0.10 * interaction_component)

    groups = np.asarray([row[3] for row in rows], dtype=object)
    supporting_share = float(weights[effects > 0.0].sum())
    opposing_share = float(weights[effects < 0.0].sum())
    return {
        "status": "EVALUATED",
        "score": score,
        "main_effect_score": main_score,
        "interaction_component": interaction_component,
        "supporting_importance_share": supporting_share,
        "opposing_importance_share": opposing_share,
        "stability_weighted_alignment": alignment,
        "weighted_sign_stability": float(np.sum(weights * stabilities)),
        "surface_importance_share": float(weights[groups == "surface"].sum()),
        "context_importance_share": float(weights[groups == "non_surface"].sum()),
        "features_scored": len(rows),
        "excluded_structural_controls": True,
        "method_version": FEATURE_SCORE_VERSION,
    }


def model_independent_risk_reward_score(
    labels: pd.DataFrame,
    *,
    family: str,
    asset: str,
    tenor_dte: int,
    horizon_sessions: int,
    side: Literal["LONG", "SHORT"],
    as_of: str | pd.Timestamp,
    minimum_observations: int = 30,
    bootstrap_replicates: int = 1_000,
    bootstrap_block_observations: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Build an unconditional reward/risk diagnostic from completed markouts.

    The proposed side is supplied by the feature model before this function is
    called.  The function never compares LONG with SHORT and deliberately refuses
    to read a prediction, feature, or target column.  Only the separately retained
    fixed-leg, daily-delta-hedged net markout for that side is used.
    """

    if side not in {"LONG", "SHORT"}:
        raise ValueError("side must be LONG or SHORT")
    if minimum_observations < 1:
        raise ValueError("minimum_observations must be positive")
    if bootstrap_replicates < 1 or bootstrap_block_observations < 1:
        raise ValueError("risk/reward bootstrap settings must be positive")
    pnl_column = _MEASURED_LONG if side == "LONG" else _MEASURED_SHORT
    required = {
        "trade_family",
        "asset",
        "tenor_dte",
        "horizon_sessions",
        "exit_date",
        "executable",
        pnl_column,
    }
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"risk/reward labels are missing required columns: {missing}")

    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_localize(None)
    cutoff = cutoff.normalize()
    exit_dates = pd.to_datetime(labels["exit_date"], errors="coerce", utc=True)
    exit_dates = exit_dates.dt.tz_convert(None).dt.normalize()
    eligible = (
        labels["trade_family"].astype(str).eq(str(family))
        & labels["asset"].astype(str).eq(str(asset))
        & pd.to_numeric(labels["tenor_dte"], errors="coerce").eq(int(tenor_dte))
        & pd.to_numeric(labels["horizon_sessions"], errors="coerce").eq(
            int(horizon_sessions)
        )
        & labels["executable"].eq(True)  # noqa: E712
        & exit_dates.le(cutoff)
    )
    if "chronology_pass" in labels:
        eligible &= labels["chronology_pass"].eq(True)  # noqa: E712
    outcome_frame = labels.loc[eligible, ["exit_date", pnl_column]].copy()
    outcome_frame["_exit_date"] = exit_dates.loc[eligible]
    outcome_frame["_outcome"] = pd.to_numeric(outcome_frame[pnl_column], errors="coerce")
    outcome_frame = outcome_frame[
        np.isfinite(outcome_frame["_outcome"].to_numpy(dtype=float))
    ].sort_values(["_exit_date", "_outcome"], kind="stable")
    outcomes = outcome_frame["_outcome"].astype(float)
    observations = int(len(outcomes))

    empty = {
        "status": "NOT_EVALUATED",
        "score": 0.0,
        "point_score": 0.0,
        "score_interval_low": 0.0,
        "score_interval_high": 0.0,
        "observations": observations,
        "minimum_observations": int(minimum_observations),
        "reward_component": 0.0,
        "risk_component": 0.0,
        "reward_to_risk_ratio": 0.0,
        "positive_outcome_rate": 0.0,
        "average_gain_when_positive": 0.0,
        "average_loss_when_negative": 0.0,
        "mean_net_markout": 0.0,
        "p10_net_markout": 0.0,
        "median_net_markout": 0.0,
        "p90_net_markout": 0.0,
        "unit": "vol points per gross entry vega",
        "side_fixed_before_outcome_analysis": True,
        "model_or_feature_inputs_used": False,
        "method_version": RISK_REWARD_SCORE_VERSION,
    }
    if observations < minimum_observations:
        return empty

    values = outcomes.to_numpy(dtype=float)
    gains = np.maximum(values, 0.0)
    losses = np.maximum(-values, 0.0)
    reward = float(gains.mean())
    risk = float(losses.mean())
    denominator = reward + risk
    if denominator <= 1e-15:
        return empty
    positive = values[values > 0.0]
    negative = values[values < 0.0]
    ratio = reward / risk if risk > 1e-15 else 1_000_000.0
    point_score = _bounded_score(100.0 * reward / denominator)
    width = max(1, min(int(bootstrap_block_observations), max(len(values) // 2, 1)))
    rng = np.random.default_rng(seed)
    draws = np.empty(int(bootstrap_replicates), dtype=float)
    for index in range(int(bootstrap_replicates)):
        sampled: list[float] = []
        while len(sampled) < len(values):
            start = int(rng.integers(0, len(values)))
            sampled.extend(values[(start + np.arange(width)) % len(values)].tolist())
        draw = np.asarray(sampled[: len(values)], dtype=float)
        draw_reward = float(np.maximum(draw, 0.0).mean())
        draw_risk = float(np.maximum(-draw, 0.0).mean())
        draw_total = draw_reward + draw_risk
        draws[index] = 100.0 * draw_reward / draw_total if draw_total > 1e-15 else 0.0
    score_low = float(np.quantile(draws, 0.10))
    score_high = float(np.quantile(draws, 0.90))
    return {
        **empty,
        "status": "EVALUATED",
        # The displayed ranking score is deliberately conservative.  The point
        # estimate and uncertainty range remain visible alongside it.
        "score": _bounded_score(score_low),
        "point_score": point_score,
        "score_interval_low": _bounded_score(score_low),
        "score_interval_high": _bounded_score(score_high),
        "reward_component": reward,
        "risk_component": risk,
        "reward_to_risk_ratio": float(ratio),
        "positive_outcome_rate": float(np.mean(values > 0.0)),
        "average_gain_when_positive": float(positive.mean()) if len(positive) else 0.0,
        "average_loss_when_negative": float(-negative.mean()) if len(negative) else 0.0,
        "mean_net_markout": float(values.mean()),
        "p10_net_markout": float(np.quantile(values, 0.10)),
        "median_net_markout": float(np.median(values)),
        "p90_net_markout": float(np.quantile(values, 0.90)),
    }


def harmonic_opportunity_score(feature_score: float, risk_reward_score: float) -> float:
    """Return the balanced overall score; zero in either component fails closed."""

    feature = _bounded_score(float(feature_score))
    risk_reward = _bounded_score(float(risk_reward_score))
    if feature <= 0.0 or risk_reward <= 0.0:
        return 0.0
    return _bounded_score(2.0 * feature * risk_reward / (feature + risk_reward))


def assign_horizon_ranks(candidates: list[dict[str, Any]]) -> None:
    """Mutate candidates with deterministic within-horizon ranks."""

    by_horizon: dict[int, list[dict[str, Any]]] = {}
    for candidate in candidates:
        horizon = int(candidate["horizon_sessions"])
        ranking = candidate.get("ranking")
        if not isinstance(ranking, dict):
            raise ValueError("candidate is missing ranking details")
        by_horizon.setdefault(horizon, []).append(candidate)

    for horizon, rows in by_horizon.items():
        del horizon
        ordered = sorted(
            rows,
            key=lambda row: (
                -float(row["ranking"]["overall_score"]),
                -float(row["ranking"]["feature_importance_score"]),
                -float(row["ranking"]["risk_reward_score"]),
                str(row["candidate_id"]),
            ),
        )
        universe = len(ordered)
        for rank, candidate in enumerate(ordered, start=1):
            candidate["ranking"]["rank"] = rank
            candidate["ranking"]["universe_size"] = universe
            candidate["ranking"]["method_version"] = RANKING_METHOD_VERSION
