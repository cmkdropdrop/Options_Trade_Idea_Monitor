from __future__ import annotations

import json
import logging
import math
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error

from .config import MonitorConfig
from .economic_benchmarks import audit_economic_benchmarks
from .forecast import (
    IDENTIFIERS,
    LEGACY_STATE_TARGETS,
    STATE_TARGETS,
    FittedFold,
    NumericPreprocessor,
    TargetScaler,
    _atomic_parquet,
    _benjamini_hochberg,
    _block_rank_null,
    _business_staleness,
    _expected_latest_session,
    _fit_full_fold,
    _latest_distribution,
    _point_metrics,
    _prepare_forecast_data,
    _probability_for_point_direction,
    _probability_metrics,
    _safe_spearman,
    _stable_seed,
    _write_json,
    add_sequential_distribution_forecasts,
    expanding_date_folds,
)

LOGGER = logging.getLogger(__name__)

PREDICTIVE_MODELS = ("xgboost", "trader_ridge", "elastic_net")
BASELINE_MODELS = ("historical_mean", "zero_change")
ALL_DECISION_MODELS = (*PREDICTIVE_MODELS, *BASELINE_MODELS)


@dataclass(frozen=True)
class StandardizedPreprocessor:
    """Training-only winsorization, imputation and standardization for linear models."""

    numeric: NumericPreprocessor
    means: dict[str, float]
    scales: dict[str, float]

    @property
    def features(self) -> list[str]:
        return self.numeric.features

    @classmethod
    def fit(cls, frame: pd.DataFrame, features: list[str]) -> StandardizedPreprocessor:
        numeric = NumericPreprocessor.fit(frame, features)
        transformed = numeric.transform(frame)
        means = transformed.mean().fillna(0.0)
        scales = transformed.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
        return cls(numeric=numeric, means=means.to_dict(), scales=scales.to_dict())

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        transformed = self.numeric.transform(frame)
        for feature in self.features:
            transformed[feature] = (transformed[feature] - self.means[feature]) / self.scales[
                feature
            ]
        return transformed


@dataclass
class FittedLinearFold:
    model: Ridge | ElasticNet
    preprocessor: StandardizedPreprocessor
    scaler: TargetScaler
    features: list[str]
    model_name: str
    hyperparameters: dict[str, float]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        transformed = self.preprocessor.transform(frame)[self.features]
        return self.scaler.decode(self.model.predict(transformed))

    def additive_values(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Exact interventional linear SHAP values around the training-feature mean."""
        transformed = self.preprocessor.transform(frame)[self.features]
        coefficients = np.asarray(self.model.coef_, dtype=float)
        values = transformed.to_numpy(dtype=float) * coefficients * self.scaler.scale
        base = np.full(
            len(frame),
            self.scaler.center + float(self.model.intercept_) * self.scaler.scale,
        )
        return transformed, values, base


def _project_seed(config: MonitorConfig) -> int:
    return int(config.raw.get("project", {}).get("random_seed", 42))


def _decision_features(
    data: pd.DataFrame,
    features: list[str],
    feature_groups: dict[str, str],
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    output = data.copy()
    output["target_current_value"] = output["current_value"]
    decision_features = [*features, "target_current_value"]
    decision_groups = {**feature_groups, "target_current_value": "target_history"}
    return output, decision_features, decision_groups


def trader_feature_names(
    target: str,
    features: list[str],
    sample: pd.DataFrame,
) -> list[str]:
    """Pre-specified parsimonious benchmark: target state/dynamics plus contract context."""
    selected: list[str] = []
    state_definition = STATE_TARGETS.get(target) or LEGACY_STATE_TARGETS.get(target)
    if state_definition is not None:
        metric = state_definition[0]
        selected.append("target_current_value")
        selected.extend(
            feature
            for feature in features
            if feature.startswith(f"{metric}_change")
            or (metric == "residual_skew" and feature == "residual_skew_robust_z")
        )
    elif target == "total_variance_risk_premium":
        selected.extend(
            [
                "truncated_total_implied_variance",
                "iv_minus_rv_20",
                "realized_vol_3",
                "realized_vol_5",
                "realized_vol_10",
                "realized_vol_20",
                "futures_log_return",
            ]
        )
    elif target == "downside_variance_risk_premium":
        selected.extend(
            [
                "truncated_downside_implied_variance",
                "downside_semivariance_20",
                "realized_vol_3",
                "realized_vol_5",
                "realized_vol_10",
                "realized_vol_20",
                "futures_log_return",
            ]
        )
    selected.extend(["asset_is_gas", "tenor_30", "tenor_60"])
    available = []
    for feature in dict.fromkeys(selected):
        if feature in features and feature in sample and not sample[feature].isna().all():
            available.append(feature)
    if not available:
        raise ValueError(f"No trader benchmark feature is available for {target}")
    return available


def broad_linear_feature_names(target: str, features: list[str]) -> list[str]:
    """Return broad linear features without a duplicate current-target alias."""
    state_definition = STATE_TARGETS.get(target) or LEGACY_STATE_TARGETS.get(target)
    if state_definition is None:
        return [feature for feature in features if feature != "target_current_value"]
    target_metric = state_definition[0]
    if target_metric in features and "target_current_value" in features:
        return [feature for feature in features if feature != target_metric]
    return list(features)


def _linear_candidates(model_name: str, config: MonitorConfig) -> list[dict[str, float]]:
    settings = config.forecast
    if model_name == "trader_ridge":
        return [
            {"alpha": float(alpha)}
            for alpha in settings.get("benchmark_ridge_alphas", [0.1, 1.0, 10.0, 100.0])
        ]
    if model_name == "elastic_net":
        return [
            {"alpha": float(alpha), "l1_ratio": float(ratio)}
            for alpha in settings.get("benchmark_elasticnet_alphas", [0.001, 0.01, 0.05])
            for ratio in settings.get("benchmark_elasticnet_l1_ratios", [0.1, 0.5, 0.9])
        ]
    raise ValueError(f"Unsupported linear model: {model_name}")


def _make_linear_model(
    model_name: str,
    hyperparameters: dict[str, float],
    config: MonitorConfig,
) -> Ridge | ElasticNet:
    if model_name == "trader_ridge":
        return Ridge(alpha=float(hyperparameters["alpha"]))
    if model_name == "elastic_net":
        return ElasticNet(
            alpha=float(hyperparameters["alpha"]),
            l1_ratio=float(hyperparameters["l1_ratio"]),
            max_iter=int(config.forecast.get("benchmark_linear_max_iter", 20_000)),
            tol=1e-7,
            selection="cyclic",
        )
    raise ValueError(f"Unsupported linear model: {model_name}")


def _inner_temporal_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(train["analysis_date"]).unique()))
    validation_dates = max(15, int(round(0.15 * len(dates))))
    if len(dates) <= validation_dates:
        return train.iloc[0:0], train.iloc[0:0]
    validation_start = dates[-validation_dates]
    inner = train[
        train["analysis_date"].lt(validation_start) & train["future_date"].lt(validation_start)
    ]
    validation = train[train["analysis_date"].ge(validation_start)]
    return inner, validation


def fit_linear_fold(
    train: pd.DataFrame,
    features: list[str],
    model_name: str,
    config: MonitorConfig,
) -> FittedLinearFold:
    """Tune on a purged inner time split, then refit preprocessing and model on outer train."""
    candidates = _linear_candidates(model_name, config)
    inner, validation = _inner_temporal_split(train)
    best = candidates[0]
    if len(inner) >= 50 and len(validation) >= 20:
        inner_preprocessor = StandardizedPreprocessor.fit(inner, features)
        inner_scaler = TargetScaler.fit(inner["target_value"])
        transformed_inner = inner_preprocessor.transform(inner)[features]
        transformed_validation = inner_preprocessor.transform(validation)[features]
        scored: list[tuple[float, int, dict[str, float]]] = []
        for order, candidate in enumerate(candidates):
            model = _make_linear_model(model_name, candidate, config)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(
                    transformed_inner,
                    inner_scaler.encode(inner["target_value"]),
                )
            prediction = inner_scaler.decode(model.predict(transformed_validation))
            scored.append(
                (
                    float(mean_absolute_error(validation["target_value"], prediction)),
                    order,
                    candidate,
                )
            )
        best = min(scored, key=lambda value: (value[0], value[1]))[2]
    preprocessor = StandardizedPreprocessor.fit(train, features)
    scaler = TargetScaler.fit(train["target_value"])
    model = _make_linear_model(model_name, best, config)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(preprocessor.transform(train)[features], scaler.encode(train["target_value"]))
    return FittedLinearFold(
        model=model,
        preprocessor=preprocessor,
        scaler=scaler,
        features=features,
        model_name=model_name,
        hyperparameters=best,
    )


def _linear_specification(
    sample: pd.DataFrame,
    target: str,
    horizon: int,
    decision_features: list[str],
    decision_groups: dict[str, str],
    config: MonitorConfig,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_rows: list[pd.DataFrame] = []
    coefficient_rows: list[dict[str, Any]] = []
    trader_features = trader_feature_names(target, decision_features, sample)
    model_features = {
        "trader_ridge": trader_features,
        "elastic_net": broad_linear_feature_names(target, decision_features),
    }
    for _fold_index, fold in enumerate(
        expanding_date_folds(sample["analysis_date"], config, horizon)
    ):
        test_start = pd.Timestamp(fold["test_dates"].min())
        train = sample[
            sample["analysis_date"].isin(fold["train_dates"]) & sample["future_date"].lt(test_start)
        ].copy()
        test = sample[sample["analysis_date"].isin(fold["test_dates"])].copy()
        if len(train) < 60 or len(test) < 10:
            continue
        baseline = np.full(len(test), float(train["target_value"].mean()))
        for model_index, (model_name, features) in enumerate(model_features.items()):
            fitted = fit_linear_fold(train, features, model_name, config)
            prediction = fitted.predict(test)
            frame = test[
                [
                    "target_row_id",
                    "analysis_date",
                    "future_date",
                    "asset",
                    "tenor_dte",
                    "target_family",
                    "target_unit",
                    "target_kind",
                    "current_value",
                    "quality_score",
                ]
            ].copy()
            frame["target"] = target
            frame["horizon"] = int(horizon)
            frame["fold"] = str(fold["fold"])
            frame["is_final_holdout"] = bool(fold["is_final_holdout"])
            frame["actual"] = test["target_value"].to_numpy(dtype=float)
            frame["prediction"] = prediction
            frame["baseline_prediction"] = baseline
            frame["target_scale"] = fitted.scaler.scale
            frame["model"] = model_name
            frame["model_feature_count"] = len(features)
            frame["selected_hyperparameters"] = json.dumps(fitted.hyperparameters, sort_keys=True)
            frame["model_seed_base"] = seed + model_index
            prediction_rows.append(frame)
            coefficients = np.asarray(fitted.model.coef_, dtype=float)
            scaled = coefficients * fitted.scaler.scale
            absolute = np.abs(scaled)
            rank = pd.Series(absolute).rank(method="min", ascending=False).to_numpy()
            for feature_index, feature in enumerate(features):
                coefficient_rows.append(
                    {
                        "target": target,
                        "horizon": int(horizon),
                        "model": model_name,
                        "fold": str(fold["fold"]),
                        "period": (
                            "final_holdout" if bool(fold["is_final_holdout"]) else "development"
                        ),
                        "feature": feature,
                        "feature_group": decision_groups[feature],
                        "standardized_coefficient": float(scaled[feature_index]),
                        "raw_coefficient": float(
                            scaled[feature_index] / fitted.preprocessor.scales[feature]
                        ),
                        "abs_standardized_coefficient": float(absolute[feature_index]),
                        "coefficient_rank": float(rank[feature_index]),
                        "feature_train_mean": fitted.preprocessor.means[feature],
                        "feature_train_scale": fitted.preprocessor.scales[feature],
                        "target_scale": fitted.scaler.scale,
                        "selected_hyperparameters": json.dumps(
                            fitted.hyperparameters, sort_keys=True
                        ),
                    }
                )
    return (
        pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame(),
        pd.DataFrame(coefficient_rows),
    )


def _candidate_distributions(predictions: pd.DataFrame, config: MonitorConfig) -> pd.DataFrame:
    pieces = [
        add_sequential_distribution_forecasts(sample, config)
        for _, sample in predictions.groupby("model", sort=True)
    ]
    return (
        pd.concat(pieces, ignore_index=True)
        .sort_values(["target", "horizon", "model", "analysis_date", "asset", "tenor_dte"])
        .reset_index(drop=True)
    )


def _date_equal_mae(frame: pd.DataFrame) -> float:
    clean = frame.dropna(subset=["actual", "prediction"])
    if clean.empty:
        return math.nan
    daily = (
        clean.assign(absolute_error=(clean["actual"] - clean["prediction"]).abs())
        .groupby("analysis_date")["absolute_error"]
        .mean()
    )
    return float(daily.mean())


def _candidate_model_metrics(
    predictions: pd.DataFrame,
    config: MonitorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    null_frames: list[pd.DataFrame] = []
    roles = {
        "primary": int(config.forecast["null_block_days"]),
        "confirmation": int(config.forecast["null_confirmation_block_days"]),
    }
    for index, ((target, horizon, model_name), sample) in enumerate(
        predictions.groupby(["target", "horizon", "model"], sort=True)
    ):
        development = sample[~sample["is_final_holdout"]]
        holdout = sample[sample["is_final_holdout"]]
        null_results: dict[str, float] = {role: math.nan for role in roles}
        if model_name in PREDICTIVE_MODELS:
            for role_index, (role, block_days) in enumerate(roles.items()):
                seed = _stable_seed(
                    _project_seed(config),
                    "decision_null",
                    target,
                    horizon,
                    model_name,
                    role,
                    role_index,
                )
                null, p_value = _block_rank_null(sample, config, seed, block_days)
                null["target"] = target
                null["horizon"] = int(horizon)
                null["model"] = model_name
                null["null_role"] = role
                null_frames.append(null)
                null_results[role] = p_value
        rows.append(
            {
                "target": target,
                "horizon": int(horizon),
                "model": model_name,
                "model_feature_count": int(sample["model_feature_count"].iloc[0]),
                **{
                    f"development_{key}": value
                    for key, value in {
                        **_point_metrics(development),
                        **_probability_metrics(development),
                    }.items()
                },
                "development_date_equal_mae": _date_equal_mae(development),
                **{
                    f"holdout_{key}": value
                    for key, value in {
                        **_point_metrics(holdout),
                        **_probability_metrics(holdout),
                    }.items()
                },
                "holdout_date_equal_mae": _date_equal_mae(holdout),
                "development_null_rank_ic_p_value": null_results["primary"],
                "development_null_confirmation_p_value": null_results["confirmation"],
            }
        )
        if model_name in PREDICTIVE_MODELS:
            LOGGER.info(
                "decision null progress: %s (%s %sD %s)",
                index + 1,
                target,
                horizon,
                model_name,
            )
    metrics = pd.DataFrame(rows)
    predictive = metrics["model"].isin(PREDICTIVE_MODELS)
    metrics["development_model_selection_fdr_q_value"] = math.nan
    metrics["development_model_selection_confirmation_fdr_q_value"] = math.nan
    metrics.loc[predictive, "development_model_selection_fdr_q_value"] = _benjamini_hochberg(
        metrics.loc[predictive, "development_null_rank_ic_p_value"]
    )
    metrics.loc[predictive, "development_model_selection_confirmation_fdr_q_value"] = (
        _benjamini_hochberg(metrics.loc[predictive, "development_null_confirmation_p_value"])
    )
    settings = config.forecast
    metrics["development_gate"] = (
        predictive
        & metrics["development_oos_r2"].gt(float(settings["development_gate_r2"]))
        & metrics["development_rank_ic"].abs().gt(float(settings["development_gate_abs_rank_ic"]))
        & metrics["development_model_selection_fdr_q_value"].le(
            float(settings["development_gate_fdr_q"])
        )
        & metrics["development_model_selection_confirmation_fdr_q_value"].le(
            float(settings["development_gate_fdr_q"])
        )
        & metrics["development_brier_skill"].gt(float(settings["development_gate_brier_skill"]))
    )
    metrics["holdout_confirmed"] = (
        predictive
        & metrics["holdout_oos_r2"].gt(float(settings["holdout_gate_r2"]))
        & metrics["holdout_rank_ic"].gt(float(settings["holdout_gate_rank_ic"]))
        & metrics["holdout_brier_skill"].gt(float(settings["holdout_gate_brier_skill"]))
    )
    return metrics, (pd.concat(null_frames, ignore_index=True) if null_frames else pd.DataFrame())


def _paired_edge_frame(
    predictions: pd.DataFrame,
    model: str,
    competitor: str,
    holdout: bool,
) -> pd.DataFrame:
    period = predictions[predictions["is_final_holdout"].eq(holdout)]
    chosen = period[period["model"].eq(model)][
        [
            "target_row_id",
            "analysis_date",
            "asset",
            "tenor_dte",
            "actual",
            "prediction",
        ]
    ].rename(columns={"prediction": "model_prediction"})
    benchmark = period[period["model"].eq(competitor)][["target_row_id", "prediction"]].rename(
        columns={"prediction": "competitor_prediction"}
    )
    paired = chosen.merge(benchmark, on="target_row_id", how="inner", validate="one_to_one")
    paired["loss_difference"] = (paired["actual"] - paired["competitor_prediction"]).abs() - (
        paired["actual"] - paired["model_prediction"]
    ).abs()
    return paired


def _edge_statistics(
    paired: pd.DataFrame,
    config: MonitorConfig,
    seed: int,
) -> dict[str, float]:
    if paired.empty:
        return {
            "observations": 0,
            "dates": 0,
            "mean_edge": math.nan,
            "date_equal_edge": math.nan,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "positive_edge_p_value": math.nan,
            "positive_date_fraction": math.nan,
        }
    daily = paired.groupby("analysis_date")["loss_difference"].mean().sort_index()
    values = daily.to_numpy(dtype=float)
    width = max(
        1,
        min(int(config.forecast.get("decision_bootstrap_block_days", 10)), len(values)),
    )
    rng = np.random.default_rng(seed)
    statistics: list[float] = []
    for _ in range(int(config.forecast.get("decision_bootstrap_replicates", 1_000))):
        draw: list[float] = []
        while len(draw) < len(values):
            start = int(rng.integers(0, len(values)))
            draw.extend(values[(start + np.arange(width)) % len(values)].tolist())
        statistics.append(float(np.mean(draw[: len(values)])))
    distribution = np.asarray(statistics, dtype=float)
    return {
        "observations": len(paired),
        "dates": len(daily),
        "mean_edge": float(paired["loss_difference"].mean()),
        "date_equal_edge": float(daily.mean()),
        "ci_low": float(np.quantile(distribution, 0.025)),
        "ci_high": float(np.quantile(distribution, 0.975)),
        "positive_edge_p_value": (1.0 + float((distribution <= 0).sum()))
        / (len(distribution) + 1.0),
        "positive_date_fraction": float(daily.gt(0).mean()),
    }


def _cluster_rows(
    paired: pd.DataFrame,
    target: str,
    horizon: int,
    period: str,
    model: str,
    benchmark: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dimension, column in (("asset", "asset"), ("tenor", "tenor_dte")):
        for value, sample in paired.groupby(column, sort=True):
            model_mae = float(np.mean(np.abs(sample["actual"] - sample["model_prediction"])))
            benchmark_mae = float(
                np.mean(np.abs(sample["actual"] - sample["competitor_prediction"]))
            )
            rows.append(
                {
                    "target": target,
                    "horizon": int(horizon),
                    "period": period,
                    "champion_model": model,
                    "benchmark_model": benchmark,
                    "dimension": dimension,
                    "cluster": str(value),
                    "observations": len(sample),
                    "dates": sample["analysis_date"].nunique(),
                    "champion_mae": model_mae,
                    "benchmark_mae": benchmark_mae,
                    "mae_edge": benchmark_mae - model_mae,
                    "positive_edge": benchmark_mae > model_mae,
                    "rank_ic": _safe_spearman(sample["actual"], sample["model_prediction"]),
                }
            )
    return rows


def select_decision_models(
    predictions: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
    config: MonitorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select model family on development OOS only; test all gates afterward."""
    rows: list[dict[str, Any]] = []
    cluster_rows: list[dict[str, Any]] = []
    for target, horizon in (
        candidate_metrics[["target", "horizon"]].drop_duplicates().itertuples(index=False)
    ):
        metric_sample = candidate_metrics[
            candidate_metrics["target"].eq(target) & candidate_metrics["horizon"].eq(horizon)
        ]
        predictive = metric_sample[metric_sample["model"].isin(PREDICTIVE_MODELS)].sort_values(
            ["development_date_equal_mae", "model"]
        )
        baselines = metric_sample[metric_sample["model"].isin(BASELINE_MODELS)].sort_values(
            ["development_date_equal_mae", "model"]
        )
        winner = predictive.iloc[0]
        runner_up = predictive.iloc[1]
        baseline = baselines.iloc[0]
        specification = predictions[
            predictions["target"].eq(target) & predictions["horizon"].eq(horizon)
        ]
        comparisons: dict[str, dict[str, float]] = {}
        for period_name, holdout in (("development", False), ("holdout", True)):
            paired = _paired_edge_frame(
                specification, str(winner.model), str(baseline.model), holdout
            )
            comparisons[period_name] = _edge_statistics(
                paired,
                config,
                _stable_seed(
                    _project_seed(config),
                    "decision_edge",
                    target,
                    horizon,
                    winner.model,
                    baseline.model,
                    period_name,
                ),
            )
            cluster_rows.extend(
                _cluster_rows(
                    paired,
                    str(target),
                    int(horizon),
                    period_name,
                    str(winner.model),
                    str(baseline.model),
                )
            )
        parsimony_competitor = (
            "trader_ridge" if winner.model != "trader_ridge" else str(baseline.model)
        )
        parsimony: dict[str, dict[str, float]] = {}
        for period_name, holdout in (("development", False), ("holdout", True)):
            paired = _paired_edge_frame(
                specification, str(winner.model), parsimony_competitor, holdout
            )
            parsimony[period_name] = _edge_statistics(
                paired,
                config,
                _stable_seed(
                    _project_seed(config),
                    "parsimony_edge",
                    target,
                    horizon,
                    winner.model,
                    parsimony_competitor,
                    period_name,
                ),
            )
        runner_development = _edge_statistics(
            _paired_edge_frame(specification, str(winner.model), str(runner_up.model), False),
            config,
            _stable_seed(
                _project_seed(config),
                "runner_edge",
                target,
                horizon,
                winner.model,
                runner_up.model,
            ),
        )
        row = {
            "target": str(target),
            "horizon": int(horizon),
            "champion_model": str(winner.model),
            "runner_up_model": str(runner_up.model),
            "benchmark_model": str(baseline.model),
            "parsimony_benchmark_model": parsimony_competitor,
            "model_selected_on_development_only": True,
            "champion_model_feature_count": int(winner.model_feature_count),
            "development_observations": int(winner.development_observations),
            "development_mae": float(winner.development_mae),
            "development_date_equal_mae": float(winner.development_date_equal_mae),
            "development_oos_r2": float(winner.development_oos_r2),
            "development_rank_ic": float(winner.development_rank_ic),
            "development_brier_skill": float(winner.development_brier_skill),
            "development_model_selection_fdr_q_value": float(
                winner.development_model_selection_fdr_q_value
            ),
            "development_model_selection_confirmation_fdr_q_value": float(
                winner.development_model_selection_confirmation_fdr_q_value
            ),
            "development_gate": bool(winner.development_gate),
            "holdout_observations": int(winner.holdout_observations),
            "holdout_mae": float(winner.holdout_mae),
            "holdout_date_equal_mae": float(winner.holdout_date_equal_mae),
            "holdout_oos_r2": float(winner.holdout_oos_r2),
            "holdout_rank_ic": float(winner.holdout_rank_ic),
            "holdout_brier_skill": float(winner.holdout_brier_skill),
            "holdout_confirmed": bool(winner.holdout_confirmed),
            "development_incremental_mae": comparisons["development"]["date_equal_edge"],
            "development_incremental_ci_low": comparisons["development"]["ci_low"],
            "development_incremental_ci_high": comparisons["development"]["ci_high"],
            "development_incremental_p_value": comparisons["development"]["positive_edge_p_value"],
            "holdout_incremental_mae": comparisons["holdout"]["date_equal_edge"],
            "holdout_incremental_ci_low": comparisons["holdout"]["ci_low"],
            "holdout_incremental_ci_high": comparisons["holdout"]["ci_high"],
            "holdout_incremental_p_value": comparisons["holdout"]["positive_edge_p_value"],
            "development_parsimony_edge": parsimony["development"]["date_equal_edge"],
            "development_parsimony_ci_low": parsimony["development"]["ci_low"],
            "holdout_parsimony_edge": parsimony["holdout"]["date_equal_edge"],
            "holdout_parsimony_ci_low": parsimony["holdout"]["ci_low"],
            "development_runner_up_edge": runner_development["date_equal_edge"],
            "development_runner_up_ci_low": runner_development["ci_low"],
        }
        rows.append(row)
    decision = pd.DataFrame(rows)
    clusters = pd.DataFrame(cluster_rows)
    positive = (
        clusters.groupby(["target", "horizon", "period", "dimension"])["positive_edge"]
        .sum()
        .unstack(["period", "dimension"], fill_value=0)
    )

    def cluster_count(row: pd.Series, period: str, dimension: str) -> int:
        key = (period, dimension)
        return int(row.get(key, 0))

    required_assets = int(config.forecast.get("decision_required_positive_assets", 2))
    required_tenors = int(config.forecast.get("decision_required_positive_tenors", 2))
    counts: list[dict[str, Any]] = []
    for key, row in positive.iterrows():
        counts.append(
            {
                "target": key[0],
                "horizon": int(key[1]),
                "development_positive_assets": cluster_count(row, "development", "asset"),
                "development_positive_tenors": cluster_count(row, "development", "tenor"),
                "holdout_positive_assets": cluster_count(row, "holdout", "asset"),
                "holdout_positive_tenors": cluster_count(row, "holdout", "tenor"),
            }
        )
    decision = decision.merge(pd.DataFrame(counts), on=["target", "horizon"], how="left")
    decision["cluster_robust"] = (
        decision["development_positive_assets"].ge(required_assets)
        & decision["holdout_positive_assets"].ge(required_assets)
        & decision["development_positive_tenors"].ge(required_tenors)
        & decision["holdout_positive_tenors"].ge(required_tenors)
    )
    holdout_edge = decision["holdout_incremental_mae"].gt(0)
    if bool(config.forecast.get("decision_require_holdout_edge_ci", True)):
        holdout_edge &= decision["holdout_incremental_ci_low"].gt(0)
    decision["incremental_edge_confirmed"] = (
        decision["development_incremental_ci_low"].gt(0) & holdout_edge
    )
    parsimony_holdout = decision["holdout_parsimony_edge"].gt(0)
    if bool(config.forecast.get("decision_require_holdout_edge_ci", True)):
        parsimony_holdout &= decision["holdout_parsimony_ci_low"].gt(0)
    decision["broad_feature_set_justified"] = (
        decision["champion_model"].ne("trader_ridge")
        & decision["development_parsimony_ci_low"].gt(0)
        & parsimony_holdout
    )
    decision["parsimony_gate"] = (
        decision["champion_model"].eq("trader_ridge") | decision["broad_feature_set_justified"]
    )
    decision["decision_model_eligible"] = (
        decision["development_gate"]
        & decision["holdout_confirmed"]
        & decision["incremental_edge_confirmed"]
        & decision["cluster_robust"]
        & decision["parsimony_gate"]
    )
    decision["evidence_status"] = np.select(
        [
            decision["decision_model_eligible"],
            ~decision["development_gate"],
            ~decision["holdout_confirmed"],
            ~decision["incremental_edge_confirmed"],
            ~decision["cluster_robust"],
            ~decision["parsimony_gate"],
        ],
        [
            "decision_evidence_eligible",
            "no_development_edge",
            "not_holdout_confirmed",
            "no_incremental_benchmark_edge",
            "cluster_fragile",
            "complex_model_not_incremental_to_trader_ridge",
        ],
        default="research_only",
    )
    decision["development_rank"] = decision["development_oos_r2"].rank(
        method="min", ascending=False
    )
    return decision.sort_values(
        ["decision_model_eligible", "development_oos_r2", "development_rank_ic"],
        ascending=[False, False, False],
    ), clusters


def _linear_lofo_specification(
    sample: pd.DataFrame,
    target: str,
    horizon: int,
    model_name: str,
    features: list[str],
    candidate_predictions: pd.DataFrame,
    config: MonitorConfig,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    reference = candidate_predictions[
        candidate_predictions["target"].eq(target)
        & candidate_predictions["horizon"].eq(horizon)
        & candidate_predictions["model"].eq(model_name)
    ]
    for fold in expanding_date_folds(sample["analysis_date"], config, horizon):
        fold_name = str(fold["fold"])
        test_start = pd.Timestamp(fold["test_dates"].min())
        train = sample[
            sample["analysis_date"].isin(fold["train_dates"]) & sample["future_date"].lt(test_start)
        ].copy()
        test = sample[sample["analysis_date"].isin(fold["test_dates"])].copy()
        stored = reference[reference["fold"].eq(fold_name)].set_index("target_row_id")
        if len(train) < 60 or len(test) < 10 or stored.empty:
            continue
        hyperparameters = json.loads(str(stored["selected_hyperparameters"].iloc[0]))
        full_prediction = stored.loc[test["target_row_id"], "prediction"].to_numpy(dtype=float)
        actual = test["target_value"].to_numpy(dtype=float)
        for dropped in features:
            keep = [feature for feature in features if feature != dropped]
            preprocessor = StandardizedPreprocessor.fit(train, keep)
            scaler = TargetScaler.fit(train["target_value"])
            reduced = _make_linear_model(model_name, hyperparameters, config)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                reduced.fit(
                    preprocessor.transform(train)[keep],
                    scaler.encode(train["target_value"]),
                )
            reduced_prediction = scaler.decode(reduced.predict(preprocessor.transform(test)[keep]))
            frame = test[["target_row_id", *IDENTIFIERS]].copy()
            frame["target"] = target
            frame["horizon"] = int(horizon)
            frame["model"] = model_name
            frame["fold"] = fold_name
            frame["period"] = "final_holdout" if bool(fold["is_final_holdout"]) else "development"
            frame["feature"] = dropped
            frame["actual"] = actual
            frame["full_prediction"] = full_prediction
            frame["reduced_prediction"] = reduced_prediction
            frame["loss_difference"] = np.abs(actual - reduced_prediction) - np.abs(
                actual - full_prediction
            )
            rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_linear_lofo(
    data: pd.DataFrame,
    decision_features: list[str],
    decision: pd.DataFrame,
    candidate_predictions: pd.DataFrame,
    config: MonitorConfig,
) -> pd.DataFrame:
    specifications = decision[
        decision["development_gate"]
        & decision["champion_model"].isin(["trader_ridge", "elastic_net"])
    ]
    if specifications.empty:
        return pd.DataFrame()
    results: dict[tuple[str, int], pd.DataFrame] = {}
    workers = min(int(config.forecast["workers"]), len(specifications))
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        futures = {}
        for specification in specifications.itertuples():
            target = str(specification.target)
            horizon = int(specification.horizon)
            model_name = str(specification.champion_model)
            sample = data[data["target"].eq(target) & data["horizon"].eq(horizon)].copy()
            features = (
                trader_feature_names(target, decision_features, sample)
                if model_name == "trader_ridge"
                else broad_linear_feature_names(target, decision_features)
            )
            future = pool.submit(
                _linear_lofo_specification,
                sample,
                target,
                horizon,
                model_name,
                features,
                candidate_predictions,
                config,
            )
            futures[future] = (target, horizon)
        for completed, future in enumerate(as_completed(futures), start=1):
            key = futures[future]
            frame = future.result()
            if not frame.empty:
                results[key] = frame
            LOGGER.info("linear LOFO progress: %s/%s", completed, len(futures))
    return (
        pd.concat([results[key] for key in sorted(results)], ignore_index=True)
        if results
        else pd.DataFrame()
    )


def summarize_linear_lofo(
    raw: pd.DataFrame,
    decision_groups: dict[str, str],
    config: MonitorConfig,
) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    keys = ["target", "horizon", "model", "period", "feature"]
    for key, sample in raw.groupby(keys, sort=True):
        statistics = _edge_statistics(
            sample,
            config,
            _stable_seed(_project_seed(config), "linear_lofo", *key),
        )
        fold_effect = sample.groupby("fold")["loss_difference"].mean()
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "feature_group": decision_groups[str(key[-1])],
                "observations": sample["target_row_id"].nunique(),
                "dates": sample["analysis_date"].nunique(),
                "folds": sample["fold"].nunique(),
                "mean_delta_mae": float(sample["loss_difference"].mean()),
                "date_equal_delta_mae": statistics["date_equal_edge"],
                "delta_mae_ci_low": statistics["ci_low"],
                "delta_mae_ci_high": statistics["ci_high"],
                "positive_bootstrap_p_value": statistics["positive_edge_p_value"],
                "positive_date_fraction": statistics["positive_date_fraction"],
                "positive_fold_fraction": float(fold_effect.gt(0).mean()),
            }
        )
    result = pd.DataFrame(rows)
    development = result["period"].eq("development")
    result["within_spec_fdr_q_value"] = math.nan
    for _, indices in result[development].groupby(["target", "horizon"]).groups.items():
        result.loc[indices, "within_spec_fdr_q_value"] = _benjamini_hochberg(
            result.loc[indices, "positive_bootstrap_p_value"]
        )
    result["global_fdr_q_value"] = math.nan
    result.loc[development, "global_fdr_q_value"] = _benjamini_hochberg(
        result.loc[development, "positive_bootstrap_p_value"]
    )
    result["development_promoted"] = (
        development
        & result["delta_mae_ci_low"].gt(0)
        & result["positive_fold_fraction"].ge(0.60)
        & result["global_fdr_q_value"].le(float(config.forecast["loco_fdr_q"]))
    )
    holdout = result[result["period"].eq("final_holdout")][
        [
            "target",
            "horizon",
            "model",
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
    result = result.merge(holdout, on=["target", "horizon", "model", "feature"], how="left")
    result["strong_feature_confirmation"] = result["development_promoted"] & result[
        "holdout_delta_mae_ci_low"
    ].gt(0)
    result["holdout_direction_replicated"] = result["holdout_date_equal_delta_mae"].gt(0)
    result["replicated_feature_confirmation"] = (
        result["development_promoted"] & result["holdout_direction_replicated"]
    )
    result["importance_rank"] = result.groupby(["target", "horizon", "model", "period"])[
        "date_equal_delta_mae"
    ].rank(method="min", ascending=False)
    return result.sort_values(
        ["strong_feature_confirmation", "target", "horizon", "period", "importance_rank"],
        ascending=[False, True, True, True, True],
    )


def summarize_linear_features(
    coefficients: pd.DataFrame,
    decision: pd.DataFrame,
    lofo: pd.DataFrame,
    config: MonitorConfig,
) -> pd.DataFrame:
    if coefficients.empty:
        return pd.DataFrame()
    top_k = int(config.forecast.get("decision_linear_top_k", 5))
    coefficients = coefficients.copy()
    coefficients["top_k"] = coefficients["coefficient_rank"].le(top_k)
    rows: list[dict[str, Any]] = []
    keys = ["target", "horizon", "model", "period", "feature", "feature_group"]
    for key, sample in coefficients.groupby(keys, sort=True):
        values = sample["standardized_coefficient"].to_numpy(dtype=float)
        median = float(np.median(values))
        dominant = float(np.sign(median))
        if dominant == 0:
            sign_stability = float(np.mean(np.isclose(values, 0.0)))
        else:
            sign_stability = float(np.mean(np.sign(values) == dominant))
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "folds": sample["fold"].nunique(),
                "mean_abs_standardized_coefficient": float(
                    sample["abs_standardized_coefficient"].mean()
                ),
                "median_standardized_coefficient": median,
                "dominant_sign": dominant,
                "sign_stability": sign_stability,
                "fold_top_k_frequency": float(sample["top_k"].mean()),
                "nonzero_fold_frequency": float(
                    sample["standardized_coefficient"].abs().gt(1e-12).mean()
                ),
            }
        )
    summary = pd.DataFrame(rows)
    summary["importance_share"] = summary["mean_abs_standardized_coefficient"] / summary.groupby(
        ["target", "horizon", "model", "period"]
    )["mean_abs_standardized_coefficient"].transform("sum")
    development = summary[summary["period"].eq("development")].copy()
    holdout = summary[summary["period"].eq("final_holdout")][
        [
            "target",
            "horizon",
            "model",
            "feature",
            "importance_share",
            "median_standardized_coefficient",
            "sign_stability",
            "fold_top_k_frequency",
        ]
    ].rename(
        columns={
            "importance_share": "holdout_importance_share",
            "median_standardized_coefficient": "holdout_median_standardized_coefficient",
            "sign_stability": "holdout_sign_stability",
            "fold_top_k_frequency": "holdout_top_k_frequency",
        }
    )
    development = development.merge(
        holdout, on=["target", "horizon", "model", "feature"], how="left"
    )
    evidence = decision[
        [
            "target",
            "horizon",
            "champion_model",
            "decision_model_eligible",
            "cluster_robust",
            "incremental_edge_confirmed",
        ]
    ]
    development = development.merge(evidence, on=["target", "horizon"], how="left")
    if lofo.empty:
        development["strong_feature_confirmation"] = False
        development["replicated_feature_confirmation"] = False
        development["lofo_date_equal_delta_mae"] = math.nan
        development["lofo_delta_mae_ci_low"] = math.nan
        development["lofo_holdout_delta_mae_ci_low"] = math.nan
        development["lofo_global_fdr_q_value"] = math.nan
    else:
        lofo_evidence = lofo[lofo["period"].eq("development")][
            [
                "target",
                "horizon",
                "model",
                "feature",
                "strong_feature_confirmation",
                "replicated_feature_confirmation",
                "date_equal_delta_mae",
                "delta_mae_ci_low",
                "holdout_delta_mae_ci_low",
                "global_fdr_q_value",
            ]
        ].rename(
            columns={
                "date_equal_delta_mae": "lofo_date_equal_delta_mae",
                "delta_mae_ci_low": "lofo_delta_mae_ci_low",
                "holdout_delta_mae_ci_low": "lofo_holdout_delta_mae_ci_low",
                "global_fdr_q_value": "lofo_global_fdr_q_value",
            }
        )
        development = development.merge(
            lofo_evidence,
            on=["target", "horizon", "model", "feature"],
            how="left",
        )
        development["strong_feature_confirmation"] = development["strong_feature_confirmation"].eq(
            True
        )
        development["replicated_feature_confirmation"] = development[
            "replicated_feature_confirmation"
        ].eq(True)
    minimum_stability = float(config.forecast.get("decision_linear_min_sign_stability", 0.75))
    development["directionally_stable"] = (
        development["sign_stability"].ge(minimum_stability)
        & development["holdout_sign_stability"].ge(1.0)
        & development["dominant_sign"]
        .mul(np.sign(development["holdout_median_standardized_coefficient"]))
        .gt(0)
    )
    development["is_dynamic_driver"] = ~development["feature_group"].isin(
        ["contract_context", "calendar"]
    )
    development["stable_model_feature"] = (
        development["model"].eq(development["champion_model"])
        & development["decision_model_eligible"]
        & development["directionally_stable"]
        & development["replicated_feature_confirmation"]
        & development["importance_share"].ge(
            float(config.forecast.get("decision_linear_min_importance_share", 0.01))
        )
        & development["holdout_importance_share"].ge(
            float(config.forecast.get("decision_linear_holdout_min_importance_share", 0.005))
        )
        & development["fold_top_k_frequency"].ge(0.40)
    )
    development["usable_for_decision"] = (
        development["stable_model_feature"] & development["is_dynamic_driver"]
    )
    return development.sort_values(
        ["usable_for_decision", "target", "horizon", "importance_share"],
        ascending=[False, True, True, False],
    )


def _history_robust_z(
    panel: pd.DataFrame,
    observation: pd.Series,
    latest_date: pd.Timestamp,
    feature: str,
    raw_value: float,
) -> float:
    if feature not in panel:
        return math.nan
    history = panel[
        panel["asset"].eq(observation["asset"])
        & panel["tenor_dte"].eq(int(observation["tenor_dte"]))
        & panel["analysis_date"].lt(latest_date)
    ].tail(60)
    values = history[feature].replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return math.nan
    median = float(values.median())
    mad = float(np.median(np.abs(values - median)))
    return (raw_value - median) / (1.4826 * mad) if np.isfinite(mad) and mad > 1e-12 else math.nan


def _natural_benchmark_records(
    audit: pd.DataFrame,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Collapse the two audit periods to a fail-closed specification gate."""
    if audit.empty:
        return {}
    required_columns = {
        "target",
        "horizon",
        "period",
        "economic_benchmark",
        "configured_decision_eligible",
        "ci_low",
        "natural_benchmark_sensitivity_pass",
    }
    if not required_columns.issubset(audit.columns):
        return {}
    required_periods = {"development", "fixed_confirmation"}
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for (target, horizon), sample in audit.groupby(["target", "horizon"], sort=False):
        period_counts = sample["period"].astype(str).value_counts()
        periods = set(period_counts.index)
        benchmark_names = sample["economic_benchmark"].dropna().astype(str).unique()
        configured = bool(sample["configured_decision_eligible"].eq(True).all())
        complete = bool(
            periods == required_periods
            and period_counts.eq(1).all()
            and len(sample) == len(required_periods)
            and len(benchmark_names) == 1
        )
        positive = bool(sample["ci_low"].gt(0).all())
        stored_pass = bool(sample["natural_benchmark_sensitivity_pass"].eq(True).all())
        records[(str(target), int(horizon))] = {
            "economic_benchmark": (
                str(benchmark_names[0]) if len(benchmark_names) == 1 else "NOT_EVALUATED"
            ),
            "configured_decision_eligible": configured,
            "natural_benchmark_sensitivity_pass": bool(
                configured and complete and positive and stored_pass
            ),
            "audit_complete": complete,
        }
    return records


def _run_decision_economic_benchmark_audit(
    predictions: pd.DataFrame,
    targets: pd.DataFrame,
    decision: pd.DataFrame,
    config: MonitorConfig,
) -> pd.DataFrame:
    return audit_economic_benchmarks(
        predictions,
        targets,
        decision,
        block_days=int(config.forecast.get("decision_bootstrap_block_days", 10)),
        replicates=int(config.forecast.get("decision_bootstrap_replicates", 1_000)),
        project_seed=_project_seed(config),
    )


def _decision_forecast_status(
    *,
    decision_eligible: bool,
    benchmark_available: bool,
    benchmark_pass: bool,
    driver_eligible: bool,
    staleness: int,
    maximum_staleness: int,
    trigger: bool,
) -> str:
    if not decision_eligible:
        return "RESEARCH_ONLY"
    if not benchmark_available:
        return "RESEARCH_ONLY_NATURAL_BENCHMARK_UNAVAILABLE"
    if not benchmark_pass:
        return "RESEARCH_ONLY_NATURAL_BENCHMARK_FAILED"
    if not driver_eligible:
        return "RESEARCH_ONLY_UNCONFIRMED_DRIVERS"
    if staleness > maximum_staleness:
        return "STALE_DECISION_SIGNAL" if trigger else "STALE_DECISION_MODEL"
    return "LIVE_WATCH" if trigger else "VALID_MODEL_NO_CURRENT_TRIGGER"


def _latest_decision_forecasts(
    data: pd.DataFrame,
    panel: pd.DataFrame,
    research_features: list[str],
    decision_features: list[str],
    decision_groups: dict[str, str],
    registry: pd.DataFrame,
    decision: pd.DataFrame,
    candidate_predictions: pd.DataFrame,
    linear_features: pd.DataFrame,
    xgb_usability: pd.DataFrame,
    economic_benchmark_audit: pd.DataFrame,
    config: MonitorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    latest_date = pd.Timestamp(panel["analysis_date"].max())
    now = pd.Timestamp.now(tz="UTC")
    expected_session = _expected_latest_session(now)
    staleness = _business_staleness(latest_date, expected_session)
    candidates = decision.sort_values(
        ["decision_model_eligible", "development_oos_r2", "development_rank_ic"],
        ascending=[False, False, False],
    ).head(int(config.forecast["explain_max_specs"]))
    latest_panel = panel[panel["analysis_date"].eq(latest_date)].copy().reset_index(drop=True)
    registry_map = registry.set_index("target").to_dict("index")
    benchmark_records = _natural_benchmark_records(economic_benchmark_audit)
    linear_usable = (
        {
            (str(row.target), int(row.horizon), str(row.model), str(row.feature))
            for row in linear_features[linear_features["usable_for_decision"]].itertuples()
        }
        if not linear_features.empty
        else set()
    )
    xgb_usable = (
        {
            (str(row.target), int(row.horizon), str(row.feature))
            for row in xgb_usability[xgb_usability["usable_for_live"]].itertuples()
        }
        if not xgb_usability.empty
        else set()
    )
    forecast_rows: list[dict[str, Any]] = []
    driver_rows: list[dict[str, Any]] = []
    for specification in candidates.itertuples():
        target = str(specification.target)
        horizon = int(specification.horizon)
        model_name = str(specification.champion_model)
        sample = data[data["target"].eq(target) & data["horizon"].eq(horizon)].copy()
        train = sample[sample["future_date"].le(latest_date)].copy()
        if len(train) < 60:
            continue
        target_info = registry_map[target]
        metric_name = str(target_info["target_metric"])
        current = latest_panel[[*IDENTIFIERS, "quality_score", *research_features]].copy()
        current["target_current_value"] = (
            latest_panel[metric_name] if metric_name in latest_panel else math.nan
        )
        if model_name == "xgboost":
            fitted_tree: FittedFold | None = _fit_full_fold(
                train,
                research_features,
                config,
                _stable_seed(_project_seed(config), "latest_decision", target, horizon, model_name),
            )
            fitted_linear: FittedLinearFold | None = None
            transformed = fitted_tree.preprocessor.transform(current)[research_features]
            point_prediction = fitted_tree.predict(current)
            explainer = shap.TreeExplainer(
                fitted_tree.model, feature_perturbation="tree_path_dependent"
            )
            explanation = explainer(transformed, check_additivity=True)
            values = np.asarray(explanation.values, dtype=float) * fitted_tree.scaler.scale
            base_values = (
                fitted_tree.scaler.center
                + np.asarray(explanation.base_values, dtype=float) * fitted_tree.scaler.scale
            )
            active_features = research_features
            target_scale = fitted_tree.scaler.scale
            hyperparameters = json.dumps({"estimators": fitted_tree.estimators})
            explanation_method = "TreeSHAP"
        else:
            fitted_tree = None
            active_features = (
                trader_feature_names(target, decision_features, sample)
                if model_name == "trader_ridge"
                else broad_linear_feature_names(target, decision_features)
            )
            fitted_linear = fit_linear_fold(train, active_features, model_name, config)
            point_prediction = fitted_linear.predict(current)
            transformed, values, base_values = fitted_linear.additive_values(current)
            target_scale = fitted_linear.scaler.scale
            hyperparameters = json.dumps(fitted_linear.hyperparameters, sort_keys=True)
            explanation_method = "exact_linear_SHAP"
        history = candidate_predictions[
            candidate_predictions["target"].eq(target)
            & candidate_predictions["horizon"].eq(horizon)
            & candidate_predictions["model"].eq(model_name)
        ]
        current_values = (
            latest_panel[metric_name].to_numpy(dtype=float)
            if metric_name in latest_panel
            else np.full(len(latest_panel), np.nan)
        )
        for row_position, observation in current.iterrows():
            distribution = _latest_distribution(
                float(point_prediction[row_position]), target_scale, history, config
            )
            probability_up = float(distribution["probability_up"])
            expected_change = float(point_prediction[row_position])
            probability_direction, probability_direction_agrees = _probability_for_point_direction(
                expected_change, probability_up
            )
            expected_scale = expected_change / target_scale
            trigger = bool(
                probability_direction_agrees
                and np.isfinite(probability_direction)
                and probability_direction >= float(config.forecast["live_probability_threshold"])
                and abs(expected_scale) >= float(config.forecast["live_min_expected_move_scale"])
            )
            if model_name == "xgboost":
                usable_features = {
                    feature
                    for feature in active_features
                    if (target, horizon, feature) in xgb_usable
                }
            else:
                usable_features = {
                    feature
                    for feature in active_features
                    if (target, horizon, model_name, feature) in linear_usable
                }
            driver_eligible = bool(usable_features)
            eligible = bool(specification.decision_model_eligible)
            benchmark = benchmark_records.get((target, horizon))
            benchmark_available = benchmark is not None and bool(benchmark["audit_complete"])
            benchmark_pass = bool(
                benchmark["natural_benchmark_sensitivity_pass"] if benchmark is not None else False
            )
            status = _decision_forecast_status(
                decision_eligible=eligible,
                benchmark_available=benchmark_available,
                benchmark_pass=benchmark_pass,
                driver_eligible=driver_eligible,
                staleness=staleness,
                maximum_staleness=int(config.forecast["max_live_staleness_business_days"]),
                trigger=trigger,
            )
            quality = float(observation["quality_score"])
            confidence = (
                max(2.0 * (probability_direction - 0.5), 0.0)
                * min(abs(expected_scale), 2.0)
                / 2.0
                * max(min(quality, 1.0), 0.0)
                if np.isfinite(probability_direction)
                else 0.0
            )
            current_value = (
                float(current_values[row_position])
                if np.isfinite(current_values[row_position])
                else math.nan
            )
            forecast_id = (
                f"{target}_{horizon}D_{observation['asset']}_"
                f"{int(observation['tenor_dte'])}D_{model_name}"
            )
            forecast_rows.append(
                {
                    "forecast_id": forecast_id,
                    "analysis_date": latest_date,
                    "expected_latest_session": expected_session,
                    "staleness_business_days": staleness,
                    "asset": observation["asset"],
                    "tenor_dte": int(observation["tenor_dte"]),
                    "target": target,
                    "display_name": target_info["display_name"],
                    "target_family": target_info["target_family"],
                    "target_unit": target_info["target_unit"],
                    "horizon": horizon,
                    "champion_model": model_name,
                    "benchmark_model": specification.benchmark_model,
                    "broad_feature_set_justified": bool(specification.broad_feature_set_justified),
                    "current_value": current_value,
                    "expected_change": expected_change,
                    "expected_change_scale": expected_scale,
                    "expected_future_value": (
                        current_value + expected_change if np.isfinite(current_value) else math.nan
                    ),
                    "forecast_direction": "UP" if expected_change >= 0 else "DOWN",
                    "probability_up": probability_up,
                    "probability_down": (
                        1.0 - probability_up if np.isfinite(probability_up) else math.nan
                    ),
                    "probability_direction": probability_direction,
                    "probability_direction_agrees_with_point": probability_direction_agrees,
                    **distribution,
                    "quality_score": quality,
                    "development_oos_r2": float(specification.development_oos_r2),
                    "development_rank_ic": float(specification.development_rank_ic),
                    "development_incremental_ci_low": float(
                        specification.development_incremental_ci_low
                    ),
                    "holdout_oos_r2": float(specification.holdout_oos_r2),
                    "holdout_rank_ic": float(specification.holdout_rank_ic),
                    "holdout_incremental_ci_low": float(specification.holdout_incremental_ci_low),
                    "cluster_robust": bool(specification.cluster_robust),
                    "incremental_edge_confirmed": bool(specification.incremental_edge_confirmed),
                    "decision_model_eligible": eligible,
                    "economic_benchmark": (
                        benchmark["economic_benchmark"]
                        if benchmark is not None
                        else "NOT_EVALUATED"
                    ),
                    "natural_benchmark_audit_complete": benchmark_available,
                    "natural_benchmark_sensitivity_pass": benchmark_pass,
                    "live_driver_eligible": driver_eligible,
                    "current_trigger": trigger,
                    "forecast_status": status,
                    "confidence_score": confidence,
                    "explanation_method": explanation_method,
                    "selected_hyperparameters": hyperparameters,
                    "additive_base_value": float(base_values[row_position]),
                    "additivity_error": float(
                        abs(
                            base_values[row_position]
                            + values[row_position].sum()
                            - point_prediction[row_position]
                        )
                    ),
                    "databento_requests": 0,
                }
            )
            order = np.argsort(np.abs(values[row_position]))[::-1][:8]
            for rank, feature_position in enumerate(order, start=1):
                feature = active_features[int(feature_position)]
                raw_value = float(current.loc[row_position, feature])
                contribution = float(values[row_position, feature_position])
                is_usable = feature in usable_features
                driver_rows.append(
                    {
                        "forecast_id": forecast_id,
                        "analysis_date": latest_date,
                        "asset": observation["asset"],
                        "tenor_dte": int(observation["tenor_dte"]),
                        "target": target,
                        "horizon": horizon,
                        "champion_model": model_name,
                        "driver_rank": rank,
                        "feature": feature,
                        "feature_group": decision_groups[feature],
                        "feature_value": raw_value,
                        "model_standardized_value": float(
                            transformed.iloc[row_position, feature_position]
                        ),
                        "feature_state_robust_z": _history_robust_z(
                            panel,
                            observation,
                            latest_date,
                            metric_name if feature == "target_current_value" else feature,
                            raw_value,
                        ),
                        "shap_contribution": contribution,
                        "contribution_direction": "UP" if contribution >= 0 else "DOWN",
                        "feature_usable_for_live": is_usable,
                        "explanation_method": explanation_method,
                    }
                )
    forecasts = pd.DataFrame(forecast_rows)
    if not forecasts.empty:
        forecasts = forecasts.sort_values(
            ["forecast_status", "confidence_score"], ascending=[True, False]
        ).reset_index(drop=True)
    return forecasts, pd.DataFrame(driver_rows)


def _decision_summary(
    candidate_predictions: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
    decision: pd.DataFrame,
    clusters: pd.DataFrame,
    linear_features: pd.DataFrame,
    latest: pd.DataFrame,
    economic_benchmark_audit: pd.DataFrame,
) -> dict[str, Any]:
    benchmark_records = _natural_benchmark_records(economic_benchmark_audit)
    eligible_keys = {
        (str(row.target), int(row.horizon))
        for row in decision[decision["decision_model_eligible"]].itertuples()
    }
    benchmark_available = {
        key
        for key in eligible_keys
        if key in benchmark_records and benchmark_records[key]["audit_complete"]
    }
    benchmark_passes = {
        key
        for key in benchmark_available
        if benchmark_records[key]["natural_benchmark_sensitivity_pass"]
    }
    return {
        "databento_requests": 0,
        "candidate_models": list(ALL_DECISION_MODELS),
        "candidate_prediction_rows": len(candidate_predictions),
        "candidate_model_specifications": len(candidate_metrics),
        "decision_specifications": len(decision),
        "decision_model_eligible": int(decision["decision_model_eligible"].sum()),
        "natural_benchmark_audited": len(benchmark_available),
        "natural_benchmark_sensitivity_passes": len(benchmark_passes),
        "natural_benchmark_sensitivity_failures": len(benchmark_available - benchmark_passes),
        "natural_benchmark_unavailable": len(eligible_keys - benchmark_available),
        "cluster_robust_specifications": int(decision["cluster_robust"].sum()),
        "incremental_edge_confirmed": int(decision["incremental_edge_confirmed"].sum()),
        "broad_feature_set_justified": int(decision["broad_feature_set_justified"].sum()),
        "champion_models": decision["champion_model"].value_counts().to_dict(),
        "eligible_champion_models": decision.loc[
            decision["decision_model_eligible"], "champion_model"
        ]
        .value_counts()
        .to_dict(),
        "cluster_rows": len(clusters),
        "usable_linear_features": (
            int(linear_features["usable_for_decision"].sum()) if not linear_features.empty else 0
        ),
        "strong_holdout_significant_linear_features": (
            int(
                (
                    linear_features["strong_feature_confirmation"]
                    & linear_features["decision_model_eligible"]
                    & linear_features["is_dynamic_driver"]
                ).sum()
            )
            if not linear_features.empty
            else 0
        ),
        "latest_rows": len(latest),
        "live_watch_rows": (
            int(latest["forecast_status"].eq("LIVE_WATCH").sum()) if not latest.empty else 0
        ),
        "stale_signal_rows": (
            int(latest["forecast_status"].eq("STALE_DECISION_SIGNAL").sum())
            if not latest.empty
            else 0
        ),
        "max_latest_additivity_error": (
            float(latest["additivity_error"].max()) if not latest.empty else math.nan
        ),
    }


def _render_decision_report(
    decision: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
    clusters: pd.DataFrame,
    linear_features: pd.DataFrame,
    latest: pd.DataFrame,
    latest_drivers: pd.DataFrame,
    economic_benchmark_audit: pd.DataFrame,
    summary: dict[str, Any],
) -> str:
    benchmark_records = _natural_benchmark_records(economic_benchmark_audit)
    benchmark_rows: list[dict[str, Any]] = []
    for specification in decision[decision["decision_model_eligible"]].itertuples():
        key = (str(specification.target), int(specification.horizon))
        record = benchmark_records.get(key)
        sample = (
            economic_benchmark_audit[
                economic_benchmark_audit["target"].eq(key[0])
                & economic_benchmark_audit["horizon"].eq(key[1])
            ]
            if not economic_benchmark_audit.empty
            else economic_benchmark_audit
        )
        period_ci = sample.set_index("period")["ci_low"].to_dict() if not sample.empty else {}
        benchmark_rows.append(
            {
                "target": key[0],
                "horizon": key[1],
                "economic_benchmark": (
                    record["economic_benchmark"] if record is not None else "NOT_EVALUATED"
                ),
                "development_ci_low": period_ci.get("development", math.nan),
                "fixed_confirmation_ci_low": period_ci.get("fixed_confirmation", math.nan),
                "sensitivity_status": (
                    "REMAINS_AFTER_POST_HOC_CHECK"
                    if record is not None and record["natural_benchmark_sensitivity_pass"]
                    else "DOWNGRADED"
                    if record is not None and record["audit_complete"]
                    else "UNAVAILABLE_FAIL_CLOSED"
                ),
            }
        )
    benchmark_table = pd.DataFrame(benchmark_rows)
    lines = [
        "# Energy Options ML Decision Layer",
        "",
        "> Local-only evidence. No Databento request and no synthetic observation.",
        "",
        "## Decision result",
        "",
        f"The layer compares `{len(PREDICTIVE_MODELS)}` predictive model families and "
        f"`{len(BASELINE_MODELS)}` non-predictive references in identical purged folds. "
        "In the stored run, "
        f"`{summary['decision_model_eligible']}` of `{summary['decision_specifications']}` "
        "target/horizon specifications clear the configured development, fixed-period "
        "confirmation, date-block benchmark, asset/tenor and parsimony gates.",
        "",
        f"Champion counts: `{summary['champion_models']}`. Only "
        f"`{summary['broad_feature_set_justified']}` specifications show a block-CI error "
        "reduction from a broad model beyond the parsimonious Trader-Ridge.",
        "Those broad-model incremental-edge cases fail other decision requirements. The "
        f"configured eligible champion counts are `{summary['eligible_champion_models']}`.",
        "",
        "A parsimonious winner is a useful result: it is consistent with the current target "
        "state and recent dynamics carrying most of the fitted forecast, while broad SHAP "
        "rankings must not be interpreted as incremental trading information.",
        "",
        f"`{summary['usable_linear_features']}` dynamic feature–forecast pairs pass "
        "BH-adjusted exploratory Development LOFO screening and replicate with a positive "
        "holdout point effect; they remain provisional. "
        f"`{summary['strong_holdout_significant_linear_features']}` additionally have a "
        "holdout 95% block-bootstrap interval entirely above zero.",
        "",
        "## Post-hoc natural-benchmark sensitivity",
        "",
        "After reviewing the configured result, a target-specific economic benchmark audit "
        "was added as an **invalidation-only** sensitivity check. It did not reselect a model, "
        "relax a gate or promote a configured failure.",
        "",
        (
            benchmark_table.to_markdown(index=False, floatfmt=".6f")
            if not benchmark_table.empty
            else "No configured-gate specification has a complete natural-benchmark audit."
        ),
        "",
        f"The configured pipeline count remains {summary['decision_model_eligible']} of "
        f"{summary['decision_specifications']} for auditability. "
        f"{summary['natural_benchmark_sensitivity_passes']} configured specifications remain "
        f"after the natural-benchmark sensitivity in both periods; "
        f"{summary['natural_benchmark_sensitivity_failures']} are downgraded and "
        f"{summary['natural_benchmark_unavailable']} are unavailable and therefore fail closed "
        "for forecast status. Because "
        "the benchmark audit was designed after results had been inspected, a pass is not "
        "fresh validation or a new promotion.",
        "",
        "## Observed-strike coverage boundary",
        "",
        "Deep-tail targets are truncated observed-strike measures. A separate "
        "`forecast-coverage-audit` checks missingness, strike-boundary dependence and "
        "stored OOS performance under common/stable support. A natural-benchmark pass is "
        "not a robust-signal claim; the public coverage audit can only limit that language.",
        "",
        "## Champion evidence",
        "",
        f"*Showing the top `{min(35, len(decision))}` of `{len(decision)}` specifications, "
        "sorted first by configured decision eligibility and then by Development skill. The "
        "`decision_model_eligible` column records the original configured gate; it does not "
        "include the later natural-benchmark downgrade. The complete table remains a local "
        "Parquet artifact.*",
        "",
    ]
    columns = [
        "target",
        "horizon",
        "champion_model",
        "development_oos_r2",
        "development_rank_ic",
        "development_incremental_ci_low",
        "holdout_oos_r2",
        "holdout_rank_ic",
        "holdout_incremental_ci_low",
        "development_positive_assets",
        "development_positive_tenors",
        "holdout_positive_assets",
        "holdout_positive_tenors",
        "decision_model_eligible",
    ]
    lines.extend(
        [
            decision.sort_values(
                ["decision_model_eligible", "development_oos_r2", "development_rank_ic"],
                ascending=[False, False, False],
            )[columns]
            .head(35)
            .to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Curvature-specific result",
            "",
        ]
    )
    curvature = decision[decision["target"].str.contains("curvature")]
    lines.extend(
        [
            curvature[columns].to_markdown(index=False, floatfmt=".4f")
            if not curvature.empty
            else "No curvature specification was available.",
            "",
            "## Latest feature-backed and model-only statements",
            "",
        ]
    )
    if latest.empty:
        lines.extend(["No current decision forecast was generated.", ""])
    else:
        ranked = latest.assign(
            feature_backed=(latest["decision_model_eligible"] & latest["live_driver_eligible"])
        ).sort_values(["feature_backed", "confidence_score"], ascending=[False, False])
        display = ranked.head(30)
        latest_date = pd.to_datetime(ranked["analysis_date"]).max()
        latest_date_label = (
            f"{latest_date.day} {latest_date.strftime('%B %Y')}"
            if pd.notna(latest_date)
            else "the stored"
        )
        lines.extend(
            [
                f"*Showing the top `{len(display)}` of `{len(ranked)}` current rows, ranked "
                "first by provisional feature-backed status and then by the stored confidence "
                f"score. All rows use the {latest_date_label} snapshot; the complete table "
                "remains a local Parquet artifact.*",
                "",
                display[
                    [
                        "analysis_date",
                        "asset",
                        "tenor_dte",
                        "display_name",
                        "horizon",
                        "champion_model",
                        "forecast_direction",
                        "expected_change",
                        "probability_direction",
                        "forecast_status",
                    ]
                ].to_markdown(index=False, floatfmt=".4f"),
                "",
            ]
        )
        for forecast in display.head(10).itertuples():
            drivers = latest_drivers[latest_drivers["forecast_id"].eq(forecast.forecast_id)]
            provisional = drivers[drivers["feature_usable_for_live"]].head(4)
            label = (
                "provisional drivers (Development-screened; positive holdout point effect)"
                if not provisional.empty
                else "model-only attributions"
            )
            selected = provisional if not provisional.empty else drivers.head(4)
            driver_text = "; ".join(
                f"{row.feature} (state z={row.feature_state_robust_z:.2f}, "
                f"SHAP {row.shap_contribution:+.4g})"
                for row in selected.itertuples()
            )
            lines.append(
                f"- **{forecast.asset} {forecast.tenor_dte}D · {forecast.display_name} · "
                f"{forecast.horizon}D:** {forecast.forecast_direction}, "
                f"p={forecast.probability_direction:.1%}, expected move "
                f"{forecast.expected_change:+.4g}; {forecast.champion_model}; "
                f"{label}: {driver_text}"
            )
        lines.append("")
        model_only = latest[
            latest["decision_model_eligible"] & ~latest["live_driver_eligible"]
        ].sort_values("confidence_score", ascending=False)
        if not model_only.empty:
            lines.extend(
                [
                    "### Model-combination diagnostics without an isolated LOFO driver",
                    "",
                    "These models pass the original configured model-level gates, but no "
                    "individual dynamic feature passes the feature-level rule. A failed or "
                    "unavailable natural-benchmark audit remains research-only and cannot "
                    "support a literal ‘because feature X’ statement.",
                    "",
                    model_only[
                        [
                            "analysis_date",
                            "asset",
                            "tenor_dte",
                            "display_name",
                            "horizon",
                            "champion_model",
                            "forecast_direction",
                            "expected_change",
                            "probability_direction",
                            "forecast_status",
                        ]
                    ]
                    .head(10)
                    .to_markdown(index=False, floatfmt=".4f"),
                    "",
                ]
            )
    usable = (
        linear_features[linear_features["usable_for_decision"]]
        if not linear_features.empty
        else linear_features
    )
    lines.extend(["## Replicated linear feature evidence", ""])
    if usable.empty:
        lines.extend(
            [
                "No linear feature clears model, benchmark, cluster and coefficient-stability "
                "gates simultaneously.",
                "",
            ]
        )
    else:
        all_not_strong = not bool(usable["strong_feature_confirmation"].any())
        replication_note = (
            f"*These {len(usable)} provisional rows pass the BH-adjusted exploratory "
            "Development LOFO screening and have a positive fixed-period point effect. Every "
            "`strong_feature_confirmation` value is false because the fixed-period 95% "
            "interval crosses zero.*"
            if all_not_strong
            else f"*These {len(usable)} provisional rows pass the BH-adjusted exploratory "
            "Development LOFO screening and have a positive fixed-period point effect. Point "
            "replication is weaker than a positive fixed-period 95% interval; the latter is "
            "reported separately in `strong_feature_confirmation`.*"
        )
        lines.extend(
            [
                replication_note,
                "",
                usable[
                    [
                        "target",
                        "horizon",
                        "model",
                        "feature",
                        "feature_group",
                        "importance_share",
                        "sign_stability",
                        "holdout_importance_share",
                        "median_standardized_coefficient",
                        "lofo_date_equal_delta_mae",
                        "lofo_delta_mae_ci_low",
                        "lofo_holdout_delta_mae_ci_low",
                        "strong_feature_confirmation",
                    ]
                ]
                .head(60)
                .to_markdown(index=False, floatfmt=".4f"),
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation and limitations",
            "",
            "- Model family selection uses development OOS MAE only. The fixed period is read "
            "after selection for confirmation and never used to choose the champion.",
            "- Paired MAE uncertainty is computed after equal-weighting by date with a circular "
            "moving-block bootstrap; cross-sectional rows are not treated as independent days.",
            "- Asset and tenor gates expose pooled signals driven by only one commodity or one "
            "maturity bucket.",
            "- Exact linear SHAP is relative to the training-feature mean. TreeSHAP remains in "
            "the discovery layer. Neither attribution is causal.",
            "- A provisional live-usable linear driver requires the BH-adjusted bootstrap "
            "sign-frequency rule in Development, a positive holdout point effect and stable "
            "coefficient direction. This exploratory screen is not a calibrated hypothesis "
            "test. The stricter holdout-significant flag is reported separately and is not "
            "relaxed or hidden.",
            "- The target-specific natural-benchmark audit was added after result review. It "
            "is invalidation-only: failures are downgraded, while passes remain retrospective "
            "sensitivity evidence rather than new validation.",
            "- Because the project has been iterated while reviewing the fixed confirmation "
            "period, this is research evidence, not a pristine prospective production test. "
            "Freeze the pipeline and collect future shadow forecasts before risking capital.",
            "- Current snapshot freshness remains a hard gate; stale rows cannot become "
            "LIVE_WATCH.",
            "- Databento requests: `0`.",
            "",
        ]
    )
    return "\n".join(lines)


class DecisionPipeline:
    """Benchmark, select and explain a decision model using only stored local artifacts."""

    def __init__(self, config: MonitorConfig) -> None:
        self.config = config

    def refresh_evidence(self) -> dict[str, Any]:
        """Reapply decision/driver gates without refitting stored candidate models."""
        processed = self.config.paths.processed
        required = {
            "candidate predictions": processed / "forecast_candidate_predictions.parquet",
            "candidate metrics": processed / "forecast_candidate_model_metrics.parquet",
            "linear coefficients": processed / "forecast_linear_coefficients.parquet",
        }
        missing = [label for label, path in required.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing {', '.join(missing)}; run `energy-rv forecast-decision` first."
            )
        data, panel, targets, research_features, feature_groups, registry = _prepare_forecast_data(
            self.config
        )
        data, decision_features, decision_groups = _decision_features(
            data, research_features, feature_groups
        )
        candidates = pd.read_parquet(required["candidate predictions"])
        candidate_metrics = pd.read_parquet(required["candidate metrics"])
        coefficients = pd.read_parquet(required["linear coefficients"])
        decision, clusters = select_decision_models(candidates, candidate_metrics, self.config)
        economic_benchmark_audit = _run_decision_economic_benchmark_audit(
            candidates, targets, decision, self.config
        )
        lofo_raw_path = processed / "forecast_linear_lofo_raw.parquet"
        lofo_raw = (
            pd.read_parquet(lofo_raw_path)
            if lofo_raw_path.exists()
            else run_linear_lofo(
                data,
                decision_features,
                decision,
                candidates,
                self.config,
            )
        )
        lofo_summary = summarize_linear_lofo(lofo_raw, decision_groups, self.config)
        linear_features = summarize_linear_features(
            coefficients, decision, lofo_summary, self.config
        )
        xgb_usability_path = processed / "forecast_feature_usability.parquet"
        xgb_usability = (
            pd.read_parquet(xgb_usability_path) if xgb_usability_path.exists() else pd.DataFrame()
        )
        latest, latest_drivers = _latest_decision_forecasts(
            data,
            panel,
            research_features,
            decision_features,
            decision_groups,
            registry,
            decision,
            candidates,
            linear_features,
            xgb_usability,
            economic_benchmark_audit,
            self.config,
        )
        for name, frame in {
            "forecast_decision_metrics.parquet": decision,
            "forecast_cluster_robustness.parquet": clusters,
            "forecast_linear_lofo_raw.parquet": lofo_raw,
            "forecast_linear_lofo_summary.parquet": lofo_summary,
            "forecast_linear_feature_stability.parquet": linear_features,
            "latest_decision_forecasts.parquet": latest,
            "latest_decision_forecast_drivers.parquet": latest_drivers,
        }.items():
            _atomic_parquet(frame, processed / name)
        summary = _decision_summary(
            candidates,
            candidate_metrics,
            decision,
            clusters,
            linear_features,
            latest,
            economic_benchmark_audit,
        )
        summary["report"] = "README.md"
        _write_json(summary, self.config.paths.outputs / "ml_decision_summary.json")
        return summary

    def run(self) -> dict[str, Any]:
        processed = self.config.paths.processed
        xgb_path = processed / "forecast_predictions.parquet"
        if not xgb_path.exists():
            raise FileNotFoundError(
                "Run `energy-rv forecast` once before the decision layer; no network access is used."
            )
        data, panel, targets, research_features, feature_groups, registry = _prepare_forecast_data(
            self.config
        )
        data, decision_features, decision_groups = _decision_features(
            data, research_features, feature_groups
        )
        xgb = pd.read_parquet(xgb_path).copy()
        specifications = sorted(
            set(zip(data["target"], data["horizon"], strict=False)),
            key=lambda value: (str(value[0]), int(value[1])),
        )
        # A pre-alias-removal XGBoost artifact can still contain the exact rr25 sign
        # mirror removed from current target construction. Restrict every rebuild to
        # the current registry before joining model families.
        current_specifications = pd.DataFrame(specifications, columns=["target", "horizon"])
        xgb = xgb.merge(
            current_specifications,
            on=["target", "horizon"],
            how="inner",
            validate="many_to_one",
        )
        results: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
        workers = min(int(self.config.forecast["workers"]), len(specifications))
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            futures = {}
            for index, (target, horizon) in enumerate(specifications):
                sample = data[data["target"].eq(target) & data["horizon"].eq(horizon)].copy()
                future = pool.submit(
                    _linear_specification,
                    sample,
                    str(target),
                    int(horizon),
                    decision_features,
                    decision_groups,
                    self.config,
                    _stable_seed(
                        _project_seed(self.config),
                        "linear_specification",
                        target,
                        horizon,
                    ),
                )
                futures[future] = (index, target, horizon)
            for completed, future in enumerate(as_completed(futures), start=1):
                index, target, horizon = futures[future]
                results[index] = future.result()
                LOGGER.info(
                    "decision linear progress: %s/%s (%s %sD)",
                    completed,
                    len(specifications),
                    target,
                    horizon,
                )
        linear_predictions = pd.concat(
            [results[index][0] for index in sorted(results)], ignore_index=True
        )
        coefficients = pd.concat(
            [results[index][1] for index in sorted(results)], ignore_index=True
        )
        xgb["model"] = "xgboost"
        xgb["model_feature_count"] = len(research_features)
        xgb["selected_hyperparameters"] = xgb["estimators"].map(
            lambda value: json.dumps({"estimators": int(value)})
        )
        candidate_columns = linear_predictions.columns.tolist()
        xgb_candidates = xgb.reindex(columns=candidate_columns)
        baseline_template = xgb_candidates.copy()
        historical = baseline_template.copy()
        historical["model"] = "historical_mean"
        historical["prediction"] = historical["baseline_prediction"]
        historical["model_feature_count"] = 0
        historical["selected_hyperparameters"] = "{}"
        zero = baseline_template.copy()
        zero["model"] = "zero_change"
        zero["prediction"] = 0.0
        zero["model_feature_count"] = 0
        zero["selected_hyperparameters"] = "{}"
        candidates = pd.concat(
            [xgb_candidates, linear_predictions, historical, zero], ignore_index=True
        )
        candidates = _candidate_distributions(candidates, self.config)
        candidate_metrics, candidate_null = _candidate_model_metrics(candidates, self.config)
        decision, clusters = select_decision_models(candidates, candidate_metrics, self.config)
        economic_benchmark_audit = _run_decision_economic_benchmark_audit(
            candidates, targets, decision, self.config
        )
        lofo_raw = run_linear_lofo(
            data,
            decision_features,
            decision,
            candidates,
            self.config,
        )
        lofo_summary = summarize_linear_lofo(lofo_raw, decision_groups, self.config)
        linear_features = summarize_linear_features(
            coefficients, decision, lofo_summary, self.config
        )
        xgb_usability_path = processed / "forecast_feature_usability.parquet"
        xgb_usability = (
            pd.read_parquet(xgb_usability_path) if xgb_usability_path.exists() else pd.DataFrame()
        )
        latest, latest_drivers = _latest_decision_forecasts(
            data,
            panel,
            research_features,
            decision_features,
            decision_groups,
            registry,
            decision,
            candidates,
            linear_features,
            xgb_usability,
            economic_benchmark_audit,
            self.config,
        )
        artifacts = {
            "forecast_candidate_predictions.parquet": candidates,
            "forecast_candidate_model_metrics.parquet": candidate_metrics,
            "forecast_candidate_null_distribution.parquet": candidate_null,
            "forecast_decision_metrics.parquet": decision,
            "forecast_cluster_robustness.parquet": clusters,
            "forecast_linear_coefficients.parquet": coefficients,
            "forecast_linear_lofo_raw.parquet": lofo_raw,
            "forecast_linear_lofo_summary.parquet": lofo_summary,
            "forecast_linear_feature_stability.parquet": linear_features,
            "latest_decision_forecasts.parquet": latest,
            "latest_decision_forecast_drivers.parquet": latest_drivers,
        }
        for name, frame in artifacts.items():
            _atomic_parquet(frame, processed / name)
        summary = _decision_summary(
            candidates,
            candidate_metrics,
            decision,
            clusters,
            linear_features,
            latest,
            economic_benchmark_audit,
        )
        summary["report"] = "README.md"
        _write_json(summary, self.config.paths.outputs / "ml_decision_summary.json")
        return summary
