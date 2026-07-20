"""Point-in-time models for classic option-surface repricing.

The module deliberately keeps the modelling contract narrow: features known on
``signal_date`` predict the delayed-entry change in the surface quantity that
defines a classic package. Fixed-structure paths provide availability and a
conservative transaction-cost hurdle, not the forecast target.
Every fit is isolated by trade family and holding horizon, and outer/inner time
splits purge labels whose ``exit_date`` is not strictly before the next test
period.  Realised test-period transaction costs are retained for audit only;
trade-side decisions use an upper-quantile cost estimate fitted on training data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

TARGET_COLUMN = "gross_repricing_per_gross_vega"
COST_COLUMN = "cost_per_gross_vega"
LONG_NET_COLUMN = "long_net_pnl_per_gross_vega"
SHORT_NET_COLUMN = "short_net_pnl_per_gross_vega"

_LABEL_COLUMNS = {
    "trade_family",
    "horizon_sessions",
    "signal_date",
    "entry_date",
    "exit_date",
    "asset",
    "tenor_dte",
    "executable",
    TARGET_COLUMN,
    COST_COLUMN,
    LONG_NET_COLUMN,
    SHORT_NET_COLUMN,
}
_OUTCOME_OR_AUDIT_COLUMNS = {
    *_LABEL_COLUMNS,
    "label_id",
    "rejection_reason",
    "gross_vega_usd_per_vol_point",
    "long_pnl_usd",
    "short_pnl_usd",
    "entry_observed_at",
    "exit_observed_at",
    "chronology_pass",
    "model_target_kind",
    "model_target_unit",
    "model_target_is_realized_strategy_pnl",
    "model_target_surface_measure",
    "gross_vega_surface_multiplier",
    "surface_entry_value",
    "surface_exit_value",
    "surface_entry_quality",
    "surface_exit_quality",
    "surface_target_available",
    "surface_repricing_change_vol_points",
    "measured_delta_hedged_gross_repricing_per_gross_vega",
    "measured_delta_hedged_long_net_pnl_per_gross_vega",
    "measured_delta_hedged_short_net_pnl_per_gross_vega",
}


@dataclass(frozen=True)
class TradeIdeaModelSettings:
    """Controls for time splits, regularisation, and training-only cost estimates."""

    min_train_dates: int = 60
    min_train_rows: int = 60
    test_dates: int = 20
    embargo_dates: int = 5
    ridge_alphas: tuple[float, ...] = (10.0, 1.0, 0.1, 100.0)
    inner_validation_fraction: float = 0.15
    inner_min_validation_dates: int = 10
    inner_min_train_dates: int = 30
    winsor_lower_quantile: float = 0.01
    winsor_upper_quantile: float = 0.99
    conservative_cost_quantile: float = 0.90
    min_cost_group_rows: int = 20
    final_holdout_start: str | pd.Timestamp | None = None

    def __post_init__(self) -> None:
        if self.min_train_dates < 2 or self.min_train_rows < 2:
            raise ValueError("min_train_dates and min_train_rows must be at least two")
        if self.test_dates < 1 or self.embargo_dates < 0:
            raise ValueError("test_dates must be positive and embargo_dates non-negative")
        if not self.ridge_alphas or any(alpha < 0 for alpha in self.ridge_alphas):
            raise ValueError("ridge_alphas must contain non-negative values")
        if not 0.0 < self.inner_validation_fraction < 0.5:
            raise ValueError("inner_validation_fraction must be between zero and 0.5")
        if self.inner_min_validation_dates < 1 or self.inner_min_train_dates < 2:
            raise ValueError("inner temporal split minimums are invalid")
        if not 0.0 <= self.winsor_lower_quantile < self.winsor_upper_quantile <= 1.0:
            raise ValueError("winsor quantiles must be ordered inside [0, 1]")
        if not 0.5 <= self.conservative_cost_quantile < 1.0:
            raise ValueError("conservative_cost_quantile must be in [0.5, 1.0)")
        if self.min_cost_group_rows < 1:
            raise ValueError("min_cost_group_rows must be positive")
        if self.final_holdout_start is not None:
            try:
                pd.Timestamp(self.final_holdout_start)
            except (TypeError, ValueError) as exc:
                raise ValueError("final_holdout_start is not a valid date") from exc


def _numeric_frame(frame: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    output: dict[str, pd.Series] = {}
    for feature in features:
        if feature not in frame:
            raise ValueError(f"Missing model feature: {feature}")
        original = frame[feature]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & numeric.isna()
        if invalid.any():
            raise ValueError(f"Feature {feature} contains non-numeric values")
        if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"Feature {feature} contains infinite values")
        output[feature] = numeric.astype(float)
    return pd.DataFrame(output, index=frame.index)


@dataclass(frozen=True)
class TradeFeaturePreprocessor:
    """Training-only winsorisation, median imputation, and standardisation."""

    features: tuple[str, ...]
    lower_bounds: dict[str, float]
    upper_bounds: dict[str, float]
    medians: dict[str, float]
    means: dict[str, float]
    scales: dict[str, float]

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        features: Sequence[str],
        *,
        lower_quantile: float,
        upper_quantile: float,
    ) -> TradeFeaturePreprocessor:
        names = tuple(features)
        numeric = _numeric_frame(frame, names)
        lower = numeric.quantile(lower_quantile)
        upper = numeric.quantile(upper_quantile)
        for feature in names:
            if not np.isfinite(lower[feature]) or not np.isfinite(upper[feature]):
                lower[feature] = 0.0
                upper[feature] = 0.0
        clipped = numeric.clip(lower=lower, upper=upper, axis="columns")
        medians = clipped.median().fillna(0.0)
        filled = clipped.fillna(medians)
        means = filled.mean().fillna(0.0)
        scales = filled.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
        return cls(
            features=names,
            lower_bounds={name: float(lower[name]) for name in names},
            upper_bounds={name: float(upper[name]) for name in names},
            medians={name: float(medians[name]) for name in names},
            means={name: float(means[name]) for name in names},
            scales={name: float(scales[name]) for name in names},
        )

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        numeric = _numeric_frame(frame, self.features)
        columns = {}
        for feature in self.features:
            values = numeric[feature].clip(
                lower=self.lower_bounds[feature], upper=self.upper_bounds[feature]
            )
            values = values.fillna(self.medians[feature])
            columns[feature] = (values - self.means[feature]) / self.scales[feature]
        return pd.DataFrame(columns, index=frame.index).loc[:, self.features]


@dataclass(frozen=True)
class ConservativeCostEstimator:
    """Upper-quantile round-trip cost fitted without test-period information."""

    quantile: float
    global_cost: float
    asset_tenor_costs: dict[tuple[str, int], float]
    minimum_group_rows: int

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        *,
        quantile: float,
        minimum_group_rows: int,
    ) -> ConservativeCostEstimator:
        costs = pd.to_numeric(frame[COST_COLUMN], errors="coerce")
        if costs.isna().any() or (costs < 0.0).any():
            raise ValueError("Training costs must be finite and non-negative")
        global_cost = float(costs.quantile(quantile))
        groups: dict[tuple[str, int], float] = {}
        grouped = frame.assign(_cost=costs).groupby(["asset", "tenor_dte"], sort=True)
        for (asset, tenor), group in grouped:
            if len(group) >= minimum_group_rows:
                groups[(str(asset), int(tenor))] = float(group["_cost"].quantile(quantile))
        return cls(
            quantile=float(quantile),
            global_cost=global_cost,
            asset_tenor_costs=groups,
            minimum_group_rows=int(minimum_group_rows),
        )

    def predict_with_scope(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if "asset" not in frame or "tenor_dte" not in frame:
            return (
                np.full(len(frame), self.global_cost, dtype=float),
                np.full(len(frame), "family_horizon", dtype=object),
            )
        estimates: list[float] = []
        scopes: list[str] = []
        for asset, tenor in zip(frame["asset"], frame["tenor_dte"], strict=True):
            key = (str(asset), int(tenor))
            if key in self.asset_tenor_costs:
                estimates.append(self.asset_tenor_costs[key])
                scopes.append("asset_tenor")
            else:
                estimates.append(self.global_cost)
                scopes.append("family_horizon")
        return np.asarray(estimates, dtype=float), np.asarray(scopes, dtype=object)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        estimates, _ = self.predict_with_scope(frame)
        return estimates


@dataclass
class FittedTradeIdeaModel:
    """One final or fold-level model, including its fitted feature and cost transforms."""

    trade_family: str
    horizon_sessions: int
    model_name: str
    features: tuple[str, ...]
    model: Ridge
    preprocessor: TradeFeaturePreprocessor
    cost_estimator: ConservativeCostEstimator
    selected_alpha: float
    training_rows: int
    training_dates: int
    training_signal_start: pd.Timestamp
    training_signal_end: pd.Timestamp
    max_training_exit_date: pd.Timestamp

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        transformed = self.preprocessor.transform(frame)
        return np.asarray(self.model.predict(transformed), dtype=float)

    def additive_contributions(
        self, frame: pd.DataFrame
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Return exact Ridge contributions, base values, and reconstructed predictions."""
        transformed = self.preprocessor.transform(frame)
        coefficients = np.asarray(self.model.coef_, dtype=float)
        contributions = transformed.mul(coefficients, axis="columns")
        base = np.full(len(frame), float(self.model.intercept_), dtype=float)
        prediction = base + contributions.sum(axis=1).to_numpy(dtype=float)
        return contributions, base, prediction

    def cost_adjusted_predictions(self, frame: pd.DataFrame) -> pd.DataFrame:
        gross = self.predict(frame)
        cost, scope = self.cost_estimator.predict_with_scope(frame)
        long_net = gross - cost
        short_net = -gross - cost
        preferred = np.where(long_net >= short_net, "LONG", "SHORT")
        selected = np.maximum(long_net, short_net)
        return pd.DataFrame(
            {
                "gross_prediction": gross,
                "conservative_cost_per_gross_vega": cost,
                "cost_estimate_scope": scope,
                "long_net_prediction": long_net,
                "short_net_prediction": short_net,
                "preferred_side": preferred,
                "selected_net_prediction": selected,
                "candidate_flag": selected > 0.0,
            },
            index=frame.index,
        )


@dataclass(frozen=True)
class PurgedDateFold:
    fold: int
    train_dates: tuple[pd.Timestamp, ...]
    test_dates: tuple[pd.Timestamp, ...]
    period: str = "development"
    is_final_holdout: bool = False

    @property
    def test_start(self) -> pd.Timestamp:
        return self.test_dates[0]

    @property
    def test_end(self) -> pd.Timestamp:
        return self.test_dates[-1]

    def split(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        train = frame[
            frame["signal_date"].isin(self.train_dates)
            & frame["exit_date"].lt(self.test_start)
        ].copy()
        test = frame[frame["signal_date"].isin(self.test_dates)].copy()
        return train, test


@dataclass
class TradeIdeaModelResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    coefficients: pd.DataFrame
    folds: pd.DataFrame
    specifications: pd.DataFrame
    final_models: dict[tuple[str, int, str], FittedTradeIdeaModel]

    def get_model(
        self, trade_family: str, horizon_sessions: int, model_name: str = "full_ridge"
    ) -> FittedTradeIdeaModel:
        aliases = {"full": "full_ridge", "surface_only": "surface_only_ridge"}
        key = (str(trade_family), int(horizon_sessions), aliases.get(model_name, model_name))
        if key not in self.final_models:
            raise KeyError(f"No final fitted trade-idea model for {key}")
        return self.final_models[key]


def _normalise_dates(series: pd.Series, name: str) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if parsed.isna().any():
        raise ValueError(f"{name} contains invalid dates")
    return parsed.dt.tz_convert(None).dt.normalize()


def prepare_trade_idea_frame(
    labels: pd.DataFrame,
    feature_frame: pd.DataFrame,
    *,
    full_features: Sequence[str],
    surface_features: Sequence[str],
    feature_date_column: str = "analysis_date",
) -> pd.DataFrame:
    """Validate executable labels and join signal-date features one-to-one."""
    missing_labels = sorted(_LABEL_COLUMNS - set(labels.columns))
    if missing_labels:
        raise ValueError(f"labels is missing required columns: {missing_labels}")
    full = tuple(dict.fromkeys(full_features))
    surface = tuple(dict.fromkeys(surface_features))
    if not full or not surface:
        raise ValueError("Both full_features and surface_features must be non-empty")
    missing_from_full = sorted(set(surface) - set(full))
    if missing_from_full:
        raise ValueError(f"surface_features must be nested in full_features: {missing_from_full}")
    forbidden = sorted(set(full) & _OUTCOME_OR_AUDIT_COLUMNS)
    if forbidden:
        raise ValueError(f"Outcome, chronology, and audit columns cannot be features: {forbidden}")
    feature_keys = {feature_date_column, "asset", "tenor_dte"}
    missing_feature_columns = sorted((feature_keys | set(full)) - set(feature_frame.columns))
    if missing_feature_columns:
        raise ValueError(f"feature_frame is missing columns: {missing_feature_columns}")

    outcomes = labels.copy()
    for date_column in ("signal_date", "entry_date", "exit_date"):
        outcomes[date_column] = _normalise_dates(outcomes[date_column], date_column)
    outcomes["asset"] = outcomes["asset"].astype(str)
    outcomes["tenor_dte"] = pd.to_numeric(outcomes["tenor_dte"], errors="raise").astype(int)
    outcomes["horizon_sessions"] = pd.to_numeric(
        outcomes["horizon_sessions"], errors="raise"
    ).astype(int)
    outcomes = outcomes[outcomes["executable"].eq(True)].copy()  # noqa: E712
    if outcomes.empty:
        raise ValueError("labels contains no executable observations")
    outcome_key = [
        "trade_family",
        "horizon_sessions",
        "signal_date",
        "asset",
        "tenor_dte",
    ]
    if outcomes.duplicated(outcome_key).any():
        raise ValueError("Executable labels are not unique by family, horizon, date, asset, tenor")
    for column in (TARGET_COLUMN, COST_COLUMN, LONG_NET_COLUMN, SHORT_NET_COLUMN):
        outcomes[column] = pd.to_numeric(outcomes[column], errors="coerce")
        if not np.isfinite(outcomes[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Executable labels contain non-finite {column}")
    if (outcomes[COST_COLUMN] < 0.0).any():
        raise ValueError("Executable labels contain negative costs")
    if not (
        outcomes["entry_date"].gt(outcomes["signal_date"])
        & outcomes["exit_date"].gt(outcomes["entry_date"])
    ).all():
        raise ValueError("Executable labels violate signal < entry < exit chronology")
    if not np.allclose(
        outcomes[LONG_NET_COLUMN],
        outcomes[TARGET_COLUMN] - outcomes[COST_COLUMN],
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("Long-net labels do not reconcile to gross repricing minus cost")
    if not np.allclose(
        outcomes[SHORT_NET_COLUMN],
        -outcomes[TARGET_COLUMN] - outcomes[COST_COLUMN],
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("Short-net labels do not reconcile to negative gross repricing minus cost")

    features = feature_frame[[feature_date_column, "asset", "tenor_dte", *full]].copy()
    features = features.rename(columns={feature_date_column: "signal_date"})
    features["signal_date"] = _normalise_dates(features["signal_date"], feature_date_column)
    features["asset"] = features["asset"].astype(str)
    features["tenor_dte"] = pd.to_numeric(features["tenor_dte"], errors="raise").astype(int)
    feature_key = ["signal_date", "asset", "tenor_dte"]
    if features.duplicated(feature_key).any():
        raise ValueError("feature_frame is not unique by date, asset, tenor")
    numeric = _numeric_frame(features, full)
    features.loc[:, full] = numeric
    joined = outcomes.merge(features, on=feature_key, how="left", validate="many_to_one", indicator=True)
    if joined["_merge"].ne("both").any():
        missing = int(joined["_merge"].ne("both").sum())
        raise ValueError(f"{missing} executable labels have no signal-date feature row")
    joined = joined.drop(columns="_merge")
    joined["full_feature_coverage"] = joined.loc[:, full].notna().mean(axis=1)
    joined["surface_feature_coverage"] = joined.loc[:, surface].notna().mean(axis=1)
    return joined.sort_values(outcome_key, kind="stable").reset_index(drop=True)


def make_purged_expanding_folds(
    frame: pd.DataFrame,
    settings: TradeIdeaModelSettings | None = None,
) -> tuple[PurgedDateFold, ...]:
    """Create expanding date folds with exit-date purge and a signal-date embargo."""
    settings = settings or TradeIdeaModelSettings()
    for column in ("signal_date", "exit_date"):
        if column not in frame:
            raise ValueError(f"frame is missing {column}")
    dates = tuple(pd.Timestamp(value) for value in sorted(frame["signal_date"].unique()))
    if settings.final_holdout_start is None:
        development_dates = dates
        holdout_dates: tuple[pd.Timestamp, ...] = ()
    else:
        holdout_start = pd.Timestamp(settings.final_holdout_start).normalize()
        development_dates = tuple(date for date in dates if date < holdout_start)
        holdout_dates = tuple(date for date in dates if date >= holdout_start)
    folds: list[PurgedDateFold] = []
    cursor = settings.min_train_dates
    while cursor < len(development_dates):
        test_dates = development_dates[cursor : cursor + settings.test_dates]
        if not test_dates:
            break
        test_start = test_dates[0]
        allowed_end = max(0, cursor - settings.embargo_dates)
        allowed = development_dates[:allowed_end]
        train_mask = frame["signal_date"].isin(allowed) & frame["exit_date"].lt(test_start)
        train = frame.loc[train_mask]
        actual_train_dates = tuple(
            pd.Timestamp(value) for value in sorted(train["signal_date"].unique())
        )
        test_rows = frame[frame["signal_date"].isin(test_dates)]
        enough = (
            len(actual_train_dates) >= settings.min_train_dates
            and len(train) >= settings.min_train_rows
            and not test_rows.empty
        )
        if enough:
            folds.append(
                PurgedDateFold(
                    fold=len(folds),
                    train_dates=actual_train_dates,
                    test_dates=tuple(test_dates),
                    period="development",
                    is_final_holdout=False,
                )
            )
            cursor += settings.test_dates
        else:
            cursor += 1
    if holdout_dates:
        test_start = holdout_dates[0]
        allowed_end = max(0, len(development_dates) - settings.embargo_dates)
        allowed = development_dates[:allowed_end]
        train = frame[
            frame["signal_date"].isin(allowed) & frame["exit_date"].lt(test_start)
        ]
        actual_train_dates = tuple(
            pd.Timestamp(value) for value in sorted(train["signal_date"].unique())
        )
        test_rows = frame[frame["signal_date"].isin(holdout_dates)]
        if (
            len(actual_train_dates) >= settings.min_train_dates
            and len(train) >= settings.min_train_rows
            and not test_rows.empty
        ):
            folds.append(
                PurgedDateFold(
                    fold=len(folds),
                    train_dates=actual_train_dates,
                    test_dates=holdout_dates,
                    period="final_holdout",
                    is_final_holdout=True,
                )
            )
    return tuple(folds)


def _date_equal_mae(actual: pd.Series, prediction: np.ndarray, dates: pd.Series) -> float:
    errors = pd.DataFrame(
        {"date": dates.to_numpy(), "absolute_error": np.abs(actual.to_numpy() - prediction)}
    )
    return float(errors.groupby("date", sort=False)["absolute_error"].mean().mean())


def _fit_ridge(
    train: pd.DataFrame,
    features: tuple[str, ...],
    alpha: float,
    settings: TradeIdeaModelSettings,
) -> tuple[TradeFeaturePreprocessor, Ridge]:
    preprocessor = TradeFeaturePreprocessor.fit(
        train,
        features,
        lower_quantile=settings.winsor_lower_quantile,
        upper_quantile=settings.winsor_upper_quantile,
    )
    model = Ridge(alpha=float(alpha))
    model.fit(preprocessor.transform(train), train[TARGET_COLUMN].to_numpy(dtype=float))
    return preprocessor, model


def _select_alpha(
    train: pd.DataFrame,
    features: tuple[str, ...],
    settings: TradeIdeaModelSettings,
) -> float:
    dates = tuple(pd.Timestamp(value) for value in sorted(train["signal_date"].unique()))
    validation_count = max(
        settings.inner_min_validation_dates,
        int(np.ceil(settings.inner_validation_fraction * len(dates))),
    )
    validation_start_position = len(dates) - validation_count
    allowed_end = validation_start_position - settings.embargo_dates
    if allowed_end < settings.inner_min_train_dates or validation_start_position <= 0:
        return float(settings.ridge_alphas[0])
    validation_dates = dates[validation_start_position:]
    validation_start = validation_dates[0]
    allowed = dates[:allowed_end]
    inner = train[
        train["signal_date"].isin(allowed) & train["exit_date"].lt(validation_start)
    ]
    validation = train[train["signal_date"].isin(validation_dates)]
    if (
        inner["signal_date"].nunique() < settings.inner_min_train_dates
        or len(inner) < settings.inner_min_train_dates
        or validation.empty
    ):
        return float(settings.ridge_alphas[0])
    scored: list[tuple[float, int, float]] = []
    for order, alpha in enumerate(settings.ridge_alphas):
        preprocessor, model = _fit_ridge(inner, features, float(alpha), settings)
        prediction = np.asarray(model.predict(preprocessor.transform(validation)), dtype=float)
        score = _date_equal_mae(
            validation[TARGET_COLUMN], prediction, validation["signal_date"]
        )
        scored.append((score, order, float(alpha)))
    return min(scored)[2]


def _fit_one_model(
    train: pd.DataFrame,
    *,
    trade_family: str,
    horizon_sessions: int,
    model_name: str,
    features: tuple[str, ...],
    settings: TradeIdeaModelSettings,
    cost_estimator: ConservativeCostEstimator,
) -> FittedTradeIdeaModel:
    alpha = _select_alpha(train, features, settings)
    preprocessor, model = _fit_ridge(train, features, alpha, settings)
    return FittedTradeIdeaModel(
        trade_family=str(trade_family),
        horizon_sessions=int(horizon_sessions),
        model_name=model_name,
        features=features,
        model=model,
        preprocessor=preprocessor,
        cost_estimator=cost_estimator,
        selected_alpha=alpha,
        training_rows=len(train),
        training_dates=int(train["signal_date"].nunique()),
        training_signal_start=pd.Timestamp(train["signal_date"].min()),
        training_signal_end=pd.Timestamp(train["signal_date"].max()),
        max_training_exit_date=pd.Timestamp(train["exit_date"].max()),
    )


def _model_coefficient_records(
    fitted: FittedTradeIdeaModel,
    *,
    fold: int | None,
    is_final_fit: bool,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for feature, coefficient in zip(
        fitted.features, np.asarray(fitted.model.coef_, dtype=float), strict=True
    ):
        records.append(
            {
                "trade_family": fitted.trade_family,
                "horizon_sessions": fitted.horizon_sessions,
                "model": fitted.model_name,
                "fold": fold,
                "is_final_fit": is_final_fit,
                "feature": feature,
                "standardized_coefficient": float(coefficient),
                "raw_unit_coefficient_after_winsor": float(
                    coefficient / fitted.preprocessor.scales[feature]
                ),
                "selected_alpha": fitted.selected_alpha,
                "training_rows": fitted.training_rows,
                "training_dates": fitted.training_dates,
                "training_signal_start": fitted.training_signal_start,
                "training_signal_end": fitted.training_signal_end,
                "max_training_exit_date": fitted.max_training_exit_date,
            }
        )
    return records


def _prediction_block(
    test: pd.DataFrame,
    train: pd.DataFrame,
    full_model: FittedTradeIdeaModel,
    surface_model: FittedTradeIdeaModel,
    fold: PurgedDateFold,
) -> pd.DataFrame:
    identity = [
        column
        for column in (
            "label_id",
            "trade_family",
            "horizon_sessions",
            "signal_date",
            "entry_date",
            "exit_date",
            "asset",
            "tenor_dte",
            "full_feature_coverage",
            "surface_feature_coverage",
        )
        if column in test
    ]
    output = test.loc[:, identity].copy()
    actual = test[TARGET_COLUMN].to_numpy(dtype=float)
    actual_cost = test[COST_COLUMN].to_numpy(dtype=float)
    long_actual = test[LONG_NET_COLUMN].to_numpy(dtype=float)
    short_actual = test[SHORT_NET_COLUMN].to_numpy(dtype=float)
    full_prediction = full_model.predict(test)
    surface_prediction = surface_model.predict(test)
    mean_prediction = np.full(len(test), float(train[TARGET_COLUMN].mean()))
    zero_prediction = np.zeros(len(test), dtype=float)
    conservative_cost, cost_scope = full_model.cost_estimator.predict_with_scope(test)
    output["fold"] = fold.fold
    output["period"] = fold.period
    output["is_final_holdout"] = fold.is_final_holdout
    output["train_signal_start"] = train["signal_date"].min()
    output["train_signal_end"] = train["signal_date"].max()
    output["max_train_exit_date"] = train["exit_date"].max()
    output["test_start"] = fold.test_start
    output["test_end"] = fold.test_end
    output["actual_gross_repricing_per_gross_vega"] = actual
    output["actual_cost_per_gross_vega"] = actual_cost
    output["actual_long_net_pnl_per_gross_vega"] = long_actual
    output["actual_short_net_pnl_per_gross_vega"] = short_actual
    output["full_prediction"] = full_prediction
    output["surface_only_prediction"] = surface_prediction
    output["expanding_mean_prediction"] = mean_prediction
    output["zero_prediction"] = zero_prediction
    output["full_residual"] = actual - full_prediction
    output["surface_only_residual"] = actual - surface_prediction
    output["expanding_mean_residual"] = actual - mean_prediction
    output["zero_residual"] = actual
    output["conservative_cost_per_gross_vega"] = conservative_cost
    output["cost_estimate_scope"] = cost_scope
    output["full_alpha"] = full_model.selected_alpha
    output["surface_only_alpha"] = surface_model.selected_alpha
    for prefix, prediction in (
        ("full", full_prediction),
        ("surface_only", surface_prediction),
    ):
        long_net = prediction - conservative_cost
        short_net = -prediction - conservative_cost
        preferred = np.where(long_net >= short_net, "LONG", "SHORT")
        selected = np.maximum(long_net, short_net)
        realised = np.where(preferred == "LONG", long_actual, short_actual)
        output[f"{prefix}_long_net_prediction"] = long_net
        output[f"{prefix}_short_net_prediction"] = short_net
        output[f"{prefix}_preferred_side"] = preferred
        output[f"{prefix}_selected_net_prediction"] = selected
        output[f"{prefix}_candidate_flag"] = selected > 0.0
        output[f"{prefix}_selected_realized_net_pnl_per_gross_vega"] = realised
    # The unprefixed decision columns intentionally refer to the Full model.
    output["preferred_side"] = output["full_preferred_side"]
    output["selected_net_prediction"] = output["full_selected_net_prediction"]
    output["candidate_flag"] = output["full_candidate_flag"]
    output["selected_realized_net_pnl_per_gross_vega"] = output[
        "full_selected_realized_net_pnl_per_gross_vega"
    ]
    return output


def _safe_spearman(actual: np.ndarray, prediction: np.ndarray) -> float:
    if len(actual) < 3 or np.nanstd(actual) == 0.0 or np.nanstd(prediction) == 0.0:
        return float("nan")
    return float(spearmanr(actual, prediction).statistic)


def _metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    model_columns = {
        "full_ridge": "full_prediction",
        "surface_only_ridge": "surface_only_prediction",
        "expanding_mean": "expanding_mean_prediction",
        "zero": "zero_prediction",
    }
    records: list[dict[str, object]] = []
    grouped = predictions.groupby(["trade_family", "horizon_sessions"], sort=True)
    for (family, horizon), group in grouped:
        actual = group["actual_gross_repricing_per_gross_vega"].to_numpy(dtype=float)
        baseline = group["expanding_mean_prediction"].to_numpy(dtype=float)
        surface = group["surface_only_prediction"].to_numpy(dtype=float)
        cost = group["conservative_cost_per_gross_vega"].to_numpy(dtype=float)
        baseline_mae = float(np.mean(np.abs(actual - baseline)))
        surface_mae = float(np.mean(np.abs(actual - surface)))
        baseline_sse = float(np.sum(np.square(actual - baseline)))
        for model_name, column in model_columns.items():
            prediction = group[column].to_numpy(dtype=float)
            absolute_error = np.abs(actual - prediction)
            squared_error = np.square(actual - prediction)
            preferred = np.where(prediction >= 0.0, "LONG", "SHORT")
            realised = np.where(
                preferred == "LONG",
                group["actual_long_net_pnl_per_gross_vega"],
                group["actual_short_net_pnl_per_gross_vega"],
            ).astype(float)
            selected_net = np.abs(prediction) - cost
            candidate = selected_net > 0.0
            candidate_realised = realised[candidate]
            records.append(
                {
                    "trade_family": family,
                    "horizon_sessions": int(horizon),
                    "model": model_name,
                    "observations": len(group),
                    "signal_dates": int(group["signal_date"].nunique()),
                    "folds": int(group["fold"].nunique()),
                    "mae": float(absolute_error.mean()),
                    "date_equal_mae": float(
                        pd.DataFrame(
                            {"date": group["signal_date"], "error": absolute_error}
                        )
                        .groupby("date", sort=False)["error"]
                        .mean()
                        .mean()
                    ),
                    "rmse": float(np.sqrt(squared_error.mean())),
                    "mean_residual": float(np.mean(actual - prediction)),
                    "rank_ic": _safe_spearman(actual, prediction),
                    "directional_accuracy": float(
                        np.mean(np.sign(actual) == np.sign(prediction))
                    ),
                    "oos_r2_vs_expanding_mean": (
                        float(1.0 - squared_error.sum() / baseline_sse)
                        if baseline_sse > 0.0
                        else float("nan")
                    ),
                    "mae_edge_vs_expanding_mean": baseline_mae
                    - float(absolute_error.mean()),
                    "mae_edge_vs_surface_only": surface_mae - float(absolute_error.mean()),
                    "candidate_rate": float(candidate.mean()),
                    "candidate_observations": int(candidate.sum()),
                    "mean_selected_net_prediction": float(selected_net.mean()),
                    "mean_selected_realized_net": float(realised.mean()),
                    "mean_candidate_realized_net": (
                        float(candidate_realised.mean())
                        if len(candidate_realised)
                        else float("nan")
                    ),
                    "candidate_cost_recovery_rate": (
                        float(np.mean(candidate_realised > 0.0))
                        if len(candidate_realised)
                        else float("nan")
                    ),
                }
            )
    return pd.DataFrame(records).sort_values(
        ["trade_family", "horizon_sessions", "model"], kind="stable"
    ).reset_index(drop=True)


def fit_trade_idea_models(
    labels: pd.DataFrame,
    feature_frame: pd.DataFrame,
    *,
    surface_features: Sequence[str],
    full_features: Sequence[str],
    settings: TradeIdeaModelSettings | None = None,
    feature_date_column: str = "analysis_date",
) -> TradeIdeaModelResult:
    """Fit nested Full/Surface Ridge models and return purged OOS evidence.

    ``final_models`` are refit on all supplied executable history for later
    candidate scoring.  Their ``max_training_exit_date`` makes the point-in-time
    boundary explicit to downstream callers.
    """
    settings = settings or TradeIdeaModelSettings()
    full = tuple(dict.fromkeys(full_features))
    surface = tuple(dict.fromkeys(surface_features))
    data = prepare_trade_idea_frame(
        labels,
        feature_frame,
        full_features=full,
        surface_features=surface,
        feature_date_column=feature_date_column,
    )
    prediction_blocks: list[pd.DataFrame] = []
    fold_records: list[dict[str, object]] = []
    coefficient_records: list[dict[str, object]] = []
    specification_records: list[dict[str, object]] = []
    final_models: dict[tuple[str, int, str], FittedTradeIdeaModel] = {}

    for (family, horizon), sample in data.groupby(
        ["trade_family", "horizon_sessions"], sort=True
    ):
        sample = sample.sort_values(["signal_date", "asset", "tenor_dte"], kind="stable")
        folds = make_purged_expanding_folds(sample, settings)
        for fold in folds:
            train, test = fold.split(sample)
            if not train["exit_date"].lt(fold.test_start).all():
                raise AssertionError("Purged fold contains a label not known before test start")
            cost_estimator = ConservativeCostEstimator.fit(
                train,
                quantile=settings.conservative_cost_quantile,
                minimum_group_rows=settings.min_cost_group_rows,
            )
            full_model = _fit_one_model(
                train,
                trade_family=str(family),
                horizon_sessions=int(horizon),
                model_name="full_ridge",
                features=full,
                settings=settings,
                cost_estimator=cost_estimator,
            )
            surface_model = _fit_one_model(
                train,
                trade_family=str(family),
                horizon_sessions=int(horizon),
                model_name="surface_only_ridge",
                features=surface,
                settings=settings,
                cost_estimator=cost_estimator,
            )
            prediction_blocks.append(
                _prediction_block(test, train, full_model, surface_model, fold)
            )
            coefficient_records.extend(
                _model_coefficient_records(full_model, fold=fold.fold, is_final_fit=False)
            )
            coefficient_records.extend(
                _model_coefficient_records(surface_model, fold=fold.fold, is_final_fit=False)
            )
            fold_records.append(
                {
                    "trade_family": family,
                    "horizon_sessions": int(horizon),
                    "fold": fold.fold,
                    "period": fold.period,
                    "is_final_holdout": fold.is_final_holdout,
                    "train_rows": len(train),
                    "train_dates": int(train["signal_date"].nunique()),
                    "train_signal_start": train["signal_date"].min(),
                    "train_signal_end": train["signal_date"].max(),
                    "max_train_exit_date": train["exit_date"].max(),
                    "test_rows": len(test),
                    "test_dates": int(test["signal_date"].nunique()),
                    "test_start": fold.test_start,
                    "test_end": fold.test_end,
                    "purge_pass": bool(train["exit_date"].lt(fold.test_start).all()),
                    "embargo_dates": settings.embargo_dates,
                }
            )

        enough_final_history = (
            sample["signal_date"].nunique() >= settings.min_train_dates
            and len(sample) >= settings.min_train_rows
        )
        if enough_final_history:
            final_cost = ConservativeCostEstimator.fit(
                sample,
                quantile=settings.conservative_cost_quantile,
                minimum_group_rows=settings.min_cost_group_rows,
            )
            for model_name, model_features in (
                ("full_ridge", full),
                ("surface_only_ridge", surface),
            ):
                fitted = _fit_one_model(
                    sample,
                    trade_family=str(family),
                    horizon_sessions=int(horizon),
                    model_name=model_name,
                    features=model_features,
                    settings=settings,
                    cost_estimator=final_cost,
                )
                final_models[(str(family), int(horizon), model_name)] = fitted
                coefficient_records.extend(
                    _model_coefficient_records(fitted, fold=None, is_final_fit=True)
                )
        status = (
            "oos_and_final_ready"
            if folds and enough_final_history
            else "final_only"
            if enough_final_history
            else "insufficient_history"
        )
        specification_records.append(
            {
                "trade_family": family,
                "horizon_sessions": int(horizon),
                "status": status,
                "executable_rows": len(sample),
                "signal_dates": int(sample["signal_date"].nunique()),
                "oos_folds": len(folds),
                "oos_rows": int(
                    sum(len(sample[sample["signal_date"].isin(fold.test_dates)]) for fold in folds)
                ),
                "final_models_fitted": 2 if enough_final_history else 0,
            }
        )

    predictions = (
        pd.concat(prediction_blocks, ignore_index=True)
        if prediction_blocks
        else pd.DataFrame()
    )
    if not predictions.empty:
        predictions = predictions.sort_values(
            ["trade_family", "horizon_sessions", "signal_date", "asset", "tenor_dte"],
            kind="stable",
        ).reset_index(drop=True)
    folds_frame = pd.DataFrame(fold_records)
    coefficients = pd.DataFrame(coefficient_records)
    specifications = pd.DataFrame(specification_records)
    return TradeIdeaModelResult(
        predictions=predictions,
        metrics=_metrics(predictions),
        coefficients=coefficients,
        folds=folds_frame,
        specifications=specifications,
        final_models=final_models,
    )
