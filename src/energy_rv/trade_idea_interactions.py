"""Predeclared, time-ordered feature-combination checks for classic trades.

The main trade models may learn many nonlinear relationships.  That is useful for
prediction but a poor basis for a clean claim about one particular feature pair.
This module therefore tests a short, economically motivated list of pairs with a
separate and deliberately simple ridge model.  The comparison is always main
effects versus the same main effects plus one standardized product term.

The result is predictive association, not causality and not a trading rule.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True, slots=True)
class InteractionSpec:
    feature_a: str
    feature_b: str
    market_hypothesis: str

    @property
    def interaction_id(self) -> str:
        return f"{self.feature_a}__x__{self.feature_b}"


PREDECLARED_INTERACTIONS: dict[str, tuple[InteractionSpec, ...]] = {
    "atm_straddle": (
        InteractionSpec(
            "iv_minus_rv_20",
            "jump_proxy_20",
            "The implied-versus-realized gap may matter differently after jump-heavy paths.",
        ),
        InteractionSpec(
            "eia_day",
            "front_curve_slope",
            "Inventory-event volatility may depend on the physical tightness encoded in the curve.",
        ),
        InteractionSpec(
            "cross_vol_residual",
            "cross_return_corr_60",
            "A cross-energy volatility dislocation may be more informative in connected regimes.",
        ),
    ),
    "risk_reversal_25d": (
        InteractionSpec(
            "residual_skew",
            "futures_log_return",
            "Residual skew may reprice differently after an underlying up or down move.",
        ),
        InteractionSpec(
            "spot_skew_beta",
            "futures_log_return",
            "The recent spot/skew relationship conditions the effect of today's return.",
        ),
        InteractionSpec(
            "eia_day",
            "front_curve_slope",
            "Inventory news and curve tightness can jointly change demand for downside protection.",
        ),
    ),
    "butterfly_25d": (
        InteractionSpec(
            "atm_total_variance_curvature",
            "realized_kurtosis_20",
            "Current smile curvature may mean something different in a fat-tailed realized regime.",
        ),
        InteractionSpec(
            "jump_proxy_20",
            "butterfly_volga_per_gross_vega",
            "Jump history can interact with the package's convex volatility exposure.",
        ),
    ),
    "put_wing_10d_25d": (
        InteractionSpec(
            "relative_put_wing",
            "downside_semivariance_20",
            "Far-put richness may be more persistent after concentrated downside variation.",
        ),
        InteractionSpec(
            "risk_neutral_skew",
            "jump_proxy_20",
            "The option-implied distribution and recent jump regime may jointly price the far wing.",
        ),
    ),
    "atm_calendar_30x90": (
        InteractionSpec(
            "tv_slope_30_90",
            "front_curve_slope",
            "The volatility-term structure may depend on the underlying commodity curve.",
        ),
        InteractionSpec(
            "month_cos",
            "asset_is_gas",
            "Seasonality should affect the gas volatility calendar differently from oil.",
        ),
        InteractionSpec(
            "eia_day",
            "front_curve_slope",
            "A scheduled inventory event may change the near/far balance conditional on curve tightness.",
        ),
    ),
}


def interaction_feature_name(spec: InteractionSpec) -> str:
    return f"interaction__{spec.feature_a}__x__{spec.feature_b}"


def interaction_input_features(family: str) -> tuple[str, ...]:
    if family not in PREDECLARED_INTERACTIONS:
        raise KeyError(f"no predeclared interaction set for {family}")
    return tuple(
        dict.fromkeys(
            feature
            for spec in PREDECLARED_INTERACTIONS[family]
            for feature in (spec.feature_a, spec.feature_b)
        )
    )


def add_predeclared_interaction_features(
    panel: pd.DataFrame, family: str
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Append only the family-specific, predeclared pair products.

    The products are calculated from signal-date inputs before any model split;
    all imputation, clipping, centering and scaling remain train-only inside the
    model.  Missing input values therefore stay missing at this stage.
    """

    if family not in PREDECLARED_INTERACTIONS:
        raise KeyError(f"no predeclared interaction set for {family}")
    output = panel.copy()
    names: list[str] = []
    for spec in PREDECLARED_INTERACTIONS[family]:
        missing = sorted({spec.feature_a, spec.feature_b} - set(output.columns))
        if missing:
            raise ValueError(
                f"cannot construct {spec.interaction_id}; missing features: {missing}"
            )
        name = interaction_feature_name(spec)
        output[name] = (
            pd.to_numeric(output[spec.feature_a], errors="coerce")
            * pd.to_numeric(output[spec.feature_b], errors="coerce")
        )
        names.append(name)
    return output, tuple(names)


def _stable_seed(base: int, *parts: object) -> int:
    value = "|".join([str(base), *(str(part) for part in parts)]).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little") % (2**32 - 1)


@dataclass(slots=True)
class _PairRidge:
    columns: list[str]
    imputer: SimpleImputer
    scaler: StandardScaler
    model: Ridge
    include_interaction: bool

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        columns: list[str],
        target: str,
        *,
        include_interaction: bool,
        alpha: float,
    ) -> _PairRidge:
        raw = frame[columns].replace([np.inf, -np.inf], np.nan).astype(float)
        imputer = SimpleImputer(strategy="median")
        imputed = imputer.fit_transform(raw)
        scaler = StandardScaler()
        transformed = scaler.fit_transform(imputed)
        design = cls._design(transformed, include_interaction)
        model = Ridge(alpha=float(alpha)).fit(design, frame[target].to_numpy(dtype=float))
        return cls(columns, imputer, scaler, model, include_interaction)

    @staticmethod
    def _design(transformed: np.ndarray, include_interaction: bool) -> np.ndarray:
        if not include_interaction:
            return transformed
        product = (transformed[:, 0] * transformed[:, 1]).reshape(-1, 1)
        return np.column_stack([transformed, product])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        raw = frame[self.columns].replace([np.inf, -np.inf], np.nan).astype(float)
        transformed = self.scaler.transform(self.imputer.transform(raw))
        return np.asarray(
            self.model.predict(self._design(transformed, self.include_interaction)),
            dtype=float,
        )

    def interaction_effect(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.include_interaction:
            return np.zeros(len(frame), dtype=float)
        raw = frame[self.columns].replace([np.inf, -np.inf], np.nan).astype(float)
        transformed = self.scaler.transform(self.imputer.transform(raw))
        return transformed[:, 0] * transformed[:, 1] * float(self.model.coef_[-1])


def expanding_trade_folds(
    frame: pd.DataFrame,
    *,
    min_train_dates: int,
    test_dates: int,
    embargo_days: int,
    holdout_start: str | pd.Timestamp,
) -> list[dict[str, Any]]:
    """Create date folds; actual train rows are additionally purged by ``exit_date``."""

    dates = pd.DatetimeIndex(sorted(pd.to_datetime(frame["signal_date"]).unique()))
    holdout_boundary = pd.Timestamp(holdout_start)
    development = dates[dates < holdout_boundary]
    holdout = dates[dates >= holdout_boundary]
    folds: list[dict[str, Any]] = []
    start = int(min_train_dates) + int(embargo_days)
    number = 1
    while start < len(development):
        selected = development[start : start + int(test_dates)]
        if not len(selected):
            break
        folds.append(
            {
                "fold": f"wf_{number:02d}",
                "period": "development",
                "test_dates": selected,
                "test_start": pd.Timestamp(selected.min()),
                "train_dates": development[: max(start - int(embargo_days), 0)],
            }
        )
        number += 1
        start += int(test_dates)
    if len(holdout) and len(development) >= int(min_train_dates):
        folds.append(
            {
                "fold": "final_holdout",
                "period": "final_holdout",
                "test_dates": holdout,
                "test_start": pd.Timestamp(holdout.min()),
                "train_dates": development[: max(len(development) - int(embargo_days), 0)],
            }
        )
    return folds


def _daily_mae_edge(predictions: pd.DataFrame) -> pd.Series:
    work = predictions.copy()
    work["main_error"] = (work["actual"] - work["main_prediction"]).abs()
    work["interaction_error"] = (work["actual"] - work["interaction_prediction"]).abs()
    work["edge"] = work["main_error"] - work["interaction_error"]
    return work.groupby("signal_date", sort=True)["edge"].mean()


def _moving_block_summary(
    values: pd.Series,
    *,
    block_days: int,
    replicates: int,
    seed: int,
) -> tuple[float, float, float, float]:
    clean = values.dropna().to_numpy(dtype=float)
    if not len(clean):
        return math.nan, math.nan, math.nan, math.nan
    point = float(np.mean(clean))
    width = max(1, min(int(block_days), len(clean)))
    starts = np.arange(len(clean))
    rng = np.random.default_rng(seed)
    draws = np.empty(int(replicates), dtype=float)
    for index in range(int(replicates)):
        sampled: list[float] = []
        while len(sampled) < len(clean):
            start = int(rng.choice(starts))
            sampled.extend(clean[(start + np.arange(width)) % len(clean)].tolist())
        draws[index] = float(np.mean(sampled[: len(clean)]))
    return (
        point,
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        float((np.count_nonzero(draws <= 0.0) + 1) / (len(draws) + 1)),
    )


def run_predeclared_interaction_test(
    frame: pd.DataFrame,
    *,
    family: str,
    horizon: int,
    spec: InteractionSpec,
    settings: dict[str, Any],
    target: str = "gross_repricing_per_gross_vega",
    ridge_alpha: float = 10.0,
    seed: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare a fixed main-effect model with the same model plus one product term."""

    required = {
        "signal_date",
        "exit_date",
        "trade_family",
        "horizon_sessions",
        target,
        spec.feature_a,
        spec.feature_b,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"interaction input is missing columns: {missing}")
    sample = frame[
        frame["trade_family"].eq(family)
        & frame["horizon_sessions"].eq(int(horizon))
        & frame[target].notna()
    ].copy()
    sample["signal_date"] = pd.to_datetime(sample["signal_date"])
    sample["exit_date"] = pd.to_datetime(sample["exit_date"])
    context = [
        column
        for column in ("asset_is_gas", "tenor_30", "tenor_60")
        if column in sample and column not in {spec.feature_a, spec.feature_b}
    ]
    columns = [spec.feature_a, spec.feature_b, *context]
    folds = expanding_trade_folds(
        sample,
        min_train_dates=int(settings["min_train_dates"]),
        test_dates=int(settings["test_dates"]),
        embargo_days=int(settings["embargo_days"]),
        holdout_start=settings["final_holdout_start"],
    )
    rows: list[pd.DataFrame] = []
    coefficient_signs: list[float] = []
    for fold in folds:
        test_dates_index = pd.DatetimeIndex(fold["test_dates"])
        test = sample[sample["signal_date"].isin(test_dates_index)].copy()
        # The entry delay and holding period are part of exit_date.  This stricter
        # purge prevents any training outcome from crossing the first test signal.
        train = sample[
            sample["signal_date"].isin(pd.DatetimeIndex(fold["train_dates"]))
            & sample["exit_date"].lt(fold["test_start"])
        ].copy()
        if len(train) < 40 or len(test) < 3:
            continue
        main = _PairRidge.fit(
            train, columns, target, include_interaction=False, alpha=ridge_alpha
        )
        interaction = _PairRidge.fit(
            train, columns, target, include_interaction=True, alpha=ridge_alpha
        )
        fold_rows = test[["signal_date", "asset", "tenor_dte", target]].copy()
        fold_rows = fold_rows.rename(columns={target: "actual"})
        fold_rows["main_prediction"] = main.predict(test)
        fold_rows["interaction_prediction"] = interaction.predict(test)
        fold_rows["interaction_effect"] = interaction.interaction_effect(test)
        fold_rows["fold"] = fold["fold"]
        fold_rows["period"] = fold["period"]
        rows.append(fold_rows)
        coefficient_signs.append(float(np.sign(interaction.model.coef_[-1])))
    predictions = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    development = (
        predictions[predictions["period"].eq("development")]
        if not predictions.empty
        else pd.DataFrame()
    )
    holdout = (
        predictions[predictions["period"].eq("final_holdout")]
        if not predictions.empty
        else pd.DataFrame()
    )
    dev_point, dev_low, dev_high, p_value = _moving_block_summary(
        _daily_mae_edge(development) if not development.empty else pd.Series(dtype=float),
        block_days=int(settings.get("bootstrap_block_days", 10)),
        replicates=int(settings.get("bootstrap_replicates", 1_000)),
        seed=_stable_seed(seed, family, horizon, spec.interaction_id),
    )
    holdout_edge = (
        float(_daily_mae_edge(holdout).mean()) if not holdout.empty else math.nan
    )
    result = {
        "trade_family": family,
        "horizon_sessions": int(horizon),
        "interaction_id": spec.interaction_id,
        "feature_a": spec.feature_a,
        "feature_b": spec.feature_b,
        "market_hypothesis": spec.market_hypothesis,
        "method": "predeclared ridge main-effects versus main-effects-plus-product",
        "development_observations": int(len(development)),
        "holdout_observations": int(len(holdout)),
        "development_mae_edge": dev_point,
        "development_edge_ci_low": dev_low,
        "development_edge_ci_high": dev_high,
        "development_one_sided_p_value": p_value,
        "holdout_mae_edge": holdout_edge,
        "coefficient_sign_stability": (
            float(abs(np.mean(coefficient_signs))) if coefficient_signs else math.nan
        ),
        "evidence_status": (
            "SUPPORTED"
            if np.isfinite(dev_low) and dev_low > 0.0 and np.isfinite(holdout_edge) and holdout_edge > 0
            else "NOT_SUPPORTED"
        ),
        "claim_boundary": "predictive pair association; not causality and not a stand-alone trigger",
    }
    return result, predictions


def current_interaction_effect(
    train: pd.DataFrame,
    current: pd.DataFrame,
    *,
    spec: InteractionSpec,
    target: str = "gross_repricing_per_gross_vega",
    ridge_alpha: float = 10.0,
) -> dict[str, float]:
    """Fit the predeclared pair model on completed labels and explain current rows.

    This is only called after the OOS pair test.  It must not promote an unsupported
    pair; the caller carries the separately computed evidence status.
    """

    context = [
        column
        for column in ("asset_is_gas", "tenor_30", "tenor_60")
        if column in train
        and column in current
        and column not in {spec.feature_a, spec.feature_b}
    ]
    columns = [spec.feature_a, spec.feature_b, *context]
    required = {target, *columns}
    missing_train = sorted(required - set(train.columns))
    missing_current = sorted(set(columns) - set(current.columns))
    if missing_train or missing_current:
        raise ValueError(
            "current interaction input is incomplete; "
            f"train_missing={missing_train}, current_missing={missing_current}"
        )
    main = _PairRidge.fit(
        train, columns, target, include_interaction=False, alpha=ridge_alpha
    )
    interaction = _PairRidge.fit(
        train, columns, target, include_interaction=True, alpha=ridge_alpha
    )
    return {
        "main_effect_prediction": float(main.predict(current)[0]),
        "main_plus_interaction_prediction": float(interaction.predict(current)[0]),
        "local_product_term_effect": float(interaction.interaction_effect(current)[0]),
        "interaction_coefficient": float(interaction.model.coef_[-1]),
    }


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """Return monotone BH q-values while preserving the caller's index."""

    values = pd.to_numeric(p_values, errors="coerce")
    finite = values.dropna().clip(0.0, 1.0)
    output = pd.Series(np.nan, index=values.index, dtype=float)
    if finite.empty:
        return output
    ordered = finite.sort_values()
    count = len(ordered)
    adjusted = ordered.to_numpy(dtype=float) * count / np.arange(1, count + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0.0, 1.0)
    output.loc[ordered.index] = adjusted
    return output
