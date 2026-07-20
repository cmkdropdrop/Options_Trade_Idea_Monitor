from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import MonitorConfig

EVIDENCE_STATUS = "PROVISIONAL_COVERAGE_SENSITIVE"
TAIL_METRICS = {
    "deep_tail_80_share_repricing": "deep_tail_variance_share_80",
    "deep_tail_90_share_repricing": "deep_tail_variance_share_90",
}
TARGET_LABELS = {
    "deep_tail_80_share_repricing": "Tail share below 80% forward",
    "deep_tail_90_share_repricing": "Tail share below 90% forward",
}
COVERAGE_COLUMNS = (
    "quality_score",
    "n_surface_points",
    "strip_put_points",
    "strip_left_strike_ratio",
    "strip_right_strike_ratio",
)
TAIL_FEATURES = tuple(
    f"deep_tail_variance_share_{cutoff}{suffix}"
    for cutoff in (80, 90)
    for suffix in ("", "_change_1", "_change_3", "_change_5")
)


class CoverageAuditError(RuntimeError):
    """Raised when a coverage audit cannot be evaluated without guessing."""


@dataclass(frozen=True)
class CoverageRules:
    """Post-hoc sensitivity rules; these are not model-selection gates."""

    quality_score_min: float = 0.25
    surface_points_min: int = 7
    put_points_min: int = 3
    common_left_strike_ratio_max: float = 0.80
    common_right_strike_ratio_min: float = 1.20
    max_abs_left_boundary_change: float = 0.02
    max_abs_right_boundary_change: float = 0.02
    max_abs_put_points_change: float = 2.0
    max_abs_surface_points_change: float = 4.0
    bootstrap_block_days: int = 10
    bootstrap_replicates: int = 1_000

    @classmethod
    def from_config(cls, config: MonitorConfig) -> CoverageRules:
        raw = config.raw.get("coverage_audit", {})
        return cls(
            quality_score_min=float(
                raw.get("quality_score_min", config.forecast.get("min_quality", 0.25))
            ),
            surface_points_min=int(
                raw.get("surface_points_min", config.surface.get("min_points", 7))
            ),
            put_points_min=int(raw.get("put_points_min", 3)),
            common_left_strike_ratio_max=float(raw.get("common_left_strike_ratio_max", 0.80)),
            common_right_strike_ratio_min=float(raw.get("common_right_strike_ratio_min", 1.20)),
            max_abs_left_boundary_change=float(raw.get("max_abs_left_boundary_change", 0.02)),
            max_abs_right_boundary_change=float(raw.get("max_abs_right_boundary_change", 0.02)),
            max_abs_put_points_change=float(raw.get("max_abs_put_points_change", 2.0)),
            max_abs_surface_points_change=float(raw.get("max_abs_surface_points_change", 4.0)),
            bootstrap_block_days=int(raw.get("bootstrap_block_days", 10)),
            bootstrap_replicates=int(raw.get("bootstrap_replicates", 1_000)),
        )


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise CoverageAuditError(f"{label} is missing required columns: {', '.join(missing)}")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _finite_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return _finite_float(value)
    return value


def _pair_correlation(frame: pd.DataFrame, left: str, right: str) -> dict[str, Any]:
    clean = frame[[left, right]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 3 or clean[left].nunique() < 2 or clean[right].nunique() < 2:
        return {"observations": int(len(clean)), "pearson": None, "spearman": None}
    return {
        "observations": int(len(clean)),
        "pearson": _finite_float(clean[left].corr(clean[right], method="pearson")),
        "spearman": _finite_float(clean[left].corr(clean[right], method="spearman")),
    }


def _correlation_scopes(
    frame: pd.DataFrame,
    *,
    left: str,
    right: str,
    relationship: str,
    tail_cutoff: int,
    horizon: int | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.append(
        {
            "relationship": relationship,
            "tail_cutoff_percent_forward": tail_cutoff,
            "horizon_sessions": horizon,
            "scope": "pooled_raw",
            "asset": None,
            "tenor_dte": None,
            **_pair_correlation(frame, left, right),
        }
    )
    work = frame[["asset", "tenor_dte", left, right]].copy()
    work["left_within"] = work[left] - work.groupby(["asset", "tenor_dte"])[left].transform("mean")
    work["right_within"] = work[right] - work.groupby(["asset", "tenor_dte"])[right].transform(
        "mean"
    )
    rows.append(
        {
            "relationship": relationship,
            "tail_cutoff_percent_forward": tail_cutoff,
            "horizon_sessions": horizon,
            "scope": "within_asset_tenor_demeaned",
            "asset": None,
            "tenor_dte": None,
            **_pair_correlation(work, "left_within", "right_within"),
        }
    )
    for (asset, tenor), group in frame.groupby(["asset", "tenor_dte"], sort=True):
        rows.append(
            {
                "relationship": relationship,
                "tail_cutoff_percent_forward": tail_cutoff,
                "horizon_sessions": horizon,
                "scope": "asset_tenor",
                "asset": str(asset),
                "tenor_dte": int(tenor),
                **_pair_correlation(group, left, right),
            }
        )
    return rows


def coverage_correlations(panel: pd.DataFrame) -> list[dict[str, Any]]:
    """Correlate tail levels/changes with the observed left strip boundary."""

    required = {
        "analysis_date",
        "asset",
        "tenor_dte",
        "strip_left_strike_ratio",
        "deep_tail_variance_share_80",
        "deep_tail_variance_share_90",
    }
    _require_columns(panel, required, "daily feature panel")
    ordered = panel.sort_values(["asset", "tenor_dte", "analysis_date"]).copy()
    rows: list[dict[str, Any]] = []
    for cutoff in (80, 90):
        metric = f"deep_tail_variance_share_{cutoff}"
        rows.extend(
            _correlation_scopes(
                ordered,
                left=metric,
                right="strip_left_strike_ratio",
                relationship="tail_share_level_vs_left_strike_boundary",
                tail_cutoff=cutoff,
                horizon=None,
            )
        )
        grouped = ordered.groupby(["asset", "tenor_dte"], sort=False)
        for horizon in (1, 3, 5):
            share_change = f"_tail_share_forward_change_{horizon}"
            boundary_change = f"_left_boundary_forward_change_{horizon}"
            ordered[share_change] = grouped[metric].shift(-horizon) - ordered[metric]
            ordered[boundary_change] = (
                grouped["strip_left_strike_ratio"].shift(-horizon)
                - ordered["strip_left_strike_ratio"]
            )
            rows.extend(
                _correlation_scopes(
                    ordered,
                    left=share_change,
                    right=boundary_change,
                    relationship="tail_share_forward_change_vs_left_boundary_forward_change",
                    tail_cutoff=cutoff,
                    horizon=horizon,
                )
            )
    return rows


def missingness_by_asset_tenor(
    panel: pd.DataFrame, features: tuple[str, ...] = (*TAIL_FEATURES, *COVERAGE_COLUMNS)
) -> list[dict[str, Any]]:
    required = {"asset", "tenor_dte", *features}
    _require_columns(panel, required, "daily feature panel")
    rows: list[dict[str, Any]] = []
    for (asset, tenor), group in panel.groupby(["asset", "tenor_dte"], sort=True):
        for feature in features:
            observations = int(len(group))
            available = int(group[feature].notna().sum())
            rows.append(
                {
                    "asset": str(asset),
                    "tenor_dte": int(tenor),
                    "feature": feature,
                    "observations": observations,
                    "available": available,
                    "missing": observations - available,
                    "missing_fraction": (observations - available) / observations
                    if observations
                    else None,
                }
            )
    return rows


def _attach_coverage(predictions: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    fields = [*COVERAGE_COLUMNS, *TAIL_METRICS.values()]
    lookup = panel[["analysis_date", "asset", "tenor_dte", *fields]].copy()
    current = lookup.rename(columns={field: f"current_{field}" for field in fields})
    future = lookup.rename(
        columns={
            "analysis_date": "future_date",
            **{field: f"future_{field}" for field in fields},
        }
    )
    result = predictions.merge(
        current,
        on=["analysis_date", "asset", "tenor_dte"],
        how="left",
        validate="many_to_one",
    )
    return result.merge(
        future,
        on=["future_date", "asset", "tenor_dte"],
        how="left",
        validate="many_to_one",
    )


def support_masks(frame: pd.DataFrame, rules: CoverageRules) -> dict[str, pd.Series]:
    fields = [*COVERAGE_COLUMNS, *TAIL_METRICS.values()]
    required_columns = {f"{side}_{field}" for side in ("current", "future") for field in fields}
    _require_columns(frame, required_columns, "coverage-enriched predictions")
    complete = frame[list(required_columns)].notna().all(axis=1)
    common = (
        complete
        & frame["current_quality_score"].ge(rules.quality_score_min)
        & frame["future_quality_score"].ge(rules.quality_score_min)
        & frame["current_n_surface_points"].ge(rules.surface_points_min)
        & frame["future_n_surface_points"].ge(rules.surface_points_min)
        & frame["current_strip_put_points"].ge(rules.put_points_min)
        & frame["future_strip_put_points"].ge(rules.put_points_min)
        & frame["current_strip_left_strike_ratio"].le(rules.common_left_strike_ratio_max)
        & frame["future_strip_left_strike_ratio"].le(rules.common_left_strike_ratio_max)
        & frame["current_strip_right_strike_ratio"].ge(rules.common_right_strike_ratio_min)
        & frame["future_strip_right_strike_ratio"].ge(rules.common_right_strike_ratio_min)
    )
    stable = (
        common
        & frame["future_strip_left_strike_ratio"]
        .sub(frame["current_strip_left_strike_ratio"])
        .abs()
        .le(rules.max_abs_left_boundary_change)
        & frame["future_strip_right_strike_ratio"]
        .sub(frame["current_strip_right_strike_ratio"])
        .abs()
        .le(rules.max_abs_right_boundary_change)
        & frame["future_strip_put_points"]
        .sub(frame["current_strip_put_points"])
        .abs()
        .le(rules.max_abs_put_points_change)
        & frame["future_n_surface_points"]
        .sub(frame["current_n_surface_points"])
        .abs()
        .le(rules.max_abs_surface_points_change)
    )
    return {
        "all_oos": pd.Series(True, index=frame.index, dtype=bool),
        "common_support": common.astype(bool),
        "stable_coverage": stable.astype(bool),
    }


def _circular_block_interval(
    values: np.ndarray, *, block_days: int, replicates: int, seed: int
) -> tuple[float | None, float | None]:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if not len(clean):
        return None, None
    width = max(1, min(int(block_days), len(clean)))
    generator = np.random.default_rng(seed)
    bootstrap = np.empty(int(replicates), dtype=float)
    for index in range(int(replicates)):
        draw: list[float] = []
        while len(draw) < len(clean):
            start = int(generator.integers(0, len(clean)))
            draw.extend(clean[(start + np.arange(width)) % len(clean)].tolist())
        bootstrap[index] = float(np.mean(draw[: len(clean)]))
    return (
        float(np.quantile(bootstrap, 0.025)),
        float(np.quantile(bootstrap, 0.975)),
    )


def _performance_statistics(
    frame: pd.DataFrame,
    *,
    block_days: int,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    clean = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["actual", "prediction", "baseline_prediction"]
    )
    if clean.empty:
        return {
            "observations": 0,
            "dates": 0,
            "assets": 0,
            "tenors": 0,
            "date_equal_model_mae": None,
            "date_equal_baseline_mae": None,
            "date_equal_mae_edge": None,
            "mae_edge_ci_low": None,
            "mae_edge_ci_high": None,
            "oos_r2_vs_stored_baseline": None,
            "rank_ic": None,
        }
    work = clean.copy()
    work["model_absolute_error"] = (work["actual"] - work["prediction"]).abs()
    work["baseline_absolute_error"] = (work["actual"] - work["baseline_prediction"]).abs()
    work["mae_edge"] = work["baseline_absolute_error"] - work["model_absolute_error"]
    daily = (
        work.groupby("analysis_date")[
            ["model_absolute_error", "baseline_absolute_error", "mae_edge"]
        ]
        .mean()
        .sort_index()
    )
    ci_low, ci_high = _circular_block_interval(
        daily["mae_edge"].to_numpy(dtype=float),
        block_days=block_days,
        replicates=replicates,
        seed=seed,
    )
    actual = work["actual"].to_numpy(dtype=float)
    prediction = work["prediction"].to_numpy(dtype=float)
    baseline = work["baseline_prediction"].to_numpy(dtype=float)
    model_sse = float(np.sum((actual - prediction) ** 2))
    baseline_sse = float(np.sum((actual - baseline) ** 2))
    return {
        "observations": int(len(work)),
        "dates": int(len(daily)),
        "assets": int(work["asset"].nunique()),
        "tenors": int(work["tenor_dte"].nunique()),
        "date_equal_model_mae": _finite_float(daily["model_absolute_error"].mean()),
        "date_equal_baseline_mae": _finite_float(daily["baseline_absolute_error"].mean()),
        "date_equal_mae_edge": _finite_float(daily["mae_edge"].mean()),
        "mae_edge_ci_low": ci_low,
        "mae_edge_ci_high": ci_high,
        "oos_r2_vs_stored_baseline": _finite_float(
            1.0 - model_sse / baseline_sse if baseline_sse > 0 else math.nan
        ),
        "rank_ic": _finite_float(work["actual"].corr(work["prediction"], method="spearman")),
    }


def _feature_contract(manifest: pd.DataFrame) -> list[dict[str, Any]]:
    _require_columns(
        manifest,
        {"feature", "selected", "missing_fraction", "feature_group"},
        "daily feature manifest",
    )
    manifest_lookup = manifest.set_index("feature").to_dict("index")
    definitions = {
        "deep_tail_variance_share_80": {
            "role": "audited_target_state_and_autoregressive_feature",
            "unit": "fraction_of_observed_truncated_variance_strip",
            "definition": (
                "Observed OTM-option variance integral below 80% of forward, divided by "
                "the observed put-plus-call variance integral. Expiry components are "
                "interpolated to constant maturity before the share is formed."
            ),
        },
        "deep_tail_variance_share_90": {
            "role": "audited_target_state_and_autoregressive_feature",
            "unit": "fraction_of_observed_truncated_variance_strip",
            "definition": (
                "Observed OTM-option variance integral below 90% of forward, divided by "
                "the observed put-plus-call variance integral. Expiry components are "
                "interpolated to constant maturity before the share is formed."
            ),
        },
        "strip_left_strike_ratio": {
            "role": "coverage_control",
            "unit": "strike_divided_by_forward",
            "definition": "Minimum observed OTM put strike divided by forward.",
        },
        "strip_right_strike_ratio": {
            "role": "coverage_control",
            "unit": "strike_divided_by_forward",
            "definition": "Maximum observed OTM call strike divided by forward.",
        },
        "strip_put_points": {
            "role": "coverage_control",
            "unit": "interpolated_point_count",
            "definition": "Number of OTM put observations contributing to the expiry strip.",
        },
        "n_surface_points": {
            "role": "coverage_control",
            "unit": "interpolated_point_count",
            "definition": "Option observations contributing to the fitted constant-maturity surface.",
        },
        "quality_score": {
            "role": "coverage_control",
            "unit": "upstream_composite_score",
            "definition": (
                "Imported surface-quality score. Its complete upstream formula is not "
                "reconstructible from the public aggregate."
            ),
        },
    }
    rows: list[dict[str, Any]] = []
    for feature, contract in definitions.items():
        metadata = manifest_lookup.get(feature, {})
        rows.append(
            {
                "feature": feature,
                **contract,
                "feature_group": metadata.get("feature_group"),
                "selected_in_imported_manifest": bool(metadata.get("selected", False)),
                "global_missing_fraction": _finite_float(metadata.get("missing_fraction")),
                "row_availability_field": "analysis_date_only",
                "intraday_available_at_present": False,
                "point_in_time_limit": (
                    "This audit can test date chronology but cannot independently prove "
                    "intraday release availability from the imported panel."
                ),
            }
        )
    return rows


def audit_tail_coverage(
    panel: pd.DataFrame,
    manifest: pd.DataFrame,
    predictions: pd.DataFrame,
    decision_metrics: pd.DataFrame,
    *,
    rules: CoverageRules,
    project_seed: int,
) -> dict[str, Any]:
    """Build license-safe aggregates from local row-level research artifacts."""

    panel_required = {
        "analysis_date",
        "asset",
        "tenor_dte",
        *COVERAGE_COLUMNS,
        *TAIL_FEATURES,
    }
    prediction_required = {
        "analysis_date",
        "future_date",
        "asset",
        "tenor_dte",
        "target",
        "horizon",
        "model",
        "is_final_holdout",
        "actual",
        "prediction",
        "baseline_prediction",
    }
    decision_required = {
        "target",
        "horizon",
        "champion_model",
        "decision_model_eligible",
    }
    _require_columns(panel, panel_required, "daily feature panel")
    _require_columns(predictions, prediction_required, "candidate predictions")
    _require_columns(decision_metrics, decision_required, "decision metrics")
    if panel.duplicated(["analysis_date", "asset", "tenor_dte"]).any():
        raise CoverageAuditError("daily feature panel has duplicate asset/tenor/date rows")

    specifications = decision_metrics[
        decision_metrics["decision_model_eligible"].fillna(False)
        & decision_metrics["target"].isin(TAIL_METRICS)
    ][["target", "horizon", "champion_model"]].drop_duplicates()
    specifications = specifications.sort_values(["target", "horizon"]).reset_index(drop=True)
    if specifications.empty:
        raise CoverageAuditError("no decision-eligible tail specifications are available")

    selected_parts: list[pd.DataFrame] = []
    for specification in specifications.itertuples(index=False):
        part = predictions[
            predictions["target"].eq(specification.target)
            & predictions["horizon"].eq(specification.horizon)
            & predictions["model"].eq(specification.champion_model)
        ].copy()
        if part.empty:
            raise CoverageAuditError(
                "missing stored OOS predictions for "
                f"{specification.target}/h{specification.horizon}/{specification.champion_model}"
            )
        selected_parts.append(part)
    selected = pd.concat(selected_parts, ignore_index=True)
    enriched = _attach_coverage(selected, panel)

    performance: list[dict[str, Any]] = []
    support: list[dict[str, Any]] = []
    for specification in specifications.itertuples(index=False):
        spec = enriched[
            enriched["target"].eq(specification.target)
            & enriched["horizon"].eq(specification.horizon)
            & enriched["model"].eq(specification.champion_model)
        ].copy()
        masks = support_masks(spec, rules)
        for holdout, period in ((False, "development"), (True, "fixed_confirmation")):
            period_mask = spec["is_final_holdout"].eq(holdout)
            period_total = int(period_mask.sum())
            for sample_name in ("all_oos", "common_support", "stable_coverage"):
                sample_mask = period_mask & masks[sample_name]
                stats = _performance_statistics(
                    spec.loc[sample_mask],
                    block_days=rules.bootstrap_block_days,
                    replicates=rules.bootstrap_replicates,
                    seed=_stable_seed(
                        project_seed,
                        "coverage_audit",
                        specification.target,
                        specification.horizon,
                        period,
                        sample_name,
                    ),
                )
                performance.append(
                    {
                        "target": str(specification.target),
                        "horizon": int(specification.horizon),
                        "champion_model": str(specification.champion_model),
                        "period": period,
                        "sample": sample_name,
                        "sample_fraction_of_all_oos": (
                            int(sample_mask.sum()) / period_total if period_total else None
                        ),
                        **stats,
                        "positive_edge": bool(
                            stats["date_equal_mae_edge"] is not None
                            and float(stats["date_equal_mae_edge"]) > 0
                        ),
                        "positive_edge_ci": bool(
                            stats["mae_edge_ci_low"] is not None
                            and float(stats["mae_edge_ci_low"]) > 0
                        ),
                    }
                )
            for (asset, tenor), group in spec.loc[period_mask].groupby(
                ["asset", "tenor_dte"], sort=True
            ):
                group_index = group.index
                total = int(len(group))
                common_count = int(masks["common_support"].reindex(group_index).sum())
                stable_count = int(masks["stable_coverage"].reindex(group_index).sum())
                support.append(
                    {
                        "target": str(specification.target),
                        "horizon": int(specification.horizon),
                        "period": period,
                        "asset": str(asset),
                        "tenor_dte": int(tenor),
                        "all_oos_observations": total,
                        "common_support_observations": common_count,
                        "stable_coverage_observations": stable_count,
                        "stable_coverage_fraction": stable_count / total if total else None,
                    }
                )

    performance_frame = pd.DataFrame(performance)
    fixed_full = performance_frame[
        performance_frame["period"].eq("fixed_confirmation")
        & performance_frame["sample"].eq("all_oos")
    ].set_index(["target", "horizon"])
    fixed_stable = performance_frame[
        performance_frame["period"].eq("fixed_confirmation")
        & performance_frame["sample"].eq("stable_coverage")
    ].set_index(["target", "horizon"])
    joined = fixed_full[["date_equal_mae_edge"]].join(
        fixed_stable[["date_equal_mae_edge", "positive_edge", "positive_edge_ci"]],
        lsuffix="_all_oos",
        rsuffix="_stable_coverage",
        how="inner",
    )
    sign_flips = int(
        (
            joined["date_equal_mae_edge_all_oos"].gt(0)
            != joined["date_equal_mae_edge_stable_coverage"].gt(0)
        ).sum()
    )
    correlations = coverage_correlations(panel)
    pooled_level = [
        row
        for row in correlations
        if row["relationship"] == "tail_share_level_vs_left_strike_boundary"
        and row["scope"] == "pooled_raw"
    ]
    pooled_changes = [
        row
        for row in correlations
        if row["relationship"] == "tail_share_forward_change_vs_left_boundary_forward_change"
        and row["scope"] == "pooled_raw"
    ]

    return _json_ready(
        {
            "schema_version": "1.0",
            "audit_kind": "post_hoc_tail_coverage_sensitivity",
            "evidence_status": EVIDENCE_STATUS,
            "robustness_claim": False,
            "trading_strategy_backtest": False,
            "causal_claim": False,
            "licensed_row_level_data_included": False,
            "selection_effect": "diagnostic_only_no_model_reselection_or_refit",
            "sample_period": {
                "start": pd.Timestamp(panel["analysis_date"].min()).date().isoformat(),
                "end": pd.Timestamp(panel["analysis_date"].max()).date().isoformat(),
                "panel_rows": int(len(panel)),
                "panel_dates": int(panel["analysis_date"].nunique()),
            },
            "audited_specifications": int(len(specifications)),
            "specification_selection_rule": (
                "decision_model_eligible=true and target is a deep-tail share repricing target"
            ),
            "specifications": specifications.to_dict("records"),
            "common_support_rules": {
                **asdict(rules),
                "applied_at": ["analysis_date", "future_date"],
                "common_for_tail_cutoffs": [80, 90],
                "stable_coverage_adds_boundary_and_point_count_drift_limits": True,
                "rule_origin": "post_hoc_sensitivity_definition_not_selection_gate",
            },
            "headline_findings": {
                "fixed_confirmation_stable_positive_edge_specifications": int(
                    joined["positive_edge"].sum()
                ),
                "fixed_confirmation_stable_positive_ci_specifications": int(
                    joined["positive_edge_ci"].sum()
                ),
                "fixed_confirmation_edge_sign_flips_after_stable_filter": sign_flips,
                "pooled_level_pearson_by_tail": {
                    str(row["tail_cutoff_percent_forward"]): row["pearson"] for row in pooled_level
                },
                "pooled_forward_change_pearson_by_tail_and_horizon": {
                    f"{row['tail_cutoff_percent_forward']}_h{row['horizon_sessions']}": row[
                        "pearson"
                    ]
                    for row in pooled_changes
                },
                "interpretation": (
                    "Filtering stored OOS forecasts to stable observed-strike coverage changes "
                    "the estimated edge and can reverse its sign. Results remain provisional "
                    "and coverage-sensitive even where a block interval is positive."
                ),
            },
            "feature_contract": _feature_contract(manifest),
            "derived_change_contract": {
                "grouping": ["asset", "tenor_dte"],
                "panel_features": "metric[t] - metric[t-h]",
                "audit_forward_changes": "metric[t+h] - metric[t]",
                "horizons_sessions": [1, 3, 5],
            },
            "missingness_by_asset_tenor": missingness_by_asset_tenor(panel),
            "coverage_correlations": correlations,
            "support_counts_by_specification_asset_tenor": support,
            "oos_performance_sensitivity": performance,
            "benchmark_definition": (
                "Stored fold-specific training-target-mean baseline_prediction from the "
                "candidate prediction artifact. Positive MAE edge means lower error for the model."
            ),
            "uncertainty_definition": (
                f"Paired date-equal circular moving-block bootstrap with "
                f"{rules.bootstrap_block_days}-session blocks and "
                f"{rules.bootstrap_replicates} replicates."
            ),
            "limitations": [
                "The stable-coverage rules were added after results were reviewed; this is a sensitivity audit, not fresh confirmation.",
                "The audit filters stored OOS forecasts and does not refit models on a stable-support training sample.",
                "Filtering does not reconstruct both dates on identical strikes; the target remains an observed-strike, truncated-strip share.",
                "Only one documented stable-coverage rule set is reported; threshold choices were not independently validated.",
                "The imported daily panel has analysis_date but no per-feature intraday available_at timestamp.",
                "Sparse asset/tenor slices can be hidden by pooled results; consult the support-count table.",
                "Forecast error is not option-trade P&L and does not include quotes, costs, Greeks, sizing or limits.",
            ],
        }
    )


def render_coverage_markdown(payload: dict[str, Any]) -> str:
    findings = payload["headline_findings"]
    rules = payload["common_support_rules"]
    lines = [
        "# Tail coverage sensitivity audit",
        "",
        f"> Evidence status: `{payload['evidence_status']}`. This audit does not support a robust-signal claim.",
        "",
        "This is a post-hoc measurement-sensitivity check on stored out-of-sample forecasts. "
        "It is neither a model refit nor a strategy backtest.",
        "",
        "## Headline",
        "",
        f"- Audited decision-eligible tail specifications: {payload['audited_specifications']}.",
        (
            "- Positive fixed-confirmation MAE edge on stable coverage: "
            f"{findings['fixed_confirmation_stable_positive_edge_specifications']} / "
            f"{payload['audited_specifications']}."
        ),
        (
            "- Stable-coverage fixed-confirmation block interval wholly above zero: "
            f"{findings['fixed_confirmation_stable_positive_ci_specifications']} / "
            f"{payload['audited_specifications']}."
        ),
        (
            "- Fixed-confirmation edge sign reversals after the stable-coverage filter: "
            f"{findings['fixed_confirmation_edge_sign_flips_after_stable_filter']}."
        ),
        "",
        findings["interpretation"],
        "",
        "## Common and stable support",
        "",
        "Both analysis and future dates must meet the common rules. Stable coverage additionally limits changes between those dates.",
        "",
        "| Rule | Value |",
        "|---|---:|",
        f"| Minimum quality score | {rules['quality_score_min']:.2f} |",
        f"| Minimum surface points | {rules['surface_points_min']} |",
        f"| Minimum put-strip points | {rules['put_points_min']} |",
        f"| Maximum left strike / forward | {rules['common_left_strike_ratio_max']:.2f} |",
        f"| Minimum right strike / forward | {rules['common_right_strike_ratio_min']:.2f} |",
        f"| Maximum absolute left-boundary change | {rules['max_abs_left_boundary_change']:.2f} |",
        f"| Maximum absolute right-boundary change | {rules['max_abs_right_boundary_change']:.2f} |",
        f"| Maximum absolute put-point-count change | {rules['max_abs_put_points_change']:.1f} |",
        f"| Maximum absolute surface-point-count change | {rules['max_abs_surface_points_change']:.1f} |",
        "",
        "The 80%-forward left boundary is deliberately common to the 80 and 90 tail metrics. "
        "These thresholds are documented post-hoc sensitivity choices, not pre-registered gates.",
        "",
        "## OOS performance sensitivity",
        "",
    ]
    performance = pd.DataFrame(payload["oos_performance_sensitivity"])
    display = performance[
        [
            "target",
            "horizon",
            "period",
            "sample",
            "observations",
            "dates",
            "sample_fraction_of_all_oos",
            "date_equal_model_mae",
            "date_equal_mae_edge",
            "mae_edge_ci_low",
            "mae_edge_ci_high",
            "oos_r2_vs_stored_baseline",
        ]
    ].copy()
    display["target"] = display["target"].map(TARGET_LABELS).fillna(display["target"])
    for column in (
        "date_equal_model_mae",
        "date_equal_mae_edge",
        "mae_edge_ci_low",
        "mae_edge_ci_high",
    ):
        display[column] = 100.0 * display[column]
    display.columns = [
        "target",
        "h",
        "period",
        "sample",
        "n",
        "dates",
        "fraction",
        "model MAE (pp)",
        "MAE edge (pp)",
        "edge CI low (pp)",
        "edge CI high (pp)",
        "OOS R2",
    ]
    lines.extend(
        [
            display.to_markdown(index=False, floatfmt=".4f"),
            "",
            "`MAE edge` is stored fold-specific training-mean benchmark MAE minus model MAE; positive is better. "
            "Errors and edges are shown in percentage points of tail share. OOS R2 is forecast fit, not trade return.",
            "",
        ]
    )

    lines.extend(["## Missingness by asset and tenor", ""])
    missing = pd.DataFrame(payload["missingness_by_asset_tenor"])
    missing = missing[missing["feature"].isin(TAIL_FEATURES)].copy()
    missing["missing_percent"] = 100.0 * missing["missing_fraction"]
    pivot = missing.pivot(
        index=["asset", "tenor_dte"], columns="feature", values="missing_percent"
    ).reset_index()
    lines.extend(
        [
            "Values are percentages of daily panel rows.",
            "",
            pivot.to_markdown(index=False, floatfmt=".1f"),
            "",
        ]
    )

    lines.extend(["## Tail-share dependence on the left strike boundary", ""])
    correlations = pd.DataFrame(payload["coverage_correlations"])
    correlations = correlations[
        correlations["scope"].isin(["pooled_raw", "within_asset_tenor_demeaned"])
    ][
        [
            "relationship",
            "tail_cutoff_percent_forward",
            "horizon_sessions",
            "scope",
            "observations",
            "pearson",
            "spearman",
        ]
    ]
    correlations["horizon_sessions"] = correlations["horizon_sessions"].map(
        lambda value: "level" if pd.isna(value) else f"{int(value)} sessions"
    )
    lines.extend([correlations.to_markdown(index=False, floatfmt=".3f"), ""])

    lines.extend(["## Sparse support slices", ""])
    support = pd.DataFrame(payload["support_counts_by_specification_asset_tenor"])
    sparse = support[
        support["stable_coverage_fraction"].lt(0.50)
        | support["stable_coverage_observations"].lt(20)
    ].sort_values(["period", "target", "horizon", "asset", "tenor_dte"])
    if sparse.empty:
        lines.extend(["No slice fell below 50% or 20 stable observations.", ""])
    else:
        sparse["target"] = sparse["target"].map(TARGET_LABELS).fillna(sparse["target"])
        lines.extend(
            [
                sparse.to_markdown(index=False, floatfmt=".3f"),
                "",
            ]
        )

    lines.extend(["## Feature contract and audit boundary", ""])
    contract = pd.DataFrame(payload["feature_contract"])[
        [
            "feature",
            "role",
            "unit",
            "selected_in_imported_manifest",
            "global_missing_fraction",
            "intraday_available_at_present",
        ]
    ]
    lines.extend([contract.to_markdown(index=False, floatfmt=".3f"), ""])
    lines.extend(["## Limits", ""])
    lines.extend([f"- {item}" for item in payload["limitations"]])
    lines.extend(
        [
            "",
            "Only aggregates are published. No option rows, licensed prices, predictions by date, or local filesystem paths are included.",
            "",
        ]
    )
    return "\n".join(lines)


class CoverageSensitivityAudit:
    INPUT_FILENAMES = {
        "daily_feature_panel": "daily_feature_panel.parquet",
        "daily_feature_manifest": "daily_feature_manifest.parquet",
        "forecast_candidate_predictions": "forecast_candidate_predictions.parquet",
        "forecast_decision_metrics": "forecast_decision_metrics.parquet",
    }
    JSON_FILENAME = "coverage_sensitivity_audit.json"

    def __init__(self, config: MonitorConfig) -> None:
        self.config = config

    def _input_paths(self) -> dict[str, Path]:
        return {
            name: self.config.paths.processed / filename
            for name, filename in self.INPUT_FILENAMES.items()
        }

    def run(self) -> dict[str, Any]:
        paths = self._input_paths()
        missing = [
            filename for name, filename in self.INPUT_FILENAMES.items() if not paths[name].is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Coverage audit requires local row-level research artifacts and never falls "
                "back to the public aggregate. Missing: "
                + ", ".join(missing)
                + ". In a public snapshot use 'forecast-coverage-audit --snapshot-only'."
            )
        panel = pd.read_parquet(paths["daily_feature_panel"])
        manifest = pd.read_parquet(paths["daily_feature_manifest"])
        predictions = pd.read_parquet(paths["forecast_candidate_predictions"])
        decision_metrics = pd.read_parquet(paths["forecast_decision_metrics"])
        payload = audit_tail_coverage(
            panel,
            manifest,
            predictions,
            decision_metrics,
            rules=CoverageRules.from_config(self.config),
            project_seed=int(self.config.raw.get("project", {}).get("random_seed", 42)),
        )
        payload["source_artifacts"] = {
            name: {
                "filename": path.name,
                "sha256": _file_sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in paths.items()
        }
        payload = _json_ready(payload)
        json_path = self.config.paths.outputs / self.JSON_FILENAME
        json_temporary = json_path.with_suffix(json_path.suffix + ".tmp")
        json_temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        json_temporary.replace(json_path)
        return payload

    def load_snapshot(self) -> dict[str, Any]:
        path = self.config.paths.outputs / self.JSON_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f"Public coverage aggregate is missing: outputs/{self.JSON_FILENAME}"
            )

        def reject_non_finite(value: str) -> None:
            raise ValueError(f"non-finite JSON constant: {value}")

        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_non_finite)
        if not isinstance(payload, dict):
            raise CoverageAuditError("public coverage aggregate must be a JSON object")
        if payload.get("evidence_status") != EVIDENCE_STATUS:
            raise CoverageAuditError(
                "public coverage aggregate must remain PROVISIONAL_COVERAGE_SENSITIVE"
            )
        if payload.get("robustness_claim") is not False:
            raise CoverageAuditError("public coverage aggregate must not claim robustness")
        if payload.get("licensed_row_level_data_included") is not False:
            raise CoverageAuditError(
                "public coverage aggregate cannot include row-level licensed data"
            )
        return payload
