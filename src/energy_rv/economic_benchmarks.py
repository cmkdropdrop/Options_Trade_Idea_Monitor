from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import MonitorConfig

AUDITED_TARGETS = {
    "residual_skew_repricing": "zero_residual_level",
    "deep_tail_80_share_repricing": "pit_asset_tenor_level_mean",
    "deep_tail_90_share_repricing": "pit_asset_tenor_level_mean",
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _edge_statistics(
    frame: pd.DataFrame, *, block_days: int, replicates: int, seed: int
) -> dict[str, float | int]:
    daily = frame.groupby("analysis_date")["loss_difference"].mean().sort_index()
    values = daily.to_numpy(dtype=float)
    if not len(values):
        return {
            "observations": 0,
            "dates": 0,
            "date_equal_mae_edge": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    width = max(1, min(int(block_days), len(values)))
    generator = np.random.default_rng(seed)
    bootstrap = np.empty(int(replicates), dtype=float)
    for index in range(int(replicates)):
        draw: list[float] = []
        while len(draw) < len(values):
            start = int(generator.integers(0, len(values)))
            draw.extend(values[(start + np.arange(width)) % len(values)].tolist())
        bootstrap[index] = float(np.mean(draw[: len(values)]))
    return {
        "observations": int(len(frame)),
        "dates": int(len(values)),
        "date_equal_mae_edge": float(values.mean()),
        "ci_low": float(np.quantile(bootstrap, 0.025)),
        "ci_high": float(np.quantile(bootstrap, 0.975)),
    }


def _point_in_time_level_means(targets: pd.DataFrame) -> pd.Series:
    levels = (
        targets[["analysis_date", "asset", "tenor_dte", "target", "current_value"]]
        .drop_duplicates()
        .sort_values(["target", "asset", "tenor_dte", "analysis_date"])
    )
    levels["pit_level_mean"] = levels.groupby(["target", "asset", "tenor_dte"], sort=False)[
        "current_value"
    ].transform(lambda values: values.expanding().mean().shift(1))
    return levels.set_index(["analysis_date", "asset", "tenor_dte", "target"])["pit_level_mean"]


def audit_economic_benchmarks(
    predictions: pd.DataFrame,
    targets: pd.DataFrame,
    decision_metrics: pd.DataFrame,
    *,
    block_days: int,
    replicates: int,
    project_seed: int,
) -> pd.DataFrame:
    """Post-hoc sensitivity to simple target-specific economic benchmarks.

    This audit can invalidate an interpretation but is not folded back into model
    selection. In particular, the reviewed fixed period is not made pristine again by
    adding a benchmark after results have been seen.
    """
    level_means = _point_in_time_level_means(targets)
    rows: list[dict[str, Any]] = []
    audited = decision_metrics[decision_metrics["target"].isin(AUDITED_TARGETS)]
    for specification in audited.itertuples(index=False):
        sample = predictions[
            predictions["target"].eq(specification.target)
            & predictions["horizon"].eq(specification.horizon)
            & predictions["model"].eq(specification.champion_model)
        ].copy()
        benchmark_name = AUDITED_TARGETS[str(specification.target)]
        if benchmark_name == "zero_residual_level":
            sample["economic_benchmark_prediction"] = -sample["current_value"]
        else:
            index = pd.MultiIndex.from_frame(
                sample[["analysis_date", "asset", "tenor_dte", "target"]]
            )
            sample["pit_level_mean"] = level_means.reindex(index).to_numpy()
            sample["economic_benchmark_prediction"] = (
                sample["pit_level_mean"] - sample["current_value"]
            )
        sample = sample.dropna(subset=["actual", "prediction", "economic_benchmark_prediction"])
        sample["loss_difference"] = (
            sample["actual"] - sample["economic_benchmark_prediction"]
        ).abs() - (sample["actual"] - sample["prediction"]).abs()
        period_results: list[dict[str, Any]] = []
        for holdout, period in ((False, "development"), (True, "fixed_confirmation")):
            period_sample = sample[sample["is_final_holdout"].eq(holdout)]
            stats = _edge_statistics(
                period_sample,
                block_days=block_days,
                replicates=replicates,
                seed=_stable_seed(
                    project_seed,
                    "economic_benchmark",
                    specification.target,
                    specification.horizon,
                    period,
                ),
            )
            period_results.append(
                {
                    "target": str(specification.target),
                    "horizon": int(specification.horizon),
                    "champion_model": str(specification.champion_model),
                    "configured_decision_eligible": bool(specification.decision_model_eligible),
                    "economic_benchmark": benchmark_name,
                    "period": period,
                    **stats,
                    "positive_ci": bool(float(stats["ci_low"]) > 0),
                }
            )
        sensitivity_pass = all(row["positive_ci"] for row in period_results)
        for row in period_results:
            row["natural_benchmark_sensitivity_pass"] = sensitivity_pass
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["target", "horizon", "period"]).reset_index(drop=True)


class EconomicBenchmarkAudit:
    def __init__(self, config: MonitorConfig) -> None:
        self.config = config

    def run(self) -> dict[str, Any]:
        processed = self.config.paths.processed
        paths = {
            "forecast_candidate_predictions.parquet": processed
            / "forecast_candidate_predictions.parquet",
            "forecast_targets.parquet": processed / "forecast_targets.parquet",
            "forecast_decision_metrics.parquet": processed / "forecast_decision_metrics.parquet",
        }
        missing = [name for name, path in paths.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Run the local forecast decision layer first; missing " + ", ".join(missing)
            )
        predictions = pd.read_parquet(paths["forecast_candidate_predictions.parquet"])
        targets = pd.read_parquet(paths["forecast_targets.parquet"])
        decision = pd.read_parquet(paths["forecast_decision_metrics.parquet"])
        audit = audit_economic_benchmarks(
            predictions,
            targets,
            decision,
            block_days=int(self.config.forecast.get("decision_bootstrap_block_days", 10)),
            replicates=int(self.config.forecast.get("decision_bootstrap_replicates", 1_000)),
            project_seed=int(self.config.raw["project"].get("random_seed", 42)),
        )
        output_path = processed / "forecast_economic_benchmark_audit.parquet"
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        audit.to_parquet(temporary, index=False, compression="zstd")
        temporary.replace(output_path)

        eligible = audit[audit["configured_decision_eligible"]].copy()
        specification_results = (
            eligible[
                [
                    "target",
                    "horizon",
                    "economic_benchmark",
                    "natural_benchmark_sensitivity_pass",
                ]
            ]
            .drop_duplicates()
            .sort_values(["target", "horizon"])
        )
        summary = {
            "audit_kind": "post_hoc_economic_benchmark_sensitivity",
            "selection_effect": "invalidation_only_not_used_to_reselect_models",
            "block_days": int(self.config.forecast.get("decision_bootstrap_block_days", 10)),
            "bootstrap_replicates": int(
                self.config.forecast.get("decision_bootstrap_replicates", 1_000)
            ),
            "audited_target_horizon_specifications": int(
                audit[["target", "horizon"]].drop_duplicates().shape[0]
            ),
            "configured_decision_eligible_audited": int(len(specification_results)),
            "natural_benchmark_sensitivity_passes": int(
                specification_results["natural_benchmark_sensitivity_pass"].sum()
            ),
            "natural_benchmark_sensitivity_failures": int(
                (~specification_results["natural_benchmark_sensitivity_pass"]).sum()
            ),
            "configured_eligible_results": specification_results.to_dict("records"),
            "source_artifacts": {
                name: {"sha256": _file_sha256(path), "bytes": path.stat().st_size}
                for name, path in paths.items()
            },
            "interpretation": (
                "A failure downgrades the configured result. A pass is supporting sensitivity "
                "evidence, not fresh validation, because this audit was added after reviewing results."
            ),
        }
        summary_path = self.config.paths.outputs / "economic_benchmark_audit.json"
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        return summary
