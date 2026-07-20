from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_rv.cli import _parser
from energy_rv.config import MonitorConfig, Paths
from energy_rv.coverage_audit import (
    COVERAGE_COLUMNS,
    EVIDENCE_STATUS,
    TAIL_FEATURES,
    CoverageAuditError,
    CoverageRules,
    CoverageSensitivityAudit,
    audit_tail_coverage,
    coverage_correlations,
    missingness_by_asset_tenor,
    support_masks,
)


def _panel(periods: int = 20) -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-02", periods=periods)
    left = 0.79 - np.linspace(0.0, 0.04, periods) ** 1.2
    panel = pd.DataFrame(
        {
            "analysis_date": dates,
            "asset": "LO",
            "tenor_dte": 60,
            "quality_score": 0.90,
            "n_surface_points": 30.0,
            "strip_put_points": 15.0,
            "strip_left_strike_ratio": left,
            "strip_right_strike_ratio": 1.40,
            "deep_tail_variance_share_80": 0.50 - left / 2.0,
            "deep_tail_variance_share_90": 0.60 - left / 3.0,
        }
    )
    for cutoff in (80, 90):
        metric = f"deep_tail_variance_share_{cutoff}"
        for horizon in (1, 3, 5):
            panel[f"{metric}_change_{horizon}"] = panel.groupby(["asset", "tenor_dte"])[
                metric
            ].diff(horizon)
    return panel


def _manifest(panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature": [*TAIL_FEATURES, *COVERAGE_COLUMNS],
            "selected": [
                feature in TAIL_FEATURES for feature in [*TAIL_FEATURES, *COVERAGE_COLUMNS]
            ],
            "missing_fraction": [
                float(panel[feature].isna().mean())
                for feature in [*TAIL_FEATURES, *COVERAGE_COLUMNS]
            ],
            "feature_group": ["option_surface"] * len(TAIL_FEATURES)
            + ["data_quality"] * len(COVERAGE_COLUMNS),
        }
    )


def _five_specification_predictions(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    specifications = [
        ("deep_tail_80_share_repricing", 1),
        ("deep_tail_80_share_repricing", 2),
        ("deep_tail_80_share_repricing", 3),
        ("deep_tail_80_share_repricing", 5),
        ("deep_tail_90_share_repricing", 1),
    ]
    prediction_rows: list[dict[str, object]] = []
    for target, horizon in specifications:
        metric = "deep_tail_variance_share_80" if "80" in target else "deep_tail_variance_share_90"
        for index in range(5, len(panel) - horizon):
            current = float(panel.iloc[index][metric])
            future = float(panel.iloc[index + horizon][metric])
            actual = future - current
            prediction_rows.append(
                {
                    "analysis_date": panel.iloc[index]["analysis_date"],
                    "future_date": panel.iloc[index + horizon]["analysis_date"],
                    "asset": "LO",
                    "tenor_dte": 60,
                    "target": target,
                    "horizon": horizon,
                    "model": "trader_ridge",
                    "is_final_holdout": index >= 12,
                    "actual": actual,
                    "prediction": actual * 0.9,
                    "baseline_prediction": 0.0,
                }
            )
    decisions = pd.DataFrame(
        {
            "target": [target for target, _ in specifications],
            "horizon": [horizon for _, horizon in specifications],
            "champion_model": "trader_ridge",
            "decision_model_eligible": True,
        }
    )
    return pd.DataFrame(prediction_rows), decisions


def _config(tmp_path: Path) -> MonitorConfig:
    paths = Paths.from_root(tmp_path)
    paths.create()
    return MonitorConfig(
        raw={
            "project": {"random_seed": 42},
            "forecast": {"min_quality": 0.25},
            "surface": {"min_points": 7},
        },
        paths=paths,
    )


def test_missingness_and_change_correlation_are_group_explicit() -> None:
    panel = _panel()
    panel.loc[0, "deep_tail_variance_share_80"] = np.nan

    missingness = pd.DataFrame(missingness_by_asset_tenor(panel))
    row = missingness[
        missingness["feature"].eq("deep_tail_variance_share_80")
        & missingness["asset"].eq("LO")
        & missingness["tenor_dte"].eq(60)
    ].iloc[0]
    assert row["missing"] == 1
    assert row["missing_fraction"] == pytest.approx(1 / len(panel))

    correlations = pd.DataFrame(coverage_correlations(panel))
    change = correlations[
        correlations["relationship"].eq("tail_share_forward_change_vs_left_boundary_forward_change")
        & correlations["tail_cutoff_percent_forward"].eq(80)
        & correlations["horizon_sessions"].eq(3)
        & correlations["scope"].eq("pooled_raw")
    ].iloc[0]
    assert change["pearson"] == pytest.approx(-1.0)


def test_stable_coverage_is_stricter_than_common_support() -> None:
    rows: list[dict[str, float]] = []
    for _ in range(3):
        row: dict[str, float] = {}
        for side in ("current", "future"):
            row.update(
                {
                    f"{side}_quality_score": 0.9,
                    f"{side}_n_surface_points": 30.0,
                    f"{side}_strip_put_points": 15.0,
                    f"{side}_strip_left_strike_ratio": 0.75,
                    f"{side}_strip_right_strike_ratio": 1.40,
                    f"{side}_deep_tail_variance_share_80": 0.10,
                    f"{side}_deep_tail_variance_share_90": 0.20,
                }
            )
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.loc[1, "future_strip_left_strike_ratio"] = 0.78
    frame.loc[2, "current_strip_left_strike_ratio"] = 0.81

    masks = support_masks(frame, CoverageRules(bootstrap_replicates=20))

    assert masks["common_support"].tolist() == [True, True, False]
    assert masks["stable_coverage"].tolist() == [True, False, False]


def test_audit_keeps_five_tail_specs_provisional_and_reports_stable_edge() -> None:
    panel = _panel()
    predictions, decisions = _five_specification_predictions(panel)

    payload = audit_tail_coverage(
        panel,
        _manifest(panel),
        predictions,
        decisions,
        rules=CoverageRules(bootstrap_block_days=2, bootstrap_replicates=30),
        project_seed=42,
    )

    assert payload["evidence_status"] == EVIDENCE_STATUS
    assert payload["robustness_claim"] is False
    assert payload["licensed_row_level_data_included"] is False
    assert payload["audited_specifications"] == 5
    assert len(payload["oos_performance_sensitivity"]) == 5 * 2 * 3
    stable = [
        row for row in payload["oos_performance_sensitivity"] if row["sample"] == "stable_coverage"
    ]
    assert stable
    assert all(row["date_equal_mae_edge"] > 0 for row in stable)


def test_cli_snapshot_mode_reads_aggregate_and_rebuild_fails_closed(tmp_path: Path) -> None:
    config = _config(tmp_path)
    audit = CoverageSensitivityAudit(config)
    with pytest.raises(FileNotFoundError, match="never falls back"):
        audit.run()

    payload = {
        "evidence_status": EVIDENCE_STATUS,
        "robustness_claim": False,
        "licensed_row_level_data_included": False,
    }
    snapshot = config.paths.outputs / CoverageSensitivityAudit.JSON_FILENAME
    snapshot.write_text(json.dumps(payload), encoding="utf-8")
    assert audit.load_snapshot() == payload

    payload["robustness_claim"] = True
    snapshot.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CoverageAuditError, match="must not claim robustness"):
        audit.load_snapshot()

    args = _parser().parse_args(["forecast-coverage-audit", "--snapshot-only"])
    assert args.command == "forecast-coverage-audit"
    assert args.snapshot_only is True


def test_committed_coverage_snapshot_is_small_aggregate_and_never_robust() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "outputs" / CoverageSensitivityAudit.JSON_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert path.stat().st_size < 250_000
    assert payload["evidence_status"] == EVIDENCE_STATUS
    assert payload["robustness_claim"] is False
    assert payload["licensed_row_level_data_included"] is False
    assert payload["audited_specifications"] == 5
    assert len(payload["oos_performance_sensitivity"]) == 5 * 2 * 3
