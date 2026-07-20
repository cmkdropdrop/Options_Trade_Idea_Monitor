from __future__ import annotations

import numpy as np
import pandas as pd

from energy_rv import forecast as forecast_module
from energy_rv.config import MonitorConfig, Paths
from energy_rv.forecast import (
    STATE_TARGETS,
    NumericPreprocessor,
    SynchronizedBlockPermuter,
    TargetScaler,
    _block_rank_null,
    _build_feature_usability,
    _business_staleness,
    _fit_full_fold,
    _probability_for_point_direction,
    _stable_seed,
    _write_forecast_html,
    add_sequential_distribution_forecasts,
    build_forecast_targets,
)


def _forecast_config(tmp_path, **overrides: object) -> MonitorConfig:
    forecast = {
        "horizons": [1, 2],
        "min_quality": 0.25,
        "calibration_min_observations": 2,
        "interval_lower": 0.10,
        "interval_upper": 0.90,
        "shap_development_min_top_k_frequency": 0.40,
        "shap_development_min_importance_share": 0.01,
        "shap_holdout_min_importance_share": 0.005,
        "shap_min_abs_direction_spearman": 0.20,
        **overrides,
    }
    return MonitorConfig(raw={"forecast": forecast}, paths=Paths.from_root(tmp_path))


def test_targets_are_strict_future_changes_and_realized_premia(tmp_path) -> None:
    dates = pd.bdate_range("2026-01-05", periods=6)
    panel = pd.DataFrame(
        {
            "analysis_date": dates,
            "asset": "LO",
            "tenor_dte": 30,
            "quality_score": 1.0,
            "futures_log_return": [0.00, 0.01, -0.02, 0.03, -0.01, 0.02],
            "truncated_total_implied_variance": 0.02,
            "truncated_downside_implied_variance": 0.01,
        }
    )
    for offset, (metric, *_rest) in enumerate(STATE_TARGETS.values()):
        panel[metric] = np.arange(len(panel), dtype=float) + offset

    targets, registry = build_forecast_targets(panel, _forecast_config(tmp_path))

    assert len(registry) == 21
    assert "rr25_repricing" not in set(registry["target"])
    assert set(targets["horizon"]) == {1, 2}
    assert (targets["future_date"] > targets["analysis_date"]).all()

    curvature = targets[
        targets["target"].eq("atm_curvature_repricing")
        & targets["horizon"].eq(2)
        & targets["analysis_date"].eq(dates[0])
    ].iloc[0]
    assert curvature["future_date"] == dates[2]
    assert curvature["target_value"] == 2.0

    premium = targets[
        targets["target"].eq("total_variance_risk_premium")
        & targets["horizon"].eq(2)
        & targets["analysis_date"].eq(dates[0])
    ].iloc[0]
    expected = (0.01**2 + (-0.02) ** 2) * 252.0 / 2.0 - 0.02
    assert np.isclose(premium["target_value"], expected)


def test_block_permutation_preserves_shared_date_map_and_reports_fallbacks() -> None:
    dates = pd.bdate_range("2026-01-05", periods=6)
    complete = pd.DataFrame(
        [
            {"analysis_date": date, "asset": asset, "tenor_dte": 30}
            for asset in ("LO", "ON")
            for date in dates
        ]
    )
    incomplete = pd.DataFrame(
        [{"analysis_date": date, "asset": "LO", "tenor_dte": 60} for date in dates.delete(2)]
    )
    metadata = pd.concat([complete, incomplete], ignore_index=True)
    permuter = SynchronizedBlockPermuter.from_metadata(metadata, block_days=2)
    expected_rng = np.random.default_rng(17)
    block_order = expected_rng.permutation(len(permuter.date_blocks))
    date_order = np.concatenate([permuter.date_blocks[index] for index in block_order])
    global_date_map = dict(zip(dates, dates[date_order], strict=True))
    positions, source_fallbacks = permuter.draw_with_diagnostics(np.random.default_rng(17))
    sources = metadata.iloc[positions].reset_index(drop=True)

    assert (
        metadata[["asset", "tenor_dte"]]
        .reset_index(drop=True)
        .equals(sources[["asset", "tenor_dte"]])
    )
    lo_map = dict(
        zip(
            metadata.loc[
                (metadata["asset"] == "LO") & (metadata["tenor_dte"] == 30), "analysis_date"
            ],
            sources.loc[
                (metadata["asset"] == "LO") & (metadata["tenor_dte"] == 30), "analysis_date"
            ],
            strict=True,
        )
    )
    on_map = dict(
        zip(
            metadata.loc[
                (metadata["asset"] == "ON") & (metadata["tenor_dte"] == 30), "analysis_date"
            ],
            sources.loc[
                (metadata["asset"] == "ON") & (metadata["tenor_dte"] == 30), "analysis_date"
            ],
            strict=True,
        )
    )
    assert lo_map == on_map
    expected_fallbacks = 0
    for (_asset, _tenor), indices in metadata.groupby(["asset", "tenor_dte"]).groups.items():
        group_dates = set(metadata.loc[indices, "analysis_date"])
        for index in indices:
            target_date = metadata.loc[index, "analysis_date"]
            desired_source_date = global_date_map[target_date]
            if desired_source_date in group_dates:
                assert sources.loc[index, "analysis_date"] == desired_source_date
            else:
                expected_fallbacks += 1
    assert source_fallbacks == expected_fallbacks
    assert source_fallbacks > 0


def test_block_null_persists_incomplete_series_fallback_counts(tmp_path) -> None:
    dates = pd.bdate_range("2026-01-05", periods=8)
    complete = pd.DataFrame(
        [{"analysis_date": date, "asset": "LO", "tenor_dte": 30} for date in dates]
    )
    incomplete = pd.DataFrame(
        [{"analysis_date": date, "asset": "ON", "tenor_dte": 30} for date in dates.delete([2, 5])]
    )
    sample = pd.concat([complete, incomplete], ignore_index=True)
    sample["actual"] = np.linspace(-1.0, 1.0, len(sample))
    sample["prediction"] = sample["actual"] + 0.1
    sample["is_final_holdout"] = False

    null, _p_value = _block_rank_null(
        sample,
        _forecast_config(tmp_path, null_permutations=30),
        seed=7,
        block_days=2,
    )

    assert null["source_fallbacks"].ge(0).all()
    assert null["source_fallbacks"].gt(0).any()


def test_xgb_early_stopping_preprocessing_is_fit_on_inner_train_only(tmp_path, monkeypatch) -> None:
    dates = pd.bdate_range("2025-01-02", periods=140)
    validation_rows = 21
    train = pd.DataFrame(
        {
            "analysis_date": dates,
            "future_date": dates + pd.offsets.BDay(1),
            "x": np.r_[
                np.linspace(0.0, 1.0, len(dates) - validation_rows), [1_000.0] * validation_rows
            ],
            "target_value": np.r_[
                np.linspace(-1.0, 1.0, len(dates) - validation_rows),
                [10_000.0] * validation_rows,
            ],
        }
    )
    fitted_models = []

    class FakeXGB:
        def __init__(self, *, early_stopping: bool, estimators: int) -> None:
            self.early_stopping = early_stopping
            self.estimators = estimators
            self.best_iteration = 6 if early_stopping else None
            self.fit_x = None
            self.fit_y = None
            self.eval_set = None

        def fit(self, x, y, *, eval_set=None, verbose=False):
            del verbose
            self.fit_x = x.copy()
            self.fit_y = np.asarray(y, dtype=float).copy()
            self.eval_set = eval_set
            return self

        def predict(self, frame):
            return np.zeros(len(frame), dtype=float)

    def fake_make_xgb(_config, *, estimators, seed, early_stopping):
        del seed
        model = FakeXGB(early_stopping=early_stopping, estimators=estimators)
        fitted_models.append(model)
        return model

    monkeypatch.setattr(forecast_module, "_make_xgb", fake_make_xgb)
    config = _forecast_config(tmp_path, estimators=100)

    fitted = _fit_full_fold(train, ["x"], config, seed=42)

    validation_start = dates[-validation_rows]
    inner = train[
        train["analysis_date"].lt(validation_start) & train["future_date"].lt(validation_start)
    ]
    validation = train[train["analysis_date"].ge(validation_start)]
    expected_preprocessor = NumericPreprocessor.fit(inner, ["x"])
    expected_scaler = TargetScaler.fit(inner["target_value"])
    tuning = fitted_models[0]
    np.testing.assert_allclose(tuning.fit_x["x"], expected_preprocessor.transform(inner)["x"])
    np.testing.assert_allclose(tuning.fit_y, expected_scaler.encode(inner["target_value"]))
    np.testing.assert_allclose(
        tuning.eval_set[0][0]["x"], expected_preprocessor.transform(validation)["x"]
    )
    np.testing.assert_allclose(
        tuning.eval_set[0][1], expected_scaler.encode(validation["target_value"])
    )
    assert tuning.fit_x["x"].max() < 2.0
    assert fitted.preprocessor.upper["x"] > expected_preprocessor.upper["x"]
    assert fitted.estimators == 20


def test_directional_probability_is_for_the_point_forecast_direction() -> None:
    probability, agrees = _probability_for_point_direction(0.25, 0.20)
    assert probability == 0.20
    assert not agrees

    probability, agrees = _probability_for_point_direction(-0.25, 0.20)
    assert probability == 0.80
    assert agrees


def test_probability_calibration_never_uses_later_oos_outcomes(tmp_path) -> None:
    predictions = pd.DataFrame(
        {
            "target": "atm_curvature_repricing",
            "horizon": 3,
            "fold": ["wf_01", "wf_01", "wf_02", "wf_02", "wf_03", "wf_03", "final_holdout"],
            "analysis_date": pd.bdate_range("2026-01-05", periods=7),
            "is_final_holdout": [False] * 6 + [True],
            "actual": [-1.0, 1.0, -0.5, 0.7, 0.2, -0.3, 0.8],
            "prediction": [0.1] * 7,
            "target_scale": [1.0] * 7,
        }
    )
    config = _forecast_config(tmp_path)
    original = add_sequential_distribution_forecasts(predictions, config)
    changed = predictions.copy()
    changed.loc[changed["fold"].isin(["wf_03", "final_holdout"]), "actual"] = 1000.0
    recalibrated = add_sequential_distribution_forecasts(changed, config)

    earlier = original["fold"].eq("wf_02")
    assert original.loc[earlier, "probability_up"].notna().all()
    assert np.allclose(
        original.loc[earlier, "probability_up"],
        recalibrated.loc[earlier, "probability_up"],
    )


def test_business_staleness_ignores_weekends() -> None:
    assert _business_staleness(pd.Timestamp("2026-07-10"), pd.Timestamp("2026-07-13")) == 1
    assert _business_staleness(pd.Timestamp("2026-07-13"), pd.Timestamp("2026-07-13")) == 0


def test_semantic_bootstrap_seed_is_process_independent() -> None:
    assert (
        _stable_seed(
            42,
            "loco",
            "residual_skew_repricing",
            4,
            "development",
            "option_surface",
        )
        == 2_905_224_908
    )


def test_live_feature_requires_holdout_recurrence_and_stable_direction(tmp_path) -> None:
    shap_summary = pd.DataFrame(
        [
            {
                "target": "residual_skew_repricing",
                "horizon": 3,
                "period": period,
                "feature": feature,
                "feature_group": "option_surface",
                "importance_share": 0.20,
                "importance_rank": 1 if feature == "stable" else 2,
                "fold_top_k_frequency": 1.0,
                "feature_shap_spearman": rho,
            }
            for feature, development_rho, holdout_rho in (
                ("stable", -0.8, -0.7),
                ("unstable", -0.8, 0.7),
            )
            for period, rho in (
                ("development", development_rho),
                ("final_holdout", holdout_rho),
            )
        ]
    )
    loco = pd.DataFrame(
        {
            "target": ["residual_skew_repricing"],
            "horizon": [3],
            "period": ["development"],
            "feature_group": ["option_surface"],
            "strong_group_confirmation": [True],
        }
    )
    metrics = pd.DataFrame(
        {
            "target": ["residual_skew_repricing"],
            "horizon": [3],
            "development_gate": [True],
            "holdout_confirmed": [True],
            "live_model_eligible": [True],
        }
    )

    result = _build_feature_usability(
        shap_summary, loco, metrics, _forecast_config(tmp_path)
    ).set_index("feature")

    assert bool(result.loc["stable", "predictively_usable"])
    assert bool(result.loc["stable", "usable_for_live"])
    assert bool(result.loc["unstable", "predictively_usable"])
    assert not bool(result.loc["unstable", "usable_for_live"])


def test_discovery_html_leads_with_stale_no_trade_boundary(tmp_path) -> None:
    latest = pd.DataFrame(
        {
            "analysis_date": [pd.Timestamp("2026-07-14")],
            "expected_latest_session": [pd.Timestamp("2026-07-16")],
            "staleness_business_days": [2],
            "forecast_status": ["STALE_VALIDATED_SIGNAL"],
            "asset": ["LO"],
            "tenor_dte": [90],
            "display_name": ["regime-residual skew"],
            "horizon": [4],
            "confidence_score": [0.94],
            "probability_direction": [0.94],
            "expected_change": [-0.018],
            "interval_low": [-0.034],
            "interval_high": [-0.006],
        }
    )
    metrics = pd.DataFrame(
        {
            "target": ["residual_skew_repricing"],
            "horizon": [4],
            "development_oos_r2": [0.22],
            "live_model_eligible": [True],
        }
    )
    path = tmp_path / "ml_discovery_report.html"

    _write_forecast_html(
        latest,
        metrics,
        {"source_end": "2026-07-14", "live_watch_rows": 0, "stale_rows": 1},
        path,
    )

    report = path.read_text(encoding="utf-8")
    assert "DISCOVERY ONLY · STALE SNAPSHOT · NO_TRADE" in report
    assert "2026-07-14" in report
    assert "<strong>0 LIVE_WATCH</strong>" in report
    assert "STALE DISCOVERY TRIGGER — NOT DECISION-ELIGIBLE" in report
    assert 'href="../README.md"' in report
    assert "STALE_VALIDATED_SIGNAL" not in report
    assert "live_model_eligible" not in report


def test_forecast_reports_use_html_and_the_single_readme_pointer(tmp_path, monkeypatch) -> None:
    config = _forecast_config(tmp_path)
    config.paths.outputs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        forecast_module,
        "_render_forecast_report",
        lambda *_args: "# Discovery-only report\n",
    )

    def write_stub(
        _latest: pd.DataFrame,
        _metrics: pd.DataFrame,
        _summary: dict[str, object],
        path,
    ) -> None:
        path.write_text("<h1>Discovery only</h1>", encoding="utf-8")

    monkeypatch.setattr(forecast_module, "_write_forecast_html", write_stub)

    result = forecast_module._write_forecast_reports(
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        {},
        config,
    )

    assert result["report"] == "README.md"
    assert result["interactive_report"] == "outputs/ml_discovery_report.html"
    assert (config.paths.outputs / "ml_discovery_report.html").exists()
    assert not list(config.paths.outputs.glob("*.md"))
    assert not (config.paths.outputs / "ml_live_forecast.html").exists()
