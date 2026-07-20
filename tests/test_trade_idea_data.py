from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from energy_rv import trade_idea_data
from energy_rv.trade_idea_data import (
    LOCAL_ARTIFACT_FILENAMES,
    LocalTradeIdeaDataError,
    build_local_trade_idea_dataset,
    build_local_trade_idea_datasets,
    load_local_trade_idea_artifacts,
    normalize_feature_selection,
)


def _feature_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "analysis_date": [pd.Timestamp("2026-01-02")],
            "asset": ["LO"],
            "tenor_dte": [30],
            "surface_feature": [0.25],
            "control_feature": [1.0],
            "non_surface_feature": [-0.02],
            "not_selected": [99.0],
        }
    )


def _feature_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature": [
                "surface_feature",
                "control_feature",
                "non_surface_feature",
                "not_selected",
            ],
            "feature_group": [
                "surface_shape",
                "calendar",
                "underlying_realized",
                "surface_shape",
            ],
            "loco_group": [
                "option_surface",
                "calendar",
                "underlying_realized",
                "option_surface",
            ],
            "selected": [True, True, True, False],
            "missing_fraction": [0.0, 0.0, 0.0, 0.0],
            "dtype": ["float64"] * 4,
        }
    )


def _option_snapshots() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "analysis_date": [pd.Timestamp("2026-01-02")],
            "raw_symbol": ["OPT"],
            "asset": ["LO"],
            "instrument_class": ["C"],
            "strike_price": [70.0],
            "expiration": [pd.Timestamp("2026-02-01")],
            "dte": [30],
            "futures_price": [70.0],
            "underlying": ["FUT"],
            "unit_of_measure_qty": [1000.0],
            "bid": [1.0],
            "ask": [1.1],
            "mid": [1.05],
            "delta": [0.5],
            "vega": [0.1],
        }
    )


def _futures_context() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "analysis_date": [pd.Timestamp("2026-01-02")],
            "raw_symbol": ["FUT"],
            "bid": [69.99],
            "ask": [70.01],
            "mid": [70.0],
        }
    )


def _write_local_sources(root: Path) -> None:
    root.mkdir(parents=True)
    frames = {
        "feature_panel": _feature_panel(),
        "feature_manifest": _feature_manifest(),
        "option_snapshots": _option_snapshots(),
        "futures_context": _futures_context(),
    }
    for role, frame in frames.items():
        frame.to_parquet(root / LOCAL_ARTIFACT_FILENAMES[role], index=False)


def _labels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "label_id": ["atm_straddle_LO_30D_3D_2026-01-02"],
            "trade_family": ["atm_straddle"],
            "asset": ["LO"],
            "tenor_dte": [30],
            "horizon_sessions": [3],
            "signal_date": [pd.Timestamp("2026-01-02")],
            "entry_date": [pd.Timestamp("2026-01-05")],
            "exit_date": [pd.Timestamp("2026-01-08")],
            "executable": [True],
            "gross_repricing_per_gross_vega": [0.75],
            "cost_per_gross_vega": [0.10],
            "long_net_pnl_per_gross_vega": [0.65],
            "short_net_pnl_per_gross_vega": [-0.85],
            "rejection_reason": [""],
        }
    )


def test_feature_groups_share_controls_but_separate_surface_and_non_surface() -> None:
    selection = normalize_feature_selection(_feature_manifest(), _feature_panel())

    assert selection.surface_features == ("surface_feature",)
    assert selection.control_features == ("control_feature",)
    assert selection.non_surface_features == ("non_surface_feature",)
    assert selection.columns_for("surface_control") == (
        "surface_feature",
        "control_feature",
    )
    assert selection.columns_for("non_surface_control") == (
        "control_feature",
        "non_surface_feature",
    )
    assert "not_selected" not in selection.columns_for("all")


def test_unknown_selected_group_and_missing_panel_feature_fail_clearly() -> None:
    unknown = _feature_manifest()
    unknown.loc[0, "loco_group"] = "mystery"
    with pytest.raises(LocalTradeIdeaDataError, match="unmapped selected loco_group.*mystery"):
        normalize_feature_selection(unknown, _feature_panel())

    missing = _feature_panel().drop(columns="surface_feature")
    with pytest.raises(LocalTradeIdeaDataError, match="absent.*surface_feature"):
        normalize_feature_selection(_feature_manifest(), missing)


def test_local_loader_hashes_exactly_four_sources(tmp_path: Path) -> None:
    source_root = tmp_path / "processed"
    _write_local_sources(source_root)

    loaded = load_local_trade_idea_artifacts(source_root)

    assert set(loaded.provenance_manifest["artifact_role"]) == set(LOCAL_ARTIFACT_FILENAMES)
    assert loaded.provenance_manifest["local_only"].all()
    assert loaded.provenance_manifest["network_requests"].eq(0).all()
    panel_record = loaded.provenance_manifest.set_index("artifact_role").loc["feature_panel"]
    panel_path = source_root / LOCAL_ARTIFACT_FILENAMES["feature_panel"]
    assert panel_record["sha256"] == hashlib.sha256(panel_path.read_bytes()).hexdigest()
    assert panel_record["row_count"] == 1


def test_local_loader_lists_missing_required_artifacts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="option_snapshots.parquet"):
        load_local_trade_idea_artifacts(tmp_path)


def test_model_dataset_calls_delayed_label_builder_and_joins_signal_date(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tmp_path / "processed"
    _write_local_sources(source_root)
    calls: list[dict[str, object]] = []

    def fake_build_trade_labels(
        option_snapshots: pd.DataFrame,
        futures_context: pd.DataFrame,
        **kwargs: object,
    ) -> pd.DataFrame:
        calls.append(
            {
                "option_rows": len(option_snapshots),
                "futures_rows": len(futures_context),
                **kwargs,
            }
        )
        return _labels()

    monkeypatch.setattr(trade_idea_data.trade_labels, "build_trade_labels", fake_build_trade_labels)

    dataset = build_local_trade_idea_dataset(
        "atm_straddle",
        3,
        feature_set="surface_control",
        processed_root=source_root,
    )

    settings = calls[0]["settings"]
    assert settings.families == ("atm_straddle",)
    assert settings.horizons == (3,)
    assert "output_path" not in calls[0]
    assert dataset.feature_columns == ("surface_feature", "control_feature")
    assert dataset.generated_label_rows == 1
    assert dataset.executable_label_rows == 1
    assert dataset.frame.loc[0, "analysis_date"] == pd.Timestamp("2026-01-02")
    assert dataset.frame.loc[0, "entry_date"] == pd.Timestamp("2026-01-05")
    assert dataset.frame.loc[0, "surface_feature"] == pytest.approx(0.25)
    assert dataset.frame.loc[0, "target_value"] == pytest.approx(0.75)


def test_model_dataset_does_not_silently_drop_unmatched_or_rejected_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tmp_path / "processed"
    _write_local_sources(source_root)
    unmatched = _labels()
    unmatched["signal_date"] = pd.Timestamp("2026-01-01")
    monkeypatch.setattr(
        trade_idea_data.trade_labels,
        "build_trade_labels",
        lambda *_args, **_kwargs: unmatched,
    )
    with pytest.raises(LocalTradeIdeaDataError, match="no signal-date feature row"):
        build_local_trade_idea_dataset("atm_straddle", 3, processed_root=source_root)

    rejected = _labels()
    rejected["executable"] = False
    rejected["rejection_reason"] = "missing delayed quote"
    monkeypatch.setattr(
        trade_idea_data.trade_labels,
        "build_trade_labels",
        lambda *_args, **_kwargs: rejected,
    )
    with pytest.raises(LocalTradeIdeaDataError, match="No executable delayed-entry labels"):
        build_local_trade_idea_dataset("atm_straddle", 3, processed_root=source_root)


def test_multi_dataset_builder_simulates_labels_only_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tmp_path / "processed"
    _write_local_sources(source_root)
    calls = 0

    def fake_build(*_args: object, **_kwargs: object) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        labels = _labels()
        second = labels.copy()
        second["horizon_sessions"] = 5
        second["label_id"] = second["label_id"].str.replace("_3D_", "_5D_")
        return pd.concat([labels, second], ignore_index=True)

    monkeypatch.setattr(trade_idea_data.trade_labels, "build_trade_labels", fake_build)
    bundle = build_local_trade_idea_datasets(
        ("atm_straddle",),
        (3, 5),
        processed_root=source_root,
    )

    assert calls == 1
    assert set(bundle.datasets) == {("atm_straddle", 3), ("atm_straddle", 5)}
    assert len(bundle.labels) == 2
