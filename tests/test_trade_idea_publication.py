from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from energy_rv.trade_idea_publication import (
    LOCAL_RESEARCH_ARTIFACT_FILENAMES,
    TradeIdeaPublicationError,
    write_trade_idea_research_artifacts,
)


def _frames() -> dict[str, pd.DataFrame]:
    labels = pd.DataFrame(
        {
            "label_id": ["atm_straddle_LO_30D_3D_2026-01-02"],
            "trade_family": ["atm_straddle"],
            "horizon_sessions": [3],
            "signal_date": [pd.Timestamp("2026-01-02")],
            "entry_date": [pd.Timestamp("2026-01-05")],
            "exit_date": [pd.Timestamp("2026-01-08")],
            "executable": [True],
            "gross_repricing_per_gross_vega": [0.75],
            "raw_symbol": ["LICENSED_OPTION"],
            "bid": [1.0],
            "ask": [1.1],
        }
    )
    predictions = pd.DataFrame(
        {
            "label_id": labels["label_id"],
            "trade_family": ["atm_straddle"],
            "horizon_sessions": [3],
            "signal_date": labels["signal_date"],
            "entry_date": labels["entry_date"],
            "exit_date": labels["exit_date"],
            "max_train_exit_date": [pd.Timestamp("2025-12-30")],
            "test_start": [pd.Timestamp("2026-01-02")],
            "actual_gross_repricing_per_gross_vega": [0.75],
            "full_prediction": [0.50],
            "surface_only_prediction": [0.40],
        }
    )
    metrics = pd.DataFrame(
        {
            "trade_family": ["atm_straddle"],
            "horizon_sessions": [3],
            "model_evidence_gate": [True],
            "development_rank_ic": [0.12],
        }
    )
    coefficients = pd.DataFrame(
        {
            "trade_family": ["atm_straddle"],
            "horizon_sessions": [3],
            "model": ["full_ridge"],
            "feature": ["atm_iv_change_3"],
            "standardized_coefficient": [0.20],
            "is_final_fit": [True],
        }
    )
    interactions = pd.DataFrame(
        {
            "trade_family": ["atm_straddle"],
            "horizon_sessions": [3],
            "interaction_id": ["atm_level_x_change"],
            "evidence_status": ["NOT_SUPPORTED"],
        }
    )
    candidates = pd.DataFrame(
        {
            "trade_family": ["atm_straddle"],
            "horizon_sessions": [3],
            "analysis_date": [pd.Timestamp("2026-07-14")],
            "gross_prediction": [0.6],
            "raw_symbol": ["LOCAL_ONLY_SYMBOL"],
        }
    )
    return {
        "labels": labels,
        "oos_predictions": predictions,
        "metrics_evidence": metrics,
        "coefficients": coefficients,
        "interactions": interactions,
        "current_candidate_research_rows": candidates,
    }


def _source_provenance(tmp_path: Path) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "artifact_role": ["feature_panel", "option_snapshots"],
            "file_name": ["feature_panel.parquet", "option_snapshots.parquet"],
            "resolved_path": [
                str(tmp_path / "private" / "feature_panel.parquet"),
                str(tmp_path / "private" / "option_snapshots.parquet"),
            ],
            "sha256": ["a" * 64, "b" * 64],
            "size_bytes": [100, 200],
            "row_count": [10, 20],
            "column_count": [5, 15],
            "columns_json": ['["analysis_date"]', '["raw_symbol","bid","ask"]'],
            "local_only": [True, True],
            "network_requests": [0, 0],
        }
    )


def _write(tmp_path: Path, **overrides: object):
    arguments: dict[str, object] = {
        **_frames(),
        "source_provenance": _source_provenance(tmp_path),
    }
    arguments.update(overrides)
    return write_trade_idea_research_artifacts(tmp_path / "local_outputs", **arguments)


def _all_keys(value: object):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _all_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_keys(item)


def _all_strings(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _all_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_strings(item)


def test_writer_atomically_persists_all_six_local_parquets_and_safe_json(
    tmp_path: Path,
) -> None:
    result = _write(tmp_path)

    assert set(result.parquet_paths) == set(LOCAL_RESEARCH_ARTIFACT_FILENAMES)
    assert all(path.is_file() for path in result.parquet_paths.values())
    assert not list((tmp_path / "local_outputs").glob("*.tmp"))
    labels = pd.read_parquet(result.parquet_paths["labels"])
    assert labels.loc[0, "raw_symbol"] == "LICENSED_OPTION"

    payload = json.loads(result.validation_path.read_text(encoding="utf-8"))
    assert payload["validation"]["passed"] is True
    assert payload["data_boundary"]["row_level_research_data_in_json"] is False
    assert payload["data_boundary"]["local_parquets_redistributable"] is False
    assert len(payload["local_outputs"]) == 6
    assert payload["aggregate_coverage"]["label_specifications"] == 1


def test_validation_json_strips_paths_schemas_and_row_level_values(tmp_path: Path) -> None:
    result = _write(tmp_path)
    payload = result.validation_payload
    serialized = json.dumps(payload, allow_nan=False)

    prohibited_keys = {
        "resolved_path",
        "path",
        "columns_json",
        "analysis_date",
        "signal_date",
        "entry_date",
        "exit_date",
        "raw_symbol",
        "bid",
        "ask",
        "prediction",
        "feature",
        "coefficient",
    }
    assert prohibited_keys.isdisjoint(set(_all_keys(payload)))
    assert "LICENSED_OPTION" not in serialized
    assert "LOCAL_ONLY_SYMBOL" not in serialized
    assert "analysis_date" not in serialized
    assert not any(
        re.match(r"^(?:[A-Za-z]:[\\/]|/|\\\\)", value)
        for value in _all_strings(payload)
    )
    source = payload["source_provenance"]["artifacts"][0]
    assert set(source) == {
        "artifact_role",
        "file_name",
        "sha256",
        "size_bytes",
        "row_count",
        "column_count",
        "local_only",
        "network_requests",
    }


def test_output_manifest_hashes_match_final_local_parquets(tmp_path: Path) -> None:
    result = _write(tmp_path)
    records = {
        record["artifact_role"]: record
        for record in result.validation_payload["local_outputs"]
    }

    for role, path in result.parquet_paths.items():
        assert records[role]["file_name"] == path.name
        assert records[role]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert records[role]["row_count"] == len(pd.read_parquet(path))
        assert records[role]["local_parquet_redistributable"] is False


def test_invalid_schema_or_chronology_fails_before_creating_outputs(tmp_path: Path) -> None:
    predictions = _frames()["oos_predictions"].drop(columns="full_prediction")
    with pytest.raises(TradeIdeaPublicationError, match="missing required columns.*full_prediction"):
        _write(tmp_path, oos_predictions=predictions)
    assert not (tmp_path / "local_outputs").exists()

    labels = _frames()["labels"]
    labels["entry_date"] = labels["signal_date"]
    with pytest.raises(TradeIdeaPublicationError, match="signal < entry < exit"):
        _write(tmp_path, labels=labels)
    assert not (tmp_path / "local_outputs").exists()


def test_purged_oos_boundary_and_local_source_boundary_fail_closed(tmp_path: Path) -> None:
    predictions = _frames()["oos_predictions"]
    predictions["max_train_exit_date"] = predictions["test_start"]
    with pytest.raises(TradeIdeaPublicationError, match="purged OOS boundary"):
        _write(tmp_path, oos_predictions=predictions)

    provenance = _source_provenance(tmp_path)
    provenance.loc[0, "network_requests"] = 1
    with pytest.raises(TradeIdeaPublicationError, match="network_requests=1"):
        _write(tmp_path, source_provenance=provenance)


def test_second_write_atomically_replaces_prior_artifact_set(tmp_path: Path) -> None:
    first = _write(tmp_path)
    first_hash = hashlib.sha256(first.parquet_paths["labels"].read_bytes()).hexdigest()
    changed = _frames()["labels"]
    changed["gross_repricing_per_gross_vega"] = 1.25

    second = _write(tmp_path, labels=changed)

    assert pd.read_parquet(second.parquet_paths["labels"]).loc[
        0, "gross_repricing_per_gross_vega"
    ] == pytest.approx(1.25)
    assert hashlib.sha256(second.parquet_paths["labels"].read_bytes()).hexdigest() != first_hash
    assert not list((tmp_path / "local_outputs").glob("*.tmp"))


def test_empty_optional_interaction_and_candidate_results_keep_stable_schemas(
    tmp_path: Path,
) -> None:
    result = _write(
        tmp_path,
        interactions=pd.DataFrame(),
        current_candidate_research_rows=pd.DataFrame(),
    )

    interactions = pd.read_parquet(result.parquet_paths["interactions"])
    candidates = pd.read_parquet(
        result.parquet_paths["current_candidate_research_rows"]
    )
    assert interactions.empty
    assert {
        "trade_family",
        "horizon_sessions",
        "interaction_id",
        "evidence_status",
    }.issubset(interactions.columns)
    assert candidates.empty
    assert {"trade_family", "horizon_sessions"}.issubset(candidates.columns)
    assert result.validation_payload["aggregate_coverage"][
        "current_candidate_research_rows"
    ] == 0
