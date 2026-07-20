from __future__ import annotations

from copy import deepcopy

from energy_rv.config import MonitorConfig, Paths, load_config
from energy_rv.provenance import (
    verify_build_manifest,
    write_build_manifest,
    write_signal_manifest,
)


def test_build_manifest_binds_inputs_and_outputs(tmp_path) -> None:
    input_path = tmp_path / "data" / "raw" / "input.txt"
    output_path = tmp_path / "data" / "processed" / "output.txt"
    input_path.parent.mkdir(parents=True)
    output_path.parent.mkdir(parents=True)
    input_path.write_text("point-in-time input", encoding="utf-8")
    output_path.write_text("derived output", encoding="utf-8")
    manifest_path = tmp_path / "outputs" / "build_manifest.json"

    payload = write_build_manifest(
        tmp_path,
        manifest_path,
        stage="test-stage",
        inputs=[input_path],
        outputs=[output_path],
    )

    assert payload["inputs"][0]["path"] == "data/raw/input.txt"
    assert payload["outputs"][0]["path"] == "data/processed/output.txt"
    assert verify_build_manifest(tmp_path, manifest_path) == {
        "passed": True,
        "stage": "test-stage",
        "inputs": 1,
        "outputs": 1,
        "mismatches": [],
    }

    output_path.write_text("changed after the build", encoding="utf-8")
    verification = verify_build_manifest(tmp_path, manifest_path)

    assert verification["passed"] is False
    assert verification["mismatches"] == ["outputs:data/processed/output.txt"]


def test_missing_build_manifest_fails_closed(tmp_path) -> None:
    verification = verify_build_manifest(tmp_path, tmp_path / "missing.json")

    assert verification["passed"] is False
    assert verification["missing_manifest"] == "missing.json"


def test_signal_manifest_includes_point_in_time_feature_events(tmp_path) -> None:
    default = load_config()
    config = MonitorConfig(raw=deepcopy(default.raw), paths=Paths.from_root(tmp_path))
    config_path = tmp_path / "config" / "default.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("signals: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    for name in ("feature_matrix", "signals", "feature_events", "markouts", "markout_summary"):
        (processed / f"{name}.parquet").write_text(name, encoding="utf-8")

    payload = write_signal_manifest(config)

    output_paths = {record["path"] for record in payload["outputs"]}
    assert "data/processed/feature_events.parquet" in output_paths
