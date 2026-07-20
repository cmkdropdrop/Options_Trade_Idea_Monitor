from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from scripts.package_work_sample import (
    LICENSE_BOUNDARY,
    MARKET_CONTRACT_ROW,
    PROHIBITED_ROW_LEVEL_KEYS,
    build_clean_directory,
    build_package,
    verify_directory_manifest,
)
from scripts.verify_work_sample_package import (
    _validated_members,
    _verify_manifest,
    verify_package,
)


def _keys(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_public_package_has_one_markdown_and_withholds_row_level_data(tmp_path: Path) -> None:
    archive = build_package(tmp_path / "work_sample.zip")
    with zipfile.ZipFile(archive) as package:
        markdown_members = sorted(
            info.filename for info in package.infolist() if info.filename.endswith(".md")
        )
        readme = package.read("README.md").decode("utf-8")
        worked = json.loads(package.read("outputs/historical_worked_case.json"))
        trade_csv = package.read("outputs/classic_trade_ideas.csv")
        trade_ideas = json.loads(package.read("outputs/classic_trade_ideas.json"))
        surface_monitor = json.loads(package.read("outputs/current_surface_monitor.json"))
        trade_validation = json.loads(package.read("outputs/trade_idea_validation.json"))
        manifest = json.loads(package.read("PACKAGE_MANIFEST.json"))

    assert worked["data_boundary"]["row_level_market_data_included"] is False
    assert not set(_keys(worked)).intersection(PROHIBITED_ROW_LEVEL_KEYS)
    assert markdown_members == ["README.md"]
    assert not MARKET_CONTRACT_ROW.search(readme)
    assert "Surface fit" in readme
    assert "Classic trades" in readme
    assert "Feature Importance" in readme
    assert "Trade-idea scoring" in readme
    assert worked["signal_lineage"]["selected_by_daily_ml_forecast"] is False
    assert trade_csv.startswith(b"\xef\xbb\xbf")
    assert b"candidate_id" in trade_csv.splitlines()[0]
    assert trade_ideas["product_role"] == (
        "SURFACE_MONITOR_AND_CLASSIC_TRADE_IDEA_GENERATOR_NOT_ORDER_SYSTEM"
    )
    assert trade_ideas["data_boundary"]["row_level_market_data_included"] is False
    assert surface_monitor["role"] == "CURRENT_SURFACE_DESCRIPTION_NOT_TRADE_SELECTOR"
    assert all(
        measure["used_as_trade_selector"] is False
        for node in surface_monitor["nodes"]
        for measure in node["measures"]
    )
    assert trade_validation["databento_requests"] == 0
    assert trade_validation["local_research_validation_passed"] is True
    assert manifest["license_boundary"] == (
        "allowlisted_receiver_snapshot_with_derived_aggregates_without_"
        "row_level_market_data"
    )


def test_clean_directory_is_allowlisted_manifested_and_replaces_stale_content(
    tmp_path: Path,
) -> None:
    clean = build_clean_directory(tmp_path / "clean")
    markdowns = sorted(
        path.relative_to(clean).as_posix()
        for path in clean.rglob("*")
        if path.is_file() and path.suffix.casefold() == ".md"
    )
    figures = sorted(path.name for path in (clean / "docs" / "figures").glob("*.png"))
    assert markdowns == ["README.md"]
    assert figures == [
        "dashboard_reviewer_path.png",
        "feature_importance_summary.png",
        "trade_idea_ranking.png",
        "volatility_surface_fit.png",
    ]
    assert not (clean / "old").exists()
    assert not list(clean.rglob("*.parquet"))
    for legacy_script in (
        "build_historical_worked_case.py",
        "build_readme_figures.py",
        "run_decision_layer.ps1",
    ):
        assert not (clean / "scripts" / legacy_script).exists()
    manifest = json.loads((clean / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["license_boundary"] == LICENSE_BOUNDARY
    verify_directory_manifest(clean)

    (clean / "stale.md").write_text("stale\n", encoding="utf-8")
    build_clean_directory(clean, replace=True)
    assert not (clean / "stale.md").exists()
    verify_directory_manifest(clean)


def test_clean_directory_manifest_detects_tampering_and_root_target_is_rejected(
    tmp_path: Path,
) -> None:
    clean = build_clean_directory(tmp_path / "clean")
    (clean / "README.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest (byte count|hash) mismatch"):
        verify_directory_manifest(clean)
    with pytest.raises(ValueError, match="source root or its ancestor"):
        build_clean_directory(Path(__file__).resolve().parents[1])


def test_existing_archive_is_verified_without_being_rebuilt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = build_package(tmp_path / "existing.zip")
    before = _sha256(archive)

    def fail_if_called(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("existing --archive path must not be rebuilt")

    monkeypatch.setattr(
        "scripts.verify_work_sample_package.build_package", fail_if_called
    )
    monkeypatch.setattr(
        "scripts.verify_work_sample_package._verify_locked_environment",
        lambda _path: None,
    )
    monkeypatch.setattr(
        "scripts.verify_work_sample_package._run",
        lambda *_args, **_kwargs: None,
    )

    assert verify_package(archive) == archive.resolve()
    assert _sha256(archive) == before


def test_manifest_verification_rejects_modified_member(tmp_path: Path) -> None:
    archive = build_package(tmp_path / "original.zip")
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(
        tampered, "w", compression=zipfile.ZIP_DEFLATED
    ) as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename == "README.md":
                data += b"\nmodified"
            target.writestr(info, data)

    with zipfile.ZipFile(tampered) as package:
        members = _validated_members(package)
        with pytest.raises(ValueError, match="Manifest (byte count|hash) mismatch"):
            _verify_manifest(package, members)
