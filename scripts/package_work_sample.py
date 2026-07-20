"""Build a license-safe receiver folder or work-sample archive.

Both outputs are deliberately allowlisted. Licensed row-level market data and local
research artifacts are never discovered dynamically and therefore cannot ride along by
accident.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SNAPSHOT_UNAVAILABLE = "NOT_AVAILABLE_IN_PUBLIC_SNAPSHOT"
INCLUDE_DIRS = (
    "src/energy_rv",
    "config",
    "dashboard",
    "docs",
    "tests",
    ".github",
)
INCLUDE_FILES = (
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "requirements-lock.txt",
    "Dockerfile",
    ".dockerignore",
    ".gitignore",
    "scripts/build_feature_importance_figure.py",
    "scripts/build_trade_idea_ranking_figure.py",
    "scripts/package_work_sample.py",
    "scripts/package_work_sample.ps1",
    "scripts/run_demo.ps1",
    "scripts/verify_work_sample_package.py",
    "data/raw/.gitkeep",
    "data/processed/.gitkeep",
    "outputs/.gitkeep",
    "outputs/summary.json",
    "outputs/candidate_feasibility_summary.json",
    "outputs/validation.json",
    "outputs/forecast_validation.json",
    "outputs/ml_decision_summary.json",
    "outputs/ml_forecast_summary.json",
    "outputs/economic_benchmark_audit.json",
    "outputs/trade_cards.json",
    "outputs/surface_build_manifest.json",
    "outputs/signal_build_manifest.json",
    "outputs/classic_trade_ideas.csv",
    "outputs/classic_trade_ideas.json",
    "outputs/current_surface_monitor.json",
    "outputs/trade_idea_validation.json",
    "outputs/historical_worked_case.json",
)
OPTIONAL_INCLUDE_FILES = (
    "outputs/coverage_sensitivity_audit.json",
)
PUBLIC_JSONS = (
    "outputs/summary.json",
    "outputs/candidate_feasibility_summary.json",
    "outputs/validation.json",
    "outputs/forecast_validation.json",
    "outputs/ml_decision_summary.json",
    "outputs/ml_forecast_summary.json",
    "outputs/economic_benchmark_audit.json",
    "outputs/trade_cards.json",
    "outputs/surface_build_manifest.json",
    "outputs/signal_build_manifest.json",
    "outputs/historical_worked_case.json",
    "outputs/classic_trade_ideas.json",
    "outputs/current_surface_monitor.json",
    "outputs/trade_idea_validation.json",
)
EXCLUDED_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".venv",
    "clean",
    "old",
}
PROHIBITED_DATA_SUFFIXES = {".parquet", ".db", ".sqlite", ".feather", ".arrow"}
ABSOLUTE_LOCAL_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|/(?:Users|home|var|tmp)/)")
MARKET_CONTRACT_ROW = re.compile(r"\b(?:LO|ON)[FGHJKMNQUVXZ]\d\s+[CP]\d+\b")
INTRADAY_MARKET_TIMESTAMP = re.compile(r"T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?")
LICENSE_BOUNDARY = (
    "allowlisted_receiver_snapshot_with_derived_aggregates_without_"
    "row_level_market_data"
)
PROHIBITED_ROW_LEVEL_KEYS = {
    "instrument_id",
    "raw_symbol",
    "strike_price",
    "bid",
    "ask",
    "mid",
    "quote_touch_price",
    "displayed_touch_size",
    "quote_snapshot_time",
    "underlying_bid",
    "underlying_ask",
    "underlying_mid",
    "underlying_bid_size",
    "underlying_ask_size",
    "underlying_quote_snapshot_time",
    "signal_available_at",
    "quote_window_start",
    "quote_window_end",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _keys(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def _is_excluded(relative: Path) -> bool:
    return bool(EXCLUDED_PARTS.intersection(relative.parts)) or any(
        part.endswith(".egg-info") for part in relative.parts
    )


def _copy_file(source_root: Path, staging: Path, relative: Path) -> None:
    source = source_root / relative
    if not source.is_file():
        raise FileNotFoundError(f"Required package file is missing: {relative.as_posix()}")
    if source.is_symlink():
        raise ValueError(f"Symlinks are not allowed in the public archive: {relative.as_posix()}")
    target = staging / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _copy_allowlist(source_root: Path, staging: Path) -> None:
    for directory in INCLUDE_DIRS:
        source_dir = source_root / directory
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Required package directory is missing: {directory}")
        for source in sorted(source_dir.rglob("*")):
            if not source.is_file():
                continue
            relative = source.relative_to(source_root)
            if _is_excluded(relative):
                continue
            _copy_file(source_root, staging, relative)
    for filename in INCLUDE_FILES:
        _copy_file(source_root, staging, Path(filename))
    for filename in OPTIONAL_INCLUDE_FILES:
        if (source_root / filename).is_file():
            _copy_file(source_root, staging, Path(filename))


def _sanitize_receiver_references(staging: Path) -> None:
    """Make optional generated-report references truthful in the receiver copy."""
    summary_path = staging / "outputs" / "ml_forecast_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in ("report", "interactive_report"):
        value = payload.get(key)
        if isinstance(value, str) and not (staging / value).is_file():
            payload[key] = PUBLIC_SNAPSHOT_UNAVAILABLE
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _validate_public_tree(staging: Path) -> None:
    files = [path for path in staging.rglob("*") if path.is_file()]
    if not files:
        raise ValueError("The public archive staging tree is empty")
    markdowns = sorted(
        path.relative_to(staging).as_posix()
        for path in files
        if path.suffix.casefold() == ".md"
    )
    if markdowns != ["README.md"]:
        raise ValueError(
            f"Receiver snapshot must contain exactly one Markdown: {markdowns}"
        )
    for path in files:
        relative = path.relative_to(staging)
        if _is_excluded(relative):
            raise ValueError(f"Excluded path reached public archive: {relative.as_posix()}")
        if path.suffix.casefold() in PROHIBITED_DATA_SUFFIXES:
            raise ValueError(f"Row-level data reached public archive: {relative.as_posix()}")
        if relative.parts[:2] in {("data", "raw"), ("data", "processed")} and path.name != (
            ".gitkeep"
        ):
            raise ValueError(f"Non-placeholder data file reached archive: {relative.as_posix()}")

    for filename in PUBLIC_JSONS:
        if not (staging / filename).is_file():
            raise FileNotFoundError(f"Required public JSON is missing: {filename}")
    for path in sorted((staging / "outputs").glob("*.json")):
        filename = path.relative_to(staging).as_posix()
        payload = json.loads(path.read_text(encoding="utf-8"))
        exposed = [value for value in _strings(payload) if ABSOLUTE_LOCAL_PATH.match(value)]
        if exposed:
            raise ValueError(f"{filename} exposes absolute local paths: {exposed}")
        prohibited_keys = sorted(set(_keys(payload)).intersection(PROHIBITED_ROW_LEVEL_KEYS))
        if prohibited_keys:
            raise ValueError(
                f"{filename} exposes row-level market fields: {prohibited_keys}"
            )

    for path in sorted((staging / "outputs").glob("*")):
        if path.suffix.casefold() not in {".csv", ".json", ".md"}:
            continue
        text = path.read_text(encoding="utf-8-sig")
        if MARKET_CONTRACT_ROW.search(text):
            raise ValueError(
                f"{path.relative_to(staging).as_posix()} exposes a listed contract row"
            )
        if INTRADAY_MARKET_TIMESTAMP.search(text):
            raise ValueError(
                f"{path.relative_to(staging).as_posix()} exposes an intraday market timestamp"
            )

    worked = json.loads(
        (staging / "outputs" / "historical_worked_case.json").read_text(encoding="utf-8")
    )
    boundary = worked.get("data_boundary")
    if (
        not isinstance(boundary, dict)
        or boundary.get("row_level_market_data_included") is not False
    ):
        raise ValueError("Worked-case receiver artifact lacks the row-level data boundary")

    trade_ideas = json.loads(
        (staging / "outputs" / "classic_trade_ideas.json").read_text(encoding="utf-8")
    )
    trade_boundary = trade_ideas.get("data_boundary")
    if (
        not isinstance(trade_boundary, dict)
        or trade_boundary.get("row_level_market_data_included") is not False
        or trade_boundary.get("contract_identifiers_included") is not False
    ):
        raise ValueError("Classic-trade receiver artifact lacks the row-level data boundary")

    surface_monitor = json.loads(
        (staging / "outputs" / "current_surface_monitor.json").read_text(encoding="utf-8")
    )
    if surface_monitor.get("role") != "CURRENT_SURFACE_DESCRIPTION_NOT_TRADE_SELECTOR":
        raise ValueError("Current-surface receiver artifact does not preserve its context-only role")

    trade_validation = json.loads(
        (staging / "outputs" / "trade_idea_validation.json").read_text(encoding="utf-8")
    )
    if (
        trade_validation.get("databento_requests") != 0
        or trade_validation.get("local_research_validation_passed") is not True
    ):
        raise ValueError("Trade-idea receiver validation does not preserve the local-only boundary")

    if not (staging / "requirements-lock.txt").is_file():
        raise ValueError("requirements-lock.txt is required in the receiver archive")


def _write_package_manifest(staging: Path) -> None:
    rows = []
    for path in sorted(value for value in staging.rglob("*") if value.is_file()):
        relative = path.relative_to(staging).as_posix()
        rows.append({"path": relative, "bytes": path.stat().st_size, "sha256": _sha256(path)})
    manifest = {
        "format_version": 1,
        "license_boundary": LICENSE_BOUNDARY,
        "files": rows,
    }
    (staging / "PACKAGE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def verify_directory_manifest(root: Path) -> None:
    """Verify the exact file set, sizes and hashes of a materialized receiver tree."""

    root = root.resolve()
    manifest_path = root / "PACKAGE_MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Receiver directory has no PACKAGE_MANIFEST.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("license_boundary") != LICENSE_BOUNDARY:
        raise ValueError("Receiver directory has an unexpected license boundary")
    rows = manifest.get("files")
    if not isinstance(rows, list):
        raise ValueError("PACKAGE_MANIFEST.json has no file list")
    expected: dict[str, dict[str, object]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise ValueError("PACKAGE_MANIFEST.json contains an invalid file row")
        path = str(row["path"])
        if path in expected:
            raise ValueError(f"Duplicate manifest path: {path}")
        expected[path] = row

    actual = {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if set(expected) != set(actual):
        missing = sorted(set(actual).difference(expected))
        extra = sorted(set(expected).difference(actual))
        raise ValueError(
            f"Manifest/directory path mismatch; missing={missing}, extra={extra}"
        )
    for relative, row in expected.items():
        path = actual[relative]
        if row.get("bytes") != path.stat().st_size:
            raise ValueError(f"Manifest byte count mismatch: {relative}")
        if row.get("sha256") != _sha256(path):
            raise ValueError(f"Manifest hash mismatch: {relative}")


def _build_public_tree(source_root: Path, staging: Path) -> None:
    _copy_allowlist(source_root, staging)
    _sanitize_receiver_references(staging)
    _validate_public_tree(staging)
    _write_package_manifest(staging)
    verify_directory_manifest(staging)


def _write_zip(staging: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(
        destination, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in sorted(value for value in staging.rglob("*") if value.is_file()):
            archive.write(path, path.relative_to(staging).as_posix())


def build_package(destination: Path, *, source_root: Path = ROOT) -> Path:
    source_root = source_root.resolve()
    destination = destination.resolve()
    with tempfile.TemporaryDirectory(prefix="energy_rv_public_package_") as temporary:
        staging = Path(temporary) / "work_sample"
        staging.mkdir()
        _build_public_tree(source_root, staging)
        _write_zip(staging, destination)
    return destination


def _validate_replaceable_clean_directory(destination: Path) -> None:
    if destination.is_symlink() or not destination.is_dir():
        raise ValueError("Existing clean destination must be a real directory")
    manifest_path = destination / "PACKAGE_MANIFEST.json"
    if not manifest_path.is_file():
        raise ValueError(
            "Refusing to replace a directory without a receiver PACKAGE_MANIFEST.json"
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("license_boundary") != LICENSE_BOUNDARY:
        raise ValueError("Refusing to replace a directory with an unknown license boundary")


def build_clean_directory(
    destination: Path,
    *,
    source_root: Path = ROOT,
    replace: bool = False,
) -> Path:
    """Materialize the validated receiver snapshot as a normal directory."""

    source_root = source_root.resolve()
    raw_destination = destination.expanduser().absolute()
    if raw_destination.is_symlink():
        raise ValueError("Clean destination must not be a symlink")
    destination = raw_destination.resolve()
    if destination == source_root or destination in source_root.parents:
        raise ValueError("Clean destination must not be the source root or its ancestor")
    if destination.exists():
        if not replace:
            raise FileExistsError(f"Clean destination already exists: {destination}")
        _validate_replaceable_clean_directory(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="energy_rv_clean_build_") as temporary:
        staging = Path(temporary) / "clean"
        staging.mkdir()
        _build_public_tree(source_root, staging)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(staging, destination)
    verify_directory_manifest(destination)
    _validate_public_tree(destination)
    return destination


def _default_destination() -> Path:
    name = "energy_options_rv_monitor_work_sample_" + datetime.now().strftime("%Y%m%d")
    return ROOT.parent / f"{name}.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--destination", type=Path, default=None)
    output.add_argument(
        "--clean-directory",
        type=Path,
        default=None,
        help="Build a normal receiver directory instead of a ZIP archive.",
    )
    parser.add_argument(
        "--replace-clean",
        action="store_true",
        help="Replace only a previously manifested receiver directory.",
    )
    args = parser.parse_args()
    if args.clean_directory is not None:
        destination = build_clean_directory(
            args.clean_directory,
            replace=bool(args.replace_clean),
        )
        print(f"clean receiver directory: {destination}")
        return
    if args.replace_clean:
        parser.error("--replace-clean requires --clean-directory")
    destination = build_package(args.destination or _default_destination())
    size_mb = destination.stat().st_size / (1024 * 1024)
    print(f"packaged: {destination} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
