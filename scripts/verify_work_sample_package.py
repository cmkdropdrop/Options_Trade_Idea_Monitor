"""Verify the receiver archive from a clean extraction without market-data access."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

sys.dont_write_bytecode = True

try:
    from .package_work_sample import (
        LICENSE_BOUNDARY,
        _validate_public_tree,
        build_package,
        verify_directory_manifest,
    )
except ImportError:  # Direct script execution.
    from package_work_sample import (  # type: ignore[no-redef]
        LICENSE_BOUNDARY,
        _validate_public_tree,
        build_package,
        verify_directory_manifest,
    )


REQUIRED_RECEIVER_FILES = (
    "PACKAGE_MANIFEST.json",
    "requirements-lock.txt",
    "pyproject.toml",
    "dashboard/app.py",
    "outputs/summary.json",
    "outputs/classic_trade_ideas.csv",
    "outputs/classic_trade_ideas.json",
    "outputs/current_surface_monitor.json",
    "outputs/trade_idea_validation.json",
    "outputs/historical_worked_case.json",
    "tests/test_dashboard.py",
)


def _run(command: list[str], *, cwd: Path, environment: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=environment, check=True)


def _verify_locked_environment(lock_path: Path) -> None:
    mismatches = []
    for raw_line in lock_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            raise ValueError(f"Unpinned receiver requirement: {line}")
        distribution, expected = line.split("==", 1)
        actual = importlib.metadata.version(distribution)
        if actual != expected:
            mismatches.append(f"{distribution}: expected {expected}, found {actual}")
    if mismatches:
        raise RuntimeError(
            "Receiver environment does not match requirements-lock.txt: " + "; ".join(mismatches)
        )


def _sha256_member(package: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    digest = hashlib.sha256()
    with package.open(info) as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_members(package: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    total_uncompressed = 0
    for info in package.infolist():
        name = info.filename
        relative = PurePosixPath(name)
        if (
            not name
            or "\\" in name
            or relative.is_absolute()
            or ".." in relative.parts
            or name in members
        ):
            raise ValueError(f"Unsafe or duplicate archive member: {name!r}")
        file_type = (info.external_attr >> 16) & 0o170000
        if file_type == stat.S_IFLNK:
            raise ValueError(f"Archive symlinks are not allowed: {name}")
        if not info.is_dir():
            total_uncompressed += info.file_size
            members[name] = info
    if total_uncompressed > 100 * 1024 * 1024:
        raise ValueError("Receiver archive exceeds the 100 MB uncompressed safety limit")
    return members


def _verify_manifest(
    package: zipfile.ZipFile, members: dict[str, zipfile.ZipInfo]
) -> None:
    manifest_info = members.get("PACKAGE_MANIFEST.json")
    if manifest_info is None:
        raise FileNotFoundError("Receiver archive has no PACKAGE_MANIFEST.json")
    manifest = json.loads(package.read(manifest_info))
    if manifest.get("license_boundary") != LICENSE_BOUNDARY:
        raise ValueError("Receiver archive has an unexpected license boundary")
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

    actual_paths = set(members).difference({"PACKAGE_MANIFEST.json"})
    if set(expected) != actual_paths:
        missing = sorted(actual_paths.difference(expected))
        extra = sorted(set(expected).difference(actual_paths))
        raise ValueError(f"Manifest/archive path mismatch; missing={missing}, extra={extra}")
    for path, row in expected.items():
        info = members[path]
        if row.get("bytes") != info.file_size:
            raise ValueError(f"Manifest byte count mismatch: {path}")
        if row.get("sha256") != _sha256_member(package, info):
            raise ValueError(f"Manifest hash mismatch: {path}")


def _smoke_test_tree(root: Path) -> None:
    missing = [filename for filename in REQUIRED_RECEIVER_FILES if not (root / filename).is_file()]
    if missing:
        raise FileNotFoundError("Receiver snapshot is incomplete: " + ", ".join(missing))
    _verify_locked_environment(root / "requirements-lock.txt")

    environment = os.environ.copy()
    extracted_source = root / "src"
    environment["PYTHONPATH"] = str(extracted_source)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    resolved_package_check = (
        "from pathlib import Path; import energy_rv; "
        f"root=Path({str(extracted_source)!r}).resolve(); "
        "module=Path(energy_rv.__file__).resolve(); "
        "assert root in module.parents, (root, module); print(module)"
    )
    _run(
        [sys.executable, "-c", resolved_package_check],
        cwd=root,
        environment=environment,
    )
    _run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=root,
        environment=environment,
    )
    _run(
        [sys.executable, "-m", "energy_rv", "snapshot"],
        cwd=root,
        environment=environment,
    )


def verify_clean_directory(directory: Path) -> Path:
    root = directory.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Receiver directory does not exist: {root}")
    _validate_public_tree(root)
    verify_directory_manifest(root)
    _smoke_test_tree(root)
    return root


def verify_package(existing_archive: Path | None = None) -> Path | None:
    with tempfile.TemporaryDirectory(prefix="energy_rv_receiver_smoke_") as temporary:
        temporary_root = Path(temporary)
        archive = (
            existing_archive.resolve()
            if existing_archive is not None
            else build_package(temporary_root / "work_sample.zip")
        )
        if not archive.is_file():
            raise FileNotFoundError(f"Receiver archive does not exist: {archive}")

        extracted = temporary_root / "extracted"
        extracted.mkdir()
        with zipfile.ZipFile(archive) as package:
            members = _validated_members(package)
            markdowns = sorted(
                name for name in members if Path(name).suffix.casefold() == ".md"
            )
            if markdowns != ["README.md"]:
                raise ValueError(
                    f"Receiver archive must contain exactly one Markdown: {markdowns}"
                )
            _verify_manifest(package, members)
            package.extractall(extracted)

        _smoke_test_tree(extracted)

        if existing_archive is not None:
            return archive
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--archive",
        type=Path,
        default=None,
        help=(
            "Existing archive to verify read-only. If omitted, a fresh temporary archive is "
            "built and verified."
        ),
    )
    source.add_argument(
        "--directory",
        type=Path,
        default=None,
        help="Existing clean receiver directory to verify in place.",
    )
    args = parser.parse_args()
    if args.directory is not None:
        directory = verify_clean_directory(args.directory)
        print(f"verified clean receiver directory: {directory}")
        return
    archive = verify_package(args.archive)
    if archive is not None:
        print(f"verified receiver archive: {archive}")
    else:
        print("verified receiver archive from a clean temporary extraction")


if __name__ == "__main__":
    main()
