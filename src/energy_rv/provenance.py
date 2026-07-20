from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from .config import MonitorConfig


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _records(root: Path, paths: Iterable[Path]) -> list[dict[str, object]]:
    records = []
    for path in sorted({Path(value).resolve() for value in paths}):
        if not path.exists() or not path.is_file():
            continue
        records.append(
            {
                "path": path.relative_to(root.resolve()).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


def write_build_manifest(
    root: Path,
    destination: Path,
    *,
    stage: str,
    inputs: Iterable[Path],
    outputs: Iterable[Path],
) -> dict[str, object]:
    payload = {
        "stage": stage,
        "inputs": _records(root, inputs),
        "outputs": _records(root, outputs),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(destination)
    return payload


def verify_build_manifest(root: Path, manifest_path: Path) -> dict[str, object]:
    if not manifest_path.exists():
        return {"passed": False, "missing_manifest": manifest_path.name, "mismatches": []}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    for role in ("inputs", "outputs"):
        for record in payload.get(role, []):
            relative = str(record["path"])
            path = root / relative
            if (
                not path.exists()
                or path.stat().st_size != int(record["bytes"])
                or sha256_file(path) != record["sha256"]
            ):
                mismatches.append(f"{role}:{relative}")
    return {
        "passed": not mismatches,
        "stage": payload.get("stage"),
        "inputs": len(payload.get("inputs", [])),
        "outputs": len(payload.get("outputs", [])),
        "mismatches": mismatches,
    }


def write_surface_manifest(config: MonitorConfig) -> dict[str, object]:
    raw = config.paths.raw
    processed = config.paths.processed
    inputs = [
        *sorted((raw / "universe").glob("*.parquet")),
        *sorted((raw / "statistics" / "options").glob("*.parquet")),
        raw / "rates" / "sofr.csv",
        raw / "dataset_conditions.parquet",
        config.paths.root / "config" / "default.yaml",
    ]
    names = (
        "option_chain",
        "expiry_surfaces",
        "surface_points",
        "constant_maturity",
        "feature_matrix",
        "surface_rejections",
        "excluded_dates",
    )
    return write_build_manifest(
        config.paths.root,
        config.paths.outputs / "surface_build_manifest.json",
        stage="surface",
        inputs=inputs,
        outputs=[processed / f"{name}.parquet" for name in names],
    )


def write_signal_manifest(config: MonitorConfig) -> dict[str, object]:
    processed = config.paths.processed
    return write_build_manifest(
        config.paths.root,
        config.paths.outputs / "signal_build_manifest.json",
        stage="signals",
        inputs=[
            processed / "feature_matrix.parquet",
            config.paths.root / "config" / "default.yaml",
        ],
        outputs=[
            processed / "signals.parquet",
            processed / "feature_events.parquet",
            processed / "markouts.parquet",
            processed / "markout_summary.parquet",
        ],
    )
