"""Atomic local persistence for classical trade-idea research artifacts.

The Parquet files produced here are local research artifacts and may contain
row-level licensed observations.  They are not receiver artifacts.  The companion
JSON is deliberately different: it contains only aggregate counts, file hashes and
validation states, and is safe to inspect without the local Parquets.

This module does not calculate labels, fit models, refresh data or publish reports.
It accepts completed DataFrames and persists exactly those inputs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np
import pandas as pd

from .trade_labels import SUPPORTED_FAMILIES

LOCAL_RESEARCH_ARTIFACT_FILENAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "labels": "trade_idea_labels.parquet",
        "oos_predictions": "trade_idea_oos_predictions.parquet",
        "metrics_evidence": "trade_idea_metrics_evidence.parquet",
        "coefficients": "trade_idea_coefficients.parquet",
        "interactions": "trade_idea_interactions.parquet",
        "current_candidate_research_rows": (
            "trade_idea_current_candidate_research_rows.parquet"
        ),
    }
)
VALIDATION_FILENAME: Final = "trade_idea_research_validation.json"

_REQUIRED_COLUMNS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "labels": frozenset(
            {
                "label_id",
                "trade_family",
                "horizon_sessions",
                "signal_date",
                "entry_date",
                "exit_date",
                "executable",
                "gross_repricing_per_gross_vega",
            }
        ),
        "oos_predictions": frozenset(
            {
                "label_id",
                "trade_family",
                "horizon_sessions",
                "signal_date",
                "entry_date",
                "exit_date",
                "max_train_exit_date",
                "test_start",
                "actual_gross_repricing_per_gross_vega",
                "full_prediction",
                "surface_only_prediction",
            }
        ),
        "metrics_evidence": frozenset(
            {"trade_family", "horizon_sessions", "model_evidence_gate"}
        ),
        "coefficients": frozenset(
            {
                "trade_family",
                "horizon_sessions",
                "model",
                "feature",
                "standardized_coefficient",
                "is_final_fit",
            }
        ),
        "interactions": frozenset(
            {
                "trade_family",
                "horizon_sessions",
                "interaction_id",
                "evidence_status",
            }
        ),
        "current_candidate_research_rows": frozenset(
            {"trade_family", "horizon_sessions"}
        ),
    }
)

_MANDATORY_NON_EMPTY = frozenset(
    {"labels", "oos_predictions", "metrics_evidence", "coefficients"}
)
_SOURCE_PROVENANCE_COLUMNS = frozenset(
    {
        "artifact_role",
        "file_name",
        "sha256",
        "size_bytes",
        "row_count",
        "column_count",
        "local_only",
        "network_requests",
    }
)
_ROW_LEVEL_JSON_KEYS = frozenset(
    {
        "analysis_date",
        "signal_date",
        "entry_date",
        "exit_date",
        "label_id",
        "raw_symbol",
        "symbol",
        "instrument_id",
        "underlying",
        "strike",
        "strike_price",
        "bid",
        "ask",
        "mid",
        "price",
        "prediction",
        "actual",
        "feature",
        "coefficient",
        "resolved_path",
        "path",
        "columns_json",
    }
)
_ABSOLUTE_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|/|\\\\)")
_SAFE_ROLE = re.compile(r"^[a-z][a-z0-9_]*$")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


class TradeIdeaPublicationError(ValueError):
    """Raised before persistence when a research artifact violates its contract."""


@dataclass(frozen=True, slots=True)
class TradeIdeaPublicationResult:
    """Paths and receiver-safe validation payload for one completed write."""

    parquet_paths: Mapping[str, Path]
    validation_path: Path
    validation_payload: dict[str, object]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_frame(role: str, frame: object) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{role} must be a pandas DataFrame")
    missing = sorted(_REQUIRED_COLUMNS[role] - set(frame.columns))
    if frame.empty and role not in _MANDATORY_NON_EMPTY:
        # "No supported interaction" and "no current candidate" are valid
        # research results.  Retain any caller-supplied columns and add the
        # minimal stable schema needed by downstream readers.
        return frame.reindex(columns=[*frame.columns, *missing])
    if missing:
        raise TradeIdeaPublicationError(f"{role} is missing required columns: {missing}")
    if role in _MANDATORY_NON_EMPTY and frame.empty:
        raise TradeIdeaPublicationError(f"{role} must contain at least one research row")
    return frame


def _normalise_specifications(frame: pd.DataFrame, role: str) -> set[tuple[str, int]]:
    if frame.empty:
        return set()
    families = frame["trade_family"].astype(str)
    unknown = sorted(set(families) - set(SUPPORTED_FAMILIES))
    if unknown:
        raise TradeIdeaPublicationError(f"{role} contains unsupported trade families: {unknown}")
    horizons = pd.to_numeric(frame["horizon_sessions"], errors="coerce")
    if horizons.isna().any() or not np.equal(horizons, np.floor(horizons)).all():
        raise TradeIdeaPublicationError(f"{role} contains invalid horizon_sessions")
    integer_horizons = horizons.astype(int)
    if integer_horizons.le(0).any():
        raise TradeIdeaPublicationError(f"{role} contains non-positive horizon_sessions")
    return set(zip(families, integer_horizons, strict=True))


def _parsed_dates(frame: pd.DataFrame, columns: tuple[str, ...], role: str) -> dict[str, pd.Series]:
    parsed: dict[str, pd.Series] = {}
    for column in columns:
        values = pd.to_datetime(frame[column], errors="coerce", utc=True)
        if values.isna().any():
            raise TradeIdeaPublicationError(f"{role}.{column} contains invalid timestamps")
        parsed[column] = values
    return parsed


def _validate_label_chronology(labels: pd.DataFrame) -> None:
    if labels["label_id"].astype(str).duplicated().any():
        raise TradeIdeaPublicationError("labels contains duplicated label_id values")
    executable = labels[labels["executable"].eq(True)]  # noqa: E712
    if executable.empty:
        raise TradeIdeaPublicationError("labels contains no executable delayed-entry rows")
    dates = _parsed_dates(
        executable,
        ("signal_date", "entry_date", "exit_date"),
        "labels",
    )
    chronology = dates["entry_date"].gt(dates["signal_date"]) & dates["exit_date"].gt(
        dates["entry_date"]
    )
    if not chronology.all():
        raise TradeIdeaPublicationError(
            "labels violates delayed-entry chronology: signal < entry < exit is required"
        )
    target = pd.to_numeric(
        executable["gross_repricing_per_gross_vega"], errors="coerce"
    )
    if not np.isfinite(target).all():
        raise TradeIdeaPublicationError(
            "executable labels contains non-finite gross repricing targets"
        )


def _validate_oos_predictions(predictions: pd.DataFrame) -> None:
    if predictions["label_id"].astype(str).duplicated().any():
        raise TradeIdeaPublicationError("oos_predictions contains duplicated label_id values")
    dates = _parsed_dates(
        predictions,
        (
            "signal_date",
            "entry_date",
            "exit_date",
            "max_train_exit_date",
            "test_start",
        ),
        "oos_predictions",
    )
    if not (
        dates["entry_date"].gt(dates["signal_date"])
        & dates["exit_date"].gt(dates["entry_date"])
    ).all():
        raise TradeIdeaPublicationError(
            "oos_predictions violates delayed-entry chronology"
        )
    if not dates["max_train_exit_date"].lt(dates["test_start"]).all():
        raise TradeIdeaPublicationError(
            "oos_predictions violates the purged OOS boundary: "
            "max_train_exit_date must be before test_start"
        )
    for column in (
        "actual_gross_repricing_per_gross_vega",
        "full_prediction",
        "surface_only_prediction",
    ):
        values = pd.to_numeric(predictions[column], errors="coerce")
        if not np.isfinite(values).all():
            raise TradeIdeaPublicationError(f"oos_predictions.{column} is non-finite")


def _sanitize_source_provenance(source_provenance: pd.DataFrame) -> list[dict[str, object]]:
    if not isinstance(source_provenance, pd.DataFrame):
        raise TypeError("source_provenance must be a pandas DataFrame")
    missing = sorted(_SOURCE_PROVENANCE_COLUMNS - set(source_provenance.columns))
    if missing:
        raise TradeIdeaPublicationError(
            f"source_provenance is missing required columns: {missing}"
        )
    if source_provenance.empty:
        raise TradeIdeaPublicationError("source_provenance must contain at least one source")

    records: list[dict[str, object]] = []
    seen_roles: set[str] = set()
    for row in source_provenance.to_dict("records"):
        role = str(row["artifact_role"])
        file_name = str(row["file_name"])
        checksum = str(row["sha256"])
        if not _SAFE_ROLE.fullmatch(role):
            raise TradeIdeaPublicationError(f"source_provenance has unsafe artifact_role {role!r}")
        if role in seen_roles:
            raise TradeIdeaPublicationError(f"source_provenance duplicates artifact_role {role!r}")
        seen_roles.add(role)
        if Path(file_name).name != file_name or _ABSOLUTE_PATH.match(file_name):
            raise TradeIdeaPublicationError(
                f"source_provenance file_name must be a basename, got {file_name!r}"
            )
        if not _SHA256.fullmatch(checksum):
            raise TradeIdeaPublicationError(
                f"source_provenance has invalid sha256 for {role}"
            )
        if row["local_only"] is not True and not isinstance(row["local_only"], np.bool_):
            raise TradeIdeaPublicationError(f"source_provenance {role} is not marked local_only")
        if not bool(row["local_only"]):
            raise TradeIdeaPublicationError(f"source_provenance {role} is not marked local_only")
        try:
            network_requests = int(row["network_requests"])
            size_bytes = int(row["size_bytes"])
            row_count = int(row["row_count"])
            column_count = int(row["column_count"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise TradeIdeaPublicationError(
                f"source_provenance contains invalid aggregate counts for {role}"
            ) from exc
        if network_requests != 0:
            raise TradeIdeaPublicationError(
                f"source_provenance {role} records network_requests={network_requests}"
            )
        if min(size_bytes, row_count, column_count) < 0:
            raise TradeIdeaPublicationError(
                f"source_provenance contains negative aggregate counts for {role}"
            )
        records.append(
            {
                "artifact_role": role,
                "file_name": file_name,
                "sha256": checksum.lower(),
                "size_bytes": size_bytes,
                "row_count": row_count,
                "column_count": column_count,
                "local_only": True,
                "network_requests": 0,
            }
        )
    return sorted(records, key=lambda record: str(record["artifact_role"]))


def _validate_specification_coverage(frames: Mapping[str, pd.DataFrame]) -> dict[str, set[tuple[str, int]]]:
    specifications = {
        role: _normalise_specifications(frame, role) for role, frame in frames.items()
    }
    label_specs = specifications["labels"]
    for role in (
        "oos_predictions",
        "metrics_evidence",
        "coefficients",
        "interactions",
        "current_candidate_research_rows",
    ):
        outside = sorted(specifications[role] - label_specs)
        if outside:
            raise TradeIdeaPublicationError(
                f"{role} contains family/horizon specifications absent from labels: {outside}"
            )
    prediction_specs = specifications["oos_predictions"]
    for role in ("metrics_evidence", "coefficients"):
        missing = sorted(prediction_specs - specifications[role])
        if missing:
            raise TradeIdeaPublicationError(
                f"{role} does not cover all OOS prediction specifications: {missing}"
            )
    return specifications


def _aggregate_coverage(
    frames: Mapping[str, pd.DataFrame],
    specifications: Mapping[str, set[tuple[str, int]]],
) -> dict[str, object]:
    all_specs = specifications["labels"]
    return {
        "trade_families": sorted({family for family, _ in all_specs}),
        "horizons_sessions": sorted({horizon for _, horizon in all_specs}),
        "label_specifications": len(all_specs),
        "executable_label_rows": int(frames["labels"]["executable"].eq(True).sum()),  # noqa: E712
        "oos_prediction_specifications": len(specifications["oos_predictions"]),
        "metrics_evidence_specifications": len(specifications["metrics_evidence"]),
        "interaction_specifications": len(specifications["interactions"]),
        "current_candidate_research_rows": int(
            len(frames["current_candidate_research_rows"])
        ),
    }


def _iter_json(value: object):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key), item
            yield from _iter_json(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_json(item)


def _assert_license_safe_json(payload: dict[str, object]) -> None:
    for key, value in _iter_json(payload):
        if key in _ROW_LEVEL_JSON_KEYS:
            raise TradeIdeaPublicationError(
                f"license-safe validation JSON contains prohibited row-level key {key!r}"
            )
        if isinstance(value, str) and _ABSOLUTE_PATH.match(value):
            raise TradeIdeaPublicationError(
                "license-safe validation JSON contains an absolute filesystem path"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise TradeIdeaPublicationError(
                "license-safe validation JSON contains a non-finite number"
            )


def _temporary_path(destination: Path) -> Path:
    return destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")


def _stage_parquet(frame: pd.DataFrame, destination: Path) -> Path:
    temporary = _temporary_path(destination)
    frame.to_parquet(temporary, index=False, compression="zstd")
    return temporary


def write_trade_idea_research_artifacts(
    output_directory: str | Path,
    *,
    labels: pd.DataFrame,
    oos_predictions: pd.DataFrame,
    metrics_evidence: pd.DataFrame,
    coefficients: pd.DataFrame,
    interactions: pd.DataFrame,
    current_candidate_research_rows: pd.DataFrame,
    source_provenance: pd.DataFrame,
) -> TradeIdeaPublicationResult:
    """Validate and atomically persist completed local research DataFrames.

    Each Parquet is first written to a same-directory temporary file.  All six
    serializations and the receiver-safe JSON are staged before final replacement;
    the JSON is replaced last, so it never advertises a partially staged build.
    """

    supplied = {
        "labels": labels,
        "oos_predictions": oos_predictions,
        "metrics_evidence": metrics_evidence,
        "coefficients": coefficients,
        "interactions": interactions,
        "current_candidate_research_rows": current_candidate_research_rows,
    }
    frames = {role: _require_frame(role, frame) for role, frame in supplied.items()}
    source_records = _sanitize_source_provenance(source_provenance)
    _validate_label_chronology(frames["labels"])
    _validate_oos_predictions(frames["oos_predictions"])
    specifications = _validate_specification_coverage(frames)

    output = Path(output_directory).expanduser().resolve()
    destinations = {
        role: output / file_name
        for role, file_name in LOCAL_RESEARCH_ARTIFACT_FILENAMES.items()
    }
    validation_path = output / VALIDATION_FILENAME
    output.mkdir(parents=True, exist_ok=True)

    staged: dict[str, Path] = {}
    json_temporary: Path | None = None
    try:
        for role, frame in frames.items():
            staged[role] = _stage_parquet(frame, destinations[role])

        output_records = []
        for role in LOCAL_RESEARCH_ARTIFACT_FILENAMES:
            path = staged[role]
            output_records.append(
                {
                    "artifact_role": role,
                    "file_name": destinations[role].name,
                    "sha256": _sha256_file(path),
                    "size_bytes": int(path.stat().st_size),
                    "row_count": int(len(frames[role])),
                    "column_count": int(len(frames[role].columns)),
                    "empty": bool(frames[role].empty),
                    "local_parquet_redistributable": False,
                }
            )

        payload: dict[str, object] = {
            "schema_version": 1,
            "artifact_type": "TRADE_IDEA_RESEARCH_PROVENANCE_AND_VALIDATION",
            "data_boundary": {
                "json_is_license_safe_aggregate": True,
                "row_level_research_data_in_json": False,
                "licensed_market_rows_in_json": False,
                "absolute_paths_included": False,
                "local_parquets_may_contain_row_level_licensed_research_data": True,
                "local_parquets_redistributable": False,
            },
            "source_provenance": {
                "source_artifact_count": len(source_records),
                "artifacts": source_records,
            },
            "local_outputs": output_records,
            "aggregate_coverage": _aggregate_coverage(frames, specifications),
            "validation": {
                "passed": True,
                "checks": [
                    {"check": "required_schemas", "passed": True},
                    {"check": "local_only_source_provenance", "passed": True},
                    {"check": "delayed_entry_label_chronology", "passed": True},
                    {"check": "purged_oos_prediction_boundary", "passed": True},
                    {"check": "family_horizon_coverage", "passed": True},
                    {"check": "six_atomic_local_parquets_staged", "passed": True},
                    {"check": "license_safe_aggregate_json", "passed": True},
                ],
            },
        }
        _assert_license_safe_json(payload)
        json_record = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        json_temporary = _temporary_path(validation_path)
        json_temporary.write_text(json_record, encoding="utf-8")

        for role in LOCAL_RESEARCH_ARTIFACT_FILENAMES:
            staged[role].replace(destinations[role])
        json_temporary.replace(validation_path)
    except Exception:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)
        if json_temporary is not None:
            json_temporary.unlink(missing_ok=True)
        raise

    return TradeIdeaPublicationResult(
        parquet_paths=MappingProxyType(destinations),
        validation_path=validation_path,
        validation_payload=payload,
    )
