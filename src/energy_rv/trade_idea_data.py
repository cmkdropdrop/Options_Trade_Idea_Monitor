"""Local data assembly for feature-led classical option-trade research.

The module has a deliberately narrow boundary:

* read four already-produced artifacts from the sibling signal lab;
* record their file hashes and provenance in memory;
* normalise the feature manifest into surface, control and non-surface groups;
* build fixed-contract, delayed-entry labels through :mod:`energy_rv.trade_labels`;
* join signal-date features to one requested trade family and horizon.

There is no network client, refresh path, model fitting or public-output writer here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from . import trade_labels

FeatureSet = Literal["surface_control", "non_surface_control", "all"]
NormalizedFeatureGroup = Literal["surface", "control", "non_surface"]

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIGNAL_LAB_PROCESSED: Final = (
    _PROJECT_ROOT.parent / "energy_options_signal_lab" / "data" / "processed"
)

LOCAL_ARTIFACT_FILENAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "feature_panel": "skew_ml_feature_panel.parquet",
        "feature_manifest": "skew_ml_feature_manifest.parquet",
        "option_snapshots": "option_snapshots.parquet",
        "futures_context": "futures_context.parquet",
    }
)

_PANEL_KEYS = ("analysis_date", "asset", "tenor_dte")
_FEATURE_MANIFEST_COLUMNS = {
    "feature",
    "feature_group",
    "loco_group",
    "selected",
    "missing_fraction",
    "dtype",
}
_OPTION_SNAPSHOT_COLUMNS = {
    "analysis_date",
    "raw_symbol",
    "asset",
    "instrument_class",
    "strike_price",
    "expiration",
    "dte",
    "futures_price",
    "underlying",
    "unit_of_measure_qty",
    "bid",
    "ask",
    "mid",
    "delta",
    "vega",
}
_FUTURES_CONTEXT_COLUMNS = {"analysis_date", "raw_symbol", "bid", "ask", "mid"}
_LABEL_COLUMNS = {
    "label_id",
    "trade_family",
    "asset",
    "tenor_dte",
    "horizon_sessions",
    "signal_date",
    "entry_date",
    "exit_date",
    "executable",
    "gross_repricing_per_gross_vega",
}

_NORMALIZED_GROUP_BY_LOCO: Final[Mapping[str, NormalizedFeatureGroup]] = MappingProxyType(
    {
        "option_surface": "surface",
        "calendar": "control",
        "carry_exposure": "control",
        "contract_context": "control",
        "liquidity_quality": "control",
        "cross_market": "non_surface",
        "underlying_realized": "non_surface",
    }
)
_FEATURE_SET_GROUPS: Final[Mapping[str, tuple[NormalizedFeatureGroup, ...]]] = (
    MappingProxyType(
        {
            "surface_control": ("surface", "control"),
            "non_surface_control": ("non_surface", "control"),
            "all": ("surface", "control", "non_surface"),
        }
    )
)


class LocalTradeIdeaDataError(ValueError):
    """Raised when a local artifact cannot satisfy the model-data contract."""


@dataclass(frozen=True, slots=True)
class TradeIdeaArtifactPaths:
    """Resolved locations of the four permitted local source artifacts."""

    feature_panel: Path
    feature_manifest: Path
    option_snapshots: Path
    futures_context: Path

    @classmethod
    def from_processed_root(cls, processed_root: str | Path) -> TradeIdeaArtifactPaths:
        root = Path(processed_root).expanduser().resolve()
        return cls(
            **{
                role: root / filename
                for role, filename in LOCAL_ARTIFACT_FILENAMES.items()
            }
        )

    def as_mapping(self) -> Mapping[str, Path]:
        return MappingProxyType(
            {
                "feature_panel": self.feature_panel,
                "feature_manifest": self.feature_manifest,
                "option_snapshots": self.option_snapshots,
                "futures_context": self.futures_context,
            }
        )


@dataclass(frozen=True, slots=True)
class LoadedTradeIdeaArtifacts:
    """In-memory local inputs plus a hash manifest of exactly what was read."""

    paths: TradeIdeaArtifactPaths
    feature_panel: pd.DataFrame
    feature_manifest: pd.DataFrame
    option_snapshots: pd.DataFrame
    futures_context: pd.DataFrame
    provenance_manifest: pd.DataFrame


@dataclass(frozen=True, slots=True)
class NormalizedFeatureSelection:
    """Selected manifest rows with stable research-vs-control group semantics."""

    manifest: pd.DataFrame
    surface_features: tuple[str, ...]
    control_features: tuple[str, ...]
    non_surface_features: tuple[str, ...]

    def columns_for(self, feature_set: FeatureSet) -> tuple[str, ...]:
        groups = _feature_set_groups(feature_set)
        selected = self.manifest[self.manifest["normalized_group"].isin(groups)]
        return tuple(selected["feature"].astype(str))


@dataclass(frozen=True, slots=True)
class TradeIdeaModelDataset:
    """One executable family-by-horizon modelling table and its provenance."""

    family: str
    horizon_sessions: int
    feature_set: FeatureSet
    feature_columns: tuple[str, ...]
    frame: pd.DataFrame
    feature_manifest: pd.DataFrame
    provenance_manifest: pd.DataFrame
    generated_label_rows: int
    executable_label_rows: int


@dataclass(frozen=True, slots=True)
class TradeIdeaDataBundle:
    """All requested family/horizon tables built from one local label pass."""

    datasets: Mapping[tuple[str, int], TradeIdeaModelDataset]
    labels: pd.DataFrame
    feature_panel: pd.DataFrame
    current_option_snapshots: pd.DataFrame
    feature_selection: NormalizedFeatureSelection
    provenance_manifest: pd.DataFrame


def _require_columns(frame: pd.DataFrame, required: set[str], source_name: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise LocalTradeIdeaDataError(
            f"Local {source_name} is missing required columns: {missing}"
        )


def _require_non_empty(frame: pd.DataFrame, source_name: str) -> None:
    if frame.empty:
        raise LocalTradeIdeaDataError(f"Local {source_name} contains no rows")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _feature_set_groups(feature_set: str) -> tuple[NormalizedFeatureGroup, ...]:
    try:
        return _FEATURE_SET_GROUPS[feature_set]
    except KeyError as exc:
        choices = ", ".join(_FEATURE_SET_GROUPS)
        raise LocalTradeIdeaDataError(
            f"Unknown feature_set {feature_set!r}; choose from {choices}"
        ) from exc


def _coerce_selected(values: pd.Series) -> pd.Series:
    def convert(value: object) -> bool | None:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)) and int(value) in {0, 1}:
            return bool(value)
        if isinstance(value, str):
            return {"true": True, "false": False, "1": True, "0": False}.get(
                value.casefold()
            )
        return None

    normalized = values.map(convert)
    if normalized.isna().any():
        invalid = sorted({str(value) for value in values[normalized.isna()].tolist()})
        raise LocalTradeIdeaDataError(
            f"Local feature_manifest has invalid selected values: {invalid}"
        )
    return normalized.astype(bool)


def normalize_feature_selection(
    feature_manifest: pd.DataFrame,
    feature_panel: pd.DataFrame,
) -> NormalizedFeatureSelection:
    """Map selected source groups to surface, control and non-surface buckets.

    Surface features are the economic option-surface hypotheses.  Controls are
    calendar, contract, liquidity and carry/exposure context.  Non-surface
    features are underlying-realized and cross-market information.  The two
    comparison feature sets deliberately share the same controls.
    """

    _require_columns(feature_manifest, _FEATURE_MANIFEST_COLUMNS, "feature_manifest")
    _require_columns(feature_panel, set(_PANEL_KEYS), "feature_panel")
    _require_non_empty(feature_manifest, "feature_manifest")
    _require_non_empty(feature_panel, "feature_panel")

    manifest = feature_manifest.copy()
    manifest["feature"] = manifest["feature"].astype(str)
    manifest["selected"] = _coerce_selected(manifest["selected"])
    manifest = manifest[manifest["selected"]].copy()
    if manifest.empty:
        raise LocalTradeIdeaDataError("Local feature_manifest selects no features")
    duplicated = sorted(manifest.loc[manifest["feature"].duplicated(False), "feature"].unique())
    if duplicated:
        raise LocalTradeIdeaDataError(
            f"Local feature_manifest contains duplicated selected features: {duplicated}"
        )

    manifest["source_feature_group"] = manifest["feature_group"].astype(str)
    manifest["source_loco_group"] = manifest["loco_group"].astype(str)
    manifest["normalized_group"] = manifest["source_loco_group"].map(
        _NORMALIZED_GROUP_BY_LOCO
    )
    unknown = sorted(
        manifest.loc[manifest["normalized_group"].isna(), "source_loco_group"].unique()
    )
    if unknown:
        raise LocalTradeIdeaDataError(
            f"Local feature_manifest contains unmapped selected loco_group values: {unknown}"
        )

    missing_features = sorted(set(manifest["feature"]) - set(feature_panel.columns))
    if missing_features:
        raise LocalTradeIdeaDataError(
            "Selected manifest features are absent from the local feature_panel: "
            f"{missing_features}"
        )
    non_numeric = sorted(
        feature
        for feature in manifest["feature"]
        if not is_numeric_dtype(feature_panel[feature])
    )
    if non_numeric:
        raise LocalTradeIdeaDataError(
            f"Selected model features are not numeric in feature_panel: {non_numeric}"
        )

    ordered_columns = [
        "feature",
        "normalized_group",
        "source_feature_group",
        "source_loco_group",
        "missing_fraction",
        "dtype",
        "selected",
    ]
    normalized_manifest = manifest[ordered_columns].reset_index(drop=True)

    def features(group: NormalizedFeatureGroup) -> tuple[str, ...]:
        rows = normalized_manifest[normalized_manifest["normalized_group"].eq(group)]
        return tuple(rows["feature"].astype(str))

    return NormalizedFeatureSelection(
        manifest=normalized_manifest,
        surface_features=features("surface"),
        control_features=features("control"),
        non_surface_features=features("non_surface"),
    )


def _read_local_parquet(path: Path, role: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required local {role} artifact does not exist: {path}")
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise LocalTradeIdeaDataError(
            f"Could not read required local {role} artifact {path}: {exc}"
        ) from exc
    _require_non_empty(frame, role)
    return frame


def build_local_provenance_manifest(
    paths: TradeIdeaArtifactPaths,
    frames: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build an in-memory file-level provenance manifest for the four inputs."""

    rows: list[dict[str, object]] = []
    for role, path in paths.as_mapping().items():
        if role not in frames:
            raise LocalTradeIdeaDataError(f"No loaded frame supplied for provenance role {role}")
        if not path.is_file():
            raise FileNotFoundError(f"Required local {role} artifact does not exist: {path}")
        stat = path.stat()
        frame = frames[role]
        rows.append(
            {
                "artifact_role": role,
                "source_label": "energy_options_signal_lab/local_processed",
                "file_name": path.name,
                "resolved_path": str(path.resolve()),
                "sha256": _sha256(path),
                "size_bytes": int(stat.st_size),
                "modified_time_utc": pd.Timestamp(stat.st_mtime, unit="s", tz="UTC"),
                "row_count": int(len(frame)),
                "column_count": int(len(frame.columns)),
                "columns_json": json.dumps([str(column) for column in frame.columns]),
                "local_only": True,
                "network_requests": 0,
            }
        )
    return pd.DataFrame(rows)


def load_local_trade_idea_artifacts(
    processed_root: str | Path | None = None,
) -> LoadedTradeIdeaArtifacts:
    """Load and validate only the four permitted sibling-lab artifacts."""

    paths = TradeIdeaArtifactPaths.from_processed_root(
        processed_root if processed_root is not None else DEFAULT_SIGNAL_LAB_PROCESSED
    )
    missing = [str(path) for path in paths.as_mapping().values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required local trade-idea artifacts are missing: " + ", ".join(missing)
        )

    frames = {
        role: _read_local_parquet(path, role)
        for role, path in paths.as_mapping().items()
    }
    panel = frames["feature_panel"]
    manifest = frames["feature_manifest"]
    options = frames["option_snapshots"]
    futures = frames["futures_context"]
    _require_columns(panel, set(_PANEL_KEYS), "feature_panel")
    _require_columns(manifest, _FEATURE_MANIFEST_COLUMNS, "feature_manifest")
    _require_columns(options, _OPTION_SNAPSHOT_COLUMNS, "option_snapshots")
    _require_columns(futures, _FUTURES_CONTEXT_COLUMNS, "futures_context")
    provenance = build_local_provenance_manifest(paths, frames)
    return LoadedTradeIdeaArtifacts(
        paths=paths,
        feature_panel=panel,
        feature_manifest=manifest,
        option_snapshots=options,
        futures_context=futures,
        provenance_manifest=provenance,
    )


def _normalise_panel_dates(panel: pd.DataFrame) -> pd.DataFrame:
    output = panel.copy()
    parsed = pd.to_datetime(output["analysis_date"], errors="coerce")
    if parsed.isna().any():
        raise LocalTradeIdeaDataError("Local feature_panel contains invalid analysis_date values")
    output["analysis_date"] = parsed.dt.tz_localize(None).dt.normalize()
    output["asset"] = output["asset"].astype(str)
    output["tenor_dte"] = pd.to_numeric(output["tenor_dte"], errors="coerce")
    if output["tenor_dte"].isna().any():
        raise LocalTradeIdeaDataError("Local feature_panel contains invalid tenor_dte values")
    output["tenor_dte"] = output["tenor_dte"].astype(int)
    duplicates = output.duplicated(list(_PANEL_KEYS), keep=False)
    if duplicates.any():
        sample = output.loc[duplicates, list(_PANEL_KEYS)].head(5).to_dict("records")
        raise LocalTradeIdeaDataError(
            f"Local feature_panel keys are not unique; examples: {sample}"
        )
    return output


def _executable_labels(
    labels: pd.DataFrame,
    *,
    family: str,
    horizon_sessions: int,
) -> tuple[pd.DataFrame, int]:
    _require_columns(labels, _LABEL_COLUMNS, "trade_labels")
    selected = labels[
        labels["trade_family"].astype(str).eq(family)
        & pd.to_numeric(labels["horizon_sessions"], errors="coerce").eq(horizon_sessions)
    ].copy()
    generated = len(selected)
    if selected.empty:
        raise LocalTradeIdeaDataError(
            f"trade_labels.build_trade_labels returned no rows for {family} x {horizon_sessions}"
        )
    selected = selected[selected["executable"].eq(True)].copy()  # noqa: E712
    if selected.empty:
        reasons = (
            labels.get("rejection_reason", pd.Series(dtype=str))
            .dropna()
            .astype(str)
            .value_counts()
            .head(3)
            .index.tolist()
        )
        raise LocalTradeIdeaDataError(
            f"No executable delayed-entry labels for {family} x {horizon_sessions}; "
            f"leading rejection reasons: {reasons}"
        )

    parsed = pd.to_datetime(selected["signal_date"], errors="coerce")
    if parsed.isna().any():
        raise LocalTradeIdeaDataError("Generated trade labels contain invalid signal_date values")
    selected["analysis_date"] = parsed.dt.tz_localize(None).dt.normalize()
    selected["asset"] = selected["asset"].astype(str)
    selected["tenor_dte"] = pd.to_numeric(
        selected["tenor_dte"], errors="coerce"
    )
    if selected["tenor_dte"].isna().any():
        raise LocalTradeIdeaDataError("Generated trade labels contain invalid tenor_dte values")
    selected["tenor_dte"] = selected["tenor_dte"].astype(int)
    outcomes = pd.to_numeric(
        selected["gross_repricing_per_gross_vega"], errors="coerce"
    )
    if not np.isfinite(outcomes).all():
        raise LocalTradeIdeaDataError(
            "Executable trade labels contain non-finite gross_repricing_per_gross_vega"
        )
    selected["gross_repricing_per_gross_vega"] = outcomes.astype(float)
    selected["target_value"] = selected["gross_repricing_per_gross_vega"]
    duplicates = selected.duplicated(list(_PANEL_KEYS), keep=False)
    if duplicates.any():
        sample = selected.loc[duplicates, list(_PANEL_KEYS)].head(5).to_dict("records")
        raise LocalTradeIdeaDataError(
            f"Executable labels are not unique by signal-date/asset/tenor; examples: {sample}"
        )
    return selected, generated


def build_local_trade_idea_dataset(
    family: str,
    horizon_sessions: int,
    *,
    feature_set: FeatureSet = "surface_control",
    processed_root: str | Path | None = None,
    label_settings: trade_labels.TradeLabelSettings | None = None,
    signal_dates: Sequence[str | pd.Timestamp] | None = None,
    assets: Sequence[str] | None = None,
) -> TradeIdeaModelDataset:
    """Return one local, signal-date feature table for a family and horizon.

    Only executable delayed-entry labels become model observations.  Rejected
    labels still count in the returned coverage fields.  Features are joined on
    ``signal_date``—never on the later entry or exit date—so the label path
    cannot leak into the model information set.
    """

    if family not in trade_labels.SUPPORTED_FAMILIES:
        raise LocalTradeIdeaDataError(
            f"Unsupported family {family!r}; choose from {', '.join(trade_labels.SUPPORTED_FAMILIES)}"
        )
    if int(horizon_sessions) <= 0:
        raise LocalTradeIdeaDataError("horizon_sessions must be a positive integer")
    horizon_sessions = int(horizon_sessions)
    _feature_set_groups(feature_set)

    artifacts = load_local_trade_idea_artifacts(processed_root)
    feature_selection = normalize_feature_selection(
        artifacts.feature_manifest,
        artifacts.feature_panel,
    )
    feature_columns = feature_selection.columns_for(feature_set)
    if not feature_columns:
        raise LocalTradeIdeaDataError(
            f"Feature set {feature_set!r} contains no selected local features"
        )

    base_settings = label_settings or trade_labels.TradeLabelSettings()
    settings = replace(
        base_settings,
        families=(family,),
        horizons=(horizon_sessions,),
    )
    labels = trade_labels.build_trade_labels(
        artifacts.option_snapshots,
        artifacts.futures_context,
        settings=settings,
        signal_dates=signal_dates,
        assets=assets,
    )
    executable, generated_label_rows = _executable_labels(
        labels,
        family=family,
        horizon_sessions=horizon_sessions,
    )

    panel = _normalise_panel_dates(artifacts.feature_panel)
    panel_slice = panel[[*_PANEL_KEYS, *feature_columns]].copy()
    merged = executable.merge(
        panel_slice,
        on=list(_PANEL_KEYS),
        how="left",
        validate="one_to_one",
        indicator="_feature_join",
    )
    unmatched = merged["_feature_join"].ne("both")
    if unmatched.any():
        sample = merged.loc[unmatched, list(_PANEL_KEYS)].head(5).to_dict("records")
        raise LocalTradeIdeaDataError(
            "Executable delayed-entry labels have no signal-date feature row; "
            f"examples: {sample}"
        )
    merged = merged.drop(columns="_feature_join")
    merged = merged.sort_values(list(_PANEL_KEYS)).reset_index(drop=True)

    selected_manifest = feature_selection.manifest[
        feature_selection.manifest["feature"].isin(feature_columns)
    ].reset_index(drop=True)
    return TradeIdeaModelDataset(
        family=family,
        horizon_sessions=horizon_sessions,
        feature_set=feature_set,
        feature_columns=feature_columns,
        frame=merged,
        feature_manifest=selected_manifest,
        provenance_manifest=artifacts.provenance_manifest.copy(),
        generated_label_rows=generated_label_rows,
        executable_label_rows=len(executable),
    )


def build_local_trade_idea_datasets(
    families: Sequence[str],
    horizons: Sequence[int],
    *,
    feature_set: FeatureSet = "all",
    processed_root: str | Path | None = None,
    label_settings: trade_labels.TradeLabelSettings | None = None,
    signal_dates: Sequence[str | pd.Timestamp] | None = None,
    assets: Sequence[str] | None = None,
    label_output_path: str | Path | None = None,
    prebuilt_labels: pd.DataFrame | None = None,
) -> TradeIdeaDataBundle:
    """Build several model datasets while simulating every label exactly once."""

    requested_families = tuple(dict.fromkeys(str(value) for value in families))
    requested_horizons = tuple(dict.fromkeys(int(value) for value in horizons))
    unknown = sorted(set(requested_families) - set(trade_labels.SUPPORTED_FAMILIES))
    if not requested_families or unknown:
        raise LocalTradeIdeaDataError(
            f"Invalid requested families; unknown={unknown}, requested={requested_families}"
        )
    if not requested_horizons or any(value <= 0 for value in requested_horizons):
        raise LocalTradeIdeaDataError("horizons must contain positive session counts")
    _feature_set_groups(feature_set)

    artifacts = load_local_trade_idea_artifacts(processed_root)
    selection = normalize_feature_selection(
        artifacts.feature_manifest, artifacts.feature_panel
    )
    feature_columns = selection.columns_for(feature_set)
    panel = _normalise_panel_dates(artifacts.feature_panel)
    latest_panel_date = pd.Timestamp(panel["analysis_date"].max()).normalize()
    option_dates = pd.to_datetime(
        artifacts.option_snapshots["analysis_date"], errors="coerce", utc=True
    ).dt.tz_convert(None).dt.normalize()
    current_option_snapshots = artifacts.option_snapshots[
        option_dates.eq(latest_panel_date)
    ].copy()
    if current_option_snapshots.empty:
        raise LocalTradeIdeaDataError(
            "Local option_snapshots contain no rows for the latest feature-panel date "
            f"{latest_panel_date.date().isoformat()}"
        )
    requested_dates = signal_dates
    if requested_dates is None:
        requested_dates = tuple(pd.DatetimeIndex(panel["analysis_date"].unique()))
    base_settings = label_settings or trade_labels.TradeLabelSettings()
    settings = replace(
        base_settings,
        families=requested_families,
        horizons=requested_horizons,
    )
    if prebuilt_labels is None:
        labels = trade_labels.build_trade_labels(
            artifacts.option_snapshots,
            artifacts.futures_context,
            settings=settings,
            signal_dates=requested_dates,
            assets=assets,
            output_path=label_output_path,
        )
    else:
        if not isinstance(prebuilt_labels, pd.DataFrame) or prebuilt_labels.empty:
            raise LocalTradeIdeaDataError("prebuilt_labels must be a non-empty DataFrame")
        labels = prebuilt_labels.copy()

    datasets: dict[tuple[str, int], TradeIdeaModelDataset] = {}
    panel_slice = panel[[*_PANEL_KEYS, *feature_columns]].copy()
    for family in requested_families:
        for horizon in requested_horizons:
            executable, generated = _executable_labels(
                labels, family=family, horizon_sessions=horizon
            )
            merged = executable.merge(
                panel_slice,
                on=list(_PANEL_KEYS),
                how="left",
                validate="one_to_one",
                indicator="_feature_join",
            )
            unmatched = merged["_feature_join"].ne("both")
            if unmatched.any():
                sample = merged.loc[unmatched, list(_PANEL_KEYS)].head(5).to_dict("records")
                raise LocalTradeIdeaDataError(
                    "Executable delayed-entry labels have no signal-date feature row; "
                    f"examples: {sample}"
                )
            merged = merged.drop(columns="_feature_join")
            merged = merged.sort_values(list(_PANEL_KEYS)).reset_index(drop=True)
            selected_manifest = selection.manifest[
                selection.manifest["feature"].isin(feature_columns)
            ].reset_index(drop=True)
            datasets[(family, horizon)] = TradeIdeaModelDataset(
                family=family,
                horizon_sessions=horizon,
                feature_set=feature_set,
                feature_columns=feature_columns,
                frame=merged,
                feature_manifest=selected_manifest,
                provenance_manifest=artifacts.provenance_manifest.copy(),
                generated_label_rows=generated,
                executable_label_rows=len(executable),
            )
    return TradeIdeaDataBundle(
        datasets=MappingProxyType(datasets),
        labels=labels,
        feature_panel=panel,
        current_option_snapshots=current_option_snapshots,
        feature_selection=selection,
        provenance_manifest=artifacts.provenance_manifest.copy(),
    )
