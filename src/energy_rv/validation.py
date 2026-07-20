from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import MonitorConfig
from .data import STAT_SETTLEMENT
from .forecast import PREMIUM_TARGETS, STATE_TARGETS
from .provenance import verify_build_manifest


class ValidationError(RuntimeError):
    pass


class ProjectValidator:
    def __init__(self, config: MonitorConfig) -> None:
        self.config = config
        self.checks: list[dict[str, Any]] = []

    def _record(self, name: str, passed: bool, detail: Any) -> None:
        self.checks.append({"name": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise ValidationError(f"{name}: {detail}")

    def _point_in_time(self) -> None:
        activation_or_expiration_violations = 0
        snapshot_availability_violations = 0
        rows = 0
        for path in sorted((self.config.paths.raw / "universe").glob("*.parquet")):
            frame = pd.read_parquet(path)
            cutoff = pd.Timestamp(path.stem, tz="UTC") + pd.Timedelta(
                hours=23, minutes=59, seconds=59
            )
            activation = pd.to_datetime(frame["activation"], utc=True)
            expiration = pd.to_datetime(frame["expiration"], utc=True)
            activation_or_expiration_violations += int(
                ((activation > cutoff) | (expiration <= cutoff)).sum()
            )
            if {"snapshot_date", "ts_recv"}.issubset(frame.columns):
                snapshot = pd.to_datetime(frame["snapshot_date"], utc=True, errors="coerce")
                received = pd.to_datetime(frame["ts_recv"], utc=True, errors="coerce")
                snapshot_availability_violations += int(
                    (
                        snapshot.isna()
                        | received.isna()
                        | snapshot.gt(cutoff)
                        | received.gt(cutoff)
                    ).sum()
                )
            else:
                snapshot_availability_violations += len(frame)
            rows += len(frame)
        violations = activation_or_expiration_violations + snapshot_availability_violations
        self._record(
            "point_in_time_instruments",
            violations == 0,
            {
                "rows": rows,
                "activation_or_expiration_violations": activation_or_expiration_violations,
                "snapshot_availability_violations": snapshot_availability_violations,
            },
        )

    def _settlement_reference_dates(self) -> None:
        raw_stale: list[tuple[str, str]] = []
        processed_dates = set(
            pd.to_datetime(
                pd.read_parquet(self.config.paths.processed / "feature_matrix.parquet")[
                    "analysis_date"
                ]
            ).dt.date
        )
        for path in sorted((self.config.paths.raw / "statistics" / "options").glob("*.parquet")):
            if pd.Timestamp(path.stem).date() not in processed_dates:
                continue
            frame = pd.read_parquet(path)
            values = frame[frame["stat_type"].eq(STAT_SETTLEMENT)]
            references = pd.to_datetime(values["ts_ref"], utc=True).dt.date
            stale = values[references != pd.Timestamp(path.stem).date()]
            raw_stale.extend((path.stem, str(symbol)) for symbol in stale["symbol"])
        chain = pd.read_parquet(self.config.paths.processed / "option_chain.parquet")
        used = set(
            zip(
                pd.to_datetime(chain.loc[chain["settlement"].notna(), "analysis_date"]).dt.strftime(
                    "%Y-%m-%d"
                ),
                chain.loc[chain["settlement"].notna(), "raw_symbol"].astype(str),
                strict=False,
            )
        )
        used_stale = sorted(set(raw_stale) & used)
        self._record(
            "settlement_reference_dates",
            not used_stale,
            {
                "raw_stale_reference_records": len(raw_stale),
                "stale_records_used_by_surface": used_stale,
            },
        )

    def _build_provenance(self) -> None:
        results = [
            verify_build_manifest(
                self.config.paths.root,
                self.config.paths.outputs / name,
            )
            for name in ("surface_build_manifest.json", "signal_build_manifest.json")
        ]
        self._record(
            "surface_and_signal_build_provenance",
            all(bool(result.get("passed")) for result in results),
            {"manifests": results},
        )

    def _quality_exclusions(self) -> None:
        excluded = pd.read_parquet(self.config.paths.processed / "excluded_dates.parquet")
        features = pd.read_parquet(self.config.paths.processed / "feature_matrix.parquet")
        excluded_dates = set(pd.to_datetime(excluded["date"]).dt.date)
        feature_dates = set(pd.to_datetime(features["analysis_date"]).dt.date)
        overlap = sorted(str(value) for value in excluded_dates & feature_dates)
        self._record(
            "dataset_condition_exclusions",
            not overlap,
            {"excluded_dates": sorted(str(value) for value in excluded_dates), "overlap": overlap},
        )

    def _surface_outputs(self) -> None:
        expiry = pd.read_parquet(self.config.paths.processed / "expiry_surfaces.parquet")
        rejections = pd.read_parquet(self.config.paths.processed / "surface_rejections.parquet")
        iv_columns = ["atm_iv", "put25_iv", "call25_iv"]
        finite = bool(np.isfinite(expiry[iv_columns].to_numpy(dtype=float)).all())
        bounds = bool(
            expiry[iv_columns].ge(float(self.config.surface["min_iv"])).all().all()
            and expiry[iv_columns].le(float(self.config.surface["max_iv"])).all().all()
        )
        self._record(
            "surface_outputs",
            finite and bounds and rejections.empty,
            {
                "listed_surfaces": len(expiry),
                "rejections": len(rejections),
                "finite": finite,
                "inside_iv_bounds": bounds,
            },
        )

    def _signal_leakage(self) -> None:
        signals = pd.read_parquet(self.config.paths.processed / "signals.parquet")
        analysis = pd.to_datetime(signals["analysis_date"])
        training_end = pd.to_datetime(signals["training_end"])
        violations = int((training_end >= analysis).sum())
        self._record(
            "signal_training_precedes_prediction",
            violations == 0,
            {"scores": len(signals), "violations": violations},
        )

    def _candidate_feasibility_semantics(self) -> None:
        audit = pd.read_parquet(self.config.paths.processed / "candidate_feasibility_audit.parquet")
        details = json.loads(
            (self.config.paths.outputs / "candidate_feasibility_details.json").read_text(
                encoding="utf-8"
            )
        )
        summary = json.loads(
            (self.config.paths.outputs / "candidate_feasibility_summary.json").read_text(
                encoding="utf-8"
            )
        )
        gate_columns = [
            "feature_gate",
            "quality_gate",
            "chronology_gate",
            "contract_gate",
            "quote_gate",
            "cost_gate",
            "greek_gate",
            "scenario_gate",
        ]
        gate_names = {
            "feature_gate": "feature_dislocation",
            "quality_gate": "surface_quality",
            "chronology_gate": "signal_before_quote_window_end",
            "contract_gate": "listed_contracts_and_conventions",
            "quote_gate": "post_signal_quotes_and_liquidity",
            "cost_gate": "fees_and_cost_limit",
            "greek_gate": "greek_limits",
            "scenario_gate": "scenario_loss_limit",
        }
        required = {
            "selection_order",
            "assessment_status",
            "rejection_reasons",
            "first_failed_gate",
            "risk_evaluation",
            *gate_columns,
        }
        missing_columns = sorted(required - set(audit.columns))
        prohibited_fragments = (
            "pnl",
            "profit",
            "return_usd",
            "hit_rate",
            "entry_",
            "exit_",
            "holding_",
            "drawdown",
            "spread_drag",
            "performance_",
            "expected_gross_reversion",
            "reversion_to_cost",
        )
        performance_columns = sorted(
            column
            for column in audit.columns
            if any(token in column.lower() for token in prohibited_fragments)
        )
        assessment_allowed = {"REVIEW_CANDIDATE", "NO_TRADE"}
        gate_allowed = {"PASS", "FAIL", "NOT_EVALUATED"}
        risk_allowed = {"PASS", "FAIL", "NOT_EVALUATED"}
        violations: list[str] = []

        def nested_keys(value: Any) -> list[str]:
            if isinstance(value, dict):
                return [
                    *(str(key) for key in value),
                    *(key for item in value.values() for key in nested_keys(item)),
                ]
            if isinstance(value, list):
                return [key for item in value for key in nested_keys(item)]
            return []

        prohibited_detail_keys = sorted(
            {
                key
                for key in nested_keys(details)
                if any(token in key.lower() for token in prohibited_fragments)
            }
        )
        if prohibited_detail_keys:
            violations.append(f"prohibited candidate-detail keys present: {prohibited_detail_keys}")
        if not missing_columns:
            for row in audit.itertuples(index=False):
                order = int(row.selection_order)
                assessment = row.assessment_status
                outcomes = [getattr(row, column) for column in gate_columns]
                if assessment not in assessment_allowed:
                    violations.append(f"row {order}: invalid assessment {assessment!r}")
                    continue
                if any(pd.isna(value) or value not in gate_allowed for value in outcomes):
                    violations.append(f"row {order}: null or invalid gate outcome")
                    continue
                if pd.isna(row.risk_evaluation) or row.risk_evaluation not in risk_allowed:
                    violations.append(f"row {order}: invalid risk_evaluation")
                failed = [index for index, value in enumerate(outcomes) if value == "FAIL"]
                if assessment == "REVIEW_CANDIDATE":
                    if any(value != "PASS" for value in outcomes):
                        violations.append(f"row {order}: review without every gate PASS")
                    if row.first_failed_gate != "NOT_EVALUATED":
                        violations.append(f"row {order}: review identifies a failed gate")
                    if str(row.rejection_reasons).strip():
                        violations.append(f"row {order}: review has rejection reasons")
                    if row.risk_evaluation != "PASS":
                        violations.append(f"row {order}: review risk is not PASS")
                    continue
                if not failed:
                    violations.append(f"row {order}: NO_TRADE has no failed gate")
                    continue
                first = failed[0]
                expected = (
                    ["PASS"] * first + ["FAIL"] + ["NOT_EVALUATED"] * (len(outcomes) - first - 1)
                )
                if outcomes != expected:
                    violations.append(f"row {order}: gates do not short-circuit after failure")
                if row.first_failed_gate != gate_names[gate_columns[first]]:
                    violations.append(f"row {order}: first_failed_gate does not match outcomes")
                if not str(row.rejection_reasons).strip():
                    violations.append(f"row {order}: NO_TRADE has no reason")
                expected_risk = "NOT_EVALUATED" if first <= 4 else "FAIL"
                if row.risk_evaluation != expected_risk:
                    violations.append(f"row {order}: risk {row.risk_evaluation} != {expected_risk}")

        detail_orders = {int(detail.get("selection_order", -1)): detail for detail in details}
        if len(details) != len(audit) or len(detail_orders) != len(details):
            violations.append("detail records do not reconcile one-to-one with audit rows")
        for row in audit.itertuples(index=False):
            detail = detail_orders.get(int(row.selection_order), {})
            detail_gates = detail.get("gate_assessment")
            if not isinstance(detail_gates, list):
                violations.append(f"row {row.selection_order}: missing detailed gates")
                continue
            observed = [gate.get("status") for gate in detail_gates]
            expected = [getattr(row, column) for column in gate_columns]
            if observed != expected:
                violations.append(f"row {row.selection_order}: row/detail gate mismatch")
            for payload_name in ("listed_structure", "quotes_and_liquidity", "risk"):
                payload = detail.get(payload_name)
                status = payload.get("evaluation_status") if isinstance(payload, dict) else None
                if status not in gate_allowed:
                    violations.append(f"row {row.selection_order}: invalid {payload_name} status")

        review_count = int(
            audit.get("assessment_status", pd.Series(dtype=str)).eq("REVIEW_CANDIDATE").sum()
        )
        no_trade_count = int(len(audit) - review_count)
        chronology_failures = int(
            audit.get("chronology_gate", pd.Series(dtype=str)).eq("FAIL").sum()
        )
        observed_first = {
            str(key): int(value)
            for key, value in audit.get("first_failed_gate", pd.Series(dtype=str))
            .value_counts()
            .items()
        }
        summary_expected = {
            "candidates": len(audit),
            "review_candidates": review_count,
            "no_trade": no_trade_count,
            "chronology_failures": chronology_failures,
            "first_failed_gate_counts": observed_first,
        }
        for key, expected in summary_expected.items():
            if summary.get(key) != expected:
                violations.append(f"summary {key} does not reconcile")
        if summary.get("strategy_backtest") is not False:
            violations.append("summary must state strategy_backtest=false")
        legacy_summary_keys = {
            "performance_claim",
            "performance_fields_present",
            "research_status",
            "timing_invalidated",
        }
        unexpected_summary_keys = sorted(legacy_summary_keys & set(summary))
        if unexpected_summary_keys:
            violations.append(f"legacy summary keys present: {unexpected_summary_keys}")

        self._record(
            "candidate_feasibility_has_no_strategy_performance_fields",
            not missing_columns and not performance_columns and not violations,
            {
                "candidates": len(audit),
                "missing_columns": missing_columns,
                "prohibited_performance_columns": performance_columns,
                "prohibited_detail_keys": prohibited_detail_keys,
                "invalid_statuses": sorted(
                    set(audit.get("assessment_status", pd.Series(dtype=str)).dropna())
                    - assessment_allowed
                ),
                "semantic_violations": violations,
            },
        )

    def _execution_signal_timing(self) -> None:
        audit = pd.read_parquet(self.config.paths.processed / "candidate_feasibility_audit.parquet")
        required = {
            "assessment_status",
            "signal_available_at",
            "quote_window_end",
            "chronology_code",
            "chronology_gate",
        }
        missing_columns = sorted(required - set(audit.columns))
        if missing_columns:
            self._record(
                "candidate_signal_precedes_quote_window",
                False,
                {"missing_columns": missing_columns},
            )
            return
        reviewed = audit[audit["assessment_status"].eq("REVIEW_CANDIDATE")].copy()
        available = pd.to_datetime(reviewed["signal_available_at"], utc=True, errors="coerce")
        window_end = pd.to_datetime(reviewed["quote_window_end"], utc=True, errors="coerce")
        violations = int((available.isna() | window_end.isna() | (available >= window_end)).sum())
        chronology_codes = {
            "PASS",
            "UNVERIFIABLE_SIGNAL_AVAILABILITY",
            "SIGNAL_NOT_BEFORE_WINDOW_END",
        }
        invalid_codes = sorted(set(audit["chronology_code"].dropna()) - chronology_codes)
        null_codes = int(audit["chronology_code"].isna().sum())
        code_gate_mismatches = int(
            audit["chronology_code"].eq("PASS").ne(audit["chronology_gate"].eq("PASS")).sum()
        )
        details = json.loads(
            (self.config.paths.outputs / "candidate_feasibility_details.json").read_text(
                encoding="utf-8"
            )
        )
        detail_map = {int(detail.get("selection_order", -1)): detail for detail in details}
        quote_timestamp_violations = 0
        for row in audit[audit["quote_gate"].eq("PASS")].itertuples(index=False):
            detail = detail_map.get(int(row.selection_order), {})
            quote_payload = detail.get("quotes_and_liquidity", {})
            legs = quote_payload.get("listed_legs", [])
            signal = pd.to_datetime(row.signal_available_at, utc=True, errors="coerce")
            end = pd.to_datetime(row.quote_window_end, utc=True, errors="coerce")
            if not legs or pd.isna(signal) or pd.isna(end):
                quote_timestamp_violations += 1
                continue
            for leg in legs:
                observed = pd.to_datetime(leg.get("quote_snapshot_time"), utc=True, errors="coerce")
                if pd.isna(observed) or observed <= signal or observed > end:
                    quote_timestamp_violations += 1
        self._record(
            "candidate_signal_precedes_quote_window",
            violations == 0
            and not invalid_codes
            and null_codes == 0
            and code_gate_mismatches == 0
            and quote_timestamp_violations == 0,
            {
                "review_candidates": len(reviewed),
                "violations": violations,
                "chronology_failures": int(audit["chronology_gate"].eq("FAIL").sum()),
                "invalid_chronology_codes": invalid_codes,
                "null_chronology_codes": null_codes,
                "code_gate_mismatches": code_gate_mismatches,
                "quote_timestamp_violations": quote_timestamp_violations,
            },
        )

    def _trade_card_semantics(self) -> None:
        cards = json.loads(
            (self.config.paths.outputs / "trade_cards.json").read_text(encoding="utf-8")
        )
        required = {
            "card_id",
            "lens_origin",
            "assessment_scope",
            "assessment_status",
            "selection_evidence",
            "forecast_evidence",
            "feature_evidence",
            "causality_assessment",
            "independent_rv_context",
            "gate_assessment",
            "first_failed_gate",
            "blockers",
            "listed_structure",
            "contract_conventions",
            "quotes_and_liquidity",
            "costs",
            "greeks",
            "scenarios",
            "limits",
            "rejected_alternatives",
            "next_action",
        }
        downstream = (
            "listed_structure",
            "contract_conventions",
            "quotes_and_liquidity",
            "costs",
            "greeks",
            "scenarios",
            "limits",
        )
        assessment_allowed = {"REVIEW_CANDIDATE", "NO_TRADE"}
        gate_allowed = {"PASS", "FAIL", "NOT_EVALUATED"}
        prohibited_key_fragments = (
            "pnl",
            "profit",
            "hit_rate",
            "entry_price",
            "exit",
            "holding",
            "drawdown",
            "expected_gross_reversion",
            "reversion_to_cost",
            "linearized_move",
        )

        def recursive_keys(value: Any) -> list[str]:
            if isinstance(value, dict):
                return [
                    *(str(key) for key in value),
                    *(key for item in value.values() for key in recursive_keys(item)),
                ]
            if isinstance(value, list):
                return [key for item in value for key in recursive_keys(item)]
            return []

        violations: list[str] = []
        if not isinstance(cards, list) or not cards:
            violations.append("trade_cards.json must contain at least one card")
            cards = []
        for index, card in enumerate(cards, start=1):
            missing = sorted(required - set(card))
            if missing:
                violations.append(f"card {index}: missing {missing}")
                continue
            if card["lens_origin"] != "DAILY_ML_FORECAST":
                violations.append(f"card {index}: primary lens is not DAILY_ML_FORECAST")
            if card["assessment_scope"] != ("FEATURE_BASED_TRADE_CANDIDATE_NOT_STRATEGY_BACKTEST"):
                violations.append(f"card {index}: invalid assessment scope")
            if card["assessment_status"] not in assessment_allowed:
                violations.append(f"card {index}: invalid assessment status")
            selection = card["selection_evidence"]
            if (
                not isinstance(selection, dict)
                or selection.get("origin") != "DAILY_ML_FORECAST"
                or selection.get("weekly_rv_zscore_used_for_selection") is not False
                or selection.get("historical_execution_drill_used_for_selection") is not False
                or not isinstance(selection.get("selection_rank"), int)
                or not isinstance(selection.get("ranking_inputs"), dict)
            ):
                violations.append(f"card {index}: invalid feature-led selection lineage")
            gates = card["gate_assessment"]
            if not isinstance(gates, list) or not gates:
                violations.append(f"card {index}: missing ordered gates")
                continue
            outcomes = [gate.get("status") for gate in gates]
            names = [gate.get("gate") for gate in gates]
            if len(set(names)) != len(names) or any(
                value not in gate_allowed for value in outcomes
            ):
                violations.append(f"card {index}: duplicate gate or invalid outcome")
                continue
            failed = [position for position, value in enumerate(outcomes) if value == "FAIL"]
            if card["assessment_status"] == "REVIEW_CANDIDATE":
                if any(value != "PASS" for value in outcomes):
                    violations.append(f"card {index}: review without every gate PASS")
            elif not failed:
                violations.append(f"card {index}: NO_TRADE without a failed gate")
            else:
                first = failed[0]
                expected = (
                    ["PASS"] * first + ["FAIL"] + ["NOT_EVALUATED"] * (len(outcomes) - first - 1)
                )
                if outcomes != expected:
                    violations.append(f"card {index}: gates do not short-circuit")
                if card["first_failed_gate"] != names[first]:
                    violations.append(f"card {index}: first_failed_gate mismatch")
                if not card["blockers"]:
                    violations.append(f"card {index}: NO_TRADE without blocker")
            for name in downstream:
                payload = card[name]
                status = payload.get("evaluation_status") if isinstance(payload, dict) else None
                if status not in gate_allowed:
                    violations.append(f"card {index}: invalid {name} status")
            forecast = card["forecast_evidence"]
            if not isinstance(forecast, dict) or not {
                "natural_benchmark",
                "natural_benchmark_sensitivity",
                "directional_probability",
                "probability_interpretation",
            }.issubset(forecast):
                violations.append(f"card {index}: incomplete forecast evidence")
            feature = card["feature_evidence"]
            attributions = feature.get("attributions") if isinstance(feature, dict) else None
            if not isinstance(attributions, list) or any(
                item.get("causal_interpretation") is not False
                or "incremental_evidence" not in item
                or "attribution" not in item
                for item in (attributions or [])
            ):
                violations.append(f"card {index}: attribution/causality contract invalid")
            reconciliation = (
                feature.get("prediction_reconciliation") if isinstance(feature, dict) else None
            )
            if not isinstance(reconciliation, dict):
                violations.append(f"card {index}: prediction reconciliation missing")
            else:
                expected = pd.to_numeric(
                    reconciliation.get("expected_change"), errors="coerce"
                )
                reconstructed = pd.to_numeric(
                    reconciliation.get("reconstructed_expected_change"), errors="coerce"
                )
                forecast_expected = pd.to_numeric(
                    forecast.get("expected_change"), errors="coerce"
                )
                if (
                    not np.isfinite(expected)
                    or not np.isfinite(reconstructed)
                    or not np.isfinite(forecast_expected)
                    or not np.isclose(expected, reconstructed, atol=1e-12, rtol=0.0)
                    or not np.isclose(expected, forecast_expected, atol=1e-12, rtol=0.0)
                ):
                    violations.append(f"card {index}: prediction reconciliation mismatch")
            if card["causality_assessment"].get("status") != "NOT_ESTABLISHED":
                violations.append(f"card {index}: causal claim is not explicitly rejected")
            if (
                not isinstance(card["rejected_alternatives"], list)
                or not card["rejected_alternatives"]
            ):
                violations.append(f"card {index}: rejected alternatives missing")
            bad_keys = sorted(
                key
                for key in recursive_keys(card)
                if any(token in key.lower() for token in prohibited_key_fragments)
            )
            if bad_keys:
                violations.append(f"card {index}: prohibited keys {bad_keys}")
        self._record(
            "trade_cards_fail_closed_contract",
            not violations,
            {"cards": len(cards), "semantic_violations": violations},
        )

    def _secret_hygiene(self) -> None:
        pattern = re.compile(r"db-[A-Za-z0-9]{20,}")
        extensions = {".py", ".toml", ".yaml", ".yml", ".md", ".ps1", ".json"}
        matches: list[str] = []
        for path in self.config.paths.root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            if self.config.paths.raw in path.parents or self.config.paths.outputs in path.parents:
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if pattern.search(content):
                matches.append(str(path.relative_to(self.config.paths.root)))
        self._record("no_embedded_databento_key", not matches, {"matching_files": matches})

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _forecast_source_lineage(self) -> None:
        manifest_path = self.config.paths.outputs / "forecast_source_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches: list[str] = []
        for record in manifest["files"]:
            local = Path(record["local_copy"])
            if not local.exists() or self._sha256(local) != record["sha256"]:
                mismatches.append(str(local))
        self._record(
            "forecast_local_only_lineage",
            manifest.get("databento_requests") == 0
            and manifest.get("source_kind") == "existing_local_artifacts"
            and not mismatches,
            {
                "databento_requests": manifest.get("databento_requests"),
                "source_kind": manifest.get("source_kind"),
                "hash_mismatches": mismatches,
            },
        )

    def _forecast_targets(self) -> None:
        targets = pd.read_parquet(self.config.paths.processed / "forecast_targets.parquet")
        registry = pd.read_parquet(self.config.paths.processed / "forecast_target_registry.parquet")
        analysis = pd.to_datetime(targets["analysis_date"])
        future = pd.to_datetime(targets["future_date"])
        expected_horizons = {int(value) for value in self.config.forecast["horizons"]}
        expected_specs = len(registry) * len(expected_horizons)
        observed_specs = targets[["target", "horizon"]].drop_duplicates().shape[0]
        registry_targets = set(registry["target"].astype(str))
        current_targets = set(STATE_TARGETS) | set(PREMIUM_TARGETS)
        current_generation = registry_targets == current_targets
        target_generation = (
            "CURRENT_21_TARGET_GENERATION" if current_generation else "NON_CURRENT_TARGET_REGISTRY"
        )
        self._record(
            "forecast_targets_are_observed_strict_future_labels",
            bool(
                (future > analysis).all()
                and set(targets["horizon"].astype(int)) == expected_horizons
                and observed_specs == expected_specs
                and current_generation
                and targets["target_row_id"].is_unique
                and np.isfinite(targets["target_value"].to_numpy(dtype=float)).all()
            ),
            {
                "rows": len(targets),
                "target_quantities": len(registry),
                "specifications": observed_specs,
                "current_code_target_quantities": len(current_targets),
                "target_generation": target_generation,
                "unexpected_targets": sorted(registry_targets - current_targets),
                "missing_targets": sorted(current_targets - registry_targets),
                "strict_future_violations": int((future <= analysis).sum()),
            },
        )

    def _forecast_oos_chronology(self) -> None:
        predictions = pd.read_parquet(self.config.paths.processed / "forecast_predictions.parquet")
        folds = pd.read_parquet(self.config.paths.processed / "forecast_fold_metrics.parquet")
        duplicate_predictions = int(
            predictions.duplicated(["target", "horizon", "target_row_id"]).sum()
        )
        chronology_violations = int(
            (
                pd.to_datetime(folds["max_train_future_date"])
                >= pd.to_datetime(folds["test_start"])
            ).sum()
        )
        self._record(
            "forecast_purged_oos_chronology",
            duplicate_predictions == 0 and chronology_violations == 0,
            {
                "predictions": len(predictions),
                "duplicate_predictions": duplicate_predictions,
                "folds": len(folds),
                "train_label_overlap_violations": chronology_violations,
            },
        )

    def _forecast_null_tests(self) -> None:
        null = pd.read_parquet(self.config.paths.processed / "forecast_null_distribution.parquet")
        expected_repeats = int(self.config.forecast["null_permutations"])
        counts = null.groupby(["target", "horizon", "null_role"]).size()
        expected_roles = {"primary", "confirmation", "stress"}
        role_days = null.groupby("null_role")["block_days"].unique().to_dict()
        expected_days = {
            "primary": int(self.config.forecast["null_block_days"]),
            "confirmation": int(self.config.forecast["null_confirmation_block_days"]),
            "stress": int(self.config.forecast["null_stress_block_days"]),
        }
        days_match = all(
            len(role_days.get(role, [])) == 1 and int(role_days[role][0]) == expected
            for role, expected in expected_days.items()
        )
        fallback_counts_valid = bool(
            null["source_fallbacks"].notna().all()
            and null["source_fallbacks"].ge(0).all()
            and np.isclose(null["source_fallbacks"], null["source_fallbacks"].round()).all()
        )
        self._record(
            "forecast_synchronized_block_null_tests",
            bool(
                set(null["null_role"]) == expected_roles
                and counts.eq(expected_repeats).all()
                and fallback_counts_valid
                and days_match
            ),
            {
                "rows": len(null),
                "per_specification_role_min": int(counts.min()),
                "per_specification_role_max": int(counts.max()),
                "source_fallbacks": int(null["source_fallbacks"].sum()),
                "block_days": {key: list(map(int, value)) for key, value in role_days.items()},
            },
        )

    def _forecast_probabilities_and_gates(self) -> None:
        predictions = pd.read_parquet(self.config.paths.processed / "forecast_predictions.parquet")
        metrics = pd.read_parquet(self.config.paths.processed / "forecast_model_metrics.parquet")
        calibrated = predictions.dropna(subset=["probability_up"])
        probabilities_valid = bool(
            calibrated["probability_up"].between(0, 1).all()
            and calibrated["baseline_probability_up"].between(0, 1).all()
            and calibrated["material_move_probability"].between(0, 1).all()
            and calibrated["interval_low"].le(calibrated["interval_high"]).all()
        )
        settings = self.config.forecast
        expected_development = (
            metrics["development_oos_r2"].gt(float(settings["development_gate_r2"]))
            & metrics["development_rank_ic"]
            .abs()
            .gt(float(settings["development_gate_abs_rank_ic"]))
            & metrics["development_null_fdr_q_value"].le(float(settings["development_gate_fdr_q"]))
            & metrics["development_null_confirmation_fdr_q_value"].le(
                float(settings["development_gate_fdr_q"])
            )
            & metrics["development_brier_skill"].gt(float(settings["development_gate_brier_skill"]))
        )
        expected_holdout = (
            metrics["holdout_oos_r2"].gt(float(settings["holdout_gate_r2"]))
            & metrics["holdout_rank_ic"].gt(float(settings["holdout_gate_rank_ic"]))
            & metrics["holdout_brier_skill"].gt(float(settings["holdout_gate_brier_skill"]))
        )
        gate_mismatches = int(
            expected_development.ne(metrics["development_gate"]).sum()
            + expected_holdout.ne(metrics["holdout_confirmed"]).sum()
            + (expected_development & expected_holdout).ne(metrics["live_model_eligible"]).sum()
        )
        self._record(
            "forecast_calibration_and_evidence_gates",
            probabilities_valid and gate_mismatches == 0,
            {
                "calibrated_predictions": len(calibrated),
                "probabilities_valid": probabilities_valid,
                "gate_mismatches": gate_mismatches,
                "development_passes": int(metrics["development_gate"].sum()),
                "live_model_eligible": int(metrics["live_model_eligible"].sum()),
            },
        )

    def _forecast_explainability(self) -> None:
        shap_values = pd.read_parquet(self.config.paths.processed / "forecast_shap_values.parquet")
        usability = pd.read_parquet(
            self.config.paths.processed / "forecast_feature_usability.parquet"
        )
        usable = usability[usability["usable_for_live"]]
        usable_violations = int(
            (
                ~usable["live_model_eligible"]
                | ~usable["strong_group_confirmation"]
                | ~usable["predictively_usable"]
                | ~usable["directionally_stable"]
                | usable["holdout_top_k_frequency"].lt(1.0)
            ).sum()
        )
        max_additivity = float(shap_values["additivity_error"].max())
        max_reproduction = float(shap_values["prediction_reproduction_error"].max())
        self._record(
            "forecast_cross_fitted_shap_and_feature_usability",
            max_additivity < 1e-7 and max_reproduction < 1e-7 and usable_violations == 0,
            {
                "shap_rows": len(shap_values),
                "max_additivity_error": max_additivity,
                "max_prediction_reproduction_error": max_reproduction,
                "usable_features": len(usable),
                "usable_feature_rule_violations": usable_violations,
            },
        )

    def _forecast_live_safety(self) -> None:
        latest = pd.read_parquet(self.config.paths.processed / "latest_ml_forecasts.parquet")
        drivers = pd.read_parquet(
            self.config.paths.processed / "latest_ml_forecast_drivers.parquet"
        )
        live = latest[latest["forecast_status"].eq("LIVE_WATCH")]
        live_violations = int(
            (
                ~live["live_model_eligible"]
                | ~live["live_driver_eligible"]
                | ~live["current_trigger"]
                | live["staleness_business_days"].gt(
                    int(self.config.forecast["max_live_staleness_business_days"])
                )
            ).sum()
        )
        driver_violations = int(
            (drivers["feature_usable_for_live"] & ~drivers["strong_group_confirmation"]).sum()
        )
        self._record(
            "forecast_live_status_and_zero_request_safety",
            live_violations == 0
            and driver_violations == 0
            and latest["databento_requests"].eq(0).all(),
            {
                "latest_rows": len(latest),
                "live_watch_rows": len(live),
                "live_status_violations": live_violations,
                "driver_confirmation_violations": driver_violations,
                "maximum_staleness_business_days": int(latest["staleness_business_days"].max()),
            },
        )

    def _forecast_decision_layer(self) -> None:
        processed = self.config.paths.processed
        candidates = pd.read_parquet(processed / "forecast_candidate_predictions.parquet")
        candidate_metrics = pd.read_parquet(processed / "forecast_candidate_model_metrics.parquet")
        candidate_null = pd.read_parquet(processed / "forecast_candidate_null_distribution.parquet")
        decision = pd.read_parquet(processed / "forecast_decision_metrics.parquet")
        clusters = pd.read_parquet(processed / "forecast_cluster_robustness.parquet")
        features = pd.read_parquet(processed / "forecast_linear_feature_stability.parquet")
        lofo = pd.read_parquet(processed / "forecast_linear_lofo_summary.parquet")
        latest = pd.read_parquet(processed / "latest_decision_forecasts.parquet")
        models = {
            "xgboost",
            "trader_ridge",
            "elastic_net",
            "historical_mean",
            "zero_change",
        }
        predictive_models = {"xgboost", "trader_ridge", "elastic_net"}
        duplicate_predictions = int(
            candidates.duplicated(["model", "target", "horizon", "target_row_id"]).sum()
        )
        expected_null_rows = (
            len(predictive_models)
            * decision[["target", "horizon"]].drop_duplicates().shape[0]
            * 2
            * int(self.config.forecast["null_permutations"])
        )
        winner = (
            candidate_metrics[candidate_metrics["model"].isin(predictive_models)]
            .sort_values(["development_date_equal_mae", "model"])
            .groupby(["target", "horizon"], as_index=False)
            .first()[["target", "horizon", "model"]]
            .rename(columns={"model": "expected_champion"})
        )
        selection = decision.merge(winner, on=["target", "horizon"], how="left")
        selection_violations = int(
            selection["champion_model"].ne(selection["expected_champion"]).sum()
        )
        eligible = decision[decision["decision_model_eligible"]]
        eligibility_violations = int(
            (
                ~eligible["development_gate"]
                | ~eligible["holdout_confirmed"]
                | ~eligible["incremental_edge_confirmed"]
                | ~eligible["cluster_robust"]
                | ~eligible["parsimony_gate"]
                | (
                    eligible["champion_model"].ne("trader_ridge")
                    & ~eligible["broad_feature_set_justified"]
                )
            ).sum()
        )
        usable = features[features["usable_for_decision"]]
        feature_violations = int(
            (
                ~usable["decision_model_eligible"]
                | ~usable["directionally_stable"]
                | ~usable["replicated_feature_confirmation"]
                | ~usable["is_dynamic_driver"]
            ).sum()
        )
        strong = lofo[lofo["strong_feature_confirmation"]]
        strong_eligible_dynamic = features[
            features["strong_feature_confirmation"]
            & features["decision_model_eligible"]
            & features["is_dynamic_driver"]
        ]
        strong_violations = int(
            (~strong["development_promoted"] | ~strong["holdout_delta_mae_ci_low"].gt(0)).sum()
        )
        live = latest[latest["forecast_status"].eq("LIVE_WATCH")]
        live_benchmark_pass = (
            live["natural_benchmark_sensitivity_pass"]
            if "natural_benchmark_sensitivity_pass" in live
            else pd.Series(False, index=live.index, dtype=bool)
        )
        live_violations = int(
            (
                ~live["decision_model_eligible"]
                | ~live_benchmark_pass
                | ~live["live_driver_eligible"]
                | ~live["current_trigger"]
                | live["staleness_business_days"].gt(
                    int(self.config.forecast["max_live_staleness_business_days"])
                )
            ).sum()
        )
        maximum_additivity_error = float(latest["additivity_error"].max())
        candidate_fallback_counts_valid = bool(
            candidate_null["source_fallbacks"].notna().all()
            and candidate_null["source_fallbacks"].ge(0).all()
            and np.isclose(
                candidate_null["source_fallbacks"],
                candidate_null["source_fallbacks"].round(),
            ).all()
        )
        self._record(
            "forecast_decision_benchmarks_clusters_and_lofo",
            bool(
                set(candidates["model"]) == models
                and duplicate_predictions == 0
                and len(candidate_null) == expected_null_rows
                and candidate_fallback_counts_valid
                and selection_violations == 0
                and eligibility_violations == 0
                and feature_violations == 0
                and strong_violations == 0
                and live_violations == 0
                and maximum_additivity_error < 1e-7
                and latest["databento_requests"].eq(0).all()
                and clusters.groupby(["target", "horizon"]).size().eq(10).all()
            ),
            {
                "candidate_prediction_rows": len(candidates),
                "candidate_models": sorted(candidates["model"].unique()),
                "duplicate_predictions": duplicate_predictions,
                "candidate_null_rows": len(candidate_null),
                "expected_candidate_null_rows": expected_null_rows,
                "selection_violations": selection_violations,
                "decision_eligible": len(eligible),
                "eligibility_violations": eligibility_violations,
                "usable_dynamic_features": len(usable),
                "feature_rule_violations": feature_violations,
                "strong_holdout_significant_features_all_tested": len(strong),
                "strong_holdout_significant_eligible_dynamic_features": len(
                    strong_eligible_dynamic
                ),
                "strong_feature_rule_violations": strong_violations,
                "live_watch_rows": len(live),
                "live_status_violations": live_violations,
                "maximum_additivity_error": maximum_additivity_error,
            },
        )

    def run_forecast(self) -> dict[str, Any]:
        self.checks = []
        for operation in (
            self._forecast_source_lineage,
            self._forecast_targets,
            self._forecast_oos_chronology,
            self._forecast_null_tests,
            self._forecast_probabilities_and_gates,
            self._forecast_explainability,
            self._forecast_live_safety,
            self._forecast_decision_layer,
            self._secret_hygiene,
        ):
            operation()
        payload = {"passed": all(check["passed"] for check in self.checks), "checks": self.checks}
        path = self.config.paths.outputs / "forecast_validation.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return payload

    def run(self) -> dict[str, Any]:
        self.checks = []
        for operation in (
            self._point_in_time,
            self._build_provenance,
            self._settlement_reference_dates,
            self._quality_exclusions,
            self._surface_outputs,
            self._signal_leakage,
            self._execution_signal_timing,
            self._candidate_feasibility_semantics,
            self._trade_card_semantics,
            self._secret_hygiene,
        ):
            operation()
        payload = {"passed": all(check["passed"] for check in self.checks), "checks": self.checks}
        path = self.config.paths.outputs / "validation.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return payload
