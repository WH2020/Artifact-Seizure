"""Cross-fit the homogeneous patient-balanced ConvNeXt + Transformer OOF axes.

Each target inner fold is calibrated and thresholded from the other three
folds only.  A final all-OOF calibration/threshold artifact is frozen for a
possible later outer evaluation, but no outer-held waveform, label, or event
interval is read or evaluated by this runner.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Mapping, Sequence
import uuid

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection import (  # noqa: E402
    calibrate_tusz_convnext1d_transformer_oof_v1 as calibration_runtime,
)
from Seizure_Detection import (  # noqa: E402
    run_tusz_convnext1d_end_to_end_single_fold as source_contract,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_oof_calibration_v1 import (  # noqa: E402
    apply_platt_scaler_v1,
    build_crossfit_routes_v1,
    estimate_calibration_peak_bytes_v1,
    fit_platt_scaler_v1,
    load_selected_train_events_v1,
    probability_quantile_grid_v1,
    select_threshold_metric_v1,
    validate_crossfit_axes_v1,
    validate_fold_sequence_boundaries_v1,
)
from Seizure_Detection.prepare_tusz_convnext1d_nested_store import (  # noqa: E402
    FROZEN_TRAIN_EVENTS_SHA256,
)


OUTER_FOLD = 2
INNER_FOLDS = (0, 1, 2, 3)
SEED = 43
MINIMUM_SOURCE_EVENT_SENSITIVITY = 0.80
MAXIMUM_SOURCE_DUTY_CYCLE = 0.10
THRESHOLD_QUANTILE_POINTS = 17
PLATT_CHUNK_ROWS = 131_072
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024
BALANCED_STAGE_SCOPE = "train_only_outer2_balanced_inner_oof_stage_v1"
BALANCED_MANIFEST_SCHEMA = "convnext_transformer_balanced_oof_stage_artifact_v1"
BALANCED_RESULT_SCHEMA = "convnext_transformer_balanced_oof_stage_result_v1"


INPUT_SPECS = (
    calibration_runtime.InputProbabilitySpecV1(
        inner_fold=0,
        directory_name="inner0",
        probability_filename="fused_probabilities.f32.npy",
        expected_manifest_sha256=(
            "96ce365820cc8d03701c32770d799d6cf6188fabc43085e06b1ad2f8a8c36dcf"
        ),
        expected_manifest_schema=BALANCED_MANIFEST_SCHEMA,
        expected_result_schema=BALANCED_RESULT_SCHEMA,
        expected_scope=BALANCED_STAGE_SCOPE,
    ),
    calibration_runtime.InputProbabilitySpecV1(
        inner_fold=1,
        directory_name="inner1",
        probability_filename="fused_probabilities.f32.npy",
        expected_manifest_sha256=(
            "c8916613479fe531b8ec5a7bee74ca09254bc67a20913a4a8587db18b14522bb"
        ),
        expected_manifest_schema=BALANCED_MANIFEST_SCHEMA,
        expected_result_schema=BALANCED_RESULT_SCHEMA,
        expected_scope=BALANCED_STAGE_SCOPE,
    ),
    calibration_runtime.InputProbabilitySpecV1(
        inner_fold=2,
        directory_name="inner2",
        probability_filename="fused_probabilities.f32.npy",
        expected_manifest_sha256=(
            "6e4e4858273b3b12765826b96bcb007cdd27f351fc3a117b65c0e2afb6fc76c5"
        ),
        expected_manifest_schema=BALANCED_MANIFEST_SCHEMA,
        expected_result_schema=BALANCED_RESULT_SCHEMA,
        expected_scope=BALANCED_STAGE_SCOPE,
    ),
    calibration_runtime.InputProbabilitySpecV1(
        inner_fold=3,
        directory_name="inner3",
        probability_filename="fused_probabilities.f32.npy",
        expected_manifest_sha256=(
            "7e659e16829138255a7019cac04aae9aff8cadf5613f5e123f670973e8309b4d"
        ),
        expected_manifest_schema=BALANCED_MANIFEST_SCHEMA,
        expected_result_schema=BALANCED_RESULT_SCHEMA,
        expected_scope=BALANCED_STAGE_SCOPE,
    ),
)


DEFAULT_INPUT_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "balanced_oof_v1_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "balanced_oof_crossfit_calibration_v1_seed43"
)


_RUN_CONTRACT = {
    "schema_version": "convnext1d_balanced_oof_crossfit_run_contract_v1",
    "scope": "train_only_outer2_balanced_oof_crossfit_v1",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "inner_folds": list(INNER_FOLDS),
    "seed": SEED,
    "homogeneous_parent_training_protocol": True,
    "calibration": "leave_one_inner_fold_out_monotone_platt_v1",
    "threshold_selection": (
        "source_three_folds_only_event_sensitivity_0p80_duty_0p10_v1"
    ),
    "threshold_quantile_points": THRESHOLD_QUANTILE_POINTS,
    "target_fold_used_for_own_calibration": False,
    "target_fold_used_for_own_threshold": False,
    "outer_final_calibrator_fit_on_all_oof": True,
    "outer_final_threshold_fit_on_all_oof": True,
    "outer_final_operating_point_evaluated": False,
    "training_performed": False,
    "model_scoring_performed": False,
    "model_checkpoints_opened": False,
    "waveforms_read": False,
    "future_dependency_samples_added": 0,
    "candidate_gate_used": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "outer_held_accessed": False,
    "outer_held_interval_values_used": False,
    "dev_eval_accessed": False,
    "require_guard_present": False,
    "comparative_xgboost_gate_assessed": False,
    "promotable": False,
    "input_manifest_sha256": {
        str(spec.inner_fold): spec.expected_manifest_sha256 for spec in INPUT_SPECS
    },
    "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
    "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
}


def build_dry_run_contract() -> dict[str, object]:
    return json.loads(_canonical(_RUN_CONTRACT).decode("utf-8"))


def decide_model_only_gate_v1(
    *,
    event_sensitivity: float,
    duty_cycle: float,
    all_source_threshold_gates_passed: bool,
    resource_hard_passed: bool,
    complete_crossfit_axis: bool,
) -> dict[str, object]:
    values = np.asarray([event_sensitivity, duty_cycle], dtype=np.float64)
    if (
        not np.isfinite(values).all()
        or not 0.0 <= float(event_sensitivity) <= 1.0
        or not 0.0 <= float(duty_cycle) <= 1.0
        or not all(
            isinstance(value, bool)
            for value in (
                all_source_threshold_gates_passed,
                resource_hard_passed,
                complete_crossfit_axis,
            )
        )
    ):
        raise ValueError("model-only gate inputs are invalid")
    checks = {
        "event_sensitivity_at_least_0p80": bool(event_sensitivity >= 0.80),
        "duty_cycle_at_most_0p10": bool(duty_cycle <= 0.10),
        "all_source_threshold_gates_passed": all_source_threshold_gates_passed,
        "resource_hard_passed": resource_hard_passed,
        "complete_crossfit_axis": complete_crossfit_axis,
    }
    passed = all(checks.values())
    return {
        "schema_version": "convnext1d_balanced_oof_model_only_gate_v1",
        **checks,
        "passed": passed,
        "decision": (
            "balanced_oof_model_only_gate_pass"
            if passed
            else "controlled_reject_balanced_oof_model_only_gate"
        ),
        "comparative_xgboost_gate_assessed": False,
        "comparative_tcn_gate_assessed": False,
    }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_paths(paths: Mapping[str, Path]) -> dict[str, str]:
    return {name: _sha256(path) for name, path in sorted(paths.items())}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _code_paths() -> dict[str, Path]:
    return {
        "balanced_calibrator": Path(__file__).resolve(),
        "calibration_primitives": (
            SCRIPT_DIR / "optimized_pipeline" / "convnext1d_oof_calibration_v1.py"
        ),
        "metric_runtime": (
            SCRIPT_DIR / "calibrate_tusz_convnext1d_transformer_oof_v1.py"
        ),
    }


def _source_paths(input_root: Path) -> dict[str, Path]:
    paths = {
        f"inner{spec.inner_fold}_manifest": (
            input_root / spec.directory_name / "manifest.json"
        )
        for spec in INPUT_SPECS
    }
    paths.update(
        {
            "timeline_schema": source_contract.DEFAULT_TIMELINE_STORE / "schema.json",
            "train_events": source_contract.DEFAULT_TRAIN_EVENTS,
        }
    )
    return paths


def _runtime() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "device": "cpu",
    }


def run(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    input_root = Path(input_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite balanced calibration: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    store = None
    inputs: dict[int, dict[str, object]] = {}
    try:
        code_at_start = _hash_paths(_code_paths())
        source_paths = _source_paths(input_root)
        source_at_start = _hash_paths(source_paths)
        if source_at_start["train_events"] != FROZEN_TRAIN_EVENTS_SHA256:
            raise ValueError("train event truth fingerprint drift")
        _progress("balanced_crossfit_input_authentication_started")
        for spec in INPUT_SPECS:
            inputs[spec.inner_fold] = calibration_runtime._authenticate_input_v1(
                spec, input_root=input_root
            )
        rows_by_fold = {fold: inputs[fold]["rows"] for fold in INNER_FOLDS}
        probabilities_by_fold = {
            fold: inputs[fold]["probabilities"] for fold in INNER_FOLDS
        }

        store = load_train_timeline_store(
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        )
        axis_audit = validate_crossfit_axes_v1(
            rows_by_fold,
            timeline_patient_codes=store.patient_codes,
            timeline_outer_folds=store.outer_folds,
            excluded_outer_fold=OUTER_FOLD,
        )
        sequence_audit = {
            str(fold): validate_fold_sequence_boundaries_v1(
                rows_by_fold[fold], timeline_record_codes=store.record_codes
            )
            for fold in INNER_FOLDS
        }
        labels_by_fold = {
            fold: np.asarray(store.labels[rows_by_fold[fold]], dtype=np.int8)
            for fold in INNER_FOLDS
        }
        records_by_fold = {
            fold: set(
                int(value)
                for value in np.unique(store.record_codes[rows_by_fold[fold]])
            )
            for fold in INNER_FOLDS
        }
        selected_record_codes = set().union(*records_by_fold.values())
        selected_records = {
            str(record["record_id"]): (
                str(record["patient_id"]),
                int(record["record_code"]),
                float(record["duration_seconds"]),
            )
            for record in store.records
            if int(record["record_code"]) in selected_record_codes
        }
        known_record_patients = {
            str(record["record_id"]): str(record["patient_id"])
            for record in store.records
        }
        true_events, truth_audit = load_selected_train_events_v1(
            source_contract.DEFAULT_TRAIN_EVENTS,
            expected_sha256=FROZEN_TRAIN_EVENTS_SHA256,
            selected_records=selected_records,
            known_record_patients=known_record_patients,
        )
        events_by_fold = {
            fold: calibration_runtime._events_for_records(
                true_events, records_by_fold[fold]
            )
            for fold in INNER_FOLDS
        }
        if not true_events or any(not events_by_fold[fold] for fold in INNER_FOLDS):
            raise ValueError("balanced crossfit event truth coverage is incomplete")
        event_counts = {fold: len(events_by_fold[fold]) for fold in INNER_FOLDS}
        _progress(
            "balanced_crossfit_input_authentication_complete",
            rows=axis_audit["union_rows"],
            patients=axis_audit["union_patients"],
            events=len(true_events),
            event_counts=event_counts,
        )

        crossfit: dict[str, dict[str, object]] = {}
        calibrated_by_fold: dict[int, np.ndarray] = {}
        decisions_by_fold: dict[int, np.ndarray] = {}
        crossfit_started = time.perf_counter()
        for route in build_crossfit_routes_v1(INNER_FOLDS):
            target = route.target_fold
            fold_started = time.perf_counter()
            _progress(
                "balanced_crossfit_target_started",
                target_fold=target,
                source_folds=list(route.source_folds),
            )
            scaler = fit_platt_scaler_v1(
                tuple(probabilities_by_fold[fold] for fold in route.source_folds),
                tuple(labels_by_fold[fold] for fold in route.source_folds),
                chunk_rows=PLATT_CHUNK_ROWS,
            )
            source_calibrated = {
                fold: apply_platt_scaler_v1(probabilities_by_fold[fold], scaler)
                for fold in route.source_folds
            }
            source_rows, source_probabilities = calibration_runtime._combine_fold_values(
                route.source_folds,
                rows_by_fold,
                source_calibrated,
                value_dtype=np.dtype("<f4"),
            )
            source_events = sorted(
                event
                for fold in route.source_folds
                for event in events_by_fold[fold]
            )
            threshold_grid = probability_quantile_grid_v1(
                source_probabilities,
                quantile_points=THRESHOLD_QUANTILE_POINTS,
            )
            metric_grid = calibration_runtime._evaluate_threshold_grid(
                store,
                source_rows,
                source_probabilities,
                source_events,
                threshold_grid,
            )
            selection = select_threshold_metric_v1(
                metric_grid,
                minimum_event_sensitivity=MINIMUM_SOURCE_EVENT_SENSITIVITY,
                maximum_duty_cycle=MAXIMUM_SOURCE_DUTY_CYCLE,
            )
            target_probabilities = apply_platt_scaler_v1(
                probabilities_by_fold[target], scaler
            )
            target_threshold = float(selection["threshold"])
            target_metrics = calibration_runtime._evaluate_operating_point(
                store,
                rows_by_fold[target],
                target_probabilities,
                true_events=events_by_fold[target],
                alarm_config=calibration_runtime._base_alarm(target_threshold),
                include_per_patient=False,
            )
            target_decisions = np.asarray(
                target_probabilities >= target_threshold, dtype=np.uint8
            )
            target_decisions.flags.writeable = False
            calibrated_by_fold[target] = target_probabilities
            decisions_by_fold[target] = target_decisions
            crossfit[str(target)] = {
                "schema_version": "convnext1d_balanced_crossfit_target_v1",
                "target_fold": target,
                "source_folds": list(route.source_folds),
                "target_fold_used_for_calibration": False,
                "target_fold_used_for_threshold": False,
                "calibrator": asdict(scaler),
                "threshold_grid": metric_grid,
                "selection": selection,
                "target_metrics": target_metrics,
                "target_projection": calibration_runtime._metric_projection(
                    target_metrics
                ),
                "elapsed_seconds": time.perf_counter() - fold_started,
            }
            _progress(
                "balanced_crossfit_target_complete",
                target_fold=target,
                threshold=target_threshold,
                source_gate_passed=selection["joint_gate_passed"],
                event_sensitivity=target_metrics["event"]["event_sensitivity"],
                false_alarms_per_hour=target_metrics["event"][
                    "false_alarms_per_hour"
                ],
                duty_cycle=target_metrics["event"]["alarm_duty_cycle"],
            )
            del source_rows, source_probabilities, source_calibrated
            gc.collect()
        crossfit_elapsed = time.perf_counter() - crossfit_started

        union_rows = np.flatnonzero(
            np.asarray(store.outer_folds) != OUTER_FOLD
        ).astype(np.int64)
        union_calibrated_probabilities = calibration_runtime._pool_values_on_axis(
            union_rows,
            rows_by_fold,
            calibrated_by_fold,
            value_dtype=np.dtype("<f4"),
        )
        union_decisions = calibration_runtime._pool_values_on_axis(
            union_rows,
            rows_by_fold,
            decisions_by_fold,
            value_dtype=np.dtype("u1"),
        )
        pooled_started = time.perf_counter()
        pooled_metrics = calibration_runtime._evaluate_operating_point(
            store,
            union_rows,
            union_decisions,
            true_events=true_events,
            alarm_config=calibration_runtime._base_alarm(0.5),
            include_per_patient=True,
        )
        pooled_labels = np.asarray(store.labels[union_rows], dtype=np.int8)
        pooled_metrics["probability"] = calibration_runtime._exact_probability_summary(
            pooled_labels, union_calibrated_probabilities
        )
        pooled_projection = calibration_runtime._metric_projection(pooled_metrics)
        pooled_patient_distribution = calibration_runtime._patient_distribution(
            pooled_metrics
        )
        pooled_elapsed = time.perf_counter() - pooled_started

        freeze_started = time.perf_counter()
        final_scaler = fit_platt_scaler_v1(
            tuple(probabilities_by_fold[fold] for fold in INNER_FOLDS),
            tuple(labels_by_fold[fold] for fold in INNER_FOLDS),
            chunk_rows=PLATT_CHUNK_ROWS,
        )
        final_calibrated_by_fold = {
            fold: apply_platt_scaler_v1(probabilities_by_fold[fold], final_scaler)
            for fold in INNER_FOLDS
        }
        final_rows, final_probabilities = calibration_runtime._combine_fold_values(
            INNER_FOLDS,
            rows_by_fold,
            final_calibrated_by_fold,
            value_dtype=np.dtype("<f4"),
        )
        if not np.array_equal(final_rows, union_rows):
            raise RuntimeError("final frozen source axis differs from OOF union")
        final_threshold_grid = probability_quantile_grid_v1(
            final_probabilities,
            quantile_points=THRESHOLD_QUANTILE_POINTS,
        )
        final_metric_grid = calibration_runtime._evaluate_threshold_grid(
            store,
            final_rows,
            final_probabilities,
            true_events,
            final_threshold_grid,
        )
        final_selection = select_threshold_metric_v1(
            final_metric_grid,
            minimum_event_sensitivity=MINIMUM_SOURCE_EVENT_SENSITIVITY,
            maximum_duty_cycle=MAXIMUM_SOURCE_DUTY_CYCLE,
        )
        frozen_outer_operating_point = {
            "schema_version": "convnext1d_balanced_outer_frozen_operating_point_v1",
            "fit_partition": "complete_outer2_training_crossfit_oof",
            "calibrator": asdict(final_scaler),
            "threshold_grid": final_metric_grid,
            "selection": final_selection,
            "outer_fold": OUTER_FOLD,
            "outer_held_accessed": False,
            "outer_held_operating_point_evaluated": False,
            "usable_for_future_outer_scoring": bool(
                final_selection["joint_gate_passed"]
            ),
        }
        freeze_elapsed = time.perf_counter() - freeze_started

        memory_estimate = estimate_calibration_peak_bytes_v1(
            total_rows=int(union_rows.size),
            largest_fold_rows=max(
                int(np.asarray(rows_by_fold[fold]).size) for fold in INNER_FOLDS
            ),
            chunk_rows=PLATT_CHUNK_ROWS,
        )
        resource = monitor.finish()
        monitor_finished = True
        rss_delta = int(resource["sampled_peak_rss_delta_bytes"])
        resource.update(
            {
                "preferred_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
                "hard_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
                "preferred_passed": rss_delta <= PREFERRED_RSS_DELTA_BYTES,
                "hard_passed": rss_delta < HARD_RSS_DELTA_BYTES,
                "estimate": memory_estimate,
            }
        )
        code_at_end = _hash_paths(_code_paths())
        source_at_end = _hash_paths(source_paths)
        if code_at_end != code_at_start or source_at_end != source_at_start:
            raise RuntimeError("balanced calibration source drift during run")

        all_source_gates = all(
            bool(crossfit[str(fold)]["selection"]["joint_gate_passed"])
            for fold in INNER_FOLDS
        )
        model_only_gate = decide_model_only_gate_v1(
            event_sensitivity=float(pooled_projection["event_sensitivity"]),
            duty_cycle=float(pooled_projection["duty_cycle"]),
            all_source_threshold_gates_passed=all_source_gates,
            resource_hard_passed=bool(resource["hard_passed"]),
            complete_crossfit_axis=bool(axis_audit["union_exact"]),
        )
        if model_only_gate["passed"]:
            decision = "controlled_hold_model_only_pass_comparative_baseline_not_run"
        else:
            decision = "controlled_reject_balanced_oof_model_only_gate"

        result = {
            "schema_version": "convnext1d_balanced_oof_crossfit_result_v1",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_folds": list(INNER_FOLDS),
            "seed": SEED,
            "model_family": "causal_convnext1d_tiny_transformer_maximum_fusion",
            "decision": decision,
            "promotable": False,
            "formal_comparative_acceptance_assessable": False,
            "formal_comparative_acceptance_blocker": (
                "user_directed_model_only_run_did_not_access_xgboost_or_tcn_baselines"
            ),
            "run_contract": build_dry_run_contract(),
            "input_artifacts": {
                str(fold): inputs[fold]["audit"] for fold in INNER_FOLDS
            },
            "axis_audit": axis_audit,
            "sequence_boundary_audit": sequence_audit,
            "truth_audit": truth_audit,
            "event_counts_by_fold": {
                str(fold): event_counts[fold] for fold in INNER_FOLDS
            },
            "crossfit": crossfit,
            "pooled": {
                "metrics": pooled_metrics,
                "projection": pooled_projection,
                "patient_distribution": pooled_patient_distribution,
                "model_only_gate": model_only_gate,
            },
            "frozen_outer_operating_point": frozen_outer_operating_point,
            "causality": {
                "probability_transform": (
                    "row_local_monotone_logit_affine_sigmoid"
                ),
                "future_dependency_samples_added": 0,
                "postprocessing": (
                    "causal_1_of_1_vote_merge_gap_0_refractory_30s"
                ),
                "target_fold_used_for_own_fit": False,
            },
            "external_access": {
                "candidate_gate_used": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "outer_held_accessed": False,
                "outer_held_interval_values_used": False,
                "dev_eval_accessed": False,
            },
            "resource": resource,
            "provenance": {
                "code_sha256_at_start": code_at_start,
                "code_sha256_at_end": code_at_end,
                "source_sha256_at_start": source_at_start,
                "source_sha256_at_end": source_at_end,
                "drift_detected": False,
            },
            "runtime": _runtime(),
            "phase_timing": {
                "crossfit_seconds": crossfit_elapsed,
                "pooled_evaluation_seconds": pooled_elapsed,
                "final_freeze_seconds": freeze_elapsed,
                "total_elapsed_seconds": time.perf_counter() - started,
            },
        }
        comparison = {
            "schema_version": "causal_seizure_confirmation_comparison_v1",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_fold": None,
            "evaluation_partition": "balanced_cross_fitted_outer2_train_oof",
            "model_family": result["model_family"],
            "operator": "maximum_then_leave_one_inner_fold_out_platt",
            "threshold": {
                "per_target_fold": {
                    key: value["selection"]["threshold"]
                    for key, value in crossfit.items()
                },
                "target_fold_used_for_selection": False,
                "outer_final_frozen_threshold": final_selection["threshold"],
                "outer_final_evaluated": False,
            },
            "metrics": pooled_projection,
            "patient_distribution": pooled_patient_distribution,
            "model_only_gate": model_only_gate,
            "comparative_xgboost_gate_assessed": False,
            "comparative_tcn_gate_assessed": False,
            "parameter_count": 105_122,
            "resource": resource,
            "candidate_gate_used": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "outer_held_accessed": False,
            "promotable": False,
            "decision": decision,
        }

        _write_npy(staging / "row_indices.i64.npy", union_rows.astype("<i8"))
        _write_npy(
            staging / "crossfit_calibrated_probabilities.f32.npy",
            union_calibrated_probabilities.astype("<f4"),
        )
        _write_npy(
            staging / "crossfit_decisions.u8.npy", union_decisions.astype("u1")
        )
        _write_json(staging / "frozen_outer_operating_point.json", frozen_outer_operating_point)
        _write_json(staging / "result.json", result)
        _write_json(staging / "comparison_result.json", comparison)
        artifacts = {
            path.name: _sha256(path)
            for path in sorted(staging.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_balanced_oof_crossfit_artifact_v1",
            "scope": _RUN_CONTRACT["scope"],
            "decision": decision,
            "promotable": False,
            "model_only_gate_passed": bool(model_only_gate["passed"]),
            "comparative_xgboost_gate_assessed": False,
            "result_sha256": artifacts["result.json"],
            "comparison_result_sha256": artifacts["comparison_result.json"],
            "frozen_outer_operating_point_sha256": artifacts[
                "frozen_outer_operating_point.json"
            ],
            "artifacts_sha256": artifacts,
            "input_manifest_sha256": _RUN_CONTRACT["input_manifest_sha256"],
            "resource": resource,
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "balanced_crossfit_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=decision,
            model_only_gate_passed=model_only_gate["passed"],
            event_sensitivity=pooled_projection["event_sensitivity"],
            false_alarms_per_hour=pooled_projection["false_alarms_per_hour"],
            duty_cycle=pooled_projection["duty_cycle"],
        )
        return result
    except Exception as error:
        failure = {
            "schema_version": "convnext1d_balanced_oof_crossfit_failure_v1",
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.perf_counter() - started,
            "outer_held_accessed": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "dev_eval_accessed": False,
        }
        try:
            _write_json(staging / "failure.json", failure)
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
        except OSError:
            pass
        raise
    finally:
        if not monitor_finished:
            monitor.__exit__()
        if store is not None:
            store.close()
        for artifact in inputs.values():
            for key in ("rows", "probabilities"):
                value = artifact.get(key)
                if isinstance(value, np.ndarray):
                    calibration_runtime._close_memmap(value)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-contract", action="store_true")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run_contract:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    run(args.output_dir, input_root=args.input_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
