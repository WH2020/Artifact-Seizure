"""Evaluate fixed ConvNeXt/CNN+Transformer late fusion on one train inner fold.

This runner performs no fitting and never opens model weights or waveforms.  It
authenticates two already-scored train-only inner-held artifacts, applies the
predeclared row-local min/mean/max operators, and remains permanently
nonpromotable because the same inner fold has already informed prior routing.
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

from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    evaluate_timeline_partition,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_late_fusion_v1 import (
    FIXED_FUSION_OPERATORS_V1,
    FusionGateV1,
    ProbabilityArtifactSpecV1,
    authenticate_probability_artifact_metadata_v1,
    fuse_probabilities_v1,
    load_probability_payload_v1,
    select_fixed_fusion_diagnostic_v1,
    validate_aligned_probability_axes_v1,
    validate_exact_inner_held_scope_v1,
)
from Seizure_Detection.optimized_pipeline.postprocessing import AlarmConfig
from Seizure_Detection.train_tusz_convnext1d_transformer_inner_ablation_v1 import (
    derive_inner_partition,
    filter_inner_held_true_events,
    select_diagnostic_threshold_row,
)


OUTER_FOLD = 2
INNER_FOLD = 1
SEED = 43
PREFERRED_RSS_DELTA_BYTES = 128 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 256 * 1024 * 1024
PURE_CONVNEXT_DIR = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "inner1_event_sampling_ablation_v3_seed43"
)
TRANSFORMER_DIR = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner1_diagnostic_v2_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner1_fixed_late_fusion_v1_seed43"
)


PURE_CONVNEXT_SPEC = ProbabilityArtifactSpecV1(
    name="causal_convnext_event_sampling_v3",
    directory=PURE_CONVNEXT_DIR,
    expected_manifest_sha256=(
        "5cceb87078c5a95ae29f5297d226553d14b862f6e65302b3e1e5e17998b0596f"
    ),
    expected_manifest_schema="convnext1d_event_sampling_ablation_artifact_v3",
    expected_result_schema="convnext1d_event_sampling_ablation_result_v3",
    expected_scope="train_only_outer2_inner1_event_sampling_ablation_v3",
)
TRANSFORMER_SPEC = ProbabilityArtifactSpecV1(
    name="cnn_tiny_transformer_v2",
    directory=TRANSFORMER_DIR,
    expected_manifest_sha256=(
        "32e94008cba86f7b43cc1203122b82bb740c1abd527e1035a8b8668670b6a2fd"
    ),
    expected_manifest_schema="cnn_transformer_inner_diagnostic_artifact_v2",
    expected_result_schema="unified_confirmation_result_v1",
    expected_scope="train_only_outer2_inner1_cnn_transformer_diagnostic_v2",
)


_RUN_CONTRACT = {
    "schema_version": "fixed_late_fusion_run_contract_v1",
    "scope": "train_only_outer2_inner1_fixed_late_fusion_v1",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "inner_fold": INNER_FOLD,
    "seed": SEED,
    "operator_names": [spec.name for spec in FIXED_FUSION_OPERATORS_V1],
    "operator_formulas": {
        "minimum": "min(p_convnext,p_transformer)",
        "arithmetic_mean": "0.5*(p_convnext+p_transformer)",
        "maximum": "max(p_convnext,p_transformer)",
    },
    "operator_family_frozen_before_payload_open": True,
    "training_performed": False,
    "operator_fitting_performed": False,
    "operator_calibration_performed": False,
    "held_probabilities_used_for_training": False,
    "same_inner_repeated_tuning": True,
    "promotable": False,
    "outer_held_waveforms_read": False,
    "outer_held_scores_computed": False,
    "outer_held_truth_used": False,
    "candidate_gate_used": False,
    "xgboost_role": "comparison_metadata_only_not_model_input_or_gate",
    "xgboost_scores_accessed": False,
    "tcn_accessed": False,
    "dev_eval_accessed": False,
    "threshold_grid": "fixed_0_to_1_step_0p005_plus_101_score_quantiles",
    "decision_time_semantics": "window_end_available_time_no_backfill",
    "event_merge_gap_seconds": 0.0,
    "refractory_seconds": 30.0,
    "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
    "hard_rss_delta_limit_bytes": HARD_RSS_DELTA_BYTES,
}


def build_dry_run_contract() -> dict[str, object]:
    """Return a detached copy of the immutable no-training contract."""

    return json.loads(json.dumps(_RUN_CONTRACT))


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
    path.write_bytes(_canonical(value))


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)


def _close_memmaps_v1(values: Sequence[np.ndarray]) -> None:
    """Release read-only NPY handles explicitly for Windows/reused processes."""

    seen: set[int] = set()
    for value in reversed(tuple(values)):
        mmap = getattr(value, "_mmap", None)
        if mmap is not None and id(mmap) not in seen and not mmap.closed:
            mmap.close()
            seen.add(id(mmap))


def _build_resource_evidence(
    raw_resource: Mapping[str, object], *, rows_count: int
) -> dict[str, object]:
    """Make the task-local 256 MiB hard gate the unambiguous passed field."""

    delta = int(raw_resource["sampled_peak_rss_delta_bytes"])
    monitor_passed = bool(raw_resource.get("passed", False))
    preferred_passed = delta <= PREFERRED_RSS_DELTA_BYTES
    hard_passed = delta < HARD_RSS_DELTA_BYTES
    return {
        **dict(raw_resource),
        "monitor_512mib_passed": monitor_passed,
        "monitor_512mib_limit_bytes": int(
            raw_resource.get("max_sampled_peak_rss_delta_bytes", 512 * 1024 * 1024)
        ),
        "passed": hard_passed,
        "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
        "preferred_resource_passed": preferred_passed,
        "hard_resource_passed": hard_passed,
        "added_trainable_parameters": 0,
        "input_probability_memmap_bytes": int(rows_count) * 2 * 4,
        "peak_single_fused_activation_bytes": int(rows_count) * 4,
    }


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _runtime() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
        "device": "cpu_probability_fusion_only",
    }


def _identifier_sha256(values: Sequence[object] | set[object]) -> str:
    return hashlib.sha256(_canonical(sorted(str(value) for value in values))).hexdigest()


def _row_axis_sha256(rows: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(rows, dtype="<i8").tobytes(order="C")
    ).hexdigest()


def _base_alarm(threshold: float) -> AlarmConfig:
    return AlarmConfig(
        seizure_threshold=float(threshold),
        artifact_suppression=0.0,
        seizure_override_threshold=0.9,
        vote_window=1,
        votes_required=1,
        min_alarm_seconds=1.0,
        merge_gap_seconds=0.0,
        refractory_seconds=30.0,
    )


def _threshold_candidates(probabilities: np.ndarray) -> tuple[float, ...]:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("threshold probabilities must be a finite nonempty vector")
    fixed = np.linspace(0.0, 1.0, 201)
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, 101))
    return tuple(sorted({float(value) for value in np.concatenate((fixed, quantiles))}))


def _evaluate_grid(
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    true_events: Sequence[object],
) -> list[dict[str, float]]:
    grid: list[dict[str, float]] = []
    for threshold in _threshold_candidates(probabilities):
        metrics = evaluate_timeline_partition(
            store,
            rows,
            probabilities,
            true_events=true_events,
            alarm_config=_base_alarm(threshold),
            early_detection_tolerance_seconds=30.0,
        )
        event = metrics["event"]
        grid.append(
            {
                "threshold": float(threshold),
                "event_sensitivity": float(event["event_sensitivity"]),
                "false_alarms_per_hour": float(event["false_alarms_per_hour"]),
                "duty_cycle": float(event["alarm_duty_cycle"]),
            }
        )
    return grid


def _artifact_evidence(artifact: object) -> dict[str, object]:
    result = artifact.result
    return {
        "name": artifact.name,
        "directory": str(artifact.directory.relative_to(REPO_ROOT)),
        "manifest_sha256": artifact.manifest_sha256,
        "result_sha256": artifact.result_sha256,
        "row_indices_sha256": artifact.row_indices_sha256,
        "probabilities_sha256": artifact.probabilities_sha256,
        "schema_version": result["schema_version"],
        "scope": result["scope"],
        "decision": result["decision"],
        "promotable": False,
        "candidate_gate_used": False,
        "xgboost_scores_accessed": False,
        "tcn_accessed": False,
        "outer_held_accessed": False,
        "future_samples_read": int(result["training"]["future_samples_read"]),
    }


def _build_partition_evidence(
    *,
    partition: object,
    inner_held_record_ids: set[str],
    outer_held_record_ids: set[str],
    row_indices: np.ndarray,
    true_events: Sequence[object],
) -> dict[str, object]:
    event_rows = [
        {
            "record_id": str(getattr(event, "record_id", "")),
            "start_seconds": getattr(event, "start_seconds", None),
            "end_seconds": getattr(event, "end_seconds", None),
        }
        for event in true_events
    ]
    return {
        "schema_version": "fixed_late_fusion_partition_evidence_v1",
        "inner_train_patients": len(partition.inner_train_patients),
        "inner_train_patient_ids_sha256": _identifier_sha256(
            partition.inner_train_patients
        ),
        "inner_held_patients": len(partition.inner_held_patients),
        "inner_held_patient_ids_sha256": _identifier_sha256(
            partition.inner_held_patients
        ),
        "outer_held_patients": len(partition.outer_held_patients),
        "outer_held_patient_ids_sha256": _identifier_sha256(
            partition.outer_held_patients
        ),
        "inner_held_records": len(inner_held_record_ids),
        "inner_held_record_ids_sha256": _identifier_sha256(
            inner_held_record_ids
        ),
        "outer_held_records": len(outer_held_record_ids),
        "outer_held_record_ids_sha256": _identifier_sha256(
            outer_held_record_ids
        ),
        "scored_rows": int(row_indices.size),
        "scored_rows_sha256": _row_axis_sha256(row_indices),
        "inner_held_true_events": len(event_rows),
        "inner_held_true_events_sha256": hashlib.sha256(
            _canonical(event_rows)
        ).hexdigest(),
        "probability_payloads_opened_before_full_truth_authentication": True,
        "full_train_truth_file_authenticated": True,
        "inner_held_truth_filtered_before_metrics": True,
        "outer_held_truth_used": False,
        "outer_held_waveforms_read": False,
        "outer_held_scores_computed": False,
    }


def _code_paths() -> dict[str, Path]:
    pipeline = SCRIPT_DIR / "optimized_pipeline"
    return {
        "late_fusion_runner": Path(__file__).resolve(),
        "late_fusion_helper": pipeline / "convnext1d_transformer_late_fusion_v1.py",
        "timeline_store": pipeline / "convnext1d_end_to_end.py",
        "metric_helpers": pipeline / "convnext1d_end_to_end_single_fold_v2.py",
        "metrics": pipeline / "metrics.py",
        "postprocessing": pipeline / "postprocessing.py",
        "source_contract": SCRIPT_DIR / "run_tusz_convnext1d_end_to_end_single_fold.py",
        "partition_contract": (
            SCRIPT_DIR / "train_tusz_convnext1d_transformer_inner_ablation_v1.py"
        ),
    }


def _nontruth_source_paths() -> dict[str, Path]:
    timeline = source_contract.DEFAULT_TIMELINE_STORE
    paths = {
        "fold_manifest": source_contract.DEFAULT_FOLD_MANIFEST,
        "convnext_manifest": PURE_CONVNEXT_DIR / "manifest.json",
        "convnext_result": PURE_CONVNEXT_DIR / "result.json",
        "convnext_rows": PURE_CONVNEXT_DIR / "row_indices.i64.npy",
        "convnext_probabilities": PURE_CONVNEXT_DIR / "probabilities.f32.npy",
        "transformer_manifest": TRANSFORMER_DIR / "manifest.json",
        "transformer_result": TRANSFORMER_DIR / "result.json",
        "transformer_rows": TRANSFORMER_DIR / "row_indices.i64.npy",
        "transformer_probabilities": TRANSFORMER_DIR / "probabilities.f32.npy",
    }
    for name in (
        "schema.json",
        "outer_fold.i8",
        "patient_code.u16",
        "record_code.u16",
        "starts.f64",
        "records.jsonl",
    ):
        paths[f"timeline_{name}"] = timeline / name
    return paths


def _truth_source_paths() -> dict[str, Path]:
    return {
        "timeline_labels.i8": source_contract.DEFAULT_TIMELINE_STORE / "labels.i8",
        "train_audit": source_contract.DEFAULT_TRAIN_AUDIT,
        "train_durations": source_contract.DEFAULT_TRAIN_DURATIONS,
        "train_events": source_contract.DEFAULT_TRAIN_EVENTS,
    }


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    """Run the bounded no-training diagnostic and atomically publish evidence."""

    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite fixed late-fusion result: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    resource = None
    store = None
    probability_memmaps: list[np.ndarray] = []
    try:
        code_paths = _code_paths()
        nontruth_paths = _nontruth_source_paths()
        code_at_start = _hash_paths(code_paths)
        nontruth_at_start = _hash_paths(nontruth_paths)

        _progress("late_fusion_metadata_authentication_started")
        convnext_artifact = authenticate_probability_artifact_metadata_v1(
            PURE_CONVNEXT_SPEC
        )
        transformer_artifact = authenticate_probability_artifact_metadata_v1(
            TRANSFORMER_SPEC
        )
        convnext_rows, convnext_probabilities = load_probability_payload_v1(
            convnext_artifact
        )
        transformer_rows, transformer_probabilities = load_probability_payload_v1(
            transformer_artifact
        )
        probability_memmaps.extend(
            (
                convnext_rows,
                convnext_probabilities,
                transformer_rows,
                transformer_probabilities,
            )
        )
        axis_audit = validate_aligned_probability_axes_v1(
            convnext_rows,
            convnext_probabilities,
            transformer_rows,
            transformer_probabilities,
        )
        fusion_started = time.perf_counter()
        fused_by_operator = {
            spec.name: fuse_probabilities_v1(
                spec.name, convnext_probabilities, transformer_probabilities
            )
            for spec in FIXED_FUSION_OPERATORS_V1
        }
        fusion_elapsed = time.perf_counter() - fusion_started
        _progress(
            "late_fusion_probability_scoring_complete",
            rows=int(convnext_rows.size),
            operators=len(fused_by_operator),
            elapsed_seconds=fusion_elapsed,
        )

        # Dataset truth is intentionally opened only after all fused scores exist.
        store = load_train_timeline_store(
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        )
        fold = source_contract._load_json(
            source_contract.DEFAULT_FOLD_MANIFEST,
            source_contract.FROZEN_SOURCE_SHA256["fold_manifest"],
            "frozen patient fold manifest",
        )
        inner_assignment, outer_training, outer_held = source_contract._validate_outer_manifest(
            fold, store
        )
        patient_codes = source_contract._patient_code_map(store)
        partition = derive_inner_partition(
            inner_assignment=inner_assignment,
            outer_training=outer_training,
            outer_held=outer_held,
            patient_codes=patient_codes,
        )
        scope_audit = validate_exact_inner_held_scope_v1(
            convnext_rows,
            timeline_patient_codes=store.patient_codes,
            inner_held_codes=partition.inner_held_codes,
            outer_held_codes=partition.outer_held_codes,
        )
        truth_paths = _truth_source_paths()
        truth_at_start = _hash_paths(truth_paths)
        _audit, _edf_root, all_true_events = source_contract._load_bound_train_sources(
            store,
            source_contract.DEFAULT_TRAIN_AUDIT,
            source_contract.DEFAULT_TRAIN_DURATIONS,
            source_contract.DEFAULT_TRAIN_EVENTS,
        )
        inner_held_record_ids = {
            str(int(record["record_code"]))
            for record in store.records
            if int(record["patient_code"]) in partition.inner_held_codes
        }
        outer_held_record_ids = {
            str(int(record["record_code"]))
            for record in store.records
            if int(record["patient_code"]) in partition.outer_held_codes
        }
        inner_held_true_events = filter_inner_held_true_events(
            all_true_events,
            inner_held_record_ids=inner_held_record_ids,
            outer_held_record_ids=outer_held_record_ids,
        )
        del all_true_events
        gc.collect()
        if len(inner_held_true_events) != 209:
            raise ValueError("inner-held event truth count changed from the frozen axis")
        partition_evidence = _build_partition_evidence(
            partition=partition,
            inner_held_record_ids=inner_held_record_ids,
            outer_held_record_ids=outer_held_record_ids,
            row_indices=convnext_rows,
            true_events=inner_held_true_events,
        )

        operator_grids: dict[str, list[dict[str, float]]] = {}
        operator_results: dict[str, dict[str, object]] = {}
        threshold_started = time.perf_counter()
        for spec in FIXED_FUSION_OPERATORS_V1:
            name = spec.name
            phase_started = time.perf_counter()
            _progress("late_fusion_operator_grid_started", operator=name)
            grid = _evaluate_grid(
                store,
                convnext_rows,
                fused_by_operator[name],
                inner_held_true_events,
            )
            diagnostic_row, diagnostic_selection = select_diagnostic_threshold_row(grid)
            diagnostic_metrics = evaluate_timeline_partition(
                store,
                convnext_rows,
                fused_by_operator[name],
                true_events=inner_held_true_events,
                alarm_config=_base_alarm(diagnostic_row["threshold"]),
                early_detection_tolerance_seconds=30.0,
            )
            operator_grids[name] = grid
            operator_results[name] = {
                "operator": asdict(spec),
                "threshold_grid": grid,
                "diagnostic_threshold": diagnostic_row,
                "diagnostic_selection": diagnostic_selection,
                "diagnostic_metrics": diagnostic_metrics,
                "elapsed_seconds": time.perf_counter() - phase_started,
            }
            _progress(
                "late_fusion_operator_grid_complete",
                operator=name,
                grid_points=len(grid),
                elapsed_seconds=operator_results[name]["elapsed_seconds"],
            )
        gate = FusionGateV1()
        selection = select_fixed_fusion_diagnostic_v1(
            operator_grids=operator_grids,
            parent_grids={
                "causal_convnext_event_sampling_v3": convnext_artifact.result[
                    "threshold_grid"
                ],
                "cnn_tiny_transformer_v2": transformer_artifact.result[
                    "threshold_grid"
                ],
            },
            gate=gate,
        )
        selected_name = str(selection["selected_operator"])
        selected_threshold = float(selection["selected_threshold"])
        selected_probabilities = fused_by_operator[selected_name]
        selected_metrics = evaluate_timeline_partition(
            store,
            convnext_rows,
            selected_probabilities,
            true_events=inner_held_true_events,
            alarm_config=_base_alarm(selected_threshold),
            early_detection_tolerance_seconds=30.0,
        )
        threshold_elapsed = time.perf_counter() - threshold_started

        _write_npy(
            staging / "row_indices.i64.npy",
            np.asarray(convnext_rows, dtype="<i8"),
        )
        _write_npy(
            staging / "selected_probabilities.f32.npy",
            np.asarray(selected_probabilities, dtype="<f4"),
        )
        resource = monitor.finish()
        resource_evidence = _build_resource_evidence(
            resource, rows_count=int(convnext_rows.size)
        )
        hard_resource_passed = bool(resource_evidence["hard_resource_passed"])
        if not hard_resource_passed:
            selection = dict(selection)
            selection["pareto_improved"] = False
            selection["predeclared_constrained_endpoint_improved"] = False
            selection["exploration_conclusion"] = "controlled_reject_resource_gate"

        code_at_end = _hash_paths(code_paths)
        nontruth_at_end = _hash_paths(nontruth_paths)
        truth_at_end = _hash_paths(truth_paths)
        if (
            code_at_end != code_at_start
            or nontruth_at_end != nontruth_at_start
            or truth_at_end != truth_at_start
        ):
            raise RuntimeError("fixed late-fusion code or source drift detected")

        rows_count = int(convnext_rows.size)
        result = {
            "schema_version": "convnext1d_transformer_fixed_late_fusion_result_v1",
            "scope": _RUN_CONTRACT["scope"],
            "decision": "controlled_stop_no_outer_access",
            "exploration_conclusion": selection["exploration_conclusion"],
            "promotable": False,
            "promotion_status": "same_inner_repeated_tuning_never_promotable",
            "run_contract": build_dry_run_contract(),
            "input_artifacts": {
                "causal_convnext_event_sampling_v3": _artifact_evidence(
                    convnext_artifact
                ),
                "cnn_tiny_transformer_v2": _artifact_evidence(
                    transformer_artifact
                ),
            },
            "axis_audit": axis_audit,
            "scope_audit": scope_audit,
            "partition_evidence": partition_evidence,
            "selection": selection,
            "selected_operator": selected_name,
            "selected_threshold": selected_threshold,
            "selected_alarm_config": asdict(_base_alarm(selected_threshold)),
            "selected_metrics": selected_metrics,
            "operator_results": operator_results,
            "gate_reference": {
                "role": "frozen_historical_pure_convnext_v2_same_inner_limits_only",
                "not_a_probability_input": True,
                "minimum_event_sensitivity": gate.minimum_event_sensitivity,
                "maximum_false_alarms_per_hour": gate.maximum_false_alarms_per_hour,
                "maximum_duty_cycle": gate.maximum_duty_cycle,
            },
            "causality_evidence": {
                "fusion_is_strictly_row_local": True,
                "fusion_future_probability_reads": 0,
                "source_model_reported_future_samples_read": 0,
                "transformer_physical_future_prefetch_allowed": False,
                "convnext_v3_chunk_prefetch_means_physical_io_causality_not_equivalent": True,
                "fusion_does_not_add_future_dependency": True,
            },
            "candidate_gate_used": False,
            "xgboost_scores_accessed": False,
            "tcn_accessed": False,
            "outer_held_accessed": False,
            "resource": resource_evidence,
            "phase_timing": {
                "fusion_elapsed_seconds": fusion_elapsed,
                "threshold_evaluation_elapsed_seconds": threshold_elapsed,
                "fused_decisions": rows_count * len(FIXED_FUSION_OPERATORS_V1),
                "fusion_decisions_per_second": (
                    rows_count * len(FIXED_FUSION_OPERATORS_V1) / fusion_elapsed
                ),
            },
            "runtime": _runtime(),
            "provenance": {
                "code_sha256_at_start": code_at_start,
                "code_sha256_at_end": code_at_end,
                "nontruth_source_sha256_at_start": nontruth_at_start,
                "nontruth_source_sha256_at_end": nontruth_at_end,
                "truth_source_sha256_after_probability_scoring": truth_at_start,
                "truth_source_sha256_at_end": truth_at_end,
                "drift_detected": False,
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_transformer_fixed_late_fusion_artifact_v1",
            "scope": result["scope"],
            "decision": result["decision"],
            "exploration_conclusion": result["exploration_conclusion"],
            "promotable": False,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "resource": result["resource"],
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "late_fusion_diagnostic_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            exploration_conclusion=result["exploration_conclusion"],
        )
        return result
    except BaseException as error:
        if resource is None and monitor._thread.is_alive():
            resource = monitor.finish()
        try:
            _write_json(
                staging / "failure.json",
                {
                    "schema_version": "fixed_late_fusion_failure_v1",
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "resource": resource,
                    "elapsed_seconds": time.perf_counter() - started,
                    "promotable": False,
                    "decision": "controlled_stop_no_outer_access",
                },
            )
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            _progress(
                "late_fusion_diagnostic_failed",
                evidence=str(failed),
                error_type=type(error).__name__,
            )
        except BaseException:
            pass
        raise
    finally:
        _close_memmaps_v1(probability_memmaps)
        if store is not None:
            store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    run(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
