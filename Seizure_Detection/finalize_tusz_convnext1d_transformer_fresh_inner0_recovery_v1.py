"""Finalize the completed outer2/inner0 fresh confirmation after path relocation.

The original long run reached the late source-drift check after both dense
scores and fixed-threshold evaluation.  Its frozen fold manifest was moved by
an independent workflow during the run.  This recovery accepts only a
byte-identical relocated manifest and fully authenticated failed/resume
payloads.  It never reads outer-held waveforms or truth and is permanently
non-promotable.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Mapping, Sequence
import uuid

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection import (  # noqa: E402
    run_tusz_convnext1d_end_to_end_single_fold as source_contract,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1 as fresh,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_run_support_v3 import (  # noqa: E402
    load_streaming_hybrid_source_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_sampling_v3 import (  # noqa: E402
    EventBalancedSamplingConfigV3,
    build_event_balanced_sample_plan_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (  # noqa: E402
    evaluate_timeline_partition,
    train_model_from_sample_plan,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_end_to_end import (  # noqa: E402
    CausalConvNeXtTransformer1DEndToEnd,
    ConvNeXtTransformer1DConfig,
    score_records_dense_cnn_transformer_streaming,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_fresh_recovery_v1 import (  # noqa: E402
    authenticate_completed_failed_payload_v1,
    authenticate_failed_run_context_v1,
    authenticate_relocated_fold_manifest_v1,
    sha256_file_v1,
)


DEFAULT_FAILED_DIR = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner0_maximum_fresh_confirmation_v1_seed43.FAILED-24161ee17b5b47fe9dd195ea15253b10"
)
DEFAULT_RELOCATED_FOLD_MANIFEST = (
    REPO_ROOT
    / "tmp"
    / "failed-formal-archive"
    / "tusz_v16_seed42_partial_missing_assignment_rule_20260825"
    / "patient_fold_manifest.json"
)
EXPECTED_FOLD_MANIFEST_SHA256 = (
    "313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083"
)
_PAYLOAD_FILES = (
    "row_indices.i64.npy",
    "transformer_probabilities.f32.npy",
    "convnext_probabilities.f32.npy",
    "fused_probabilities.f32.npy",
    "transformer_model_state.pt",
    "convnext_model_state.pt",
)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def _load_mapping(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(Path(path).read_text("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is missing or invalid") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _copy_exact(source: Path, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open("rb") as source_handle, destination.open("xb") as target_handle:
        shutil.copyfileobj(source_handle, target_handle, length=4 * 1024 * 1024)
        target_handle.flush()
        os.fsync(target_handle.fileno())
    if sha256_file_v1(destination) != expected_sha256:
        raise RuntimeError(f"copied recovery artifact fingerprint drift: {source}")


def _close_memmap(value: object) -> None:
    mmap = getattr(value, "_mmap", None)
    if mmap is not None:
        mmap.close()


def _authenticate_model_state(
    model: torch.nn.Module,
    state_path: Path,
    *,
    expected_model_sha256: str | None = None,
) -> str:
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    observed = fresh._model_sha256(model)
    if expected_model_sha256 is not None and observed != expected_model_sha256:
        raise ValueError("recovered model state fingerprint drift")
    return observed


def _derive_route_and_plan(store: object, fold_path: Path):
    fold = source_contract._load_json(
        fold_path,
        EXPECTED_FOLD_MANIFEST_SHA256,
        "relocated frozen patient fold manifest",
    )
    inner_assignment, outer_training, outer_held = source_contract._validate_outer_manifest(
        fold, store
    )
    patient_codes = source_contract._patient_code_map(store)
    route = fresh.derive_fresh_inner_partition_v1(
        inner_assignment=inner_assignment,
        outer_training=outer_training,
        outer_held=outer_held,
        patient_codes=patient_codes,
        record_codes=fresh._record_code_map(store),
        outer_fold=fresh.OUTER_FOLD,
        inner_fold=fresh.INNER_FOLD,
        seed=fresh.SEED,
        threshold=fresh.FROZEN_THRESHOLD,
    )
    fresh._validate_fixed_partition_counts(route)
    route_artifact = route.to_artifact()
    if (
        fresh.validate_frozen_inner1_route_v1(
            route_artifact, expected_threshold=fresh.FROZEN_THRESHOLD
        )
        != route
    ):
        raise RuntimeError("recovered fresh route failed round-trip authentication")
    sampling_config = EventBalancedSamplingConfigV3(
        seed=fresh.SEED,
        positive_samples_per_run=3,
        max_negative_per_record=24,
        background_negative_per_record=1,
        negative_to_positive_ratio=2.0,
        short_event_weight=2.0,
        medium_event_weight=1.5,
    )
    all_codes = set(patient_codes.values())
    plan = build_event_balanced_sample_plan_v3(
        store.labels,
        store.patient_codes,
        store.record_codes,
        store.outer_folds,
        train_patient_codes=set(route.inner_train_codes),
        held_patient_codes=all_codes - set(route.inner_train_codes),
        config=sampling_config,
    )
    sample_evidence = fresh._validate_sample_plan(store, plan, route)
    return route, route_artifact, sampling_config, plan, sample_evidence, patient_codes


def _smallest_held_patient(store: object, held_codes: frozenset[int]) -> tuple[int, int]:
    row_counts: dict[int, int] = {}
    for record in store.records:
        patient = int(record["patient_code"])
        if patient in held_codes:
            row_counts[patient] = row_counts.get(patient, 0) + int(
                record["row_stop"]
            ) - int(record["row_start"])
    if set(row_counts) != set(held_codes):
        raise RuntimeError("batch stability patient scope drift")
    patient, rows = min(row_counts.items(), key=lambda item: (item[1], item[0]))
    return patient, rows


def _batch_stability_audit(
    model: CausalConvNeXtTransformer1DEndToEnd,
    store: object,
    source: object,
    held_codes: frozenset[int],
) -> dict[str, object]:
    patient, expected_rows = _smallest_held_patient(store, held_codes)
    score10 = score_records_dense_cnn_transformer_streaming(
        model, store, {patient}, source, endpoint_batch_size=10
    )
    score16 = score_records_dense_cnn_transformer_streaming(
        model, store, {patient}, source, endpoint_batch_size=16
    )
    try:
        if (
            not np.array_equal(score10.row_indices, score16.row_indices)
            or int(score10.row_indices.size) != expected_rows
            or score10.record_codes != score16.record_codes
            or score10.patient_codes != score16.patient_codes
            or int(score10.future_dependency_samples) != 0
            or int(score16.future_dependency_samples) != 0
        ):
            raise RuntimeError("actual-model endpoint batch audit axis drift")
        probabilities10 = np.asarray(score10.probabilities, dtype=np.float32)
        probabilities16 = np.asarray(score16.probabilities, dtype=np.float32)
        maximum_absolute_difference = float(
            np.max(np.abs(probabilities10.astype(np.float64) - probabilities16.astype(np.float64)))
        )
        decisions_equal = bool(
            np.array_equal(
                probabilities10 >= fresh.FROZEN_THRESHOLD,
                probabilities16 >= fresh.FROZEN_THRESHOLD,
            )
        )
        if maximum_absolute_difference > 1e-6 or not decisions_equal:
            raise RuntimeError("actual-model endpoint batch threshold stability failed")
        return {
            "schema_version": "cnn_transformer_endpoint_batch_stability_audit_v1",
            "patient_code": patient,
            "rows": expected_rows,
            "reference_endpoint_batch_size": 10,
            "execution_endpoint_batch_size": 16,
            "maximum_absolute_probability_difference": maximum_absolute_difference,
            "tolerance": 1e-6,
            "fixed_threshold": fresh.FROZEN_THRESHOLD,
            "threshold_decisions_equal": True,
            "future_dependency_samples": 0,
            "passed": True,
        }
    finally:
        del score10, score16
        gc.collect()


def _hash_recovery_code() -> dict[str, str]:
    return {
        "recovery_runner": sha256_file_v1(Path(__file__)),
        "recovery_authenticator": sha256_file_v1(
            REPO_ROOT
            / "Seizure_Detection"
            / "optimized_pipeline"
            / "convnext1d_transformer_fresh_recovery_v1.py"
        ),
    }


def recover(
    *,
    failed_dir: Path = DEFAULT_FAILED_DIR,
    relocated_fold_manifest: Path = DEFAULT_RELOCATED_FOLD_MANIFEST,
    resume_root: Path = fresh.DEFAULT_RESUME_ROOT,
    output_dir: Path = fresh.DEFAULT_OUTPUT,
) -> dict[str, object]:
    """Authenticate, minimally reconstruct missing audit, and publish the result."""

    failed = Path(failed_dir).resolve()
    relocated = Path(relocated_fold_manifest).resolve()
    resume = Path(resume_root).resolve()
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite recovered fresh confirmation: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".recovering-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    store = None
    source = None
    rows = None
    fused_probabilities = None
    recovery_resource: dict[str, object] | None = None
    try:
        fold_evidence = authenticate_relocated_fold_manifest_v1(
            original_path=source_contract.DEFAULT_FOLD_MANIFEST,
            relocated_path=relocated,
            expected_sha256=EXPECTED_FOLD_MANIFEST_SHA256,
        )
        failed_context = authenticate_failed_run_context_v1(
            failed_dir=failed,
            expected_original_fold_path=source_contract.DEFAULT_FOLD_MANIFEST,
            relocated_fold_evidence=fold_evidence,
        )
        failed_code_sha = dict(failed_context["run_start_code_sha256"])
        current_failed_code_sha = fresh._hash_paths(fresh._code_paths())
        if current_failed_code_sha != failed_code_sha:
            raise RuntimeError("original fresh-run code changed after failed payload publication")
        frozen_fold_snapshot = staging / "recovered_fold_manifest.json"
        _copy_exact(relocated, frozen_fold_snapshot, EXPECTED_FOLD_MANIFEST_SHA256)

        recovery_code_at_start = _hash_recovery_code()
        small_source_paths = fresh._small_source_paths()
        small_source_paths["fold_manifest"] = frozen_fold_snapshot
        current_source_sha = fresh._hash_paths(small_source_paths)
        if current_source_sha != dict(failed_context["run_start_small_source_sha256"]):
            raise RuntimeError("non-fold source content changed after the original run started")
        large_states_at_start = fresh._file_states(fresh._large_timeline_paths())
        frozen_selection = fresh._authenticate_frozen_selection()

        torch.manual_seed(fresh.SEED)
        np.random.seed(fresh.SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        store = load_train_timeline_store(
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        )
        (
            route,
            route_artifact,
            sampling_config,
            plan,
            sample_evidence,
            patient_codes,
        ) = _derive_route_and_plan(store, frozen_fold_snapshot)
        expected_record_spans = tuple(
            (int(record["row_start"]), int(record["row_stop"]))
            for record in store.records
            if int(record["patient_code"]) in route.inner_held_codes
        )

        transformer_training_path = resume / "transformer_training" / "training_evidence.json"
        transformer_training_checkpoint = _load_mapping(
            transformer_training_path, "Transformer training evidence"
        )
        transformer_training = transformer_training_checkpoint.get("training")
        transformer_training_contract = transformer_training_checkpoint.get("training_contract")
        if not isinstance(transformer_training, dict) or not isinstance(
            transformer_training_contract, dict
        ):
            raise ValueError("Transformer training checkpoint audit is incomplete")
        if (
            transformer_training_contract.get("route_sha256")
            != route_artifact["route_sha256"]
            or transformer_training_contract.get("sample_row_sha256")
            != sample_evidence["row_sha256"]
            or transformer_training_contract.get("sample_weight_sha256")
            != sample_evidence["weight_sha256"]
            or transformer_training_contract.get("code_sha256") != failed_code_sha
        ):
            raise ValueError("Transformer training checkpoint provenance drift")
        expected_transformer_model_sha = str(
            transformer_training_checkpoint.get("model_sha256", "")
        )
        transformer_model = CausalConvNeXtTransformer1DEndToEnd(
            ConvNeXtTransformer1DConfig()
        )
        observed_transformer_model_sha = _authenticate_model_state(
            transformer_model,
            failed / "transformer_model_state.pt",
            expected_model_sha256=expected_transformer_model_sha,
        )
        resume_transformer_model = CausalConvNeXtTransformer1DEndToEnd(
            ConvNeXtTransformer1DConfig()
        )
        resume_transformer_sha = _authenticate_model_state(
            resume_transformer_model,
            resume / "transformer_training" / "model_state.pt",
            expected_model_sha256=expected_transformer_model_sha,
        )
        del resume_transformer_model
        gc.collect()

        payload_evidence = authenticate_completed_failed_payload_v1(
            failed_dir=failed,
            transformer_resume_dir=resume / "transformer_scoring",
            expected_rows=fresh.EXPECTED_INNER_HELD_ROWS,
            expected_record_spans=expected_record_spans,
            expected_model_sha256=expected_transformer_model_sha,
            expected_route_sha256=str(route_artifact["route_sha256"]),
            expected_endpoint_batch_size=fresh.TRANSFORMER_ENDPOINT_BATCH_SIZE,
            expected_checkpoint_patient_group_size=fresh.TRANSFORMER_CHECKPOINT_PATIENTS,
        )

        staged_convnext_model = CausalConvNeXt1DEndToEnd(
            EndToEndConvNeXtConfig(chunk_seconds=60)
        )
        staged_convnext_model_sha = _authenticate_model_state(
            staged_convnext_model, failed / "convnext_model_state.pt"
        )
        del staged_convnext_model
        gc.collect()

        source, source_evidence = load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=source_contract.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=source_contract.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=fresh.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=fresh.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        torch.manual_seed(fresh.SEED)
        reconstructed_convnext = CausalConvNeXt1DEndToEnd(
            EndToEndConvNeXtConfig(chunk_seconds=60)
        )
        reconstruction_started = time.perf_counter()
        convnext_training = train_model_from_sample_plan(
            reconstructed_convnext,
            store,
            plan,
            source,
            seed=fresh.SEED,
            epochs=1,
            batch_size=4,
            learning_rate=1e-3,
            weight_decay=1e-4,
        )
        convnext_training_reconstruction_seconds = time.perf_counter() - reconstruction_started
        reconstructed_convnext_sha = fresh._model_sha256(reconstructed_convnext)
        if (
            reconstructed_convnext_sha != staged_convnext_model_sha
            or reconstructed_convnext_sha != str(convnext_training.get("final_model_sha256", ""))
        ):
            raise RuntimeError("deterministic ConvNeXt training reconstruction mismatch")
        del reconstructed_convnext
        gc.collect()

        batch_stability = _batch_stability_audit(
            transformer_model, store, source, route.inner_held_codes
        )
        source_snapshot = source.snapshot()
        del transformer_model
        gc.collect()
        source.close()
        source = None

        truth_first_access_unix_seconds = time.time()
        _audit, _edf_root, all_true_events = source_contract._load_bound_train_sources(
            store,
            source_contract.DEFAULT_TRAIN_AUDIT,
            source_contract.DEFAULT_TRAIN_DURATIONS,
            source_contract.DEFAULT_TRAIN_EVENTS,
        )
        held_record_tokens = {str(value) for value in route.inner_held_record_codes}
        outer_record_tokens = {str(value) for value in route.outer_held_record_codes}
        inner_true_events = tuple(
            event for event in all_true_events if str(event.record_id) in held_record_tokens
        )
        full_train_event_count = len(all_true_events)
        if any(str(event.record_id) in outer_record_tokens for event in inner_true_events):
            raise RuntimeError("outer-held truth entered recovered fresh-inner evaluation")
        del all_true_events, _audit, _edf_root
        gc.collect()

        rows = np.load(
            failed / "row_indices.i64.npy", mmap_mode="r", allow_pickle=False
        )
        fused_probabilities = np.load(
            failed / "fused_probabilities.f32.npy", mmap_mode="r", allow_pickle=False
        )
        evaluation_started = time.perf_counter()
        metrics = evaluate_timeline_partition(
            store,
            rows,
            fused_probabilities,
            true_events=inner_true_events,
            alarm_config=fresh._alarm_config(),
            early_detection_tolerance_seconds=30.0,
        )
        evaluation_seconds = time.perf_counter() - evaluation_started
        event_metrics = metrics["event"]
        selected_metrics = {
            "threshold": fresh.FROZEN_THRESHOLD,
            "event_sensitivity": float(event_metrics["event_sensitivity"]),
            "false_alarms_per_hour": float(event_metrics["false_alarms_per_hour"]),
            "duty_cycle": float(event_metrics["alarm_duty_cycle"]),
        }
        original_resource = dict(failed_context["resource"])
        gate = fresh.evaluate_fresh_confirmation_gate_v1(
            selected_metrics=selected_metrics,
            resource=original_resource,
            threshold=fresh.FROZEN_THRESHOLD,
            thresholds_evaluated=[fresh.FROZEN_THRESHOLD],
        )
        _close_memmap(rows)
        _close_memmap(fused_probabilities)
        rows = None
        fused_probabilities = None

        large_states_at_end = fresh._file_states(fresh._large_timeline_paths())
        if large_states_at_end != large_states_at_start:
            raise RuntimeError("large timeline state drift during recovery")
        source_sha_at_end = fresh._hash_paths(small_source_paths)
        if source_sha_at_end != current_source_sha:
            raise RuntimeError("small source content drift during recovery")
        code_sha_at_end = fresh._hash_paths(fresh._code_paths())
        recovery_code_at_end = _hash_recovery_code()
        if code_sha_at_end != current_failed_code_sha or recovery_code_at_end != recovery_code_at_start:
            raise RuntimeError("code drift during recovery")
        store.close()
        store = None

        recovery_resource = fresh._resource_evidence(monitor.finish())
        original_elapsed_seconds = float(failed_context["original_elapsed_seconds"])
        transformer_probability_mtime = (
            failed / "transformer_probabilities.f32.npy"
        ).stat().st_mtime
        convnext_probability_mtime = (
            failed / "convnext_probabilities.f32.npy"
        ).stat().st_mtime
        transformer_training_mtime = transformer_training_path.stat().st_mtime
        phase_timing = {
            "original_end_to_end_seconds_until_late_failure": original_elapsed_seconds,
            "transformer_training_seconds": float(
                transformer_training_checkpoint["training_elapsed_seconds"]
            ),
            "transformer_scoring_upper_bound_from_artifact_mtime_seconds": max(
                0.0, transformer_probability_mtime - transformer_training_mtime
            ),
            "convnext_training_and_scoring_upper_bound_from_artifact_mtime_seconds": max(
                0.0, convnext_probability_mtime - transformer_probability_mtime
            ),
            "exact_original_phase_timing_not_persisted_by_late_failure": True,
            "recovery_convnext_training_reconstruction_seconds": (
                convnext_training_reconstruction_seconds
            ),
            "recovery_fixed_threshold_evaluation_seconds": evaluation_seconds,
            "recovery_elapsed_seconds": time.perf_counter() - started,
        }
        comparison_projection = fresh._build_comparison_projection_v1(
            metrics=metrics,
            selected_metrics=selected_metrics,
            gate=gate,
            resource=original_resource,
            phase_timing=phase_timing,
        )
        truth_provenance = {
            "original_runner_truth_access_after_both_scores_proven_by_failure_location": True,
            "recovery_truth_access_after_payload_and_batch_stability_authentication": True,
            "recovery_truth_first_access_unix_seconds": truth_first_access_unix_seconds,
            "train_audit_sha256": source_contract.FROZEN_SOURCE_SHA256["train_audit"],
            "train_durations_sha256": source_contract.FROZEN_TRAIN_DURATIONS_SHA256,
            "train_events_sha256": source_contract.FROZEN_TRAIN_EVENTS_SHA256,
            "inner_held_events": len(inner_true_events),
            "full_train_events_authenticated_then_filtered": full_train_event_count,
            "outer_held_truth_used": False,
        }
        transformer_axis = {
            "rows": payload_evidence["rows"],
            "records": payload_evidence["records"],
            "patients": payload_evidence["patients"],
            "row_sha256": payload_evidence["row_sha256"],
            "probability_sha256": payload_evidence[
                "transformer_probability_sha256"
            ],
            "future_dependency_samples": 0,
            "completed_checkpoint_groups": payload_evidence["completed_groups"],
            "authenticated_resume_raw_match": True,
        }
        convnext_axis = {
            "rows": payload_evidence["rows"],
            "records": payload_evidence["records"],
            "patients": payload_evidence["patients"],
            "row_sha256": payload_evidence["row_sha256"],
            "probability_sha256": payload_evidence["convnext_probability_sha256"],
            "future_dependency_samples": 0,
            "exact_record_boundaries_authenticated": True,
        }
        recovery_evidence = {
            "schema_version": "cnn_transformer_fresh_inner_recovery_evidence_v1",
            "reason": "run_start_fold_manifest_was_relocated_during_long_run",
            "failed_context": failed_context,
            "relocated_fold_manifest": fold_evidence,
            "payload": payload_evidence,
            "original_failed_directory_preserved": True,
            "original_scoring_reused_without_reexecution": True,
            "convnext_training_audit_reconstructed_deterministically": True,
            "convnext_reconstructed_model_sha256": reconstructed_convnext_sha,
            "transformer_staged_model_sha256": observed_transformer_model_sha,
            "transformer_resume_model_sha256": resume_transformer_sha,
            "batch_stability": batch_stability,
            "recovery_resource": recovery_resource,
        }
        result = {
            "schema_version": "cnn_transformer_fresh_inner_confirmation_result_v1",
            "scope": fresh._RUN_CONTRACT["scope"],
            "source_split": "train",
            "outer_fold": fresh.OUTER_FOLD,
            "inner_fold": fresh.INNER_FOLD,
            "seed": fresh.SEED,
            "model_family": "causal_convnext1d_cnn_tiny_transformer_fixed_maximum",
            "promotable": False,
            "promotion_status": (
                "fresh_inner_confirmation_passed_eligible_for_train_only_nested_design"
                if gate["all_required_passed"]
                else "controlled_reject_fresh_inner_confirmation_failed"
            ),
            "decision": gate["decision"],
            "outer_held_accessed": False,
            "outer_held_waveforms_read": False,
            "outer_held_scores_computed": False,
            "outer_held_truth_used": False,
            "candidate_gate_used": False,
            "candidate_record_filter_used": False,
            "candidate_policy": "none_full_timeline_dense_scan",
            "xgboost_role": "baseline_only_not_model_input_or_gate",
            "xgboost_80d_baseline_metrics": None,
            "tcn_comparison_status": "not_accessed_parallel_boundary",
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "dev_eval_accessed": False,
            "run_contract": fresh.build_dry_run_contract(),
            "frozen_inner1_selection": frozen_selection,
            "fresh_route": route_artifact,
            "sample_plan": sample_evidence,
            "sampling_config": asdict(sampling_config),
            "parameter_count": 30_433 + 74_689,
            "model_config": {
                "convnext": asdict(EndToEndConvNeXtConfig(chunk_seconds=60)),
                "cnn_transformer": asdict(ConvNeXtTransformer1DConfig()),
                "fusion_operator": fresh.FROZEN_OPERATOR,
            },
            "models": {
                "convnext": {
                    "config": asdict(EndToEndConvNeXtConfig(chunk_seconds=60)),
                    "parameter_count": 30_433,
                    "training": convnext_training,
                    "training_audit_reconstructed_with_exact_model_hash": True,
                    "scoring": convnext_axis,
                    "physical_future_signal_prefetch": "bounded_chunk_offline_only",
                },
                "cnn_transformer": {
                    "config": asdict(ConvNeXtTransformer1DConfig()),
                    "parameter_count": 74_689,
                    "training": transformer_training,
                    "training_checkpoint": transformer_training_checkpoint,
                    "scoring": transformer_axis,
                    "physical_future_signal_prefetch": False,
                    "endpoint_batch_stability": batch_stability,
                },
            },
            "fusion": {
                "operator": fresh.FROZEN_OPERATOR,
                "threshold": fresh.FROZEN_THRESHOLD,
                "operator_fitting_performed": False,
                "calibration_performed": False,
                "threshold_search_used": False,
                "thresholds_evaluated": [fresh.FROZEN_THRESHOLD],
                "axis_audit": {
                    "rows": payload_evidence["rows"],
                    "row_sha256": payload_evidence["row_sha256"],
                    "aligned": True,
                },
                "probability_sha256": payload_evidence[
                    "fused_probability_sha256"
                ],
                "recomputed_chunkwise_during_recovery": True,
            },
            "alarm_config": asdict(fresh._alarm_config()),
            "model_metrics": metrics,
            "cnn_transformer_metrics": metrics,
            "selected_metrics": selected_metrics,
            "confirmation_gate": gate,
            "diagnostic_gate": gate,
            "threshold": {
                "source_split": "train",
                "outer_fold": fresh.OUTER_FOLD,
                "inner_fold": fresh.INNER_FOLD,
                "value": fresh.FROZEN_THRESHOLD,
                "selection_policy": "predeclared_inner1_maximum_endpoint",
                "threshold_search_used": False,
            },
            "threshold_grid": [dict(selected_metrics)],
            "partition_evidence": {
                "fresh_route": route_artifact,
                "sample_plan": sample_evidence,
                "outer_held_truth_used": False,
                "outer_held_waveforms_read": False,
                "outer_held_scores_computed": False,
            },
            "diagnostic_reference": frozen_selection,
            "resource": original_resource,
            "source": {
                **source_evidence,
                "recovery_signal_snapshot": source_snapshot,
                "relocated_fold_manifest": fold_evidence,
            },
            "truth_provenance": truth_provenance,
            "provenance": {
                "original_run_code_sha256": failed_code_sha,
                "original_run_small_source_sha256": dict(
                    failed_context["run_start_small_source_sha256"]
                ),
                "recovery_source_sha256_at_start": current_source_sha,
                "recovery_source_sha256_at_end": source_sha_at_end,
                "large_timeline_file_states_at_start": large_states_at_start,
                "large_timeline_file_states_at_end": large_states_at_end,
                "recovery_code_sha256_at_start": recovery_code_at_start,
                "recovery_code_sha256_at_end": recovery_code_at_end,
                "content_drift_detected": False,
                "path_relocation_reconciled": True,
            },
            "recovery": recovery_evidence,
            "phase_timing": phase_timing,
            "comparison_projection": comparison_projection,
            "runtime": fresh._runtime(),
            "original_run_elapsed_seconds": original_elapsed_seconds,
            "recovery_elapsed_seconds": time.perf_counter() - started,
        }

        for name in _PAYLOAD_FILES:
            source_path = failed / name
            expected_sha = payload_evidence["artifacts_sha256"][name]
            _copy_exact(source_path, staging / name, str(expected_sha))
        _copy_exact(
            failed / "failure.json",
            staging / "source_failure.json",
            str(failed_context["failure_file_sha256"]),
        )
        resume_copies = {
            "transformer_resume_contract.json": resume
            / "transformer_scoring"
            / "contract.json",
            "transformer_resume_checkpoint.json": resume
            / "transformer_scoring"
            / "checkpoint.json",
            "transformer_training_evidence.json": transformer_training_path,
        }
        for name, path in resume_copies.items():
            _copy_exact(path, staging / name, sha256_file_v1(path))
        _write_json(staging / "recovery_evidence.json", recovery_evidence)
        _write_json(staging / "comparison_result.json", comparison_projection)
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): sha256_file_v1(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "cnn_transformer_fresh_inner_confirmation_recovered_artifact_v1",
            "result_schema_version": result["schema_version"],
            "comparison_schema_version": comparison_projection["schema_version"],
            "scope": result["scope"],
            "promotable": False,
            "decision": result["decision"],
            "promotion_status": result["promotion_status"],
            "confirmation_gate": gate,
            "recovered_from_late_path_relocation": True,
            "result_sha256": artifacts["result.json"],
            "comparison_result_sha256": artifacts["comparison_result.json"],
            "recovery_evidence_sha256": artifacts["recovery_evidence.json"],
            "artifacts_sha256": artifacts,
            "resource": original_resource,
            "original_run_elapsed_seconds": original_elapsed_seconds,
            "recovery_elapsed_seconds": result["recovery_elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        print(
            _canonical(
                {
                    "phase": "fresh_inner_recovery_published",
                    "output": str(output),
                    "manifest_sha256": sha256_file_v1(output / "manifest.json"),
                    "decision": result["decision"],
                    "confirmation_passed": gate["all_required_passed"],
                }
            ).decode("utf-8"),
            flush=True,
        )
        return result
    except BaseException as error:
        _close_memmap(rows)
        _close_memmap(fused_probabilities)
        if source is not None:
            source.close()
            source = None
        if store is not None:
            store.close()
            store = None
        if recovery_resource is None and monitor._thread.is_alive():
            recovery_resource = fresh._resource_evidence(monitor.finish())
        gc.collect()
        try:
            _write_json(
                staging / "recovery_failure.json",
                {
                    "schema_version": "cnn_transformer_fresh_inner_recovery_failure_v1",
                    "promotable": False,
                    "decision": "controlled_stop_no_outer_access",
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "recovery_resource": recovery_resource,
                },
            )
            failed_recovery = output.with_name(
                output.name + ".RECOVERY-FAILED-" + uuid.uuid4().hex
            )
            staging.replace(failed_recovery)
        except BaseException:
            pass
        raise
    finally:
        _close_memmap(rows)
        _close_memmap(fused_probabilities)
        if source is not None:
            source.close()
        if store is not None:
            store.close()
        if monitor._thread.is_alive():
            monitor.finish()
        gc.collect()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-dir", type=Path, default=DEFAULT_FAILED_DIR)
    parser.add_argument(
        "--relocated-fold-manifest",
        type=Path,
        default=DEFAULT_RELOCATED_FOLD_MANIFEST,
    )
    parser.add_argument("--resume-root", type=Path, default=fresh.DEFAULT_RESUME_ROOT)
    parser.add_argument("--output-dir", type=Path, default=fresh.DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    recover(
        failed_dir=args.failed_dir,
        relocated_fold_manifest=args.relocated_fold_manifest,
        resume_root=args.resume_root,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
