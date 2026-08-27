"""Run the frozen outer2/inner0 ConvNeXt + Transformer confirmation once.

This runner is train-only and permanently non-promotable.  It rebuilds one
shared event-balanced training plan, trains the two already-selected causal
parents, scores exactly fresh inner fold 0, applies only ``maximum`` at the
predeclared numerical threshold, and stops before outer-held access.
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
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_run_support_v3 import (
    load_streaming_hybrid_source_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_sampling_v3 import (
    EventBalancedSamplingConfigV3,
    build_event_balanced_sample_plan_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    evaluate_timeline_partition,
    train_model_from_sample_plan,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    score_records_dense_streaming,
    train_model_from_sample_plan_buffered_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_end_to_end import (
    CausalConvNeXtTransformer1DEndToEnd,
    ConvNeXtTransformer1DConfig,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_fresh_confirmation_v1 import (
    FROZEN_OPERATOR,
    FROZEN_THRESHOLD,
    HARD_RSS_DELTA_BYTES,
    PREFERRED_RSS_DELTA_BYTES,
    derive_fresh_inner_partition_v1,
    evaluate_fresh_confirmation_gate_v1,
    validate_fresh_training_scoring_scope_v1,
    validate_frozen_inner1_route_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_late_fusion_v1 import (
    fuse_probabilities_v1,
    validate_aligned_probability_axes_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_resumable_scoring_v1 import (
    score_patients_resumable_v1,
)
from Seizure_Detection.optimized_pipeline.postprocessing import AlarmConfig


OUTER_FOLD = 2
INNER_FOLD = 0
SEED = 43
TRANSFORMER_ENDPOINT_BATCH_SIZE = 16
TRANSFORMER_CHECKPOINT_PATIENTS = 16
EXPECTED_INNER_TRAIN_PATIENTS = 57
EXPECTED_INNER_HELD_PATIENTS = 503
EXPECTED_OUTER_HELD_PATIENTS = 19
EXPECTED_INNER_HELD_RECORDS = 3625
EXPECTED_INNER_HELD_ROWS = 2_429_395
EXPECTED_SAMPLE_ROWS = 6881
EXPECTED_POSITIVE_ROWS = 2726
EXPECTED_NEGATIVE_ROWS = 4155
EXPECTED_SAMPLE_ROW_SHA256 = (
    "dca69ad14322ce365bcf26df568b08c07b3fc9f9895b8b6d199c67e888293994"
)
EXPECTED_SAMPLE_WEIGHT_SHA256 = (
    "ba5c3fd12aba7f9f583efba36bdd7c3f3cff4b01f100b4ac02b0271e0d28b147"
)
FALLBACK_MANIFEST_SHA256 = (
    "5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945"
)
FROZEN_SELECTION_MANIFEST_SHA256 = (
    "f8a11d071b9df8529ca1d2a875978fe433a7244cbb7f11317024c8315bd423fe"
)
DEFAULT_FALLBACK_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "train_streaming_fallback_v3_seed42"
    / "trusted_manifest.json"
)
FROZEN_SELECTION_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner1_fixed_late_fusion_v1_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner0_maximum_fresh_confirmation_v1_seed43"
)
DEFAULT_RESUME_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner0_maximum_fresh_confirmation_v1_seed43.resume-v1"
)


_RUN_CONTRACT = {
    "schema_version": "cnn_transformer_fresh_inner_confirmation_contract_v1",
    "scope": "train_only_outer2_fresh_inner0_cnn_transformer_confirmation_v1",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "inner_fold": INNER_FOLD,
    "seed": SEED,
    "operator": FROZEN_OPERATOR,
    "frozen_threshold": FROZEN_THRESHOLD,
    "threshold_count": 1,
    "threshold_search_used": False,
    "result_schema_version": "cnn_transformer_fresh_inner_confirmation_result_v1",
    "comparison_schema_version": "causal_seizure_confirmation_comparison_v1",
    "epochs": 1,
    "sampling": {
        "positive_samples_per_run": 3,
        "max_negative_per_record": 24,
        "background_negative_per_record": 1,
        "negative_to_positive_ratio": 2.0,
        "short_event_weight": 2.0,
        "medium_event_weight": 1.5,
    },
    "convnext": {
        "batch_size": 4,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "chunk_seconds": 60,
    },
    "transformer": {
        "batch_size": 8,
        "shuffle_buffer_rows": 128,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "endpoint_batch_size": TRANSFORMER_ENDPOINT_BATCH_SIZE,
        "endpoint_batch_change_role": "frozen_execution_batch_with_postrun_threshold_stability_audit",
        "checkpoint_patient_group_size": TRANSFORMER_CHECKPOINT_PATIENTS,
        "resumable_group_scoring": True,
    },
    "alarm": {
        "merge_gap_seconds": 0.0,
        "refractory_seconds": 30.0,
        "decision_time_semantics": "window_end_available_time_no_backfill",
    },
    "candidate_gate_used": False,
    "candidate_record_filter_used": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "dev_eval_accessed": False,
    "outer_held_scoring_allowed": False,
    "outer_held_truth_allowed": False,
    "promotable": False,
    "hard_rss_delta_limit_bytes": HARD_RSS_DELTA_BYTES,
    "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
    "truth_loaded_after_both_model_scores": True,
    "truth_definition": "full_event_truth_not_training_window_labels",
    "windows_signal_source_close_required": True,
}


def build_dry_run_contract() -> dict[str, object]:
    """Return a detached deterministic contract without dataset access."""

    return json.loads(_canonical(_RUN_CONTRACT).decode("utf-8"))


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _contracts_equivalent_v1(left: object, right: object) -> bool:
    """Compare contracts after the exact JSON representation used on disk."""

    try:
        return _canonical(left) == _canonical(right)
    except (TypeError, ValueError):
        return False


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_paths(paths: Mapping[str, str | Path]) -> dict[str, str]:
    return {name: _sha256(path) for name, path in sorted(paths.items())}


def _file_states(paths: Mapping[str, str | Path]) -> dict[str, dict[str, int]]:
    states: dict[str, dict[str, int]] = {}
    for name, value in sorted(paths.items()):
        stat = Path(value).stat()
        states[name] = {"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    return states


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _model_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _load_json_mapping(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is missing or invalid") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _load_or_train_transformer_v1(
    model: CausalConvNeXtTransformer1DEndToEnd,
    store: object,
    plan: object,
    source: object,
    *,
    resume_root: Path,
    training_contract: Mapping[str, object],
) -> tuple[dict[str, object], float, dict[str, object]]:
    """Reuse only a fully authenticated deterministic training checkpoint."""

    resume_root.mkdir(parents=True, exist_ok=True)
    target = resume_root / "transformer_training"
    state_path = target / "model_state.pt"
    evidence_path = target / "training_evidence.json"
    expected_contract = dict(training_contract)
    if target.exists():
        evidence = _load_json_mapping(evidence_path, "Transformer training checkpoint")
        observed_contract = evidence.get("training_contract")
        if not _contracts_equivalent_v1(observed_contract, expected_contract):
            raise ValueError("Transformer training checkpoint contract drift")
        expected_state_sha = str(evidence.get("model_state_file_sha256", ""))
        if len(expected_state_sha) != 64 or _sha256(state_path) != expected_state_sha:
            raise ValueError("Transformer training checkpoint state fingerprint drift")
        training = evidence.get("training")
        if not isinstance(training, dict):
            raise ValueError("Transformer training checkpoint audit is invalid")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        observed_model_sha = _model_sha256(model)
        if observed_model_sha != str(training.get("final_model_sha256", "")):
            raise ValueError("Transformer training checkpoint model fingerprint drift")
        return (
            dict(training),
            0.0,
            {
                "reused": True,
                "path": str(target),
                "model_state_file_sha256": expected_state_sha,
                "model_sha256": observed_model_sha,
                "original_training_elapsed_seconds": float(
                    evidence["training_elapsed_seconds"]
                ),
            },
        )

    temporary = resume_root / ("transformer_training.building-" + uuid.uuid4().hex)
    temporary.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    training = train_model_from_sample_plan_buffered_v3(
        model,
        store,
        plan,
        source,
        seed=SEED,
        epochs=1,
        batch_size=8,
        shuffle_buffer_rows=128,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )
    elapsed = time.perf_counter() - started
    observed_model_sha = _model_sha256(model)
    if observed_model_sha != str(training.get("final_model_sha256", "")):
        raise RuntimeError("Transformer training audit/model fingerprint mismatch")
    temporary_state = temporary / "model_state.pt"
    torch.save(model.state_dict(), temporary_state)
    with temporary_state.open("r+b") as handle:
        os.fsync(handle.fileno())
    state_sha = _sha256(temporary_state)
    _write_json(
        temporary / "training_evidence.json",
        {
            "schema_version": "cnn_transformer_training_checkpoint_v1",
            "training_contract": expected_contract,
            "training": training,
            "training_elapsed_seconds": elapsed,
            "model_sha256": observed_model_sha,
            "model_state_file_sha256": state_sha,
        },
    )
    temporary.replace(target)
    return (
        dict(training),
        elapsed,
        {
            "reused": False,
            "path": str(target),
            "model_state_file_sha256": state_sha,
            "model_sha256": observed_model_sha,
            "original_training_elapsed_seconds": elapsed,
        },
    )


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _close_memmaps(values: Sequence[np.ndarray]) -> None:
    seen: set[int] = set()
    for value in reversed(tuple(values)):
        mmap = getattr(value, "_mmap", None)
        if mmap is not None and id(mmap) not in seen and not mmap.closed:
            mmap.close()
            seen.add(id(mmap))


def _code_paths() -> dict[str, Path]:
    pipeline = SCRIPT_DIR / "optimized_pipeline"
    return {
        "fresh_runner": Path(__file__).resolve(),
        "fresh_contract": pipeline / "convnext1d_transformer_fresh_confirmation_v1.py",
        "source_contract": SCRIPT_DIR / "run_tusz_convnext1d_end_to_end_single_fold.py",
        "convnext_model": pipeline / "convnext1d_end_to_end.py",
        "convnext_primitives": pipeline / "convnext1d_confirmation.py",
        "event_sampling": pipeline / "convnext1d_end_to_end_sampling_v3.py",
        "training_v2": pipeline / "convnext1d_end_to_end_single_fold_v2.py",
        "training_v3": pipeline / "convnext1d_end_to_end_single_fold_v3.py",
        "transformer_model": pipeline / "convnext1d_transformer_end_to_end.py",
        "signal_source": pipeline / "convnext1d_end_to_end_signal_source_v3.py",
        "source_loader": pipeline / "convnext1d_end_to_end_run_support_v3.py",
        "resumable_transformer_scoring": pipeline / "convnext1d_transformer_resumable_scoring_v1.py",
        "fusion": pipeline / "convnext1d_transformer_late_fusion_v1.py",
        "metrics": pipeline / "metrics.py",
        "postprocessing": pipeline / "postprocessing.py",
    }


def _small_source_paths() -> dict[str, Path]:
    timeline = source_contract.DEFAULT_TIMELINE_STORE
    return {
        "fold_manifest": source_contract.DEFAULT_FOLD_MANIFEST,
        "timeline_schema": timeline / "schema.json",
        "packed_manifest": source_contract.DEFAULT_PACKED_MANIFEST,
        "fallback_manifest": DEFAULT_FALLBACK_MANIFEST,
        "fallback_build_evidence": DEFAULT_FALLBACK_MANIFEST.parent / "build_evidence.json",
        "frozen_selection_manifest": FROZEN_SELECTION_ROOT / "manifest.json",
        "frozen_selection_result": FROZEN_SELECTION_ROOT / "result.json",
    }


def _large_timeline_paths() -> dict[str, Path]:
    timeline = source_contract.DEFAULT_TIMELINE_STORE
    return {
        name: timeline / name
        for name in (
            "labels.i8",
            "outer_fold.i8",
            "patient_code.u16",
            "record_code.u16",
            "starts.f64",
            "records.jsonl",
        )
    }


def _authenticate_frozen_selection() -> dict[str, object]:
    manifest_path = FROZEN_SELECTION_ROOT / "manifest.json"
    result_path = FROZEN_SELECTION_ROOT / "result.json"
    if _sha256(manifest_path) != FROZEN_SELECTION_MANIFEST_SHA256:
        raise ValueError("frozen inner1 selection manifest fingerprint mismatch")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    expected_result = str(manifest.get("result_sha256", ""))
    if _sha256(result_path) != expected_result:
        raise ValueError("frozen inner1 selection result fingerprint mismatch")
    result = json.loads(result_path.read_text("utf-8"))
    if (
        result.get("scope") != "train_only_outer2_inner1_fixed_late_fusion_v1"
        or result.get("promotable") is not False
        or result.get("selected_operator") != FROZEN_OPERATOR
        or float(result.get("selected_threshold", float("nan"))) != FROZEN_THRESHOLD
        or result.get("selection", {}).get("same_inner_repeated_tuning") is not True
    ):
        raise ValueError("frozen inner1 selection route is invalid")
    return {
        "scope": result["scope"],
        "manifest_sha256": FROZEN_SELECTION_MANIFEST_SHA256,
        "result_sha256": expected_result,
        "selected_operator": FROZEN_OPERATOR,
        "selected_threshold": FROZEN_THRESHOLD,
        "same_inner_repeated_tuning": True,
        "joint_gate_passed_on_route_selection_inner": bool(
            result["selection"]["joint_gate_passed"]
        ),
        "probability_payloads_opened": False,
    }


def _record_code_map(store: object) -> dict[str, tuple[int, ...]]:
    result: dict[str, list[int]] = {}
    for record in store.records:
        result.setdefault(str(record["patient_id"]), []).append(int(record["record_code"]))
    return {patient: tuple(values) for patient, values in result.items()}


def _validate_fixed_partition_counts(route: object) -> None:
    observed = (
        len(route.inner_train_patients),
        len(route.inner_held_patients),
        len(route.outer_held_patients),
        len(route.inner_held_record_codes),
    )
    expected = (
        EXPECTED_INNER_TRAIN_PATIENTS,
        EXPECTED_INNER_HELD_PATIENTS,
        EXPECTED_OUTER_HELD_PATIENTS,
        EXPECTED_INNER_HELD_RECORDS,
    )
    if observed != expected:
        raise RuntimeError(f"fresh inner partition drift: observed={observed}, expected={expected}")


def _validate_sample_plan(store: object, plan: object, route: object) -> dict[str, object]:
    rows = np.asarray(plan.row_indices, dtype="<i8")
    weights = np.asarray(plan.sample_weights, dtype="<f4")
    labels = np.asarray(store.labels[rows], dtype=np.int8)
    evidence = {
        "rows": int(rows.size),
        "positive_rows": int(np.sum(labels == 1)),
        "negative_rows": int(np.sum(labels == 0)),
        "row_sha256": hashlib.sha256(rows.tobytes(order="C")).hexdigest(),
        "weight_sha256": hashlib.sha256(weights.tobytes(order="C")).hexdigest(),
    }
    expected = {
        "rows": EXPECTED_SAMPLE_ROWS,
        "positive_rows": EXPECTED_POSITIVE_ROWS,
        "negative_rows": EXPECTED_NEGATIVE_ROWS,
        "row_sha256": EXPECTED_SAMPLE_ROW_SHA256,
        "weight_sha256": EXPECTED_SAMPLE_WEIGHT_SHA256,
    }
    if evidence != expected:
        raise RuntimeError("fresh inner event-balanced sample plan drift")
    sampled_patients = np.unique(store.patient_codes[rows]).astype(int).tolist()
    sampled_records = np.unique(store.record_codes[rows]).astype(int).tolist()
    validate_fresh_training_scoring_scope_v1(
        route,
        source_split="train",
        sampled_patient_codes=sampled_patients,
        sampled_record_codes=sampled_records,
        sampled_row_patient_codes=sampled_patients,
        sampled_row_record_codes=sampled_records,
        scored_patient_codes=sorted(route.inner_held_codes),
        scored_record_codes=sorted(route.inner_held_record_codes),
        scored_row_patient_codes=sorted(route.inner_held_codes),
        scored_row_record_codes=sorted(route.inner_held_record_codes),
        outer_held_accessed=False,
        truth_loaded_after_both_model_scores=True,
    )
    return evidence


def _validate_scored_axis(scored: object, store: object, route: object, label: str) -> dict[str, object]:
    rows = np.asarray(scored.row_indices)
    probabilities = np.asarray(scored.probabilities)
    expected_records = [
        record
        for record in store.records
        if int(record["patient_code"]) in route.inner_held_codes
    ]
    expected_record_codes = tuple(int(record["record_code"]) for record in expected_records)
    if tuple(int(value) for value in scored.record_codes) != expected_record_codes:
        raise RuntimeError(f"{label} scored record axis is not exact fresh inner-held")
    if set(int(value) for value in scored.patient_codes) != set(route.inner_held_codes):
        raise RuntimeError(f"{label} scored patient axis is not exact fresh inner-held")
    if rows.ndim != 1 or probabilities.shape != rows.shape or rows.size != EXPECTED_INNER_HELD_ROWS:
        raise RuntimeError(f"{label} scored row/probability shape drift")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise RuntimeError(f"{label} probabilities are invalid")
    cursor = 0
    digest = hashlib.sha256()
    for record in expected_records:
        start = int(record["row_start"])
        stop = int(record["row_stop"])
        size = stop - start
        segment = np.asarray(rows[cursor : cursor + size], dtype="<i8")
        expected = np.arange(start, stop, dtype="<i8")
        if not np.array_equal(segment, expected):
            raise RuntimeError(f"{label} row axis differs from exact record boundaries")
        digest.update(segment.tobytes(order="C"))
        cursor += size
    if cursor != rows.size:
        raise RuntimeError(f"{label} row axis has trailing rows")
    if int(getattr(scored, "future_dependency_samples", -1)) != 0:
        raise RuntimeError(f"{label} scoring reports future dependency")
    return {
        "rows": int(rows.size),
        "records": len(expected_records),
        "patients": len(route.inner_held_codes),
        "row_sha256": digest.hexdigest(),
        "probability_sha256": hashlib.sha256(
            np.asarray(probabilities, dtype="<f4").tobytes(order="C")
        ).hexdigest(),
        "source_sha256": str(scored.source_sha256),
        "future_dependency_samples": 0,
    }


def _alarm_config() -> AlarmConfig:
    return AlarmConfig(
        seizure_threshold=FROZEN_THRESHOLD,
        artifact_suppression=0.0,
        seizure_override_threshold=0.9,
        vote_window=1,
        votes_required=1,
        min_alarm_seconds=1.0,
        merge_gap_seconds=0.0,
        refractory_seconds=30.0,
    )


def _runtime() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "device": "cpu",
    }


def _resource_evidence(raw: Mapping[str, object]) -> dict[str, object]:
    result = dict(raw)
    delta = int(result["sampled_peak_rss_delta_bytes"])
    result.update(
        {
            "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
            "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
            "preferred_passed": delta <= PREFERRED_RSS_DELTA_BYTES,
            "hard_passed": delta < HARD_RSS_DELTA_BYTES,
            "passed": delta < HARD_RSS_DELTA_BYTES,
        }
    )
    return result


def _build_comparison_projection_v1(
    *,
    metrics: Mapping[str, object],
    selected_metrics: Mapping[str, object],
    gate: Mapping[str, object],
    resource: Mapping[str, object],
    phase_timing: Mapping[str, object],
) -> dict[str, object]:
    """Project the result into the branch-neutral comparison contract."""

    return {
        "schema_version": "causal_seizure_confirmation_comparison_v1",
        "scope": _RUN_CONTRACT["scope"],
        "source_split": "train",
        "outer_fold": OUTER_FOLD,
        "evaluation_partition": "fresh_inner0_held",
        "model_family": "causal_convnext1d_cnn_tiny_transformer_fixed_maximum",
        "candidate_policy": "none_full_timeline_dense_scan",
        "candidate_gate_used": False,
        "xgboost_model_input": False,
        "tcn_accessed": False,
        "operator": FROZEN_OPERATOR,
        "threshold": FROZEN_THRESHOLD,
        "threshold_count": 1,
        "threshold_search_used": False,
        "alarm": {
            "merge_gap_seconds": 0.0,
            "refractory_seconds": 30.0,
            "early_detection_tolerance_seconds": 30.0,
        },
        "parameter_count": 30_433 + 74_689,
        "metrics": {
            "selected": dict(selected_metrics),
            "event": dict(metrics["event"]),
            "window": dict(metrics["window"]),
            "probability": dict(metrics["probability"]),
            "duration_strata": dict(metrics["duration_strata"]),
            "per_patient": list(metrics["per_patient"]),
        },
        "causality": {
            "convnext_future_dependency_samples": 0,
            "convnext_physical_prefetch": "bounded_60s_chunk_offline_only",
            "transformer_future_dependency_samples": 0,
            "transformer_physical_future_signal_reads": False,
        },
        "resource": dict(resource),
        "phase_timing": dict(phase_timing),
        "gate": dict(gate),
        "decision": gate["decision"],
        "promotable": False,
        "outer_held_accessed": False,
    }


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    """Execute the one frozen fresh-inner confirmation and publish atomically."""

    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite fresh confirmation: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    resume_root = (
        DEFAULT_RESUME_ROOT.resolve()
        if output == DEFAULT_OUTPUT.resolve()
        else output.with_name(output.name + ".resume-v1")
    )
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    code_paths: dict[str, Path] = {}
    small_source_paths: dict[str, Path] = {}
    large_paths: dict[str, Path] = {}
    code_at_start: dict[str, str] = {}
    source_at_start: dict[str, str] = {}
    large_states_at_start: dict[str, dict[str, int]] = {}
    frozen_selection: dict[str, object] = {}
    monitor = None
    store = None
    source = None
    resource = None
    open_memmaps: list[np.ndarray] = []
    transformer_model = None
    convnext_model = None
    transformer_scored = None
    convnext_scored = None
    try:
        code_paths = _code_paths()
        small_source_paths = _small_source_paths()
        large_paths = _large_timeline_paths()
        code_at_start = _hash_paths(code_paths)
        source_at_start = _hash_paths(small_source_paths)
        large_states_at_start = _file_states(large_paths)
        frozen_selection = _authenticate_frozen_selection()
        monitor = source_contract._PeakRSSMonitor()
        monitor.__enter__()
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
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
        route = derive_fresh_inner_partition_v1(
            inner_assignment=inner_assignment,
            outer_training=outer_training,
            outer_held=outer_held,
            patient_codes=patient_codes,
            record_codes=_record_code_map(store),
            outer_fold=OUTER_FOLD,
            inner_fold=INNER_FOLD,
            seed=SEED,
            threshold=FROZEN_THRESHOLD,
        )
        _validate_fixed_partition_counts(route)
        route_artifact = route.to_artifact()
        if validate_frozen_inner1_route_v1(
            route_artifact, expected_threshold=FROZEN_THRESHOLD
        ) != route:
            raise RuntimeError("fresh route artifact failed round-trip authentication")
        sampling_config = EventBalancedSamplingConfigV3(
            seed=SEED,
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
        sample_evidence = _validate_sample_plan(store, plan, route)
        source, source_evidence = load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=source_contract.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=source_contract.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        _progress(
            "fresh_inner_transformer_training_started",
            sampled_rows=EXPECTED_SAMPLE_ROWS,
            inner_held_rows=EXPECTED_INNER_HELD_ROWS,
        )
        transformer_config = ConvNeXtTransformer1DConfig()
        torch.manual_seed(SEED)
        transformer_model = CausalConvNeXtTransformer1DEndToEnd(transformer_config)
        training_contract = {
            "schema_version": "cnn_transformer_training_resume_contract_v1",
            "seed": SEED,
            "outer_fold": OUTER_FOLD,
            "inner_fold": INNER_FOLD,
            "route_sha256": route_artifact["route_sha256"],
            "sample_row_sha256": sample_evidence["row_sha256"],
            "sample_weight_sha256": sample_evidence["weight_sha256"],
            "model_config": asdict(transformer_config),
            "training_config": dict(_RUN_CONTRACT["transformer"]),
            "code_sha256": code_at_start,
        }
        transformer_training, transformer_training_seconds, training_cache = (
            _load_or_train_transformer_v1(
                transformer_model,
                store,
                plan,
                source,
                resume_root=resume_root,
                training_contract=training_contract,
            )
        )
        _progress(
            "fresh_inner_transformer_training_completed",
            reused=training_cache["reused"],
            elapsed_seconds=transformer_training_seconds,
            model_sha256=training_cache["model_sha256"],
        )
        _progress(
            "fresh_inner_transformer_scoring_started",
            held_patients=len(route.inner_held_codes),
            endpoint_batch_size=TRANSFORMER_ENDPOINT_BATCH_SIZE,
            checkpoint_patients=TRANSFORMER_CHECKPOINT_PATIENTS,
        )
        phase_started = time.perf_counter()
        transformer_scored = score_patients_resumable_v1(
            transformer_model,
            store,
            set(route.inner_held_codes),
            source,
            work_dir=resume_root / "transformer_scoring",
            model_sha256=str(transformer_training["final_model_sha256"]),
            route_sha256=str(route_artifact["route_sha256"]),
            endpoint_batch_size=TRANSFORMER_ENDPOINT_BATCH_SIZE,
            checkpoint_patient_group_size=TRANSFORMER_CHECKPOINT_PATIENTS,
            progress=lambda evidence: _progress(
                "fresh_inner_transformer_scoring_checkpoint", **dict(evidence)
            ),
        )
        transformer_scoring_seconds = time.perf_counter() - phase_started
        transformer_axis = _validate_scored_axis(
            transformer_scored, store, route, "Transformer"
        )
        transformer_axis.update(
            {
                "resumed_groups": transformer_scored.resumed_groups,
                "scored_groups_this_process": transformer_scored.scored_groups,
                "total_groups": transformer_scored.total_groups,
                "checkpoint_path": transformer_scored.checkpoint_path,
            }
        )
        torch.save(transformer_model.state_dict(), staging / "transformer_model_state.pt")
        _write_npy(
            staging / "row_indices.i64.npy",
            np.asarray(transformer_scored.row_indices, dtype="<i8"),
        )
        _write_npy(
            staging / "transformer_probabilities.f32.npy",
            np.asarray(transformer_scored.probabilities, dtype="<f4"),
        )
        source_after_transformer = source.snapshot()
        del transformer_model
        transformer_model = None
        del transformer_scored
        transformer_scored = None
        gc.collect()

        _progress("fresh_inner_convnext_training_started", sampled_rows=EXPECTED_SAMPLE_ROWS)
        convnext_config = EndToEndConvNeXtConfig(chunk_seconds=60)
        torch.manual_seed(SEED)
        convnext_model = CausalConvNeXt1DEndToEnd(convnext_config)
        phase_started = time.perf_counter()
        convnext_training = train_model_from_sample_plan(
            convnext_model,
            store,
            plan,
            source,
            seed=SEED,
            epochs=1,
            batch_size=4,
            learning_rate=1e-3,
            weight_decay=1e-4,
        )
        convnext_training_seconds = time.perf_counter() - phase_started
        _progress("fresh_inner_convnext_scoring_started", held_patients=len(route.inner_held_codes))
        phase_started = time.perf_counter()
        convnext_scored = score_records_dense_streaming(
            convnext_model,
            store,
            set(route.inner_held_codes),
            source,
            chunk_seconds=60,
        )
        convnext_scoring_seconds = time.perf_counter() - phase_started
        convnext_axis = _validate_scored_axis(convnext_scored, store, route, "ConvNeXt")
        row_reference = np.load(staging / "row_indices.i64.npy", mmap_mode="r", allow_pickle=False)
        open_memmaps.append(row_reference)
        if not np.array_equal(np.asarray(convnext_scored.row_indices), row_reference):
            raise RuntimeError("ConvNeXt and Transformer fresh-inner row axes differ")
        torch.save(convnext_model.state_dict(), staging / "convnext_model_state.pt")
        _write_npy(
            staging / "convnext_probabilities.f32.npy",
            np.asarray(convnext_scored.probabilities, dtype="<f4"),
        )
        source_after_convnext = source.snapshot()
        both_scoring_completed = time.perf_counter()
        del convnext_model
        convnext_model = None
        del convnext_scored
        convnext_scored = None
        _close_memmaps(open_memmaps)
        open_memmaps.clear()
        gc.collect()

        rows = np.load(staging / "row_indices.i64.npy", mmap_mode="r", allow_pickle=False)
        convnext_probabilities = np.load(
            staging / "convnext_probabilities.f32.npy", mmap_mode="r", allow_pickle=False
        )
        transformer_probabilities = np.load(
            staging / "transformer_probabilities.f32.npy", mmap_mode="r", allow_pickle=False
        )
        open_memmaps.extend((rows, convnext_probabilities, transformer_probabilities))
        axis_audit = validate_aligned_probability_axes_v1(
            rows, convnext_probabilities, rows, transformer_probabilities
        )
        fused = fuse_probabilities_v1(
            FROZEN_OPERATOR, convnext_probabilities, transformer_probabilities
        )
        _write_npy(staging / "fused_probabilities.f32.npy", fused)
        fusion_probability_sha256 = hashlib.sha256(
            np.asarray(fused, dtype="<f4").tobytes(order="C")
        ).hexdigest()
        del fused
        _close_memmaps(open_memmaps)
        open_memmaps.clear()
        gc.collect()

        truth_first_access = time.perf_counter()
        truth_first_access_unix_seconds = time.time()
        if truth_first_access <= both_scoring_completed:
            raise RuntimeError("full event truth access order is invalid")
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
            raise RuntimeError("outer-held truth entered fresh-inner evaluation")
        del all_true_events, _audit, _edf_root
        gc.collect()
        rows = np.load(staging / "row_indices.i64.npy", mmap_mode="r", allow_pickle=False)
        fused_probabilities = np.load(
            staging / "fused_probabilities.f32.npy", mmap_mode="r", allow_pickle=False
        )
        open_memmaps.extend((rows, fused_probabilities))
        evaluation_started = time.perf_counter()
        metrics = evaluate_timeline_partition(
            store,
            rows,
            fused_probabilities,
            true_events=inner_true_events,
            alarm_config=_alarm_config(),
            early_detection_tolerance_seconds=30.0,
        )
        evaluation_seconds = time.perf_counter() - evaluation_started
        event_metrics = metrics["event"]
        selected_metrics = {
            "threshold": FROZEN_THRESHOLD,
            "event_sensitivity": float(event_metrics["event_sensitivity"]),
            "false_alarms_per_hour": float(event_metrics["false_alarms_per_hour"]),
            "duty_cycle": float(event_metrics["alarm_duty_cycle"]),
        }
        serialization_probe = _canonical(
            {
                "metrics": metrics,
                "selected_metrics": selected_metrics,
                "route": route_artifact,
                "source": source.snapshot(),
            }
        )
        monitor.peak_rss = max(
            monitor.peak_rss, int(monitor.process.memory_info().rss)
        )
        serialization_probe_bytes = len(serialization_probe)
        del serialization_probe
        resource = _resource_evidence(monitor.finish())
        resource["pre_gate_serialization_probe_bytes"] = serialization_probe_bytes
        resource["serialization_included_in_sampled_peak"] = True
        gate = evaluate_fresh_confirmation_gate_v1(
            selected_metrics=selected_metrics,
            resource=resource,
            threshold=FROZEN_THRESHOLD,
            thresholds_evaluated=[FROZEN_THRESHOLD],
        )
        _close_memmaps(open_memmaps)
        open_memmaps.clear()
        source_snapshot = source.snapshot()
        code_at_end = _hash_paths(code_paths)
        source_at_end = _hash_paths(small_source_paths)
        large_states_at_end = _file_states(large_paths)
        if (
            code_at_end != code_at_start
            or source_at_end != source_at_start
            or large_states_at_end != large_states_at_start
        ):
            raise RuntimeError("fresh confirmation code/source drift detected")
        truth_provenance = {
            "first_access_after_both_model_scores": True,
            "truth_first_access_elapsed_seconds": truth_first_access - started,
            "truth_first_access_unix_seconds": truth_first_access_unix_seconds,
            "training_window_labels_accessed_before_scoring": True,
            "train_audit_sha256": source_contract.FROZEN_SOURCE_SHA256["train_audit"],
            "train_durations_sha256": source_contract.FROZEN_TRAIN_DURATIONS_SHA256,
            "train_events_sha256": source_contract.FROZEN_TRAIN_EVENTS_SHA256,
            "inner_held_events": len(inner_true_events),
            "full_train_events_authenticated_then_filtered": full_train_event_count,
            "full_train_truth_released_after_filtering": True,
            "outer_held_truth_used": False,
        }
        phase_timing = {
            "transformer_training_seconds": transformer_training_seconds,
            "transformer_original_training_seconds": training_cache[
                "original_training_elapsed_seconds"
            ],
            "transformer_training_checkpoint_reused": training_cache["reused"],
            "transformer_scoring_seconds": transformer_scoring_seconds,
            "transformer_decisions_per_second": (
                EXPECTED_INNER_HELD_ROWS / transformer_scoring_seconds
            ),
            "convnext_training_seconds": convnext_training_seconds,
            "convnext_scoring_seconds": convnext_scoring_seconds,
            "convnext_decisions_per_second": EXPECTED_INNER_HELD_ROWS
            / convnext_scoring_seconds,
            "fixed_threshold_evaluation_seconds": evaluation_seconds,
        }
        comparison_projection = _build_comparison_projection_v1(
            metrics=metrics,
            selected_metrics=selected_metrics,
            gate=gate,
            resource=resource,
            phase_timing=phase_timing,
        )
        result = {
            "schema_version": "cnn_transformer_fresh_inner_confirmation_result_v1",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_fold": INNER_FOLD,
            "seed": SEED,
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
            "run_contract": build_dry_run_contract(),
            "frozen_inner1_selection": frozen_selection,
            "fresh_route": route_artifact,
            "sample_plan": sample_evidence,
            "sampling_config": asdict(sampling_config),
            "parameter_count": 30_433 + 74_689,
            "model_config": {
                "convnext": asdict(convnext_config),
                "cnn_transformer": asdict(transformer_config),
                "fusion_operator": FROZEN_OPERATOR,
            },
            "models": {
                "convnext": {
                    "config": asdict(convnext_config),
                    "parameter_count": 30433,
                    "training": convnext_training,
                    "scoring": convnext_axis,
                    "physical_future_signal_prefetch": "bounded_chunk_offline_only",
                },
                "cnn_transformer": {
                    "config": asdict(transformer_config),
                    "parameter_count": 74689,
                    "training": transformer_training,
                    "scoring": transformer_axis,
                    "training_checkpoint": training_cache,
                    "physical_future_signal_prefetch": False,
                },
            },
            "fusion": {
                "operator": FROZEN_OPERATOR,
                "threshold": FROZEN_THRESHOLD,
                "operator_fitting_performed": False,
                "calibration_performed": False,
                "threshold_search_used": False,
                "thresholds_evaluated": [FROZEN_THRESHOLD],
                "axis_audit": axis_audit,
                "probability_sha256": fusion_probability_sha256,
            },
            "alarm_config": asdict(_alarm_config()),
            "model_metrics": metrics,
            "cnn_transformer_metrics": metrics,
            "selected_metrics": selected_metrics,
            "confirmation_gate": gate,
            "diagnostic_gate": gate,
            "threshold": {
                "source_split": "train",
                "outer_fold": OUTER_FOLD,
                "inner_fold": INNER_FOLD,
                "value": FROZEN_THRESHOLD,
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
            "resource": resource,
            "source": {
                **source_evidence,
                "after_transformer": source_after_transformer,
                "after_convnext": source_after_convnext,
                "final_snapshot": source_snapshot,
            },
            "truth_provenance": truth_provenance,
            "provenance": {
                "code_sha256_at_start": code_at_start,
                "code_sha256_at_end": code_at_end,
                "small_source_sha256_at_start": source_at_start,
                "small_source_sha256_at_end": source_at_end,
                "large_timeline_file_states_at_start": large_states_at_start,
                "large_timeline_file_states_at_end": large_states_at_end,
                "large_timeline_sha256_authenticated_by_store_loader": True,
                "drift_detected": False,
            },
            "phase_timing": phase_timing,
            "comparison_projection": comparison_projection,
            "runtime": _runtime(),
            "elapsed_seconds": time.perf_counter() - started,
        }
        _write_json(staging / "comparison_result.json", comparison_projection)
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "cnn_transformer_fresh_inner_confirmation_artifact_v1",
            "result_schema_version": result["schema_version"],
            "comparison_schema_version": comparison_projection["schema_version"],
            "scope": result["scope"],
            "promotable": False,
            "decision": result["decision"],
            "promotion_status": result["promotion_status"],
            "confirmation_gate": gate,
            "result_sha256": artifacts["result.json"],
            "comparison_result_sha256": artifacts["comparison_result.json"],
            "artifacts_sha256": artifacts,
            "resource": resource,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        if source is not None:
            source.close()
            source = None
        if store is not None:
            store.close()
            store = None
        gc.collect()
        staging.replace(output)
        _progress(
            "fresh_inner_confirmation_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=result["decision"],
            confirmation_passed=gate["all_required_passed"],
        )
        return result
    except BaseException as error:
        if resource is None and monitor is not None and monitor._thread.is_alive():
            resource = _resource_evidence(monitor.finish())
        _close_memmaps(open_memmaps)
        open_memmaps.clear()
        if source is not None:
            source.close()
            source = None
        if store is not None:
            store.close()
            store = None
        transformer_model = None
        convnext_model = None
        transformer_scored = None
        convnext_scored = None
        gc.collect()
        failure = {
            "schema_version": "cnn_transformer_fresh_inner_confirmation_failure_v1",
            "scope": _RUN_CONTRACT["scope"],
            "promotable": False,
            "decision": "controlled_stop_no_outer_access",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "resource": resource,
            "elapsed_seconds": time.perf_counter() - started,
            "code_sha256_at_start": code_at_start,
            "small_source_sha256_at_start": source_at_start,
        }
        try:
            _write_json(staging / "failure.json", failure)
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            _progress(
                "fresh_inner_confirmation_failed",
                evidence=str(failed),
                error_type=type(error).__name__,
            )
        except BaseException:
            pass
        raise
    finally:
        _close_memmaps(open_memmaps)
        if monitor is not None and monitor._thread.is_alive():
            monitor.finish()
        if source is not None:
            source.close()
        if store is not None:
            store.close()
        transformer_model = None
        convnext_model = None
        transformer_scored = None
        convnext_scored = None
        gc.collect()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--dry-run-contract",
        action="store_true",
        help="print the frozen contract without loading TUSZ data",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run_contract:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DEFAULT_OUTPUT", "build_dry_run_contract", "main", "run"]
