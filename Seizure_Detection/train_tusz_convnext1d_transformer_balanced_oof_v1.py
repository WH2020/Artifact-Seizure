"""Train one patient-balanced ConvNeXt + tiny-Transformer inner OOF stage.

The stage produces raw, aligned probabilities only.  It performs no event
truth loading, thresholding, calibration, candidate gating, or outer-held
waveform scoring.  Four independent invocations can later be cross-fit
calibrated without ever fitting a calibrator on its target fold.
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

from Seizure_Detection.optimized_pipeline.convnext1d_balanced_inner_oof_v1 import (
    build_restricted_event_balanced_sample_plan_v1,
    derive_balanced_inner_route_v1,
)


SCOPE = "train_only_outer2_balanced_inner_oof_stage_v1"
OUTER_FOLD = 2
SEED = 43
EXPECTED_INNER_TRAIN_PATIENTS = 420
EXPECTED_INNER_HELD_PATIENTS = 140
EXPECTED_OUTER_HELD_PATIENTS = 19
TRANSFORMER_ENDPOINT_BATCH_SIZE = 16
TRANSFORMER_CHECKPOINT_PATIENTS = 32
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024
BALANCED_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "balanced_inner_manifest_v1_seed43"
)
BALANCED_MANIFEST = BALANCED_ROOT / "balanced_patient_fold_manifest.json"
BALANCED_MANIFEST_SHA256 = (
    "7cb787088ae0d057a6c9032cd5d0e3ff78c071e1a734e6c4cf898fbd63f798a6"
)
BALANCED_PREPARATION_MANIFEST = BALANCED_ROOT / "manifest.json"
BALANCED_PREPARATION_MANIFEST_SHA256 = (
    "68e667e5c71933d5032eba80b3a864a6e5b5bd9d57900e098717c168d3df5a6c"
)
DEFAULT_TIMELINE_STORE = (
    REPO_ROOT / "output" / "convnext1d_confirmation" / "train_columnar_v1"
)
TIMELINE_SCHEMA_SHA256 = (
    "5021493c578fdb702e81542be9002133de0a2ebfb4d347d7f11c82ced3fbdd81"
)
DEFAULT_PACKED_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_confirmation"
    / "packed_signals_diagnostic_v1_seed42"
    / "packed_signal_manifest.json"
)
PACKED_MANIFEST_SHA256 = (
    "a955694de2c67e2a72bd143db37e5941fd3220136f718a82ddd54345687f6f34"
)
DEFAULT_FALLBACK_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "train_streaming_fallback_v3_seed42"
    / "trusted_manifest.json"
)
FALLBACK_MANIFEST_SHA256 = (
    "5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945"
)
DEFAULT_OUTPUT_ROOT = (
    REPO_ROOT / "output" / "convnext1d_transformer" / "balanced_oof_v1_seed43"
)


def _validate_inner_fold(inner_fold: int) -> int:
    if isinstance(inner_fold, bool) or not isinstance(inner_fold, int) or not 0 <= inner_fold < 4:
        raise ValueError("inner_fold must be an integer in [0, 3]")
    return inner_fold


def output_dir_for_fold(inner_fold: int) -> Path:
    return DEFAULT_OUTPUT_ROOT / f"inner{_validate_inner_fold(inner_fold)}"


def build_dry_run_contract(*, inner_fold: int) -> dict[str, object]:
    fold = _validate_inner_fold(inner_fold)
    return {
        "schema_version": "convnext_transformer_balanced_oof_stage_contract_v1",
        "scope": SCOPE,
        "source_split": "train",
        "outer_fold": OUTER_FOLD,
        "inner_fold": fold,
        "seed": SEED,
        "expected_inner_train_patients": EXPECTED_INNER_TRAIN_PATIENTS,
        "expected_inner_held_patients": EXPECTED_INNER_HELD_PATIENTS,
        "expected_outer_held_patients": EXPECTED_OUTER_HELD_PATIENTS,
        "balanced_manifest": str(BALANCED_MANIFEST),
        "balanced_manifest_sha256": BALANCED_MANIFEST_SHA256,
        "balanced_preparation_manifest_sha256": BALANCED_PREPARATION_MANIFEST_SHA256,
        "training_objective": "weighted_binary_cross_entropy",
        "epochs": 1,
        "sampling": {
            "positive_samples_per_run": 3,
            "max_negative_per_record": 24,
            "background_negative_per_record": 1,
            "negative_to_positive_ratio": 2.0,
            "short_event_weight": 2.0,
            "medium_event_weight": 1.5,
            "outer_held_labels_not_indexed_for_sampling": True,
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
            "checkpoint_patient_group_size": TRANSFORMER_CHECKPOINT_PATIENTS,
            "resumable_group_scoring": True,
        },
        "fusion_operator": "maximum",
        "threshold_search_used": False,
        "threshold_applied": False,
        "calibration_performed": False,
        "event_truth_used": False,
        "outer_held_labels_used": False,
        "outer_held_truth_used": False,
        "outer_held_waveforms_read": False,
        "candidate_gate_used": False,
        "candidate_record_filter_used": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "dev_eval_accessed": False,
        "require_guard_present": False,
        "packed_builder_compatibility": "immutable_manifest_recorded_builder_hashes_v1",
        "packed_manifest_index_shard_range_finite_toctou_checks_retained": True,
        "promotable": False,
        "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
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


def _load_json(path: Path, expected_sha256: str, label: str) -> dict[str, object]:
    if not path.is_file() or _sha256(path) != expected_sha256:
        raise ValueError(f"{label} fingerprint mismatch")
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is invalid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _write_json(path: Path, value: object) -> None:
    with path.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def _write_npy(path: Path, value: np.ndarray) -> None:
    with path.open("xb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())


def _record_code_map(store: object) -> dict[str, tuple[int, ...]]:
    result: dict[str, list[int]] = {}
    for record in store.records:
        result.setdefault(str(record["patient_id"]), []).append(int(record["record_code"]))
    return {patient: tuple(values) for patient, values in result.items()}


def _sample_evidence(store: object, plan: object, route: object) -> dict[str, object]:
    rows = np.asarray(plan.row_indices, dtype="<i8")
    weights = np.asarray(plan.sample_weights, dtype="<f4")
    labels = np.asarray(store.labels[rows], dtype=np.int8)
    sampled_patients = set(np.unique(store.patient_codes[rows]).astype(int).tolist())
    sampled_records = set(np.unique(store.record_codes[rows]).astype(int).tolist())
    if (
        rows.ndim != 1
        or rows.size == 0
        or weights.shape != rows.shape
        or not np.isin(labels, (0, 1)).all()
        or not sampled_patients <= set(route.inner_train_codes)
        or not sampled_records <= set(route.inner_train_record_codes)
        or sampled_patients & set(route.inner_held_codes | route.outer_held_codes)
        or sampled_records & set(route.inner_held_record_codes | route.outer_held_record_codes)
    ):
        raise RuntimeError("balanced OOF sample plan leaked or is malformed")
    return {
        "rows": int(rows.size),
        "positive_rows": int(np.sum(labels == 1)),
        "negative_rows": int(np.sum(labels == 0)),
        "row_sha256": hashlib.sha256(rows.tobytes(order="C")).hexdigest(),
        "weight_sha256": hashlib.sha256(weights.tobytes(order="C")).hexdigest(),
        "sampled_patients": len(sampled_patients),
        "sampled_records": len(sampled_records),
        "outer_held_labels_indexed_for_sampling": False,
        "provenance": list(plan.provenance),
    }


def _prepare(inner_fold: int):
    from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract
    from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
        TrainingSamplePlan,
        load_train_timeline_store,
    )
    from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_sampling_v3 import (
        EventBalancedSamplingConfigV3,
    )

    fold = _validate_inner_fold(inner_fold)
    preparation = _load_json(
        BALANCED_PREPARATION_MANIFEST,
        BALANCED_PREPARATION_MANIFEST_SHA256,
        "balanced preparation manifest",
    )
    if (
        preparation.get("status") != "complete"
        or preparation.get("scope") != "train_only_outer2_balanced_inner_manifest_v1"
        or preparation.get("source_split") != "train"
        or preparation.get("outer_held_labels_used") is not False
        or preparation.get("outer_held_truth_used") is not False
    ):
        raise ValueError("balanced preparation contract is invalid")
    manifest = _load_json(
        BALANCED_MANIFEST, BALANCED_MANIFEST_SHA256, "balanced patient manifest"
    )
    store = load_train_timeline_store(
        DEFAULT_TIMELINE_STORE,
        expected_schema_sha256=TIMELINE_SCHEMA_SHA256,
    )
    try:
        inner_assignment, outer_training, outer_held = source_contract._validate_outer_manifest(
            manifest, store
        )
        patient_codes = source_contract._patient_code_map(store)
        route = derive_balanced_inner_route_v1(
            inner_assignment=inner_assignment,
            outer_training=outer_training,
            outer_held=outer_held,
            patient_codes=patient_codes,
            record_codes=_record_code_map(store),
            outer_fold=OUTER_FOLD,
            inner_fold=fold,
            seed=SEED,
        )
        if (
            len(route.inner_train_patients) != EXPECTED_INNER_TRAIN_PATIENTS
            or len(route.inner_held_patients) != EXPECTED_INNER_HELD_PATIENTS
            or len(route.outer_held_patients) != EXPECTED_OUTER_HELD_PATIENTS
        ):
            raise RuntimeError("balanced OOF patient-count contract drift")
        sampling = EventBalancedSamplingConfigV3(
            seed=SEED,
            positive_samples_per_run=3,
            max_negative_per_record=24,
            background_negative_per_record=1,
            negative_to_positive_ratio=2.0,
            short_event_weight=2.0,
            medium_event_weight=1.5,
        )
        all_codes = set(patient_codes.values())
        restricted_plan = build_restricted_event_balanced_sample_plan_v1(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=set(route.inner_train_codes),
            held_patient_codes=all_codes - set(route.inner_train_codes),
            config=sampling,
        )
        plan = TrainingSamplePlan(
            row_indices=restricted_plan.row_indices,
            sample_weights=restricted_plan.sample_weights,
            provenance=restricted_plan.provenance,
        )
        sample = _sample_evidence(store, plan, route)
        held_records = [
            record
            for record in store.records
            if int(record["record_code"]) in route.inner_held_record_codes
        ]
        held_rows = sum(int(record["row_stop"]) - int(record["row_start"]) for record in held_records)
        preflight = {
            "scope": SCOPE,
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_fold": fold,
            "route": route.to_artifact(),
            "sample_plan": sample,
            "inner_held_records": len(held_records),
            "inner_held_rows": held_rows,
            "event_truth_used": False,
            "outer_held_labels_used_for_sampling": False,
            "outer_held_waveforms_read": False,
        }
        return store, route, plan, sampling, preflight, patient_codes
    except BaseException:
        store.close()
        raise


def preflight(inner_fold: int) -> dict[str, object]:
    store = None
    try:
        store, _route, _plan, _sampling, evidence, _codes = _prepare(inner_fold)
        return evidence
    finally:
        if store is not None:
            store.close()


def _model_sha256(model: object) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _validate_scored_axis(scored: object, store: object, route: object, label: str) -> dict[str, object]:
    rows = np.asarray(scored.row_indices, dtype=np.int64)
    probabilities = np.asarray(scored.probabilities, dtype=np.float32)
    expected_records = [
        record for record in store.records if int(record["record_code"]) in route.inner_held_record_codes
    ]
    expected_record_codes = tuple(int(record["record_code"]) for record in expected_records)
    expected_rows = sum(int(record["row_stop"]) - int(record["row_start"]) for record in expected_records)
    if (
        tuple(int(value) for value in scored.record_codes) != expected_record_codes
        or set(int(value) for value in scored.patient_codes) != set(route.inner_held_codes)
        or rows.shape != (expected_rows,)
        or probabilities.shape != rows.shape
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or int(getattr(scored, "future_dependency_samples", -1)) != 0
    ):
        raise RuntimeError(f"{label} balanced OOF scored axis is invalid")
    cursor = 0
    digest = hashlib.sha256()
    for record in expected_records:
        start = int(record["row_start"])
        stop = int(record["row_stop"])
        count = stop - start
        observed = np.asarray(rows[cursor : cursor + count], dtype="<i8")
        expected = np.arange(start, stop, dtype="<i8")
        if not np.array_equal(observed, expected):
            raise RuntimeError(f"{label} balanced OOF record boundary drift")
        digest.update(observed.tobytes(order="C"))
        cursor += count
    return {
        "rows": int(rows.size),
        "records": len(expected_records),
        "patients": len(route.inner_held_codes),
        "row_sha256": digest.hexdigest(),
        "probability_sha256": hashlib.sha256(
            probabilities.astype("<f4", copy=False).tobytes(order="C")
        ).hexdigest(),
        "source_sha256": str(scored.source_sha256),
        "future_dependency_samples": 0,
    }


def _code_paths() -> dict[str, Path]:
    pipeline = SCRIPT_DIR / "optimized_pipeline"
    return {
        "balanced_runner": Path(__file__).resolve(),
        "balanced_contract": pipeline / "convnext1d_balanced_inner_oof_v1.py",
        "bce_audit": pipeline / "convnext1d_bce_training_audit_v1.py",
        "packed_builder_compatibility": pipeline / "convnext1d_packed_builder_compat_v1.py",
        "fresh_checkpoint_helper": SCRIPT_DIR / "train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1.py",
        "source_contract": SCRIPT_DIR / "run_tusz_convnext1d_end_to_end_single_fold.py",
        "convnext_model": pipeline / "convnext1d_end_to_end.py",
        "convnext_primitives": pipeline / "convnext1d_confirmation.py",
        "transformer_model": pipeline / "convnext1d_transformer_end_to_end.py",
        "training_v2": pipeline / "convnext1d_end_to_end_single_fold_v2.py",
        "training_v3": pipeline / "convnext1d_end_to_end_single_fold_v3.py",
        "scoring": pipeline / "convnext1d_transformer_resumable_scoring_v1.py",
        "signal_source": pipeline / "convnext1d_end_to_end_signal_source_v3.py",
        "source_loader": pipeline / "convnext1d_end_to_end_run_support_v3.py",
        "fusion": pipeline / "convnext1d_transformer_late_fusion_v1.py",
    }


def _hash_paths(paths: Mapping[str, Path]) -> dict[str, str]:
    return {name: _sha256(path) for name, path in paths.items()}


def _resource(raw: Mapping[str, object]) -> dict[str, object]:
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


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def run(inner_fold: int, output_dir: Path | None = None) -> dict[str, object]:
    import torch

    from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract
    from Seizure_Detection import (
        train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1 as fresh,
    )
    from Seizure_Detection.optimized_pipeline.convnext1d_bce_training_audit_v1 import (
        BCE_OBJECTIVE_NAME,
        train_model_from_sample_plan_bce_audited_v1,
        train_model_from_sample_plan_buffered_bce_audited_v1,
    )
    from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
        CausalConvNeXt1DEndToEnd,
        EndToEndConvNeXtConfig,
    )
    from Seizure_Detection.optimized_pipeline import (
        convnext1d_end_to_end_run_support_v3 as source_loader,
    )
    from Seizure_Detection.optimized_pipeline.convnext1d_packed_builder_compat_v1 import (
        FROZEN_PACKED_BUILDER_CODE_SHA256,
        load_packed_signal_source_focal_compat_v1,
    )
    from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
        score_records_dense_streaming,
    )
    from Seizure_Detection.optimized_pipeline.convnext1d_transformer_end_to_end import (
        CausalConvNeXtTransformer1DEndToEnd,
        ConvNeXtTransformer1DConfig,
    )
    from Seizure_Detection.optimized_pipeline.convnext1d_transformer_late_fusion_v1 import (
        fuse_probabilities_v1,
        validate_aligned_probability_axes_v1,
    )
    from Seizure_Detection.optimized_pipeline.convnext1d_transformer_resumable_scoring_v1 import (
        score_patients_resumable_v1,
    )

    fold = _validate_inner_fold(inner_fold)
    output = (output_dir or output_dir_for_fold(fold)).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite balanced OOF stage: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    resume_root = output.with_name(output.name + ".resume-v1")
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    store = None
    source = None
    resource = None
    transformer_model = None
    convnext_model = None
    transformer_scored = None
    convnext_scored = None
    original_buffered_trainer = fresh.train_model_from_sample_plan_buffered_v3
    original_packed_loader = source_loader.load_packed_signal_source
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        code_paths = _code_paths()
        code_at_start = _hash_paths(code_paths)
        source_paths = {
            "balanced_manifest": BALANCED_MANIFEST,
            "balanced_preparation_manifest": BALANCED_PREPARATION_MANIFEST,
            "timeline_schema": DEFAULT_TIMELINE_STORE / "schema.json",
            "packed_manifest": DEFAULT_PACKED_MANIFEST,
            "fallback_manifest": DEFAULT_FALLBACK_MANIFEST,
        }
        source_at_start = _hash_paths(source_paths)
        if source_at_start["balanced_manifest"] != BALANCED_MANIFEST_SHA256:
            raise RuntimeError("balanced manifest drift before training")
        store, route, plan, sampling, preflight_evidence, patient_codes = _prepare(fold)
        route_artifact = route.to_artifact()
        sample_evidence = dict(preflight_evidence["sample_plan"])
        _progress(
            "balanced_oof_preflight_complete",
            inner_fold=fold,
            sampled_rows=sample_evidence["rows"],
            held_rows=preflight_evidence["inner_held_rows"],
            held_patients=len(route.inner_held_patients),
        )
        source_loader.load_packed_signal_source = (
            load_packed_signal_source_focal_compat_v1
        )
        source, source_evidence = source_loader.load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=PACKED_MANIFEST_SHA256,
            fallback_manifest_path=DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )

        transformer_config = ConvNeXtTransformer1DConfig()
        torch.manual_seed(SEED)
        transformer_model = CausalConvNeXtTransformer1DEndToEnd(transformer_config)
        transformer_parameters = sum(value.numel() for value in transformer_model.parameters())
        training_contract = {
            "schema_version": "convnext_transformer_balanced_bce_training_resume_v1",
            "scope": SCOPE,
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_fold": fold,
            "seed": SEED,
            "balanced_manifest_sha256": BALANCED_MANIFEST_SHA256,
            "route_sha256": route_artifact["route_sha256"],
            "sample_row_sha256": sample_evidence["row_sha256"],
            "sample_weight_sha256": sample_evidence["weight_sha256"],
            "training_objective": BCE_OBJECTIVE_NAME,
            "model_config": asdict(transformer_config),
            "training_config": build_dry_run_contract(inner_fold=fold)["transformer"],
            "code_sha256": code_at_start,
        }
        fresh.train_model_from_sample_plan_buffered_v3 = (
            train_model_from_sample_plan_buffered_bce_audited_v1
        )
        _progress("balanced_oof_transformer_training_started", inner_fold=fold)
        transformer_training, transformer_training_seconds, transformer_cache = (
            fresh._load_or_train_transformer_v1(
                transformer_model,
                store,
                plan,
                source,
                resume_root=resume_root,
                training_contract=training_contract,
            )
        )
        if transformer_training.get("training_objective") != BCE_OBJECTIVE_NAME:
            raise RuntimeError("Transformer training objective audit is missing")
        _progress(
            "balanced_oof_transformer_training_completed",
            inner_fold=fold,
            elapsed_seconds=transformer_training_seconds,
            reused=transformer_cache["reused"],
        )
        scoring_started = time.perf_counter()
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
                "balanced_oof_transformer_scoring_checkpoint", inner_fold=fold, **dict(evidence)
            ),
        )
        transformer_scoring_seconds = time.perf_counter() - scoring_started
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
        del transformer_scored, transformer_model
        transformer_scored = None
        transformer_model = None
        gc.collect()

        convnext_config = EndToEndConvNeXtConfig(chunk_seconds=60)
        torch.manual_seed(SEED)
        convnext_model = CausalConvNeXt1DEndToEnd(convnext_config)
        convnext_parameters = sum(value.numel() for value in convnext_model.parameters())
        _progress("balanced_oof_convnext_training_started", inner_fold=fold)
        phase_started = time.perf_counter()
        convnext_training = train_model_from_sample_plan_bce_audited_v1(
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
        if convnext_training.get("training_objective") != BCE_OBJECTIVE_NAME:
            raise RuntimeError("ConvNeXt training objective audit is missing")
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
        rows = np.load(staging / "row_indices.i64.npy", mmap_mode="r", allow_pickle=False)
        if not np.array_equal(np.asarray(convnext_scored.row_indices), rows):
            raise RuntimeError("balanced ConvNeXt/Transformer axes differ")
        del rows
        torch.save(convnext_model.state_dict(), staging / "convnext_model_state.pt")
        _write_npy(
            staging / "convnext_probabilities.f32.npy",
            np.asarray(convnext_scored.probabilities, dtype="<f4"),
        )
        del convnext_scored, convnext_model
        convnext_scored = None
        convnext_model = None
        gc.collect()

        rows = np.load(staging / "row_indices.i64.npy", mmap_mode="r", allow_pickle=False)
        transformer_probability = np.load(
            staging / "transformer_probabilities.f32.npy", mmap_mode="r", allow_pickle=False
        )
        convnext_probability = np.load(
            staging / "convnext_probabilities.f32.npy", mmap_mode="r", allow_pickle=False
        )
        axis_audit = validate_aligned_probability_axes_v1(
            rows, convnext_probability, rows, transformer_probability
        )
        fused = fuse_probabilities_v1("maximum", convnext_probability, transformer_probability)
        _write_npy(staging / "fused_probabilities.f32.npy", fused)
        fused_sha256 = hashlib.sha256(
            np.asarray(fused, dtype="<f4").tobytes(order="C")
        ).hexdigest()
        del rows, transformer_probability, convnext_probability, fused
        gc.collect()

        resource = _resource(monitor.finish())
        source_snapshot = source.snapshot()
        source.close()
        source = None
        store.close()
        store = None
        code_at_end = _hash_paths(code_paths)
        source_at_end = _hash_paths(source_paths)
        if code_at_end != code_at_start or source_at_end != source_at_start:
            raise RuntimeError("balanced OOF code/source drift detected")
        elapsed = time.perf_counter() - started
        phase_timing = {
            "transformer_training_seconds": transformer_training_seconds,
            "transformer_original_training_seconds": transformer_cache[
                "original_training_elapsed_seconds"
            ],
            "transformer_training_checkpoint_reused": transformer_cache["reused"],
            "transformer_scoring_seconds": transformer_scoring_seconds,
            "transformer_decisions_per_second": (
                preflight_evidence["inner_held_rows"] / transformer_scoring_seconds
            ),
            "convnext_training_seconds": convnext_training_seconds,
            "convnext_scoring_seconds": convnext_scoring_seconds,
            "convnext_decisions_per_second": (
                preflight_evidence["inner_held_rows"] / convnext_scoring_seconds
            ),
        }
        decision = (
            "balanced_oof_stage_complete_resource_pass"
            if resource["passed"]
            else "controlled_reject_resource_gate"
        )
        result = {
            "schema_version": "convnext_transformer_balanced_oof_stage_result_v1",
            "scope": SCOPE,
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_fold": fold,
            "seed": SEED,
            "decision": decision,
            "promotable": False,
            "run_contract": build_dry_run_contract(inner_fold=fold),
            "route": route_artifact,
            "sample_plan": sample_evidence,
            "sampling_config": asdict(sampling),
            "models": {
                "convnext": {
                    "parameter_count": convnext_parameters,
                    "config": asdict(convnext_config),
                    "training": convnext_training,
                    "scoring": convnext_axis,
                },
                "cnn_transformer": {
                    "parameter_count": transformer_parameters,
                    "config": asdict(transformer_config),
                    "training": transformer_training,
                    "training_checkpoint": transformer_cache,
                    "scoring": transformer_axis,
                },
            },
            "parameter_count": convnext_parameters + transformer_parameters,
            "fusion": {
                "operator": "maximum",
                "operator_fitting_performed": False,
                "threshold_applied": False,
                "calibration_performed": False,
                "axis_audit": axis_audit,
                "probability_sha256": fused_sha256,
            },
            "event_truth_used": False,
            "outer_held_labels_used_for_sampling": False,
            "outer_held_truth_used": False,
            "outer_held_waveforms_read": False,
            "candidate_gate_used": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "dev_eval_accessed": False,
            "resource": resource,
            "phase_timing": phase_timing,
            "source": {**source_evidence, "final_snapshot": source_snapshot},
            "packed_builder_compatibility": {
                "scope": "explicit_balanced_oof_runner_only",
                "builder_code_sha256": dict(FROZEN_PACKED_BUILDER_CODE_SHA256),
                "manifest_index_shard_range_finite_toctou_checks_retained": True,
            },
            "provenance": {
                "code_sha256_at_start": code_at_start,
                "code_sha256_at_end": code_at_end,
                "source_sha256_at_start": source_at_start,
                "source_sha256_at_end": source_at_end,
                "drift_detected": False,
            },
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "torch_threads": torch.get_num_threads(),
                "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "device": "cpu",
            },
            "elapsed_seconds": elapsed,
        }
        _write_json(staging / "preflight.json", preflight_evidence)
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext_transformer_balanced_oof_stage_artifact_v1",
            "scope": SCOPE,
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_fold": fold,
            "decision": decision,
            "promotable": False,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "resource": resource,
            "elapsed_seconds": elapsed,
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "balanced_oof_stage_published",
            inner_fold=fold,
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=decision,
        )
        return result
    except BaseException as error:
        if resource is None and monitor._thread.is_alive():
            resource = _resource(monitor.finish())
        if source is not None:
            source.close()
        if store is not None:
            store.close()
        transformer_model = None
        convnext_model = None
        transformer_scored = None
        convnext_scored = None
        gc.collect()
        failure = {
            "schema_version": "convnext_transformer_balanced_oof_stage_failure_v1",
            "scope": SCOPE,
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_fold": fold,
            "decision": "controlled_stop_no_outer_access",
            "promotable": False,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "event_truth_used": False,
            "outer_held_truth_used": False,
            "outer_held_waveforms_read": False,
            "resource": resource,
            "elapsed_seconds": time.perf_counter() - started,
        }
        try:
            _write_json(staging / "failure.json", failure)
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            _progress(
                "balanced_oof_stage_failed",
                inner_fold=fold,
                evidence=str(failed),
                error_type=type(error).__name__,
            )
        except BaseException:
            pass
        raise
    finally:
        fresh.train_model_from_sample_plan_buffered_v3 = original_buffered_trainer
        source_loader.load_packed_signal_source = original_packed_loader
        if monitor._thread.is_alive():
            monitor.finish()
        if source is not None:
            source.close()
        if store is not None:
            store.close()
        gc.collect()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inner-fold", type=int, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run-contract", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    fold = _validate_inner_fold(args.inner_fold)
    if args.dry_run_contract:
        result = build_dry_run_contract(inner_fold=fold)
    elif args.preflight:
        result = preflight(fold)
    else:
        result = run(fold, args.output_dir)
    print(_canonical(result).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BALANCED_MANIFEST_SHA256",
    "build_dry_run_contract",
    "main",
    "output_dir_for_fold",
    "preflight",
    "run",
]
