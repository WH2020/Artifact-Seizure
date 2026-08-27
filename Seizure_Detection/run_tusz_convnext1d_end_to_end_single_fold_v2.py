"""Run the corrected pure ConvNeXt1D outer-2 train-only diagnostic.

Version 2 removes the XGBoost-derived record filter, trains from the complete
timeline sample plan, uses exact analytical left context, and places alarms at
the time a one-second decision is actually available.  XGBoost is opened only
after ConvNeXt threshold freezing and outer-held scoring, as a post-hoc metric
baseline on the same decision-time axis.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid
from typing import Mapping

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_tusz_convnext1d_end_to_end_single_fold as v1_runner
from optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    TimelineSamplingConfig,
    assess_end_to_end_acceptance,
    build_training_sample_plan,
    load_train_timeline_store,
    make_end_to_end_result,
)
from optimized_pipeline.convnext1d_end_to_end_signal_cache_v2 import (
    AuthenticatedEDFFallbackCache,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    evaluate_timeline_partition,
    freeze_threshold_from_inner_oof,
    score_records_dense,
    train_model_from_sample_plan,
)
from optimized_pipeline.postprocessing import AlarmConfig
from prepare_tusz_convnext1d_nested_store import (
    FROZEN_SOURCE_SHA256,
    FROZEN_TRAIN_DURATIONS_SHA256,
    FROZEN_TRAIN_EVENTS_SHA256,
)


OUTER_FOLD = 2
SEED = 42
MAX_RSS_DELTA_BYTES = 512 * 1024 * 1024
TIMELINE_SCHEMA_SHA256 = v1_runner.TIMELINE_SCHEMA_SHA256
PACKED_MANIFEST_SHA256 = v1_runner.PACKED_MANIFEST_SHA256
XGB_DIAGNOSTIC_MANIFEST_SHA256 = v1_runner.XGB_DIAGNOSTIC_MANIFEST_SHA256

DEFAULT_TIMELINE_STORE = v1_runner.DEFAULT_TIMELINE_STORE
DEFAULT_PACKED_MANIFEST = v1_runner.DEFAULT_PACKED_MANIFEST
DEFAULT_FOLD_MANIFEST = v1_runner.DEFAULT_FOLD_MANIFEST
DEFAULT_TRAIN_AUDIT = v1_runner.DEFAULT_TRAIN_AUDIT
DEFAULT_TRAIN_DURATIONS = v1_runner.DEFAULT_TRAIN_DURATIONS
DEFAULT_TRAIN_EVENTS = v1_runner.DEFAULT_TRAIN_EVENTS
DEFAULT_XGB_MANIFEST = v1_runner.DEFAULT_XGB_MANIFEST
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "single_fold_outer2_diagnostic_v2_seed42"
)
DEFAULT_FALLBACK_CACHE = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "train_edf_fallback_cache_v2_seed42"
)

RUN_CONTRACT = {
    "candidate_gate_used": False,
    "training_sample_plan": "full_timeline_plan_no_record_filter",
    "decision_time_semantics": "window_end_available_time_no_backfill",
    "xgboost_role": "posthoc_baseline_only",
    "epochs": 1,
    "batch_size": 4,
    "chunk_seconds": 60,
    "threshold_grid": "fixed_0p005_plus_101_quantiles",
}

# Captured immediately after the failed four-inner run and before the resume
# implementation changed the runner/core source.  The failed directory is
# retained read-only and these hashes identify the code that produced its OOF.
FAILED_INNER_RUN_CODE_SHA256 = {
    "confirmation_backbone_and_packed_loader": "cf3d0b38f0dd6da279f41eaeec20c9c48b4aa1568b9c3f106e0252b622e04b71",
    "hybrid_signal_source_v1": "7dce7cfcba34864d266361e1c219e808e3cab34c486c21b521850cc0e4385c33",
    "metrics": "7abcb73b7eda4945eb9328826d7bf471d296314e35ace9750a9a26f24ed162dd",
    "model": "a234ea462b5838ed732269af6afc577d218b393a659f2a5c59181a55ed28415b",
    "nested_store_preparer": "f24f0e87521013d117c444171d31a865dc6d1f2d17cf952f586c97e1ccb42856",
    "postprocessing": "992c9a16f9b5694b64c1ce4f4ee595e7dd6d1cf4f23de5ac436d2777d14c09ff",
    "runner_v1_helpers": "db601e8a73e7869841a827c98e4b08b014a7e37ef8748cdc99501388565cbea3",
    "runner_v2": "a536d0fd91a4dc8fb0bb944338e3f7ba81a312ed5922005f7259ccf43466ae23",
    "signal_cache_v2": "ec3093001630f3dd5b90deff433215564183cf5c3f3ec9554328689a4a7f6be4",
    "single_fold_core_v2": "c89316b1e34935a38af7dadf16ab2e096139e72208ec2975e1827287b9e75b3b",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    v1_runner._write_json(path, value)


def _write_npy(path: Path, value: np.ndarray) -> None:
    v1_runner._write_npy(path, value)


def _progress(phase: str, **values: object) -> None:
    print(_canonical_bytes({"phase": phase, **values}).decode("utf-8"), flush=True)


def _dependency_paths() -> dict[str, Path]:
    pipeline = SCRIPT_DIR / "optimized_pipeline"
    return {
        "runner_v2": Path(__file__).resolve(),
        "runner_v1_helpers": SCRIPT_DIR / "run_tusz_convnext1d_end_to_end_single_fold.py",
        "model": pipeline / "convnext1d_end_to_end.py",
        "single_fold_core_v2": pipeline / "convnext1d_end_to_end_single_fold_v2.py",
        "signal_cache_v2": pipeline / "convnext1d_end_to_end_signal_cache_v2.py",
        "hybrid_signal_source_v1": pipeline / "convnext1d_end_to_end_single_fold.py",
        "confirmation_backbone_and_packed_loader": pipeline / "convnext1d_confirmation.py",
        "nested_store_preparer": SCRIPT_DIR / "prepare_tusz_convnext1d_nested_store.py",
        "metrics": pipeline / "metrics.py",
        "postprocessing": pipeline / "postprocessing.py",
    }


def _snapshot_dependency_hashes(paths: Mapping[str, Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for name, path in sorted(paths.items()):
        resolved = Path(path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"dependency source is missing: {name}")
        result[str(name)] = _sha256(resolved)
    return result


def _assert_dependency_hashes_unchanged(
    paths: Mapping[str, Path], frozen: Mapping[str, str]
) -> None:
    observed = _snapshot_dependency_hashes(paths)
    if observed != dict(frozen):
        changed = sorted(
            set(observed) | set(frozen),
            key=str,
        )
        changed = [name for name in changed if observed.get(name) != frozen.get(name)]
        raise RuntimeError("dependency source drift: " + ",".join(changed))


def _package_version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _runtime_environment() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "scipy": _package_version("scipy"),
        "psutil": _package_version("psutil"),
        "pyedflib": _package_version("pyedflib"),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "torch_deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "device": "cpu",
    }


def _fixed_source_paths() -> dict[str, tuple[Path, str]]:
    return {
        "timeline_schema": (
            DEFAULT_TIMELINE_STORE / "schema.json",
            TIMELINE_SCHEMA_SHA256,
        ),
        "fold_manifest": (
            DEFAULT_FOLD_MANIFEST,
            FROZEN_SOURCE_SHA256["fold_manifest"],
        ),
        "train_audit": (
            DEFAULT_TRAIN_AUDIT,
            FROZEN_SOURCE_SHA256["train_audit"],
        ),
        "train_durations": (
            DEFAULT_TRAIN_DURATIONS,
            FROZEN_TRAIN_DURATIONS_SHA256,
        ),
        "train_events": (
            DEFAULT_TRAIN_EVENTS,
            FROZEN_TRAIN_EVENTS_SHA256,
        ),
        "packed_manifest": (
            DEFAULT_PACKED_MANIFEST,
            PACKED_MANIFEST_SHA256,
        ),
        "xgb_diagnostic_manifest_baseline_only": (
            DEFAULT_XGB_MANIFEST,
            XGB_DIAGNOSTIC_MANIFEST_SHA256,
        ),
    }


def _assert_fixed_sources() -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, (path, expected) in _fixed_source_paths().items():
        digest = _sha256(path)
        if digest != expected:
            raise RuntimeError(f"fixed source fingerprint mismatch: {name}")
        observed[name] = digest
    return observed


def _threshold_grid(probabilities: np.ndarray) -> tuple[float, ...]:
    values = np.asarray(probabilities, dtype=np.float64)
    fixed = np.linspace(0.0, 1.0, 201)
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, 101))
    return tuple(sorted({float(value) for value in np.concatenate((fixed, quantiles))}))


def _combine_resource_evidence(
    prior: Mapping[str, object], current: Mapping[str, object]
) -> dict[str, object]:
    prior_delta = int(prior["sampled_peak_rss_delta_bytes"])
    current_delta = int(current["sampled_peak_rss_delta_bytes"])
    limit = min(
        int(prior["max_sampled_peak_rss_delta_bytes"]),
        int(current["max_sampled_peak_rss_delta_bytes"]),
    )
    delta = max(prior_delta, current_delta)
    return {
        "rss_start_bytes": int(current["rss_start_bytes"]),
        "rss_end_bytes": int(current["rss_end_bytes"]),
        "sampled_peak_rss_bytes": max(
            int(prior["sampled_peak_rss_bytes"]),
            int(current["sampled_peak_rss_bytes"]),
        ),
        "sampled_peak_rss_delta_bytes": delta,
        "max_sampled_peak_rss_delta_bytes": limit,
        "rss_measurement": "max_of_failed_inner_run_and_resume_run_process_deltas",
        "passed": bool(prior.get("passed") is True and current.get("passed") is True),
        "prior_failed_run": dict(prior),
        "resume_run": dict(current),
    }


def _save_score_stage(
    root: Path,
    stage: str,
    rows: np.ndarray,
    probabilities: np.ndarray,
    audit: Mapping[str, object],
) -> dict[str, object]:
    stage_dir = root / stage
    rows_path = stage_dir / "row_indices.i64.npy"
    scores_path = stage_dir / "probabilities.f32.npy"
    audit_path = stage_dir / "audit.json"
    _write_npy(rows_path, np.asarray(rows, dtype="<i8"))
    _write_npy(scores_path, np.asarray(probabilities, dtype="<f4"))
    _write_json(audit_path, dict(audit))
    return {
        "stage": stage,
        "rows": int(len(rows)),
        "row_indices_sha256": _sha256(rows_path),
        "probabilities_sha256": _sha256(scores_path),
        "audit_sha256": _sha256(audit_path),
    }


def _load_resume_failure(root: Path) -> tuple[dict[str, object], dict[str, str]]:
    root = Path(root).resolve()
    failure_path = root / "failure.json"
    if not root.is_dir() or ".FAILED-" not in root.name or not failure_path.is_file():
        raise ValueError("resume source is not a preserved v2 FAILED directory")
    try:
        failure = json.loads(failure_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("resume failure evidence is invalid") from error
    if (
        not isinstance(failure, dict)
        or failure.get("schema_version")
        != "convnext1d_end_to_end_single_fold_failure_v2"
        or failure.get("error_type") != "ValueError"
        or failure.get("error")
        != "inner-OOF threshold gate has no sensitivity-feasible setting"
        or not isinstance(failure.get("resource"), dict)
    ):
        raise ValueError("resume failure did not stop at the expected train-only gate")
    fingerprints = {
        "failure.json": _sha256(failure_path),
    }
    return failure, fingerprints


def _expected_partition_rows(store: object, patient_codes: set[int]) -> np.ndarray:
    selected = [
        record
        for record in store.records
        if int(record["patient_code"]) in patient_codes
    ]
    return np.concatenate(
        [
            np.arange(int(record["row_start"]), int(record["row_stop"]), dtype=np.int64)
            for record in selected
        ]
    )


def _load_resumed_inner_stage(
    resume_root: Path,
    inner_fold: int,
    store: object,
    held_patient_codes: set[int],
    sampled_rows: int,
    model_config: EndToEndConvNeXtConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, object], dict[str, str]]:
    stage = Path(resume_root).resolve() / "inner_oof" / f"inner{inner_fold}"
    rows_path = stage / "row_indices.i64.npy"
    scores_path = stage / "probabilities.f32.npy"
    audit_path = stage / "audit.json"
    if not all(path.is_file() for path in (rows_path, scores_path, audit_path)):
        raise ValueError("resumed inner stage is incomplete")
    try:
        rows = np.load(rows_path, allow_pickle=False)
        scores = np.load(scores_path, allow_pickle=False)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("resumed inner stage cannot be decoded") from error
    if rows.dtype != np.dtype("int64") or scores.dtype != np.dtype("float32"):
        raise ValueError("resumed inner stage dtype is invalid")
    expected_rows = _expected_partition_rows(store, held_patient_codes)
    if (
        scores.shape != rows.shape
        or not np.array_equal(rows, expected_rows)
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("resumed inner stage axis or probabilities are invalid")
    if not isinstance(audit, dict) or not isinstance(audit.get("training"), dict):
        raise ValueError("resumed inner stage audit is invalid")
    training = audit["training"]
    if (
        audit.get("scope") != "non_promotable_outer2_inner_oof_stage_v2"
        or int(audit.get("outer_fold", -1)) != OUTER_FOLD
        or int(audit.get("inner_fold", -1)) != inner_fold
        or audit.get("source_split") != "train"
        or audit.get("candidate_gate_used") is not False
        or audit.get("training_signal_coverage_incomplete") is not False
        or int(audit.get("held_timeline_rows", -1)) != rows.size
        or int(audit.get("full_timeline_sampled_training_rows", -1)) != sampled_rows
        or int(training.get("sampled_rows", -1)) != sampled_rows
        or training.get("training_signal_coverage") != "full_plan"
        or int(training.get("future_samples_read", -1)) != 0
        or int(training.get("endpoint_input_samples", -1))
        != model_config.required_left_context_samples + 1
        or _canonical_bytes(audit.get("model_config"))
        != _canonical_bytes(asdict(model_config))
    ):
        raise ValueError("resumed inner stage violates the v2 training contract")
    fingerprints = {
        "row_indices": _sha256(rows_path),
        "probabilities": _sha256(scores_path),
        "audit": _sha256(audit_path),
    }
    return rows, scores, audit, fingerprints


def _load_hybrid_source_v2(
    store: object,
    audit_rows: Mapping[tuple[str, str], Mapping[str, object]],
    edf_root: Path,
    cache_dir: Path,
):
    source, base_record_codes, evidence = v1_runner._load_hybrid_source(
        store,
        DEFAULT_PACKED_MANIFEST,
        audit_rows,
        edf_root,
        DEFAULT_TRAIN_AUDIT,
    )
    cache = AuthenticatedEDFFallbackCache(cache_dir, source.fallback_reader)
    source.fallback_reader = cache.read
    evidence = {
        **evidence,
        "training_policy": "full_sample_plan_packed_or_persistent_authenticated_edf_cache",
        "packed_cache_used_as_record_filter": False,
        "persistent_edf_fallback_cache": str(cache_dir.resolve()),
    }
    return source, cache, base_record_codes, evidence


def _load_xgb_outer2_baseline_decision_end(
    manifest_path: Path,
    store: object,
    true_events: list[object],
    expected_outer_rows: np.ndarray,
) -> tuple[dict[str, object], dict[str, object]]:
    manifest = v1_runner._load_json(
        manifest_path,
        XGB_DIAGNOSTIC_MANIFEST_SHA256,
        "XGBoost diagnostic comparison manifest",
    )
    if (
        not isinstance(manifest, dict)
        or manifest.get("scope") != "non_promotable_constraint_diagnostic_v1"
        or manifest.get("promotable") is not False
    ):
        raise ValueError("XGBoost comparison manifest scope is invalid")
    entries = manifest.get("outer_folds")
    if not isinstance(entries, list) or len(entries) != 5:
        raise ValueError("XGBoost comparison outer list is invalid")
    entry = entries[OUTER_FOLD]
    if not isinstance(entry, dict) or int(entry.get("outer_fold", -1)) != OUTER_FOLD:
        raise ValueError("XGBoost outer-2 descriptor is invalid")
    stage = manifest_path.parent / str(entry["path"])
    hashes = entry.get("artifacts_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("XGBoost outer-2 artifact fingerprints are missing")
    score_path = stage / "scores.f32"
    row_path = stage / "timeline_source_row_index.i64"
    if _sha256(score_path) != str(hashes.get("scores.f32", "")):
        raise ValueError("XGBoost outer-2 score fingerprint mismatch")
    if _sha256(row_path) != str(hashes.get("timeline_source_row_index.i64", "")):
        raise ValueError("XGBoost outer-2 row-axis fingerprint mismatch")
    rows = np.fromfile(row_path, dtype="<i8")
    scores = np.fromfile(score_path, dtype="<f4")
    expected = np.asarray(expected_outer_rows, dtype=np.int64)
    if not np.array_equal(rows, expected) or scores.shape != rows.shape:
        raise ValueError("XGBoost outer-2 axis disagrees with ConvNeXt held axis")
    alarm_payload = entry.get("alarm_config")
    if not isinstance(alarm_payload, dict):
        raise ValueError("XGBoost frozen alarm configuration is missing")
    alarm_config = AlarmConfig(**alarm_payload)
    metrics = evaluate_timeline_partition(
        store,
        rows,
        scores,
        true_events=true_events,
        alarm_config=alarm_config,
        early_detection_tolerance_seconds=30.0,
    )
    return metrics, {
        "candidate_plan_manifest_sha256": XGB_DIAGNOSTIC_MANIFEST_SHA256,
        "outer_scores_sha256": str(hashes["scores.f32"]),
        "outer_row_axis_sha256": str(hashes["timeline_source_row_index.i64"]),
        "loaded_after_convnext_outer_scoring": True,
        "role": "posthoc_baseline_only_not_model_input_or_candidate_gate",
        "configuration": "frozen_legacy_train_oof_config_reevaluated_at_decision_end",
        "decision_time_semantics": "window_end_available_time_no_backfill",
        "alarm_config": asdict(alarm_config),
    }


def run(
    output_dir: Path = DEFAULT_OUTPUT,
    fallback_cache_dir: Path = DEFAULT_FALLBACK_CACHE,
    resume_inner_oof_dir: Path | None = None,
) -> dict[str, object]:
    output_dir = Path(output_dir).resolve()
    fallback_cache_dir = Path(fallback_cache_dir).resolve()
    resume_inner_oof_dir = (
        None if resume_inner_oof_dir is None else Path(resume_inner_oof_dir).resolve()
    )
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.with_name(output_dir.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = v1_runner._PeakRSSMonitor()
    monitor.__enter__()
    store = None
    source = None
    cache = None
    resource: dict[str, object] | None = None
    dependency_paths = _dependency_paths()
    dependency_hashes = _snapshot_dependency_hashes(dependency_paths)
    resume_failure: dict[str, object] | None = None
    resume_fingerprints: dict[str, str] = {}
    prior_resource: dict[str, object] | None = None
    prior_elapsed_seconds = 0.0
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        source_hashes = _assert_fixed_sources()
        runtime = _runtime_environment()
        if resume_inner_oof_dir is not None:
            resume_failure, resume_fingerprints = _load_resume_failure(
                resume_inner_oof_dir
            )
            prior_resource = dict(resume_failure["resource"])
            prior_elapsed_seconds = float(resume_failure["elapsed_seconds"])
        _progress("source_authentication_started", output=str(output_dir))
        store = load_train_timeline_store(
            DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=TIMELINE_SCHEMA_SHA256,
        )
        fold_payload = v1_runner._load_json(
            DEFAULT_FOLD_MANIFEST,
            FROZEN_SOURCE_SHA256["fold_manifest"],
            "frozen patient fold manifest",
        )
        inner_assignment, outer_training, outer_held = v1_runner._validate_outer_manifest(
            fold_payload, store
        )
        patient_codes = v1_runner._patient_code_map(store)
        all_patient_codes = set(patient_codes.values())
        audit_rows, edf_root, true_events = v1_runner._load_bound_train_sources(
            store,
            DEFAULT_TRAIN_AUDIT,
            DEFAULT_TRAIN_DURATIONS,
            DEFAULT_TRAIN_EVENTS,
        )
        source, cache, base_record_codes, signal_evidence = _load_hybrid_source_v2(
            store,
            audit_rows,
            edf_root,
            fallback_cache_dir,
        )
        _progress(
            "source_authentication_completed",
            timeline_rows=store.rows,
            records=len(store.records),
            patients=len(patient_codes),
            packed_records=len(base_record_codes),
            edf_cache_bundles=cache.snapshot()["bundles"],
        )

        model_config = EndToEndConvNeXtConfig(chunk_seconds=RUN_CONTRACT["chunk_seconds"])
        sampling_template = {
            "max_positive_per_record": 8,
            "max_negative_per_record": 16,
            "background_negative_per_record": 1,
            "negative_to_positive_ratio": 2.0,
            "short_event_weight": 2.0,
            "medium_event_weight": 1.5,
        }
        inner_scores: list[tuple[np.ndarray, np.ndarray]] = []
        inner_stage_evidence: list[dict[str, object]] = []
        inner_resume_evidence: list[dict[str, object]] = []
        full_sampled_total = 0
        for inner_fold in range(4):
            inner_held_patients = {
                patient for patient, fold in inner_assignment.items() if fold == inner_fold
            }
            inner_train_patients = outer_training - inner_held_patients
            inner_train_codes = {patient_codes[p] for p in inner_train_patients}
            inner_held_codes = {patient_codes[p] for p in inner_held_patients}
            excluded_codes = all_patient_codes - inner_train_codes
            sampling = TimelineSamplingConfig(
                seed=SEED + inner_fold,
                **sampling_template,
            )
            plan = build_training_sample_plan(
                store.labels,
                store.patient_codes,
                store.record_codes,
                store.outer_folds,
                train_patient_codes=inner_train_codes,
                held_patient_codes=excluded_codes,
                config=sampling,
            )
            full_sampled_total += int(plan.row_indices.size)
            if resume_inner_oof_dir is not None:
                rows, probabilities, stage_audit, source_fingerprints = (
                    _load_resumed_inner_stage(
                        resume_inner_oof_dir,
                        inner_fold,
                        store,
                        inner_held_codes,
                        int(plan.row_indices.size),
                        model_config,
                    )
                )
                descriptor = _save_score_stage(
                    staging,
                    f"inner_oof/inner{inner_fold}",
                    rows,
                    probabilities,
                    stage_audit,
                )
                training_audit = stage_audit["training"]
                descriptor.update(
                    {
                        "inner_fold": inner_fold,
                        "held_patients": len(inner_held_codes),
                        "held_records": int(stage_audit["held_record_count"]),
                        "model_sha256": str(training_audit["final_model_sha256"]),
                        "resumed_from_failed_run": True,
                        "resume_source_sha256": source_fingerprints,
                    }
                )
                inner_stage_evidence.append(descriptor)
                inner_resume_evidence.append(
                    {
                        "inner_fold": inner_fold,
                        "source_sha256": source_fingerprints,
                    }
                )
                inner_scores.append((rows.copy(), probabilities.copy()))
                _progress(
                    "inner_resumed",
                    inner_fold=inner_fold,
                    held_rows=int(rows.size),
                    sampled_rows=int(plan.row_indices.size),
                )
                del rows, probabilities, plan
                gc.collect()
                continue
            torch.manual_seed(SEED + inner_fold)
            model = CausalConvNeXt1DEndToEnd(model_config)
            _progress(
                "inner_training_started",
                inner_fold=inner_fold,
                sampled_rows=int(plan.row_indices.size),
                train_patients=len(inner_train_codes),
                held_patients=len(inner_held_codes),
            )
            training_audit = train_model_from_sample_plan(
                model,
                store,
                plan,
                source,
                seed=SEED + inner_fold,
                epochs=RUN_CONTRACT["epochs"],
                batch_size=RUN_CONTRACT["batch_size"],
                learning_rate=1e-3,
                weight_decay=1e-4,
            )
            _progress(
                "inner_scoring_started",
                inner_fold=inner_fold,
                held_patients=len(inner_held_codes),
            )
            scored = score_records_dense(
                model,
                store,
                inner_held_codes,
                source,
                chunk_seconds=RUN_CONTRACT["chunk_seconds"],
            )
            stage_audit = {
                "scope": "non_promotable_outer2_inner_oof_stage_v2",
                "outer_fold": OUTER_FOLD,
                "inner_fold": inner_fold,
                "source_split": "train",
                "promotable": False,
                "candidate_gate_used": False,
                "held_patient_count": len(inner_held_codes),
                "held_record_count": len(scored.record_codes),
                "held_timeline_rows": int(scored.row_indices.size),
                "full_timeline_sampled_training_rows": int(plan.row_indices.size),
                "training_signal_coverage_incomplete": False,
                "training": training_audit,
                "scoring_source_sha256": scored.source_sha256,
                "future_dependency_samples": scored.future_dependency_samples,
                "decision_time_semantics": RUN_CONTRACT["decision_time_semantics"],
                "model_config": asdict(model_config),
            }
            descriptor = _save_score_stage(
                staging,
                f"inner_oof/inner{inner_fold}",
                scored.row_indices,
                scored.probabilities,
                stage_audit,
            )
            descriptor.update(
                {
                    "inner_fold": inner_fold,
                    "held_patients": len(inner_held_codes),
                    "held_records": len(scored.record_codes),
                    "model_sha256": training_audit["final_model_sha256"],
                }
            )
            inner_stage_evidence.append(descriptor)
            inner_scores.append((scored.row_indices.copy(), scored.probabilities.copy()))
            _progress(
                "inner_completed",
                inner_fold=inner_fold,
                held_rows=int(scored.row_indices.size),
                model_sha256=training_audit["final_model_sha256"],
            )
            del scored, model, plan
            gc.collect()

        oof_rows = np.concatenate([value[0] for value in inner_scores])
        oof_probabilities = np.concatenate([value[1] for value in inner_scores])
        order = np.argsort(oof_rows, kind="stable")
        oof_rows = np.asarray(oof_rows[order], dtype=np.int64)
        oof_probabilities = np.asarray(oof_probabilities[order], dtype=np.float32)
        expected_oof_rows = np.flatnonzero(np.asarray(store.outer_folds) != OUTER_FOLD)
        if not np.array_equal(oof_rows, expected_oof_rows):
            raise RuntimeError("four-inner OOF predictions do not cover outer training rows")
        threshold_provenance = hashlib.sha256(
            _canonical_bytes(inner_stage_evidence)
        ).hexdigest()
        base_alarm_config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            seizure_override_threshold=0.9,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=30.0,
        )
        thresholds = _threshold_grid(oof_probabilities)
        _progress(
            "threshold_freeze_started",
            inner_oof_rows=int(oof_rows.size),
            threshold_candidates=len(thresholds),
        )
        frozen, alarm_config, threshold_metrics = freeze_threshold_from_inner_oof(
            store,
            oof_rows,
            oof_probabilities,
            true_events=true_events,
            thresholds=thresholds,
            outer_fold=OUTER_FOLD,
            provenance_sha256=threshold_provenance,
            minimum_event_sensitivity=0.80,
            base_alarm_config=base_alarm_config,
            early_detection_tolerance_seconds=30.0,
            allow_diagnostic_fallback=True,
        )
        inner_sensitivity_gate_passed = bool(
            float(frozen.selected_metrics["event_sensitivity"]) >= 0.80
            and not frozen.selection_policy.startswith("diagnostic_")
        )
        _write_json(
            staging / "threshold_freeze.json",
            {
                "frozen": asdict(frozen),
                "alarm_config": asdict(alarm_config),
                "metric_grid": threshold_metrics,
                "outer_held_predictions_accessed": False,
                "decision_time_semantics": RUN_CONTRACT["decision_time_semantics"],
                "minimum_event_sensitivity": 0.80,
                "sensitivity_gate_passed": inner_sensitivity_gate_passed,
                "diagnostic_fallback_used": not inner_sensitivity_gate_passed,
                "inner_stage_evidence": inner_stage_evidence,
            },
        )
        _progress(
            "threshold_frozen",
            threshold=frozen.value,
            selected_metrics=dict(frozen.selected_metrics),
            sensitivity_gate_passed=inner_sensitivity_gate_passed,
        )
        del inner_scores, oof_rows, oof_probabilities
        gc.collect()

        outer_train_codes = {patient_codes[p] for p in outer_training}
        outer_held_codes = {patient_codes[p] for p in outer_held}
        outer_sampling = TimelineSamplingConfig(
            seed=SEED + 100,
            **sampling_template,
        )
        outer_plan = build_training_sample_plan(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=outer_train_codes,
            held_patient_codes=outer_held_codes,
            config=outer_sampling,
        )
        full_sampled_total += int(outer_plan.row_indices.size)
        torch.manual_seed(SEED + 100)
        outer_model = CausalConvNeXt1DEndToEnd(model_config)
        _progress(
            "outer_training_started",
            sampled_rows=int(outer_plan.row_indices.size),
            train_patients=len(outer_train_codes),
        )
        outer_training_audit = train_model_from_sample_plan(
            outer_model,
            store,
            outer_plan,
            source,
            seed=SEED + 100,
            epochs=RUN_CONTRACT["epochs"],
            batch_size=RUN_CONTRACT["batch_size"],
            learning_rate=1e-3,
            weight_decay=1e-4,
        )
        _progress("outer_scoring_started", held_patients=len(outer_held_codes))
        outer_scored = score_records_dense(
            outer_model,
            store,
            outer_held_codes,
            source,
            chunk_seconds=RUN_CONTRACT["chunk_seconds"],
        )
        outer_metrics = evaluate_timeline_partition(
            store,
            outer_scored.row_indices,
            outer_scored.probabilities,
            true_events=true_events,
            alarm_config=alarm_config,
            early_detection_tolerance_seconds=30.0,
        )
        outer_stage_audit = {
            "scope": "non_promotable_outer2_final_stage_v2",
            "outer_fold": OUTER_FOLD,
            "source_split": "train",
            "promotable": False,
            "candidate_gate_used": False,
            "held_patient_count": len(outer_held_codes),
            "held_record_count": len(outer_scored.record_codes),
            "held_timeline_rows": int(outer_scored.row_indices.size),
            "threshold": frozen.value,
            "full_timeline_sampled_training_rows": int(outer_plan.row_indices.size),
            "training_signal_coverage_incomplete": False,
            "training": outer_training_audit,
            "scoring_source_sha256": outer_scored.source_sha256,
            "future_dependency_samples": outer_scored.future_dependency_samples,
            "decision_time_semantics": RUN_CONTRACT["decision_time_semantics"],
            "model_config": asdict(model_config),
        }
        outer_descriptor = _save_score_stage(
            staging,
            "outer_final",
            outer_scored.row_indices,
            outer_scored.probabilities,
            outer_stage_audit,
        )
        _write_json(staging / "outer_final" / "metrics.json", outer_metrics)
        _progress(
            "convnext_outer_scoring_completed",
            event_sensitivity=outer_metrics["event"]["event_sensitivity"],
            false_alarms_per_hour=outer_metrics["event"]["false_alarms_per_hour"],
        )

        # This is the first point in the run that opens XGBoost outputs.
        xgb_metrics, xgb_evidence = _load_xgb_outer2_baseline_decision_end(
            DEFAULT_XGB_MANIFEST,
            store,
            true_events,
            outer_scored.row_indices,
        )
        dependency_hashes_end = _snapshot_dependency_hashes(dependency_paths)
        _assert_dependency_hashes_unchanged(dependency_paths, dependency_hashes)
        source_hashes_end = _assert_fixed_sources()
        if source_hashes_end != source_hashes:
            raise RuntimeError("fixed source drift detected during run")
        current_resource = monitor.finish()
        resource = (
            current_resource
            if prior_resource is None
            else _combine_resource_evidence(prior_resource, current_resource)
        )
        acceptance = assess_end_to_end_acceptance(
            outer_metrics["event"],
            xgb_metrics["event"],
            resource_passed=bool(resource["passed"]),
            threshold_frozen=True,
        )
        acceptance["inner_oof_minimum_event_sensitivity"] = 0.80
        acceptance["inner_oof_sensitivity_gate_passed"] = inner_sensitivity_gate_passed
        acceptance["diagnostic_threshold_fallback_used"] = (
            not inner_sensitivity_gate_passed
        )
        if not inner_sensitivity_gate_passed:
            acceptance["decision"] = "controlled_reject"
        result = make_end_to_end_result(
            outer_fold=OUTER_FOLD,
            convnext_metrics=outer_metrics["event"],
            xgb_baseline_metrics=xgb_metrics["event"],
            acceptance=acceptance,
            threshold=frozen.value,
            fold_manifest_sha256=FROZEN_SOURCE_SHA256["fold_manifest"],
        )
        cache_evidence = cache.snapshot()
        result.update(
            {
                "scope": "pure_convnext1d_end_to_end_outer2_nonpromotable_diagnostic_v2",
                "promotable": False,
                "promotion_status": (
                    "controlled_reject_inner_oof_sensitivity_gate_and_single_fold"
                    if not inner_sensitivity_gate_passed
                    else "single_fold_only_requires_complete_nested_oof"
                ),
                "clinical_conclusion": acceptance["decision"],
                "convnext1d_metrics_full": outer_metrics,
                "xgboost_80d_baseline_metrics_full": xgb_metrics,
                "threshold_freeze": asdict(frozen),
                "alarm_config": asdict(alarm_config),
                "resource": resource,
                "signal_source": signal_evidence,
                "edf_fallback_cache": cache_evidence,
                "training_signal_coverage": {
                    "complete_training_timeline_labels_used_for_sampling": True,
                    "sampled_rows": full_sampled_total,
                    "sampled_row_retention": 1.0,
                    "training_signal_coverage_incomplete": False,
                    "xgboost_record_filter_used": False,
                },
                "decision_time_semantics": RUN_CONTRACT["decision_time_semantics"],
                "inner_oof": {
                    "folds": 4,
                    "outer_held_predictions_accessed_during_threshold_selection": False,
                    "minimum_event_sensitivity": 0.80,
                    "sensitivity_gate_passed": inner_sensitivity_gate_passed,
                    "diagnostic_threshold_fallback_used": not inner_sensitivity_gate_passed,
                    "provenance_sha256": threshold_provenance,
                    "stages": inner_stage_evidence,
                },
                "outer_final_stage": {
                    **outer_descriptor,
                    "metrics_sha256": _sha256(staging / "outer_final" / "metrics.json"),
                    "model_sha256": outer_training_audit["final_model_sha256"],
                },
                "xgboost_comparison_provenance": xgb_evidence,
                "tcn_comparison_status": "not_accessed_parallel_boundary",
                "features_f32_accessed": bool(store.features_accessed),
                "checkpoint_emitted": False,
                "run_contract": dict(RUN_CONTRACT),
                "runtime_environment": runtime,
                "resume_evidence": (
                    None
                    if resume_inner_oof_dir is None
                    else {
                        "source_failed_directory": str(resume_inner_oof_dir),
                        "source_failure_sha256": resume_fingerprints,
                        "source_inner_stage_sha256": inner_resume_evidence,
                        "source_training_code_sha256": FAILED_INNER_RUN_CODE_SHA256,
                        "source_elapsed_seconds": prior_elapsed_seconds,
                        "source_preserved_read_only": True,
                    }
                ),
                "elapsed_seconds_current_run": time.perf_counter() - started,
                "elapsed_seconds": prior_elapsed_seconds + time.perf_counter() - started,
            }
        )
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_end_to_end_single_fold_artifact_v2",
            "scope": result["scope"],
            "promotable": False,
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "candidate_gate_used": False,
            "xgboost_role": "baseline_only_loaded_after_convnext_outer_scoring",
            "training_signal_coverage_incomplete": False,
            "inner_oof_sensitivity_gate_passed": inner_sensitivity_gate_passed,
            "diagnostic_threshold_fallback_used": not inner_sensitivity_gate_passed,
            "decision_time_semantics": RUN_CONTRACT["decision_time_semantics"],
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "code_sha256": dependency_hashes_end,
            "resumed_inner_training_code_sha256": (
                FAILED_INNER_RUN_CODE_SHA256
                if resume_inner_oof_dir is not None
                else None
            ),
            "source_sha256": source_hashes_end,
            "runtime_environment": runtime,
            "run_contract": dict(RUN_CONTRACT),
            "resource": resource,
            "acceptance": acceptance,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output_dir)
        _progress(
            "published",
            output=str(output_dir),
            manifest_sha256=_sha256(output_dir / "manifest.json"),
            decision=acceptance["decision"],
        )
        return result
    except BaseException as error:
        if resource is None and monitor._thread.is_alive():
            current_resource = monitor.finish()
            resource = (
                current_resource
                if prior_resource is None
                else _combine_resource_evidence(prior_resource, current_resource)
            )
        try:
            _write_json(
                staging / "failure.json",
                {
                    "schema_version": "convnext1d_end_to_end_single_fold_failure_v2",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "resource": resource,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
            failed = output_dir.with_name(output_dir.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            _progress("failed", evidence=str(failed), error_type=type(error).__name__)
        except BaseException:
            pass
        raise
    finally:
        if source is not None:
            source.close()
        if store is not None:
            store.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fallback-cache-dir", type=Path, default=DEFAULT_FALLBACK_CACHE)
    parser.add_argument(
        "--resume-inner-oof-dir",
        type=Path,
        default=None,
        help="preserved v2 FAILED directory that stopped only at the inner gate",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    result = run(
        args.output_dir,
        args.fallback_cache_dir,
        args.resume_inner_oof_dir,
    )
    print(_canonical_bytes({"decision": result["clinical_conclusion"]}).decode("utf-8"))


if __name__ == "__main__":
    main()
