"""Run one non-promotable pure ConvNeXt1D nested-OOF diagnostic.

The model is trained from complete train-timeline labels and scores every
one-second endpoint.  XGBoost scores and candidate bitmaps are never model
inputs and are not opened until the ConvNeXt outer-held predictions and frozen
threshold already exist.  The existing candidate-derived packed waveform
bundle is used only as a read cache; records absent from it are read directly
from their authenticated train EDF during complete held-partition inference.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import threading
import time
import uuid
from typing import Mapping, Sequence

import numpy as np
import psutil
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from optimized_pipeline.convnext1d_confirmation import load_packed_signal_source
from optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    TimelineSamplingConfig,
    assess_end_to_end_acceptance,
    build_training_sample_plan,
    load_train_timeline_store,
    make_end_to_end_result,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold import (
    HybridSignalSource,
    evaluate_timeline_partition,
    filter_sample_plan_to_record_codes,
    freeze_threshold_from_inner_oof,
    score_records_dense,
    train_model_from_sample_plan,
)
from optimized_pipeline.postprocessing import AlarmConfig, Interval
from prepare_tusz_convnext1d_nested_store import (
    FROZEN_SOURCE_SHA256,
    FROZEN_TRAIN_DURATIONS_SHA256,
    FROZEN_TRAIN_EVENTS_SHA256,
    _read_ceribell8_edf_50hz_with_transient_retry,
    load_overlap_only_train_events,
)


OUTER_FOLD = 2
SEED = 42
TIMELINE_SCHEMA_SHA256 = (
    "5021493c578fdb702e81542be9002133de0a2ebfb4d347d7f11c82ced3fbdd81"
)
PACKED_MANIFEST_SHA256 = (
    "a955694de2c67e2a72bd143db37e5941fd3220136f718a82ddd54345687f6f34"
)
XGB_DIAGNOSTIC_MANIFEST_SHA256 = (
    "dc99d3ae1fdf2c2955c2757f4b78f54cd30a2f5c37272fbbc5aa5ab96c2eb702"
)
MAX_RSS_DELTA_BYTES = 512 * 1024 * 1024


DEFAULT_TIMELINE_STORE = (
    REPO_ROOT / "output" / "convnext1d_confirmation" / "train_columnar_v1"
)
DEFAULT_PACKED_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_confirmation"
    / "packed_signals_diagnostic_v1_seed42"
    / "packed_signal_manifest.json"
)
DEFAULT_FOLD_MANIFEST = (
    REPO_ROOT
    / "results"
    / "optimized"
    / "tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42"
    / "patient_fold_manifest.json"
)
DEFAULT_TRAIN_AUDIT = (
    REPO_ROOT
    / "results"
    / "optimized"
    / "tusz_v2_0_6_ceribell8_official"
    / "tusz_v2_0_6_train_ceribell8_audit.json"
)
DEFAULT_TRAIN_DURATIONS = (
    REPO_ROOT
    / "results"
    / "optimized"
    / "tusz_v2_0_6_ceribell8_official"
    / "tusz_v2_0_6_train_ceribell8_durations.json"
)
DEFAULT_TRAIN_EVENTS = (
    REPO_ROOT
    / "results"
    / "optimized"
    / "tusz_v2_0_6_integration_audit"
    / "tusz_events_train.csv"
)
DEFAULT_XGB_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_confirmation"
    / "xgb_candidate_plan_diagnostic_v1_seed42"
    / "candidate_plan_manifest_v1.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "single_fold_outer2_diagnostic_seed42"
)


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


def _load_json(path: Path, expected_sha256: str, context: str) -> object:
    if not path.is_file():
        raise ValueError(f"{context} is missing")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"{context} fingerprint mismatch")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{context} is invalid JSON") from error


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical_bytes(value)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _write_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(values), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _progress(phase: str, **values: object) -> None:
    print(_canonical_bytes({"phase": phase, **values}).decode("utf-8"), flush=True)


class _PeakRSSMonitor:
    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.process = psutil.Process()
        self.interval_seconds = interval_seconds
        self.start_rss = int(self.process.memory_info().rss)
        self.peak_rss = self.start_rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self.peak_rss = max(self.peak_rss, int(self.process.memory_info().rss))
            except psutil.Error:
                return

    def __enter__(self) -> "_PeakRSSMonitor":
        self._thread.start()
        return self

    def finish(self) -> dict[str, object]:
        self._stop.set()
        self._thread.join()
        end_rss = int(self.process.memory_info().rss)
        self.peak_rss = max(self.peak_rss, end_rss)
        delta = max(0, self.peak_rss - self.start_rss)
        return {
            "rss_start_bytes": self.start_rss,
            "rss_end_bytes": end_rss,
            "sampled_peak_rss_bytes": self.peak_rss,
            "sampled_peak_rss_delta_bytes": delta,
            "max_sampled_peak_rss_delta_bytes": MAX_RSS_DELTA_BYTES,
            "rss_measurement": "psutil_sampled_process_rss_50ms_single_fold_parent",
            "passed": bool(delta <= MAX_RSS_DELTA_BYTES),
        }

    def __exit__(self, *_exc: object) -> None:
        if self._thread.is_alive():
            self.finish()


def _patient_code_map(store: object) -> dict[str, int]:
    result: dict[str, int] = {}
    reverse: dict[int, str] = {}
    for record in store.records:
        patient = str(record["patient_id"])
        code = int(record["patient_code"])
        if result.setdefault(patient, code) != code or reverse.setdefault(code, patient) != patient:
            raise ValueError("timeline patient identity/code mapping is inconsistent")
    return result


def _validate_outer_manifest(
    payload: object,
    store: object,
) -> tuple[dict[str, int], set[str], set[str]]:
    if not isinstance(payload, dict) or payload.get("outer_folds_count") != 5:
        raise ValueError("fold manifest top-level schema is invalid")
    outer_folds = payload.get("outer_folds")
    if not isinstance(outer_folds, list) or len(outer_folds) != 5:
        raise ValueError("fold manifest outer-fold list is invalid")
    entry = outer_folds[OUTER_FOLD]
    if not isinstance(entry, dict) or entry.get("fold") != OUTER_FOLD:
        raise ValueError("requested outer-fold descriptor is invalid")
    training = set(str(value) for value in entry.get("training_patients", ()))
    held = set(str(value) for value in entry.get("held_out_patients", ()))
    inner_raw = entry.get("inner_assignment")
    if (
        not training
        or not held
        or training & held
        or not isinstance(inner_raw, dict)
        or set(inner_raw) != training
    ):
        raise ValueError("outer train/held or inner assignment is invalid")
    inner = {str(patient): int(fold) for patient, fold in inner_raw.items()}
    if set(inner.values()) != {0, 1, 2, 3} or any(not 0 <= value < 4 for value in inner.values()):
        raise ValueError("four-inner assignment is incomplete")
    patient_codes = _patient_code_map(store)
    if training | held != set(patient_codes):
        raise ValueError("fold manifest patient universe disagrees with timeline")
    patient_outer: dict[str, int] = {}
    for record in store.records:
        patient = str(record["patient_id"])
        fold = int(record["outer_fold"])
        if patient_outer.setdefault(patient, fold) != fold:
            raise ValueError("one timeline patient spans multiple outer folds")
    timeline_held = {
        patient for patient, fold in patient_outer.items() if fold == OUTER_FOLD
    }
    if timeline_held != held:
        raise ValueError("fold manifest held patients disagree with timeline fold column")
    return inner, training, held


def _load_bound_train_sources(
    store: object,
    audit_path: Path,
    durations_path: Path,
    events_path: Path,
) -> tuple[dict[tuple[str, str], Mapping[str, object]], Path, list[Interval]]:
    audit = _load_json(
        audit_path,
        FROZEN_SOURCE_SHA256["train_audit"],
        "frozen train EDF audit",
    )
    durations_payload = _load_json(
        durations_path,
        FROZEN_TRAIN_DURATIONS_SHA256,
        "frozen train duration map",
    )
    if not isinstance(audit, dict) or audit.get("split") != "train":
        raise ValueError("train audit schema/split is invalid")
    audit_rows_raw = audit.get("records")
    if not isinstance(audit_rows_raw, list) or len(audit_rows_raw) != len(store.records):
        raise ValueError("train audit record universe is incomplete")
    if not isinstance(durations_payload, dict) or len(durations_payload) != len(store.records):
        raise ValueError("train duration record universe is incomplete")
    audit_rows: dict[tuple[str, str], Mapping[str, object]] = {}
    duration_by_record: dict[str, float] = {}
    patient_by_record: dict[str, str] = {}
    record_code_by_id: dict[str, int] = {}
    expected_duration_tokens: set[str] = set()
    for record in store.records:
        patient = str(record["patient_id"])
        record_id = str(record["record_id"])
        if record_id in duration_by_record or record_id in patient_by_record:
            raise ValueError("train record IDs are not globally unique")
        duration = float(record["duration_seconds"])
        duration_by_record[record_id] = duration
        patient_by_record[record_id] = patient
        record_code_by_id[record_id] = int(record["record_code"])
        token = f"{patient}::{record_id}"
        expected_duration_tokens.add(token)
        observed_duration = durations_payload.get(token)
        if observed_duration is None or float(observed_duration) != duration:
            raise ValueError("train duration map disagrees with timeline")
    if set(durations_payload) != expected_duration_tokens:
        raise ValueError("train duration map contains a foreign record")
    for row in audit_rows_raw:
        if not isinstance(row, dict):
            raise ValueError("train audit record row is invalid")
        identity = (str(row.get("patient_id", "")), str(row.get("record_id", "")))
        if identity in audit_rows:
            raise ValueError("train audit contains a duplicate record")
        audit_rows[identity] = row
    expected_identities = {
        (str(record["patient_id"]), str(record["record_id"]))
        for record in store.records
    }
    if set(audit_rows) != expected_identities:
        raise ValueError("train audit identity universe disagrees with timeline")
    for record in store.records:
        row = audit_rows[(str(record["patient_id"]), str(record["record_id"]))]
        if (
            str(row.get("edf_relative_path", "")) != str(record["edf_relative_path"])
            or float(row.get("duration_seconds", -1.0)) != float(record["duration_seconds"])
            or int(row.get("windows", -1)) != int(record["windows"])
        ):
            raise ValueError("train audit row disagrees with timeline metadata")
    raw_events = load_overlap_only_train_events(
        events_path,
        expected_sha256=FROZEN_TRAIN_EVENTS_SHA256,
        allowed_patients=set(patient_by_record.values()),
        record_durations=duration_by_record,
        record_patient_ids=patient_by_record,
    )
    events = [
        Interval(
            str(record_code_by_id[event.record_id]),
            event.start_seconds,
            event.end_seconds,
        )
        for event in raw_events
    ]
    data_root = Path(str(audit.get("data_root", "")))
    if not str(data_root):
        raise ValueError("train audit data root is missing")
    return audit_rows, data_root, events


def _load_hybrid_source(
    store: object,
    packed_manifest_path: Path,
    audit_rows: Mapping[tuple[str, str], Mapping[str, object]],
    edf_root: Path,
    train_audit_path: Path,
) -> tuple[HybridSignalSource, set[int], dict[str, object]]:
    packed_manifest = _load_json(
        packed_manifest_path,
        PACKED_MANIFEST_SHA256,
        "packed train waveform manifest",
    )
    if not isinstance(packed_manifest, dict):
        raise ValueError("packed waveform manifest is not an object")
    source_descriptor = packed_manifest.get("source_index")
    if not isinstance(source_descriptor, dict):
        raise ValueError("packed waveform source descriptor is missing")
    source_index_path = packed_manifest_path.parent / str(source_descriptor.get("path", ""))
    source_rows = _load_json(
        source_index_path,
        str(source_descriptor.get("sha256", "")),
        "packed waveform source index",
    )
    if not isinstance(source_rows, list) or len(source_rows) != int(source_descriptor.get("records", -1)):
        raise ValueError("packed waveform source index is incomplete")
    base_codes = {int(row["record_code"]) for row in source_rows}
    base_edf_sha256 = {int(row["record_code"]): str(row["edf_sha256"]) for row in source_rows}
    if len(base_codes) != len(source_rows) or set(base_edf_sha256) != base_codes:
        raise ValueError("packed waveform record codes are duplicated")
    identities = [
        (str(record["patient_id"]), str(record["record_id"]))
        for record in store.records
    ]
    duration_by_record = {
        str(record["record_id"]): float(record["duration_seconds"])
        for record in store.records
    }
    patient_codes = _patient_code_map(store)
    base_source = load_packed_signal_source(
        packed_manifest_path,
        expected_manifest_sha256=PACKED_MANIFEST_SHA256,
        record_identities=identities,
        record_durations_seconds=duration_by_record,
        expected_record_indices=base_codes,
        expected_patient_codes=patient_codes,
        max_open_mmaps=1,
        scope_mode="complete_official",
    )

    def fallback_reader(record: Mapping[str, object]):
        identity = (str(record["patient_id"]), str(record["record_id"]))
        row = audit_rows[identity]
        relative = PurePosixPath(str(row["edf_relative_path"]))
        path = edf_root.joinpath(*relative.parts)
        return _read_ceribell8_edf_50hz_with_transient_retry(
            path,
            train_audit=train_audit_path,
            expected_audit_sha256=FROZEN_SOURCE_SHA256["train_audit"],
            allow_missing_leads=True,
            max_source_samples=2_000_000,
            _authenticated_audit_row=row,
            _authenticated_edf_root=edf_root,
            _single_pass_integrity=True,
            _attempts=3,
            _delay_seconds=1.0,
        )

    hybrid = HybridSignalSource(
        base_source,
        base_record_codes=base_codes,
        base_edf_sha256=base_edf_sha256,
        fallback_reader=fallback_reader,
    )
    evidence = {
        "complete_timeline_records": len(store.records),
        "packed_cache_records": len(base_codes),
        "edf_fallback_records": len(store.records) - len(base_codes),
        "packed_manifest_sha256": PACKED_MANIFEST_SHA256,
        "packed_cache_origin": "xgb_candidate_record_union_storage_only_not_a_model_gate",
        "held_inference_policy": "all_records_packed_or_authenticated_train_edf_fallback",
    }
    return hybrid, base_codes, evidence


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


def _load_xgb_outer2_baseline(manifest_path: Path) -> tuple[dict[str, object], dict[str, object]]:
    manifest = _load_json(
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
    if not isinstance(entry, dict) or entry.get("outer_fold") != OUTER_FOLD:
        raise ValueError("XGBoost outer-2 comparison descriptor is invalid")
    metrics_path = manifest_path.parent / str(entry["path"]) / "outer_metrics.json"
    expected = str(entry["artifacts_sha256"]["outer_metrics.json"])
    metrics = _load_json(metrics_path, expected, "XGBoost outer-2 comparison metrics")
    if not isinstance(metrics, dict) or not isinstance(metrics.get("event"), dict):
        raise ValueError("XGBoost outer-2 event metrics are missing")
    return metrics, {
        "candidate_plan_manifest_sha256": XGB_DIAGNOSTIC_MANIFEST_SHA256,
        "outer_metrics_sha256": expected,
        "loaded_after_convnext_outer_scoring": True,
        "role": "baseline_only_not_model_input_or_candidate_gate",
    }


def _threshold_grid(probabilities: np.ndarray) -> tuple[float, ...]:
    values = np.asarray(probabilities, dtype=np.float64)
    fixed = np.linspace(0.0, 1.0, 21)
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, 21))
    return tuple(sorted({float(value) for value in np.concatenate((fixed, quantiles))}))


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.with_name(output_dir.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = _PeakRSSMonitor()
    monitor.__enter__()
    store = None
    source = None
    resource: dict[str, object] | None = None
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        _progress("source_authentication_started", output=str(output_dir))
        store = load_train_timeline_store(
            DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=TIMELINE_SCHEMA_SHA256,
        )
        fold_payload = _load_json(
            DEFAULT_FOLD_MANIFEST,
            FROZEN_SOURCE_SHA256["fold_manifest"],
            "frozen patient fold manifest",
        )
        inner_assignment, outer_training, outer_held = _validate_outer_manifest(
            fold_payload, store
        )
        patient_codes = _patient_code_map(store)
        all_patient_codes = set(patient_codes.values())
        audit_rows, edf_root, true_events = _load_bound_train_sources(
            store,
            DEFAULT_TRAIN_AUDIT,
            DEFAULT_TRAIN_DURATIONS,
            DEFAULT_TRAIN_EVENTS,
        )
        source, base_record_codes, signal_evidence = _load_hybrid_source(
            store,
            DEFAULT_PACKED_MANIFEST,
            audit_rows,
            edf_root,
            DEFAULT_TRAIN_AUDIT,
        )
        _progress(
            "source_authentication_completed",
            timeline_rows=store.rows,
            records=len(store.records),
            patients=len(patient_codes),
            packed_records=len(base_record_codes),
        )

        model_config = EndToEndConvNeXtConfig(chunk_seconds=60)
        sampling_template = {
            "max_positive_per_record": 8,
            "max_negative_per_record": 16,
            "background_negative_per_record": 1,
            "negative_to_positive_ratio": 2.0,
            "short_event_weight": 2.0,
            "medium_event_weight": 1.5,
        }
        inner_scores = []
        inner_stage_evidence = []
        full_sampled_total = 0
        retained_sampled_total = 0
        for inner_fold in range(4):
            inner_held_patients = {
                patient for patient, fold in inner_assignment.items() if fold == inner_fold
            }
            inner_train_patients = outer_training - inner_held_patients
            inner_train_codes = {patient_codes[patient] for patient in inner_train_patients}
            inner_held_codes = {patient_codes[patient] for patient in inner_held_patients}
            excluded_codes = all_patient_codes - inner_train_codes
            sampling = TimelineSamplingConfig(
                seed=SEED + inner_fold,
                **sampling_template,
            )
            _progress(
                "inner_sampling_started",
                inner_fold=inner_fold,
                train_patients=len(inner_train_codes),
                held_patients=len(inner_held_codes),
            )
            full_plan = build_training_sample_plan(
                store.labels,
                store.patient_codes,
                store.record_codes,
                store.outer_folds,
                train_patient_codes=inner_train_codes,
                held_patient_codes=excluded_codes,
                config=sampling,
            )
            plan = filter_sample_plan_to_record_codes(
                full_plan,
                store.record_codes,
                base_record_codes,
            )
            full_sampled_total += int(full_plan.row_indices.size)
            retained_sampled_total += int(plan.row_indices.size)
            torch.manual_seed(SEED + inner_fold)
            model = CausalConvNeXt1DEndToEnd(model_config)
            _progress(
                "inner_training_started",
                inner_fold=inner_fold,
                sampled_rows=int(plan.row_indices.size),
                full_timeline_sampled_rows=int(full_plan.row_indices.size),
            )
            training_audit = train_model_from_sample_plan(
                model,
                store,
                plan,
                source,
                seed=SEED + inner_fold,
                epochs=1,
                batch_size=8,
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
                chunk_seconds=60,
            )
            stage_audit = {
                "scope": "non_promotable_outer2_inner_oof_stage_v1",
                "outer_fold": OUTER_FOLD,
                "inner_fold": inner_fold,
                "source_split": "train",
                "promotable": False,
                "candidate_gate_used": False,
                "held_patient_count": len(inner_held_codes),
                "held_record_count": len(scored.record_codes),
                "held_timeline_rows": int(scored.row_indices.size),
                "full_timeline_sampled_training_rows": int(full_plan.row_indices.size),
                "retained_packed_training_rows": int(plan.row_indices.size),
                "training_signal_coverage_incomplete": True,
                "training": training_audit,
                "scoring_source_sha256": scored.source_sha256,
                "future_dependency_samples": scored.future_dependency_samples,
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
            del scored, model, plan, full_plan
            gc.collect()

        oof_rows = np.concatenate([value[0] for value in inner_scores])
        oof_probabilities = np.concatenate([value[1] for value in inner_scores])
        order = np.argsort(oof_rows, kind="stable")
        oof_rows = np.asarray(oof_rows[order], dtype=np.int64)
        oof_probabilities = np.asarray(oof_probabilities[order], dtype=np.float32)
        expected_oof_rows = np.flatnonzero(np.asarray(store.outer_folds) != OUTER_FOLD)
        if not np.array_equal(oof_rows, expected_oof_rows):
            raise RuntimeError("four-inner OOF predictions do not exactly cover outer training rows")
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
        )
        _write_json(
            staging / "threshold_freeze.json",
            {
                "frozen": asdict(frozen),
                "alarm_config": asdict(alarm_config),
                "metric_grid": threshold_metrics,
                "outer_held_predictions_accessed": False,
                "inner_stage_evidence": inner_stage_evidence,
            },
        )
        _progress(
            "threshold_frozen",
            threshold=frozen.value,
            selected_metrics=dict(frozen.selected_metrics),
        )
        del inner_scores, oof_rows, oof_probabilities
        gc.collect()

        outer_train_codes = {patient_codes[patient] for patient in outer_training}
        outer_held_codes = {patient_codes[patient] for patient in outer_held}
        outer_sampling = TimelineSamplingConfig(
            seed=SEED + 100,
            **sampling_template,
        )
        outer_full_plan = build_training_sample_plan(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=outer_train_codes,
            held_patient_codes=outer_held_codes,
            config=outer_sampling,
        )
        outer_plan = filter_sample_plan_to_record_codes(
            outer_full_plan,
            store.record_codes,
            base_record_codes,
        )
        full_sampled_total += int(outer_full_plan.row_indices.size)
        retained_sampled_total += int(outer_plan.row_indices.size)
        torch.manual_seed(SEED + 100)
        outer_model = CausalConvNeXt1DEndToEnd(model_config)
        _progress(
            "outer_training_started",
            sampled_rows=int(outer_plan.row_indices.size),
            full_timeline_sampled_rows=int(outer_full_plan.row_indices.size),
        )
        outer_training_audit = train_model_from_sample_plan(
            outer_model,
            store,
            outer_plan,
            source,
            seed=SEED + 100,
            epochs=1,
            batch_size=8,
            learning_rate=1e-3,
            weight_decay=1e-4,
        )
        _progress("outer_scoring_started", held_patients=len(outer_held_codes))
        outer_scored = score_records_dense(
            outer_model,
            store,
            outer_held_codes,
            source,
            chunk_seconds=60,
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
            "scope": "non_promotable_outer2_final_stage_v1",
            "outer_fold": OUTER_FOLD,
            "source_split": "train",
            "promotable": False,
            "candidate_gate_used": False,
            "held_patient_count": len(outer_held_codes),
            "held_record_count": len(outer_scored.record_codes),
            "held_timeline_rows": int(outer_scored.row_indices.size),
            "threshold": frozen.value,
            "full_timeline_sampled_training_rows": int(outer_full_plan.row_indices.size),
            "retained_packed_training_rows": int(outer_plan.row_indices.size),
            "training_signal_coverage_incomplete": True,
            "training": outer_training_audit,
            "scoring_source_sha256": outer_scored.source_sha256,
            "future_dependency_samples": outer_scored.future_dependency_samples,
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

        # Deliberately opened only after threshold freeze and ConvNeXt outer scoring.
        xgb_metrics, xgb_evidence = _load_xgb_outer2_baseline(DEFAULT_XGB_MANIFEST)
        resource = monitor.finish()
        acceptance = assess_end_to_end_acceptance(
            outer_metrics["event"],
            xgb_metrics["event"],
            resource_passed=bool(resource["passed"]),
            threshold_frozen=True,
        )
        result = make_end_to_end_result(
            outer_fold=OUTER_FOLD,
            convnext_metrics=outer_metrics["event"],
            xgb_baseline_metrics=xgb_metrics["event"],
            acceptance=acceptance,
            threshold=frozen.value,
            fold_manifest_sha256=FROZEN_SOURCE_SHA256["fold_manifest"],
        )
        result.update(
            {
                "scope": "pure_convnext1d_end_to_end_outer2_nonpromotable_diagnostic_v1",
                "promotable": False,
                "promotion_status": "single_fold_and_incomplete_training_signal_coverage",
                "clinical_conclusion": acceptance["decision"],
                "convnext1d_metrics_full": outer_metrics,
                "xgboost_80d_baseline_metrics_full": xgb_metrics,
                "threshold_freeze": asdict(frozen),
                "alarm_config": asdict(alarm_config),
                "resource": resource,
                "signal_source": signal_evidence,
                "training_signal_coverage": {
                    "complete_training_timeline_labels_used_for_sampling": True,
                    "sampled_rows_before_packed_filter": full_sampled_total,
                    "sampled_rows_after_packed_filter": retained_sampled_total,
                    "sampled_row_retention": retained_sampled_total / full_sampled_total,
                    "training_signal_coverage_incomplete": True,
                    "reason": "single_fold_speed_diagnostic_reuses_authenticated_local_packed_records",
                },
                "inner_oof": {
                    "folds": 4,
                    "outer_held_predictions_accessed_during_threshold_selection": False,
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
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        _write_json(staging / "result.json", result)
        code_paths = {
            "model": SCRIPT_DIR / "optimized_pipeline" / "convnext1d_end_to_end.py",
            "single_fold_core": SCRIPT_DIR / "optimized_pipeline" / "convnext1d_end_to_end_single_fold.py",
            "runner": Path(__file__).resolve(),
        }
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_end_to_end_single_fold_artifact_v1",
            "scope": "pure_convnext1d_end_to_end_outer2_nonpromotable_diagnostic_v1",
            "promotable": False,
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "candidate_gate_used": False,
            "xgboost_role": "baseline_only_loaded_after_convnext_outer_scoring",
            "training_signal_coverage_incomplete": True,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "code_sha256": {name: _sha256(path) for name, path in code_paths.items()},
            "source_sha256": {
                "timeline_schema": TIMELINE_SCHEMA_SHA256,
                "fold_manifest": FROZEN_SOURCE_SHA256["fold_manifest"],
                "train_audit": FROZEN_SOURCE_SHA256["train_audit"],
                "train_durations": FROZEN_TRAIN_DURATIONS_SHA256,
                "train_events": FROZEN_TRAIN_EVENTS_SHA256,
                "packed_manifest": PACKED_MANIFEST_SHA256,
                "xgb_diagnostic_manifest_baseline_only": XGB_DIAGNOSTIC_MANIFEST_SHA256,
            },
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
            resource = monitor.finish()
        try:
            _write_json(
                staging / "failure.json",
                {
                    "schema_version": "convnext1d_end_to_end_single_fold_failure_v1",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "resource": resource,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
            failed = output_dir.with_name(
                output_dir.name + ".FAILED-" + uuid.uuid4().hex
            )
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="new output directory; existing targets are never overwritten",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    result = run(args.output_dir.resolve())
    print(_canonical_bytes({"decision": result["clinical_conclusion"]}).decode("utf-8"))


if __name__ == "__main__":
    main()
