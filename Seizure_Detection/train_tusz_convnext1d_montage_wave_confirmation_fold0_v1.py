"""Train-only ConvNeXt candidate plus causal montage-wave confirmation diagnostic.

This runner deliberately excludes Transformer, XGBoost, and TCN scores.  Inner
folds 1/2/3 supply every fitted parameter and threshold; inner fold 0 is read
once for a same-fold, non-promotable diagnostic.  Only TUSZ train waveforms are
opened, and the waveform stage can remove ConvNeXt candidates but cannot create
new candidates.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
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
    calibrate_tusz_convnext1d_transformer_oof_v1 as metric_runtime,
)
from Seizure_Detection import (  # noqa: E402
    run_tusz_convnext1d_end_to_end_single_fold as source_contract,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_confirmation_v1 import (  # noqa: E402
    MONTAGE_WAVE_FEATURE_NAMES_V1,
    WaveCandidateSampleConfigV1,
    build_confirmation_scores_v1,
    build_wave_candidate_sample_plan_v1,
    extract_causal_montage_wave_features_v1,
    fit_montage_wave_linear_confirmer_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_signal_source_v1 import (  # noqa: E402
    load_montage_wave_signal_source_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_oof_calibration_v1 import (  # noqa: E402
    PlattScalerV1,
    apply_platt_scaler_v1,
    fit_platt_scaler_v1,
    load_selected_train_events_v1,
    probability_quantile_grid_v1,
    select_threshold_metric_v1,
    validate_fold_sequence_boundaries_v1,
)
from Seizure_Detection.prepare_tusz_convnext1d_nested_store import (  # noqa: E402
    FROZEN_TRAIN_EVENTS_SHA256,
)

OUTER_FOLD = 2
TARGET_INNER_FOLD = 0
SOURCE_INNER_FOLDS = (1, 2, 3)
SEED = 43
MAXIMUM_SOURCE_DUTY_CYCLE = 0.10
MINIMUM_CANDIDATE_EVENT_SENSITIVITY = 0.80
THRESHOLD_QUANTILE_POINTS = 17
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024

EXPECTED_FOLD_MANIFEST_SHA256 = {
    0: "96ce365820cc8d03701c32770d799d6cf6188fabc43085e06b1ad2f8a8c36dcf",
    1: "c8916613479fe531b8ec5a7bee74ca09254bc67a20913a4a8587db18b14522bb",
    2: "6e4e4858273b3b12765826b96bcb007cdd27f351fc3a117b65c0e2afb6fc76c5",
    3: "7e659e16829138255a7019cac04aae9aff8cadf5613f5e123f670973e8309b4d",
}
EXPECTED_FOLD_SCOPE = "train_only_outer2_balanced_inner_oof_stage_v1"
EXPECTED_FOLD_MANIFEST_SCHEMA = "convnext_transformer_balanced_oof_stage_artifact_v1"
PACKED_MANIFEST_SHA256 = (
    "a955694de2c67e2a72bd143db37e5941fd3220136f718a82ddd54345687f6f34"
)
FALLBACK_MANIFEST_SHA256 = (
    "5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945"
)

DEFAULT_INPUT_ROOT = (
    REPO_ROOT / "output" / "convnext1d_transformer" / "balanced_oof_v1_seed43"
)
DEFAULT_PACKED_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_confirmation"
    / "packed_signals_diagnostic_v1_seed42"
    / "packed_signal_manifest.json"
)
DEFAULT_FALLBACK_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "train_streaming_fallback_v3_seed42"
    / "trusted_manifest.json"
)

DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_montage_wave_confirmation"
    / "outer2_inner0_wave_confirmation_v1_seed43"
)
DEFAULT_SMOKE_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_montage_wave_confirmation"
    / "fold0_smoke_v1_seed43"
)


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


_RUN_CONTRACT = {
    "schema_version": "convnext1d_montage_wave_confirmation_run_contract_v1",
    "scope": "train_only_outer2_convnext_candidate_wave_confirmation_fold0_v1",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "target_inner_fold": TARGET_INNER_FOLD,
    "source_inner_folds": list(SOURCE_INNER_FOLDS),
    "seed": SEED,
    "candidate_source": "convnext1d_only",
    "confirmation_model": "montage_aware_linear_waveform_v1",
    "confirmation_only": True,
    "candidate_can_create_new_alarms": False,
    "source_inner_oof_for_threshold": True,
    "target_fold_used_for_fit": False,
    "target_fold_used_for_threshold": False,
    "same_fold_posthoc_diagnostic": True,
    "waveforms_opened": True,
    "model_checkpoints_opened": False,
    "transformer_accessed": False,
    "transformer_probability_files_opened": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "outer_held_accessed": False,
    "dev_eval_accessed": False,
    "future_dependency_samples_added": 0,
    "promotable": False,
}


def build_dry_run_contract() -> dict[str, object]:
    """Return a detached JSON-safe copy of the frozen execution contract."""

    return json.loads(_canonical(_RUN_CONTRACT))


def build_wave_sample_config_v1() -> WaveCandidateSampleConfigV1:
    """Return the source-feasible frozen sampling budget for the 49-D model."""

    return WaveCandidateSampleConfigV1(maximum_negative_rows=50_000)


@dataclass(frozen=True)
class WaveStageAGateV1:
    """Frozen requirements for the waveform confirmer diagnostic."""

    maximum_sensitivity_drop: float = 0.02
    maximum_duty_cycle: float = 0.10
    minimum_false_alarm_reduction: float = 0.20
    minimum_tcp_le_fpr_reduction: float = 0.30

    def __post_init__(self) -> None:
        values = (
            self.maximum_sensitivity_drop,
            self.maximum_duty_cycle,
            self.minimum_false_alarm_reduction,
            self.minimum_tcp_le_fpr_reduction,
        )
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
            raise ValueError("wave Stage A gate values must be finite rates")


def evaluate_wave_stage_a_gate_v1(
    *,
    baseline_event_sensitivity: float,
    candidate_event_sensitivity: float,
    baseline_false_alarms_per_hour: float,
    candidate_false_alarms_per_hour: float,
    candidate_duty_cycle: float,
    baseline_tcp_le_negative_fpr: float,
    candidate_tcp_le_negative_fpr: float,
    gate: WaveStageAGateV1 = WaveStageAGateV1(),
) -> dict[str, object]:
    """Evaluate all frozen conditions without changing them after target access."""

    values = (
        baseline_event_sensitivity,
        candidate_event_sensitivity,
        baseline_false_alarms_per_hour,
        candidate_false_alarms_per_hour,
        candidate_duty_cycle,
        baseline_tcp_le_negative_fpr,
        candidate_tcp_le_negative_fpr,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("wave Stage A metrics must be finite")
    if any(
        not 0.0 <= value <= 1.0
        for value in (
            baseline_event_sensitivity,
            candidate_event_sensitivity,
            candidate_duty_cycle,
            baseline_tcp_le_negative_fpr,
            candidate_tcp_le_negative_fpr,
        )
    ):
        raise ValueError("wave Stage A rates must be in [0, 1]")
    if (
        baseline_false_alarms_per_hour <= 0.0
        or candidate_false_alarms_per_hour < 0.0
        or baseline_tcp_le_negative_fpr <= 0.0
    ):
        raise ValueError("wave Stage A reference metrics are invalid")
    false_alarm_reduction = 1.0 - (
        candidate_false_alarms_per_hour / baseline_false_alarms_per_hour
    )
    tcp_le_reduction = 1.0 - (
        candidate_tcp_le_negative_fpr / baseline_tcp_le_negative_fpr
    )
    sensitivity_floor = baseline_event_sensitivity - gate.maximum_sensitivity_drop
    epsilon = 1e-12
    checks = {
        "event_sensitivity_noninferior": bool(
            candidate_event_sensitivity + epsilon >= sensitivity_floor
        ),
        "false_alarm_reduction_passed": bool(
            false_alarm_reduction + epsilon >= gate.minimum_false_alarm_reduction
        ),
        "duty_cycle_passed": bool(
            candidate_duty_cycle <= gate.maximum_duty_cycle + epsilon
        ),
        "tcp_le_fpr_reduction_passed": bool(
            tcp_le_reduction + epsilon >= gate.minimum_tcp_le_fpr_reduction
        ),
    }
    passed = all(checks.values())
    return {
        "schema_version": "convnext1d_montage_wave_stage_a_gate_v1",
        **checks,
        "passed": passed,
        "decision": (
            "diagnostic_stage_a_pass"
            if passed
            else "controlled_reject_wave_stage_a_failed"
        ),
        "sensitivity_floor": sensitivity_floor,
        "false_alarm_reduction": false_alarm_reduction,
        "tcp_le_fpr_reduction": tcp_le_reduction,
        "criteria": {
            "maximum_sensitivity_drop": gate.maximum_sensitivity_drop,
            "maximum_duty_cycle": gate.maximum_duty_cycle,
            "minimum_false_alarm_reduction": gate.minimum_false_alarm_reduction,
            "minimum_tcp_le_fpr_reduction": gate.minimum_tcp_le_fpr_reduction,
        },
    }


def validate_wave_partition_v1(
    *,
    target_fold: int,
    source_folds: Sequence[int],
    patient_codes_by_fold: Mapping[int, set[int] | frozenset[int]],
) -> dict[str, object]:
    """Require the frozen 1/2/3 -> 0 route and pairwise patient isolation."""

    sources = tuple(int(value) for value in source_folds)
    if int(target_fold) != TARGET_INNER_FOLD or sources != SOURCE_INNER_FOLDS:
        raise ValueError("wave partition must use exactly source folds 1/2/3 and target fold 0")
    if set(patient_codes_by_fold) != {0, 1, 2, 3}:
        raise ValueError("patient partition must contain exactly inner folds 0/1/2/3")
    sets = {
        fold: {int(value) for value in patient_codes_by_fold[fold]}
        for fold in range(4)
    }
    if any(not values for values in sets.values()):
        raise ValueError("each inner fold must contain at least one patient")
    overlap_pairs = 0
    for left in range(4):
        for right in range(left + 1, 4):
            if sets[left] & sets[right]:
                overlap_pairs += 1
    if overlap_pairs:
        raise ValueError("patient overlap detected between inner folds")
    target_source_overlap = sets[target_fold] & set().union(
        *(sets[fold] for fold in sources)
    )
    return {
        "schema_version": "convnext1d_montage_wave_partition_v1",
        "target_fold": int(target_fold),
        "source_folds": list(sources),
        "patients_by_fold": {
            str(fold): len(sets[fold]) for fold in range(4)
        },
        "patient_overlap_pairs": 0,
        "target_source_patient_overlap": len(target_source_overlap),
    }


@dataclass(frozen=True)
class _AuthenticatedFoldV1:
    fold: int
    root: Path
    rows: np.ndarray
    convnext: np.ndarray
    manifest: Mapping[str, object]
    used_sha256: Mapping[str, str]


@dataclass(frozen=True)
class _FoldDataV1:
    fold: int
    rows: np.ndarray
    convnext: np.ndarray
    labels: np.ndarray
    patient_codes: np.ndarray
    record_codes: np.ndarray
    montage_codes: np.ndarray


@dataclass(frozen=True)
class _WaveCacheV1:
    fold: int
    candidate_positions: np.ndarray
    rows: np.ndarray
    features: np.ndarray
    montage_codes: np.ndarray
    labels: np.ndarray
    patient_codes: np.ndarray
    record_codes: np.ndarray
    convnext_probabilities: np.ndarray
    audit: Mapping[str, object]


@dataclass(frozen=True)
class _WaveFitOutcomeV1:
    model: object
    sample_audit: Mapping[str, object]
    elapsed_seconds: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    view = memoryview(array).cast("B")
    block = 4 * 1024 * 1024
    for start in range(0, len(view), block):
        digest.update(view[start : start + block])
    return digest.hexdigest()


def _load_json(path: Path, expected_sha256: str | None = None) -> object:
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"JSON fingerprint mismatch: {path}")
    return json.loads(raw.decode("utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (".tmp-" + uuid.uuid4().hex)
    raw = _canonical(value).encode("utf-8")
    with temporary.open("wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _write_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (".tmp-" + uuid.uuid4().hex)
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(values), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}), flush=True)


def _authenticate_convnext_fold_v1(
    input_root: Path, fold: int
) -> _AuthenticatedFoldV1:
    """Authenticate and open only the row axis and ConvNeXt probability file."""

    root = Path(input_root) / f"inner{fold}"
    manifest_path = root / "manifest.json"
    expected_manifest = EXPECTED_FOLD_MANIFEST_SHA256[fold]
    manifest = _load_json(manifest_path, expected_manifest)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != EXPECTED_FOLD_MANIFEST_SCHEMA
        or manifest.get("scope") != EXPECTED_FOLD_SCOPE
        or manifest.get("source_split") != "train"
        or manifest.get("outer_fold") != OUTER_FOLD
        or manifest.get("inner_fold") != fold
        or manifest.get("promotable") is not False
    ):
        raise ValueError(f"fold {fold} manifest contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ValueError(f"fold {fold} artifact map is missing")
    used = {"manifest.json": expected_manifest}
    opened: dict[str, np.ndarray] = {}
    for key, filename in (
        ("rows", "row_indices.i64.npy"),
        ("convnext", "convnext_probabilities.f32.npy"),
    ):
        path = root / filename
        digest = _sha256(path)
        if digest != artifacts.get(filename):
            raise ValueError(f"fold {fold} artifact fingerprint mismatch: {filename}")
        used[filename] = digest
        opened[key] = np.load(path, mmap_mode="r", allow_pickle=False)
    rows = opened["rows"]
    convnext = opened["convnext"]
    if (
        rows.ndim != 1
        or rows.size == 0
        or rows.dtype != np.dtype("<i8")
        or convnext.shape != rows.shape
        or convnext.dtype != np.dtype("<f4")
        or np.any(rows[1:] <= rows[:-1])
        or not np.isfinite(convnext).all()
        or np.any((convnext < 0.0) | (convnext > 1.0))
    ):
        raise ValueError(f"fold {fold} ConvNeXt payload is invalid")
    return _AuthenticatedFoldV1(
        fold=fold,
        root=root,
        rows=rows,
        convnext=convnext,
        manifest=manifest,
        used_sha256=used,
    )


def _load_montage_codes_by_record_v1(store: object) -> tuple[dict[int, int], str]:
    audit_path = Path(source_contract.DEFAULT_TRAIN_AUDIT)
    expected = str(source_contract.FROZEN_SOURCE_SHA256["train_audit"])
    audit = _load_json(audit_path, expected)
    if not isinstance(audit, Mapping) or not isinstance(audit.get("records"), list):
        raise ValueError("train audit montage metadata is invalid")
    code_by_name = {"01_tcp_ar": 0, "02_tcp_le": 1, "03_tcp_ar_a": 2}
    montage_by_id: dict[str, int] = {}
    for entry in audit["records"]:
        if not isinstance(entry, Mapping):
            raise ValueError("train audit record metadata is invalid")
        record_id = str(entry.get("record_id"))
        montage_name = str(entry.get("source_montage"))
        if montage_name not in code_by_name or record_id in montage_by_id:
            raise ValueError(f"invalid or duplicate montage metadata: {record_id}")
        montage_by_id[record_id] = code_by_name[montage_name]
    result: dict[int, int] = {}
    for record in store.records:
        record_id = str(record["record_id"])
        if record_id not in montage_by_id:
            raise ValueError(f"timeline record missing montage metadata: {record_id}")
        result[int(record["record_code"])] = montage_by_id[record_id]
    return result, expected


def _fold_data_v1(
    authenticated: _AuthenticatedFoldV1,
    *,
    store: object,
    montage_codes_by_record: Mapping[int, int],
) -> _FoldDataV1:
    rows = authenticated.rows
    if int(rows[-1]) >= int(store.rows):
        raise ValueError(f"fold {authenticated.fold} row exceeds timeline axis")
    sequence = validate_fold_sequence_boundaries_v1(
        rows, timeline_record_codes=store.record_codes
    )
    if not sequence.get("complete_records") or not sequence.get("records"):
        raise ValueError(f"fold {authenticated.fold} sequence boundary mismatch")
    outer = np.asarray(store.outer_folds[rows], dtype=np.int8)
    if np.any(outer == OUTER_FOLD):
        raise ValueError(f"fold {authenticated.fold} contains outer-held rows")
    record_codes = np.asarray(store.record_codes[rows], dtype=np.int64)
    montage = np.asarray(
        [montage_codes_by_record[int(code)] for code in record_codes], dtype=np.uint8
    )
    return _FoldDataV1(
        fold=authenticated.fold,
        rows=rows,
        convnext=authenticated.convnext,
        labels=np.asarray(store.labels[rows], dtype=np.int8),
        patient_codes=np.asarray(store.patient_codes[rows], dtype=np.int64),
        record_codes=record_codes,
        montage_codes=montage,
    )


def _selected_events_v1(
    store: object, data: Mapping[int, _FoldDataV1]
) -> tuple[list[object], dict[int, list[object]], Mapping[str, object]]:
    selected_codes = set().union(
        *(
            {int(value) for value in np.unique(data[fold].record_codes)}
            for fold in sorted(data)
        )
    )
    selected_records = {
        str(record["record_id"]): (
            str(record["patient_id"]),
            int(record["record_code"]),
            float(record["duration_seconds"]),
        )
        for record in store.records
        if int(record["record_code"]) in selected_codes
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
        fold: metric_runtime._events_for_records(
            true_events,
            {int(value) for value in np.unique(data[fold].record_codes)},
        )
        for fold in data
    }
    if not true_events or any(not events_by_fold[fold] for fold in data):
        raise ValueError("event truth coverage is incomplete")
    return true_events, events_by_fold, truth_audit


def _combine_fold_values_v1(
    folds: Sequence[int],
    data: Mapping[int, _FoldDataV1],
    values: Mapping[int, np.ndarray],
    *,
    dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.concatenate([np.asarray(data[fold].rows, dtype=np.int64) for fold in folds])
    combined = np.concatenate([np.asarray(values[fold], dtype=dtype) for fold in folds])
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    combined = combined[order]
    if np.any(np.diff(rows) <= 0):
        raise RuntimeError("combined fold row axis is not strictly increasing")
    return rows, combined


def _fit_candidate_route_v1(
    *,
    store: object,
    data: Mapping[int, _FoldDataV1],
    events_by_fold: Mapping[int, Sequence[object]],
    training_folds: Sequence[int],
    application_fold: int,
) -> tuple[np.ndarray, np.ndarray, Mapping[str, object]]:
    training = tuple(int(fold) for fold in training_folds)
    scaler = fit_platt_scaler_v1(
        tuple(data[fold].convnext for fold in training),
        tuple(data[fold].labels for fold in training),
    )
    calibrated_training = {
        fold: apply_platt_scaler_v1(data[fold].convnext, scaler) for fold in training
    }
    source_rows, source_probabilities = _combine_fold_values_v1(
        training, data, calibrated_training, dtype=np.dtype("<f4")
    )
    source_events = sorted(
        event for fold in training for event in events_by_fold[fold]
    )
    threshold_grid = probability_quantile_grid_v1(
        source_probabilities, quantile_points=THRESHOLD_QUANTILE_POINTS
    )
    metric_grid = metric_runtime._evaluate_threshold_grid(
        store, source_rows, source_probabilities, source_events, threshold_grid
    )
    selection = select_threshold_metric_v1(
        metric_grid,
        minimum_event_sensitivity=MINIMUM_CANDIDATE_EVENT_SENSITIVITY,
        maximum_duty_cycle=MAXIMUM_SOURCE_DUTY_CYCLE,
    )
    probabilities = apply_platt_scaler_v1(data[application_fold].convnext, scaler)
    decisions = np.asarray(
        probabilities >= float(selection["threshold"]), dtype=np.uint8
    )
    metrics = metric_runtime._evaluate_operating_point(
        store,
        data[application_fold].rows,
        decisions,
        true_events=events_by_fold[application_fold],
        alarm_config=metric_runtime._base_alarm(0.5),
        include_per_patient=False,
    )
    projection = metric_runtime._metric_projection(metrics)
    projection.pop("probability", None)
    audit = {
        "training_folds": list(training),
        "application_fold": int(application_fold),
        "application_fold_used_for_fit": False,
        "application_fold_used_for_threshold": False,
        "calibrator": asdict(scaler),
        "selection": selection,
        "projection": projection,
    }
    del calibrated_training, source_rows, source_probabilities
    gc.collect()
    return probabilities, decisions, audit


def _build_convnext_candidate_routes_v1(
    *,
    store: object,
    data: Mapping[int, _FoldDataV1],
    events_by_fold: Mapping[int, Sequence[object]],
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    Mapping[str, object],
    Mapping[str, object],
    Mapping[str, object],
]:
    probabilities: dict[int, np.ndarray] = {}
    decisions: dict[int, np.ndarray] = {}
    route_audit: dict[str, object] = {}
    for validation_fold in SOURCE_INNER_FOLDS:
        training = tuple(
            fold for fold in SOURCE_INNER_FOLDS if fold != validation_fold
        )
        probability, decision, audit = _fit_candidate_route_v1(
            store=store,
            data=data,
            events_by_fold=events_by_fold,
            training_folds=training,
            application_fold=validation_fold,
        )
        probabilities[validation_fold] = probability
        decisions[validation_fold] = decision
        route_audit[str(validation_fold)] = audit
    source_rows, source_decisions = _combine_fold_values_v1(
        SOURCE_INNER_FOLDS, data, decisions, dtype=np.dtype("u1")
    )
    source_events = sorted(
        event for fold in SOURCE_INNER_FOLDS for event in events_by_fold[fold]
    )
    source_metrics = metric_runtime._evaluate_operating_point(
        store,
        source_rows,
        source_decisions,
        true_events=source_events,
        alarm_config=metric_runtime._base_alarm(0.5),
        include_per_patient=False,
    )
    source_projection = metric_runtime._metric_projection(source_metrics)
    source_projection.pop("probability", None)
    target_probability, target_decision, target_route = _fit_candidate_route_v1(
        store=store,
        data=data,
        events_by_fold=events_by_fold,
        training_folds=SOURCE_INNER_FOLDS,
        application_fold=TARGET_INNER_FOLD,
    )
    probabilities[TARGET_INNER_FOLD] = target_probability
    decisions[TARGET_INNER_FOLD] = target_decision
    target_metrics = metric_runtime._evaluate_operating_point(
        store,
        data[TARGET_INNER_FOLD].rows,
        target_decision,
        true_events=events_by_fold[TARGET_INNER_FOLD],
        alarm_config=metric_runtime._base_alarm(0.5),
        include_per_patient=False,
    )
    target_projection = metric_runtime._metric_projection(target_metrics)
    target_projection.pop("probability", None)
    return (
        probabilities,
        decisions,
        source_projection,
        target_projection,
        {"source_nested": route_audit, "target": target_route},
    )


def _extract_wave_cache_v1(
    *,
    fold: int,
    store: object,
    data: _FoldDataV1,
    candidate_probabilities: np.ndarray,
    candidate_decisions: np.ndarray,
    montage_codes_by_record: Mapping[int, int],
    source: object,
    cache_root: Path,
) -> _WaveCacheV1:
    positions = np.flatnonzero(np.asarray(candidate_decisions) == 1).astype(np.int64)
    if positions.size == 0:
        raise ValueError(f"fold {fold} has no ConvNeXt candidate rows")
    rows = np.asarray(data.rows[positions], dtype=np.int64)
    probabilities = np.asarray(candidate_probabilities[positions], dtype=np.float32)
    started = time.perf_counter()
    batch = extract_causal_montage_wave_features_v1(
        store=store,
        row_indices=rows,
        convnext_probabilities=probabilities,
        montage_codes_by_record=montage_codes_by_record,
        source=source,
    )
    elapsed = time.perf_counter() - started
    feature_path = cache_root / f"fold{fold}_candidate_features.f32.npy"
    montage_path = cache_root / f"fold{fold}_candidate_montage.u8.npy"
    row_path = cache_root / f"fold{fold}_candidate_rows.i64.npy"
    _write_npy(feature_path, batch.features.astype("<f4", copy=False))
    _write_npy(montage_path, batch.montage_codes.astype("u1", copy=False))
    _write_npy(row_path, rows.astype("<i8", copy=False))
    missing_lead_rows = int(np.count_nonzero(np.any(batch.lead_masks == 0, axis=1)))
    audit = {
        **dict(batch.audit),
        "fold": int(fold),
        "elapsed_seconds": elapsed,
        "candidate_rows_per_second": float(positions.size / max(elapsed, 1e-12)),
        "missing_lead_rows": missing_lead_rows,
        "feature_file_sha256": _sha256(feature_path),
        "montage_file_sha256": _sha256(montage_path),
        "row_file_sha256": _sha256(row_path),
    }
    del batch
    gc.collect()
    feature_mmap = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    montage_mmap = np.load(montage_path, mmap_mode="r", allow_pickle=False)
    row_mmap = np.load(row_path, mmap_mode="r", allow_pickle=False)
    if (
        feature_mmap.shape != (positions.size, len(MONTAGE_WAVE_FEATURE_NAMES_V1))
        or feature_mmap.dtype != np.dtype("<f4")
        or montage_mmap.shape != (positions.size,)
        or montage_mmap.dtype != np.dtype("u1")
        or row_mmap.shape != (positions.size,)
        or row_mmap.dtype != np.dtype("<i8")
        or not np.array_equal(row_mmap, rows)
    ):
        raise RuntimeError(f"fold {fold} waveform cache round-trip mismatch")
    return _WaveCacheV1(
        fold=fold,
        candidate_positions=positions,
        rows=row_mmap,
        features=feature_mmap,
        montage_codes=montage_mmap,
        labels=np.asarray(data.labels[positions], dtype=np.int8),
        patient_codes=np.asarray(data.patient_codes[positions], dtype=np.int64),
        record_codes=np.asarray(data.record_codes[positions], dtype=np.int64),
        convnext_probabilities=probabilities,
        audit=audit,
    )


def _fit_wave_model_v1(
    folds: Sequence[int],
    caches: Mapping[int, _WaveCacheV1],
    *,
    sample_config: WaveCandidateSampleConfigV1,
) -> _WaveFitOutcomeV1:
    started = time.perf_counter()
    ordered = tuple(int(fold) for fold in folds)
    if not ordered or len(set(ordered)) != len(ordered):
        raise ValueError("wave training folds must be unique and nonempty")
    rows = np.concatenate([np.asarray(caches[fold].rows) for fold in ordered])
    labels = np.concatenate([caches[fold].labels for fold in ordered])
    patients = np.concatenate([caches[fold].patient_codes for fold in ordered])
    records = np.concatenate([caches[fold].record_codes for fold in ordered])
    probabilities = np.concatenate(
        [caches[fold].convnext_probabilities for fold in ordered]
    )
    montage = np.concatenate(
        [np.asarray(caches[fold].montage_codes) for fold in ordered]
    )
    plan = build_wave_candidate_sample_plan_v1(
        row_indices=rows,
        labels=labels,
        patient_codes=patients,
        record_codes=records,
        convnext_probabilities=probabilities,
        montage_codes=montage,
        allowed_patient_codes={int(value) for value in np.unique(patients)},
        config=sample_config,
    )
    selected = plan.selected_indices
    selected_features = np.empty(
        (selected.size, len(MONTAGE_WAVE_FEATURE_NAMES_V1)), dtype=np.float32
    )
    offset = 0
    for fold in ordered:
        count = int(caches[fold].rows.size)
        begin = int(np.searchsorted(selected, offset, side="left"))
        end = int(np.searchsorted(selected, offset + count, side="left"))
        local = selected[begin:end] - offset
        selected_features[begin:end] = caches[fold].features[local]
        offset += count
    if offset != rows.size or not np.isfinite(selected_features).all():
        raise RuntimeError("wave training feature assembly is incomplete")
    model = fit_montage_wave_linear_confirmer_v1(
        selected_features,
        labels[selected],
        montage[selected],
        plan.sample_weights,
    )
    audit = {
        **dict(plan.audit),
        "training_folds": list(ordered),
        "selected_row_indices_sha256": _array_sha256(plan.selected_row_indices),
        "selected_feature_bytes": int(selected_features.nbytes),
        "parameter_count": int(model.parameter_count),
    }
    del (
        rows,
        labels,
        patients,
        records,
        probabilities,
        montage,
        selected_features,
        plan,
    )
    gc.collect()
    return _WaveFitOutcomeV1(
        model=model,
        sample_audit=audit,
        elapsed_seconds=time.perf_counter() - started,
    )


def _score_wave_cache_v1(
    outcome: _WaveFitOutcomeV1, cache: _WaveCacheV1
) -> tuple[np.ndarray, Mapping[str, object]]:
    started = time.perf_counter()
    probabilities = outcome.model.predict_proba(cache.features, cache.montage_codes)
    elapsed = time.perf_counter() - started
    return probabilities, {
        "candidate_rows": int(cache.rows.size),
        "feature_activation_bytes": int(cache.features.nbytes),
        "inference_seconds": elapsed,
        "candidate_rows_per_second": float(cache.rows.size / max(elapsed, 1e-12)),
    }


def _full_confirmation_scores_v1(
    *,
    fold: _FoldDataV1,
    cache: _WaveCacheV1,
    calibrated_candidate_probabilities: np.ndarray,
    candidate_decisions: np.ndarray,
) -> np.ndarray:
    full = np.zeros(fold.rows.size, dtype=np.float32)
    if not np.array_equal(fold.rows[cache.candidate_positions], cache.rows):
        raise RuntimeError("candidate cache no longer maps onto its fold axis")
    full[cache.candidate_positions] = np.asarray(
        calibrated_candidate_probabilities, dtype=np.float32
    )
    result = build_confirmation_scores_v1(full, candidate_decisions)
    if np.any((result > 0.0) & (np.asarray(candidate_decisions) == 0)):
        raise RuntimeError("wave confirmation created a noncandidate score")
    return result


def _target_montage_metrics_v1(
    *,
    data: _FoldDataV1,
    baseline_decisions: np.ndarray,
    candidate_decisions: np.ndarray,
) -> list[dict[str, object]]:
    names = {0: "01_tcp_ar", 1: "02_tcp_le", 2: "03_tcp_ar_a"}
    negative = data.labels == 0
    result: list[dict[str, object]] = []
    for code in range(3):
        mask = negative & (data.montage_codes == code)
        count = int(np.count_nonzero(mask))
        if count == 0:
            raise ValueError(f"target fold has no negative windows for montage {names[code]}")
        baseline_count = int(np.count_nonzero(baseline_decisions[mask]))
        candidate_count = int(np.count_nonzero(candidate_decisions[mask]))
        result.append(
            {
                "montage": names[code],
                "negative_windows": count,
                "baseline_positive_negative_windows": baseline_count,
                "candidate_positive_negative_windows": candidate_count,
                "baseline_negative_fpr": baseline_count / count,
                "candidate_negative_fpr": candidate_count / count,
                "relative_fpr_reduction": (
                    1.0 - candidate_count / baseline_count if baseline_count else None
                ),
            }
        )
    return result


def _resource_gate_v1(resource: Mapping[str, object]) -> dict[str, object]:
    delta = int(resource["sampled_peak_rss_delta_bytes"])
    return {
        **dict(resource),
        "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
        "preferred_passed": bool(delta <= PREFERRED_RSS_DELTA_BYTES),
        "hard_passed": bool(delta < HARD_RSS_DELTA_BYTES),
    }


def _publish_failure_v1(
    staging: Path,
    output: Path,
    *,
    error: BaseException,
    resource: Mapping[str, object] | None,
    scope: str,
) -> Path:
    failure = {
        "schema_version": "convnext1d_montage_wave_confirmation_failure_v1",
        "scope": scope,
        "error_type": type(error).__name__,
        "error": str(error),
        "resource": resource,
        "transformer_accessed": False,
        "transformer_probability_files_opened": False,
        "outer_held_accessed": False,
        "dev_eval_accessed": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "promotable": False,
    }
    if staging.exists():
        _write_json(staging / "failure.json", failure)
        failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
        staging.replace(failed)
        return failed
    return output


def run_smoke_v1(
    output_dir: Path = DEFAULT_SMOKE_OUTPUT,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
) -> dict[str, object]:
    """Read a deterministic representative candidate subset from real train EEG."""

    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite waveform smoke: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    resource: Mapping[str, object] | None = None
    source = None
    try:
        authenticated = _authenticate_convnext_fold_v1(
            Path(input_root).resolve(), TARGET_INNER_FOLD
        )
        with load_train_timeline_store(
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        ) as store:
            montage_by_record, train_audit_sha = _load_montage_codes_by_record_v1(store)
            fold = _fold_data_v1(
                authenticated,
                store=store,
                montage_codes_by_record=montage_by_record,
            )
            eligible = np.flatnonzero(np.asarray(fold.convnext) >= 0.05)
            take = min(2_048, int(eligible.size))
            if take < 256:
                raise ValueError("smoke has too few fixed-threshold ConvNeXt candidates")
            selected = eligible[
                (np.arange(take, dtype=np.int64) * eligible.size // take).astype(np.int64)
            ]
            smoke_rows = np.asarray(fold.rows[selected], dtype=np.int64)
            smoke_probabilities = np.asarray(fold.convnext[selected], dtype=np.float32)
            patient_codes = source_contract._patient_code_map(store)
            source, source_evidence = load_montage_wave_signal_source_v1(
                store,
                packed_manifest_path=DEFAULT_PACKED_MANIFEST,
                expected_packed_manifest_sha256=PACKED_MANIFEST_SHA256,
                fallback_manifest_path=DEFAULT_FALLBACK_MANIFEST,
                expected_fallback_manifest_sha256=FALLBACK_MANIFEST_SHA256,
                expected_patient_codes=patient_codes,
            )
            feature_started = time.perf_counter()
            batch = extract_causal_montage_wave_features_v1(
                store=store,
                row_indices=smoke_rows,
                convnext_probabilities=smoke_probabilities,
                montage_codes_by_record=montage_by_record,
                source=source,
            )
            feature_seconds = time.perf_counter() - feature_started
            source.close()
            source = None
            endpoint_sha = _array_sha256(
                np.r_[batch.features[0], batch.features[-1]].astype("<f4", copy=False)
            )
            feature_audit = dict(batch.audit)
            missing_lead_rows = int(
                np.count_nonzero(np.any(batch.lead_masks == 0, axis=1))
            )
            feature_shape = [int(value) for value in batch.features.shape]
            feature_bytes = int(batch.features.nbytes)
            del batch
            gc.collect()
        resource = _resource_gate_v1(monitor.finish())
        monitor_finished = True
        decision = (
            "smoke_resource_gate_pass"
            if resource["hard_passed"]
            else "controlled_reject_smoke_resource_gate"
        )
        result = {
            "schema_version": "convnext1d_montage_wave_smoke_result_v1",
            "scope": "train_only_outer2_inner0_montage_wave_resource_smoke_v1",
            "run_contract": build_dry_run_contract(),
            "rows": int(take),
            "selection": "fixed_raw_convnext_probability_ge_0p05_evenly_spaced_cap_2048",
            "feature_shape": feature_shape,
            "feature_activation_bytes": feature_bytes,
            "feature_endpoint_sha256": endpoint_sha,
            "feature_audit": feature_audit,
            "missing_lead_rows": missing_lead_rows,
            "feature_seconds": feature_seconds,
            "feature_rows_per_second": float(take / max(feature_seconds, 1e-12)),
            "source_evidence": source_evidence,
            "resource": resource,
            "elapsed_seconds": time.perf_counter() - started,
            "input_sha256": dict(authenticated.used_sha256),
            "train_audit_sha256": train_audit_sha,
            "transformer_accessed": False,
            "transformer_probability_files_opened": False,
            "outer_held_accessed": False,
            "dev_eval_accessed": False,
            "promotable": False,
            "decision": decision,
        }
        _write_json(staging / "result.json", result)
        result_sha = _sha256(staging / "result.json")
        _write_json(
            staging / "manifest.json",
            {
                "schema_version": "convnext1d_montage_wave_smoke_artifact_v1",
                "scope": result["scope"],
                "result_sha256": result_sha,
                "decision": decision,
                "resource": resource,
                "promotable": False,
            },
        )
        staging.replace(output)
        _progress(
            "montage_wave_smoke_published",
            output=str(output),
            decision=decision,
            rows=take,
            feature_seconds=feature_seconds,
            peak_rss_delta_bytes=resource["sampled_peak_rss_delta_bytes"],
        )
        return result
    except Exception as error:
        if source is not None:
            source.close()
        if not monitor_finished and monitor._thread.is_alive():
            resource = _resource_gate_v1(monitor.finish())
            monitor_finished = True
        failed = _publish_failure_v1(
            staging,
            output,
            error=error,
            resource=resource,
            scope="train_only_outer2_inner0_montage_wave_resource_smoke_v1",
        )
        _progress(
            "montage_wave_smoke_failed",
            failure=str(failed),
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not monitor_finished:
            monitor.__exit__(None, None, None)


def _close_wave_caches_v1(caches: Mapping[int, _WaveCacheV1]) -> None:
    for cache in caches.values():
        for value in (cache.features, cache.montage_codes, cache.rows):
            mmap = getattr(value, "_mmap", None)
            if mmap is not None:
                mmap.close()


def run_v1(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
) -> dict[str, object]:
    """Run nested source waveform confirmation and one fold-0 diagnostic."""

    output = Path(output_dir).resolve()
    input_root = Path(input_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite waveform confirmation: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    resource: Mapping[str, object] | None = None
    source = None
    caches: dict[int, _WaveCacheV1] = {}
    try:
        _progress("montage_wave_input_authentication_started")
        authenticated = {
            fold: _authenticate_convnext_fold_v1(input_root, fold)
            for fold in range(4)
        }
        with load_train_timeline_store(
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        ) as store:
            montage_by_record, train_audit_sha = _load_montage_codes_by_record_v1(store)
            data = {
                fold: _fold_data_v1(
                    authenticated[fold],
                    store=store,
                    montage_codes_by_record=montage_by_record,
                )
                for fold in range(4)
            }
            patients_by_fold = {
                fold: {int(value) for value in np.unique(data[fold].patient_codes)}
                for fold in range(4)
            }
            partition_audit = validate_wave_partition_v1(
                target_fold=TARGET_INNER_FOLD,
                source_folds=SOURCE_INNER_FOLDS,
                patient_codes_by_fold=patients_by_fold,
            )
            _true_events, events_by_fold, truth_audit = _selected_events_v1(store, data)
            _progress(
                "montage_wave_input_authentication_complete",
                rows={str(fold): int(data[fold].rows.size) for fold in range(4)},
                patients={str(fold): len(patients_by_fold[fold]) for fold in range(4)},
                events={str(fold): len(events_by_fold[fold]) for fold in range(4)},
            )

            candidate_started = time.perf_counter()
            (
                candidate_probabilities,
                candidate_decisions,
                source_baseline_projection,
                target_baseline_projection,
                candidate_route_audit,
            ) = _build_convnext_candidate_routes_v1(
                store=store,
                data=data,
                events_by_fold=events_by_fold,
            )
            candidate_seconds = time.perf_counter() - candidate_started
            source_sensitivity_floor = max(
                0.0,
                float(source_baseline_projection["event_sensitivity"])
                - WaveStageAGateV1().maximum_sensitivity_drop,
            )
            _progress(
                "convnext_only_candidate_routes_frozen",
                seconds=candidate_seconds,
                source_event_sensitivity=source_baseline_projection["event_sensitivity"],
                source_false_alarms_per_hour=source_baseline_projection[
                    "false_alarms_per_hour"
                ],
                target_event_sensitivity=target_baseline_projection["event_sensitivity"],
                target_false_alarms_per_hour=target_baseline_projection[
                    "false_alarms_per_hour"
                ],
                candidate_rows={
                    str(fold): int(np.count_nonzero(candidate_decisions[fold]))
                    for fold in range(4)
                },
            )

            patient_code_map = source_contract._patient_code_map(store)
            source, source_evidence = load_montage_wave_signal_source_v1(
                store,
                packed_manifest_path=DEFAULT_PACKED_MANIFEST,
                expected_packed_manifest_sha256=PACKED_MANIFEST_SHA256,
                fallback_manifest_path=DEFAULT_FALLBACK_MANIFEST,
                expected_fallback_manifest_sha256=FALLBACK_MANIFEST_SHA256,
                expected_patient_codes=patient_code_map,
            )
            feature_started = time.perf_counter()
            for fold in (*SOURCE_INNER_FOLDS, TARGET_INNER_FOLD):
                _progress(
                    "montage_wave_feature_extraction_started",
                    fold=fold,
                    candidate_rows=int(np.count_nonzero(candidate_decisions[fold])),
                )
                caches[fold] = _extract_wave_cache_v1(
                    fold=fold,
                    store=store,
                    data=data[fold],
                    candidate_probabilities=candidate_probabilities[fold],
                    candidate_decisions=candidate_decisions[fold],
                    montage_codes_by_record=montage_by_record,
                    source=source,
                    cache_root=staging,
                )
                _progress(
                    "montage_wave_feature_extraction_complete",
                    fold=fold,
                    seconds=caches[fold].audit["elapsed_seconds"],
                    rows=caches[fold].audit["rows"],
                    rows_per_second=caches[fold].audit["candidate_rows_per_second"],
                    max_slice_samples=caches[fold].audit["max_slice_samples"],
                    max_working_span_samples=caches[fold].audit[
                        "max_working_span_samples"
                    ],
                )
            feature_seconds = time.perf_counter() - feature_started
            source_snapshot = source.snapshot()
            source.close()
            source = None

            sample_config = build_wave_sample_config_v1()
            nested_started = time.perf_counter()
            nested_raw: dict[int, np.ndarray] = {}
            nested_model_audit: dict[str, object] = {}
            for validation_fold in SOURCE_INNER_FOLDS:
                training_folds = tuple(
                    fold
                    for fold in SOURCE_INNER_FOLDS
                    if fold != validation_fold
                )
                _progress(
                    "montage_wave_nested_fit_started",
                    validation_fold=validation_fold,
                    training_folds=list(training_folds),
                )
                outcome = _fit_wave_model_v1(
                    training_folds,
                    caches,
                    sample_config=sample_config,
                )
                raw, scoring = _score_wave_cache_v1(outcome, caches[validation_fold])
                nested_raw[validation_fold] = raw
                nested_model_audit[str(validation_fold)] = {
                    "validation_fold": validation_fold,
                    "training_folds": list(training_folds),
                    "target_fold_used": False,
                    "model": asdict(outcome.model),
                    "sample_audit": dict(outcome.sample_audit),
                    "fit_seconds": outcome.elapsed_seconds,
                    "scoring": scoring,
                }
                _progress(
                    "montage_wave_nested_fit_complete",
                    validation_fold=validation_fold,
                    fit_seconds=outcome.elapsed_seconds,
                    scoring_seconds=scoring["inference_seconds"],
                )
                del outcome, raw
                gc.collect()
            nested_seconds = time.perf_counter() - nested_started

            wave_calibrator = fit_platt_scaler_v1(
                tuple(nested_raw[fold] for fold in SOURCE_INNER_FOLDS),
                tuple(caches[fold].labels for fold in SOURCE_INNER_FOLDS),
            )
            calibrated_nested = {
                fold: apply_platt_scaler_v1(nested_raw[fold], wave_calibrator)
                for fold in SOURCE_INNER_FOLDS
            }
            full_source_scores = {
                fold: _full_confirmation_scores_v1(
                    fold=data[fold],
                    cache=caches[fold],
                    calibrated_candidate_probabilities=calibrated_nested[fold],
                    candidate_decisions=candidate_decisions[fold],
                )
                for fold in SOURCE_INNER_FOLDS
            }
            source_rows, source_scores = _combine_fold_values_v1(
                SOURCE_INNER_FOLDS,
                data,
                full_source_scores,
                dtype=np.dtype("<f4"),
            )
            source_events = sorted(
                event
                for fold in SOURCE_INNER_FOLDS
                for event in events_by_fold[fold]
            )
            threshold_grid = probability_quantile_grid_v1(
                source_scores, quantile_points=THRESHOLD_QUANTILE_POINTS
            )
            source_metric_grid = metric_runtime._evaluate_threshold_grid(
                store,
                source_rows,
                source_scores,
                source_events,
                threshold_grid,
            )
            source_selection = select_threshold_metric_v1(
                source_metric_grid,
                minimum_event_sensitivity=source_sensitivity_floor,
                maximum_duty_cycle=MAXIMUM_SOURCE_DUTY_CYCLE,
            )
            selected_threshold = float(source_selection["threshold"])
            _progress(
                "montage_wave_source_threshold_frozen",
                threshold=selected_threshold,
                joint_gate_passed=source_selection["joint_gate_passed"],
                event_sensitivity=source_selection["event_sensitivity"],
                false_alarms_per_hour=source_selection["false_alarms_per_hour"],
                duty_cycle=source_selection["duty_cycle"],
            )
            del (
                source_rows,
                source_scores,
                nested_raw,
                calibrated_nested,
                full_source_scores,
            )
            gc.collect()

            final_outcome = _fit_wave_model_v1(
                SOURCE_INNER_FOLDS,
                caches,
                sample_config=sample_config,
            )
            target_raw, target_scoring = _score_wave_cache_v1(
                final_outcome, caches[TARGET_INNER_FOLD]
            )
            target_calibrated = apply_platt_scaler_v1(target_raw, wave_calibrator)
            target_confirmation_scores = _full_confirmation_scores_v1(
                fold=data[TARGET_INNER_FOLD],
                cache=caches[TARGET_INNER_FOLD],
                calibrated_candidate_probabilities=target_calibrated,
                candidate_decisions=candidate_decisions[TARGET_INNER_FOLD],
            )
            target_metrics = metric_runtime._evaluate_operating_point(
                store,
                data[TARGET_INNER_FOLD].rows,
                target_confirmation_scores,
                true_events=events_by_fold[TARGET_INNER_FOLD],
                alarm_config=metric_runtime._base_alarm(selected_threshold),
                include_per_patient=True,
            )
            target_projection = metric_runtime._metric_projection(target_metrics)
            patient_distribution = metric_runtime._patient_distribution(target_metrics)
            target_decisions = np.asarray(
                target_confirmation_scores >= selected_threshold, dtype=np.uint8
            )
            baseline_decisions = np.asarray(
                candidate_decisions[TARGET_INNER_FOLD], dtype=np.uint8
            )
            if np.any((target_decisions == 1) & (baseline_decisions == 0)):
                raise RuntimeError("wave confirmation created a new ConvNeXt candidate")
            montage_metrics = _target_montage_metrics_v1(
                data=data[TARGET_INNER_FOLD],
                baseline_decisions=baseline_decisions,
                candidate_decisions=target_decisions,
            )
            tcp_le = next(
                row for row in montage_metrics if row["montage"] == "02_tcp_le"
            )
            stage_a_gate = evaluate_wave_stage_a_gate_v1(
                baseline_event_sensitivity=float(
                    target_baseline_projection["event_sensitivity"]
                ),
                candidate_event_sensitivity=float(target_projection["event_sensitivity"]),
                baseline_false_alarms_per_hour=float(
                    target_baseline_projection["false_alarms_per_hour"]
                ),
                candidate_false_alarms_per_hour=float(
                    target_projection["false_alarms_per_hour"]
                ),
                candidate_duty_cycle=float(target_projection["duty_cycle"]),
                baseline_tcp_le_negative_fpr=float(tcp_le["baseline_negative_fpr"]),
                candidate_tcp_le_negative_fpr=float(tcp_le["candidate_negative_fpr"]),
            )

            resource = _resource_gate_v1(monitor.finish())
            monitor_finished = True
            decision = (
                str(stage_a_gate["decision"])
                if resource["hard_passed"]
                else "controlled_reject_montage_wave_resource_gate"
            )
            negative = data[TARGET_INNER_FOLD].labels == 0
            window_attribution = {
                "negative_windows": int(np.count_nonzero(negative)),
                "baseline_positive_negative_windows": int(
                    np.count_nonzero(negative & (baseline_decisions == 1))
                ),
                "candidate_positive_negative_windows": int(
                    np.count_nonzero(negative & (target_decisions == 1))
                ),
                "new_positive_negative_windows": int(
                    np.count_nonzero(
                        negative
                        & (baseline_decisions == 0)
                        & (target_decisions == 1)
                    )
                ),
            }
            model_payload = {
                "schema_version": "convnext1d_montage_wave_confirmation_model_v1",
                "training_folds": list(SOURCE_INNER_FOLDS),
                "target_fold": TARGET_INNER_FOLD,
                "target_fold_used_for_fit": False,
                "feature_names": list(MONTAGE_WAVE_FEATURE_NAMES_V1),
                "linear_confirmer": asdict(final_outcome.model),
                "source_oof_calibrator": asdict(wave_calibrator),
                "threshold": selected_threshold,
                "confirmation_only": True,
                "candidate_can_create_new_alarms": False,
                "sample_config": asdict(sample_config),
                "sample_audit": dict(final_outcome.sample_audit),
                "promotable": False,
            }
            result = {
                "schema_version": "convnext1d_montage_wave_confirmation_result_v1",
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "partition_audit": partition_audit,
                "truth_audit": truth_audit,
                "event_counts_by_fold": {
                    str(fold): len(events_by_fold[fold]) for fold in range(4)
                },
                "convnext_candidate": {
                    "source_projection": source_baseline_projection,
                    "target_projection": target_baseline_projection,
                    "routes": candidate_route_audit,
                    "candidate_rows_by_fold": {
                        str(fold): int(np.count_nonzero(candidate_decisions[fold]))
                        for fold in range(4)
                    },
                    "transformer_probability_files_opened": False,
                },
                "waveform_features": {
                    "schema": list(MONTAGE_WAVE_FEATURE_NAMES_V1),
                    "fold_audit": {
                        str(fold): dict(caches[fold].audit) for fold in range(4)
                    },
                    "source_evidence": source_evidence,
                    "source_snapshot": source_snapshot,
                    "strict_causal_future_samples_read": 0,
                },
                "nested_source_models": nested_model_audit,
                "source_threshold": {
                    "selection": source_selection,
                    "metric_grid": source_metric_grid,
                    "minimum_event_sensitivity": source_sensitivity_floor,
                    "maximum_duty_cycle": MAXIMUM_SOURCE_DUTY_CYCLE,
                    "target_fold_used": False,
                    "calibrator": asdict(wave_calibrator),
                },
                "final_model": model_payload,
                "target": {
                    "rows": int(data[TARGET_INNER_FOLD].rows.size),
                    "candidate_rows": int(caches[TARGET_INNER_FOLD].rows.size),
                    "events": len(events_by_fold[TARGET_INNER_FOLD]),
                    "threshold": selected_threshold,
                    "metrics": target_metrics,
                    "projection": target_projection,
                    "patient_distribution": patient_distribution,
                    "scoring": target_scoring,
                    "confirmation_only": True,
                },
                "false_alarm_analysis": {
                    "window_attribution": window_attribution,
                    "montage": montage_metrics,
                    "stage_a_gate": stage_a_gate,
                },
                "parameter_count": {
                    "convnext1d": 30_433,
                    "waveform_confirmer_increment": int(final_outcome.model.parameter_count),
                    "total": 30_433 + int(final_outcome.model.parameter_count),
                },
                "resource": resource,
                "runtime": {
                    "candidate_route_seconds": candidate_seconds,
                    "feature_extraction_seconds": feature_seconds,
                    "nested_source_seconds": nested_seconds,
                    "final_fit_seconds": final_outcome.elapsed_seconds,
                    "target_inference_seconds": target_scoring["inference_seconds"],
                    "elapsed_seconds": time.perf_counter() - started,
                    "target_candidate_rows_per_second": target_scoring[
                        "candidate_rows_per_second"
                    ],
                },
                "provenance": {
                    "fold_artifacts_sha256": {
                        str(fold): dict(authenticated[fold].used_sha256)
                        for fold in range(4)
                    },
                    "timeline_schema_sha256": source_contract.TIMELINE_SCHEMA_SHA256,
                    "train_audit_sha256": train_audit_sha,
                    "train_events_sha256": FROZEN_TRAIN_EVENTS_SHA256,
                    "packed_manifest_sha256": PACKED_MANIFEST_SHA256,
                    "fallback_manifest_sha256": FALLBACK_MANIFEST_SHA256,
                    "runner_sha256": _sha256(Path(__file__)),
                    "wave_module_sha256": _sha256(
                        REPO_ROOT
                        / "Seizure_Detection"
                        / "optimized_pipeline"
                        / "convnext1d_montage_wave_confirmation_v1.py"
                    ),
                    "transformer_files_hashed_or_opened": [],
                },
                "stage_a_passed": bool(
                    stage_a_gate["passed"] and resource["hard_passed"]
                ),
                "formal_nested_oof_authorized": False,
                "same_fold_posthoc_diagnostic": True,
                "transformer_accessed": False,
                "transformer_probability_files_opened": False,
                "outer_held_accessed": False,
                "dev_eval_accessed": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "promotable": False,
                "decision": decision,
            }
            comparison = {
                "schema_version": "convnext1d_confirmation_unified_comparison_v1",
                "scope": result["scope"],
                "source_split": "train",
                "outer_fold": OUTER_FOLD,
                "inner_fold": TARGET_INNER_FOLD,
                "evaluation_partition": "balanced_oof_inner0_seen_diagnostic_nonpromotable",
                "model_family": "convnext1d_plus_montage_wave_linear_confirmation",
                "candidate_baseline": target_baseline_projection,
                "metrics": target_projection,
                "patient_distribution": patient_distribution,
                "stage_a_gate": stage_a_gate,
                "parameter_count": result["parameter_count"],
                "resource": resource,
                "transformer_accessed": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "promotable": False,
                "decision": decision,
            }

            _write_npy(
                staging / "row_indices.i64.npy",
                np.asarray(data[TARGET_INNER_FOLD].rows, dtype="<i8"),
            )
            _write_npy(
                staging / "convnext_candidate_decisions.u8.npy",
                baseline_decisions.astype("u1", copy=False),
            )
            _write_npy(
                staging / "wave_raw_candidate_probabilities.f32.npy",
                np.asarray(target_raw, dtype="<f4"),
            )
            _write_npy(
                staging / "wave_calibrated_candidate_probabilities.f32.npy",
                np.asarray(target_calibrated, dtype="<f4"),
            )
            _write_npy(
                staging / "confirmation_scores.f32.npy",
                np.asarray(target_confirmation_scores, dtype="<f4"),
            )
            _write_npy(
                staging / "confirmation_decisions.u8.npy",
                target_decisions.astype("u1", copy=False),
            )
            _write_json(staging / "wave_model.json", model_payload)
            _write_json(staging / "result.json", result)
            _write_json(staging / "comparison_result.json", comparison)
            artifacts = {
                path.name: _sha256(path)
                for path in sorted(staging.iterdir())
                if path.is_file()
            }
            manifest = {
                "schema_version": "convnext1d_montage_wave_confirmation_artifact_v1",
                "scope": result["scope"],
                "decision": decision,
                "stage_a_passed": result["stage_a_passed"],
                "formal_nested_oof_authorized": False,
                "promotable": False,
                "artifacts_sha256": artifacts,
                "result_sha256": artifacts["result.json"],
                "comparison_result_sha256": artifacts["comparison_result.json"],
                "wave_model_sha256": artifacts["wave_model.json"],
                "input_fold_manifest_sha256": EXPECTED_FOLD_MANIFEST_SHA256,
                "resource": resource,
            }
            _write_json(staging / "manifest.json", manifest)
        _close_wave_caches_v1(caches)
        caches.clear()
        staging.replace(output)
        _progress(
            "montage_wave_confirmation_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=result["decision"],
            stage_a_passed=result["stage_a_passed"],
            event_sensitivity=target_projection["event_sensitivity"],
            false_alarms_per_hour=target_projection["false_alarms_per_hour"],
            duty_cycle=target_projection["duty_cycle"],
        )
        return result
    except Exception as error:
        if source is not None:
            source.close()
        _close_wave_caches_v1(caches)
        caches.clear()
        if not monitor_finished and monitor._thread.is_alive():
            resource = _resource_gate_v1(monitor.finish())
            monitor_finished = True
        failed = _publish_failure_v1(
            staging,
            output,
            error=error,
            resource=resource,
            scope=str(_RUN_CONTRACT["scope"]),
        )
        _progress(
            "montage_wave_confirmation_failed",
            failure=str(failed),
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not monitor_finished:
            monitor.__exit__(None, None, None)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run-contract", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run_contract:
        print(json.dumps(build_dry_run_contract(), sort_keys=True))
        return 0
    if args.smoke:
        run_smoke_v1(args.output_dir, input_root=args.input_root)
    else:
        run_v1(args.output_dir, input_root=args.input_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
