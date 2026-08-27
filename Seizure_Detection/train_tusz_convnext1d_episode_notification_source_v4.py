"""Source-first nested OOF episode notification experiment for ConvNeXt.

Only TUSZ train inner folds 1/2/3 are opened before the source acceptance gate.
Fold 0 is authenticated and evaluated once only when that source gate and the
source resource gate both pass.  Transformer, XGBoost, and TCN probabilities
are never opened.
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
    train_tusz_convnext1d_montage_wave_confirmation_fold0_v1 as v1,
)
from Seizure_Detection import (  # noqa: E402
    run_tusz_convnext1d_end_to_end_single_fold as source_contract,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_notification_v4 import (  # noqa: E402
    EPISODE_NOTIFICATION_FEATURE_NAMES_V4,
    EpisodeNotificationGateV4,
    EpisodeNotificationSampleConfigV4,
    build_causal_episode_features_v4,
    build_episode_notification_sample_plan_v4,
    build_notification_relevance_labels_v4,
    build_refractory_notification_intervals_v4,
    causal_single_notification_pulses_v4,
    evaluate_episode_notification_gate_v4,
    fit_episode_notification_ranker_v4,
    select_source_notification_threshold_v4,
)
from Seizure_Detection.optimized_pipeline.convnext1d_oof_calibration_v1 import (  # noqa: E402
    apply_platt_scaler_v1,
    fit_platt_scaler_v1,
    load_selected_train_events_v1,
    validate_fold_sequence_boundaries_v1,
)
from Seizure_Detection.prepare_tusz_convnext1d_nested_store import (  # noqa: E402
    FROZEN_TRAIN_EVENTS_SHA256,
)


OUTER_FOLD = 2
SOURCE_FOLDS = (1, 2, 3)
TARGET_FOLD = 0
SEED = 43
THRESHOLD_QUANTILE_POINTS = 33
THRESHOLD_REFINEMENT_POINTS = 65
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024

DEFAULT_INPUT_ROOT = (
    REPO_ROOT / "output" / "convnext1d_transformer" / "balanced_oof_v1_seed43"
)
DEFAULT_V1_CACHE_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_montage_wave_confirmation"
    / "outer2_inner0_wave_confirmation_v1_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_episode_notification"
    / "source_nested_v4r3_seed43"
)

EXPECTED_FOLD_MANIFEST_SHA256 = {
    0: "96ce365820cc8d03701c32770d799d6cf6188fabc43085e06b1ad2f8a8c36dcf",
    1: "c8916613479fe531b8ec5a7bee74ca09254bc67a20913a4a8587db18b14522bb",
    2: "6e4e4858273b3b12765826b96bcb007cdd27f351fc3a117b65c0e2afb6fc76c5",
    3: "7e659e16829138255a7019cac04aae9aff8cadf5613f5e123f670973e8309b4d",
}
EXPECTED_FOLD_ROW_SHA256 = {
    0: "3ba8df33bdc5fb5d976ff8836b4ee780d239d187e41ce8594503ce36d720aeb9",
    1: "75c3c837e08880b2935f82432b5bb8eff7e19471fbd894787dcff1272147b6ff",
    2: "a4dd560bec5e8f118289f44f0a8e6b9cb20c8d8789d5d2636dc9416efe246abb",
    3: "8e92a9952cf44283cfe2c6617aad9d18d1cde8ae56120cf1d25c2cc9d56ef12e",
}
SOURCE_CACHE_SHA256 = {
    1: {
        "rows": "b57de86d88965d977af2e027212d66b4d81c2507aae347e2cdb77ae81a9338cb",
        "features": "5fe5784d96d0bb345da61a3d754b16f378ed8e1eaf5fa1ab9ade1104e16a02b3",
        "montage": "6eb836f578369b25e7e72304f4a320b715845ebf36e882bc140cfd396b1b1ac3",
    },
    2: {
        "rows": "3e9b9864b6344ef1e5c1f9763085e7f7cc250c4f07fc86573ca5bf08be90db8f",
        "features": "7045dc8b9c1d2a81af1e8f7b776a3794073fdce8be7ef3dbd19a61b72f73c8c6",
        "montage": "1b07337fae7c437f6879899bcf7dcac80e61e71b8fbfd6d129ab3371e023a812",
    },
    3: {
        "rows": "714637f3d804e22deabfe4740f21e5e49c88609a0c618d6b22701b22dfc63fb0",
        "features": "c3aef4220080ca194e50a9aa94f6b983dfe11ac8f2ad8c7c28952e254b52d176",
        "montage": "66722580f9eca818510eedca611b29483213816d0205fe82633408735792e718",
    },
}
TARGET_CACHE_SHA256 = {
    0: {
        "rows": "ca05c8051912b38d62d27cfa32b9459fe94f8a68b00ef25220df24910274b9b4",
        "features": "4acb47a822fe54ef7d74199518d9cace3e205b2f12cd0ac01603010313007ff1",
        "montage": "1c2ba5551968f96779d05fed3ac6f3ef2059621ba02609a4b6a255d062af2c35",
    }
}
EXPECTED_V1_RESULT_SHA256_NOT_OPENED_BEFORE_SOURCE_GATE = (
    "175f1d05bef7ba407edcf860ac9a862b553eec99e40c190c1b80c9282b521008"
)
SOURCE_CONVNEXT_BASELINE = {
    "event_sensitivity": 0.7219298245614035,
    "false_alarms_per_hour": 43.010408069768296,
    "duty_cycle": 0.08235136893575194,
}

_RUN_CONTRACT = {
    "schema_version": "convnext1d_episode_notification_run_contract_v4",
    "scope": "train_only_outer2_source_nested_episode_notification_v4",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "source_folds": list(SOURCE_FOLDS),
    "target_fold": TARGET_FOLD,
    "seed": SEED,
    "source_nested_routes": {
        "1": [2, 3],
        "2": [1, 3],
        "3": [1, 2],
    },
    "target_access_requires_source_gate": True,
    "threshold_quantile_points": THRESHOLD_QUANTILE_POINTS,
    "threshold_refinement_points": THRESHOLD_REFINEMENT_POINTS,
    "early_detection_tolerance_seconds": 30.0,
    "merge_gap_seconds": 0.0,
    "refractory_seconds": 30.0,
    "notification_seconds": 1.0,
    "one_notification_per_candidate_episode": True,
    "candidate_can_create_new_alarms": False,
    "threshold_frozen_from_source_nested_oof": True,
    "target_metrics_used_for_selection": False,
    "transformer_probability_files_opened": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "dev_eval_accessed": False,
    "outer_held_accessed": False,
    "formal_nested_oof_authorized": False,
    "promotable": False,
}


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def build_dry_run_contract() -> dict[str, object]:
    return json.loads(_canonical(_RUN_CONTRACT))


def build_episode_sample_config_v4() -> EpisodeNotificationSampleConfigV4:
    """Return the measured-feasible, resource-bounded source sampling plan."""

    return EpisodeNotificationSampleConfigV4(maximum_negative_rows=20_000)


def source_gate_allows_target_v4(selection: Mapping[str, object]) -> bool:
    return bool(
        selection.get("source_gate_passed") is True
        and selection.get("threshold_frozen_from_source_nested_oof") is True
        and selection.get("target_metrics_used_for_selection") is False
    )


@dataclass(frozen=True)
class _FoldAxisV4:
    fold: int
    rows: np.ndarray
    labels: np.ndarray
    patient_codes: np.ndarray
    record_codes: np.ndarray
    montage_codes: np.ndarray
    starts_seconds: np.ndarray
    used_sha256: Mapping[str, str]


@dataclass(frozen=True)
class _CandidateCacheV4:
    fold: int
    positions: np.ndarray
    rows: np.ndarray
    features: np.ndarray
    montage_codes: np.ndarray
    patient_codes: np.ndarray
    record_codes: np.ndarray
    starts_seconds: np.ndarray
    timeline_labels: np.ndarray
    relevance_labels: np.ndarray
    convnext_probabilities: np.ndarray
    episode_ids: np.ndarray
    episode_start_mask: np.ndarray
    feature_audit: Mapping[str, object]
    label_audit: Mapping[str, object]
    used_sha256: Mapping[str, str]


@dataclass(frozen=True)
class _FitOutcomeV4:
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


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (".tmp-" + uuid.uuid4().hex)
    payload = _canonical(value).encode("utf-8")
    with temporary.open("wb") as handle:
        handle.write(payload)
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


def _close_mmap(value: np.ndarray) -> None:
    mmap = getattr(value, "_mmap", None)
    if mmap is not None and not mmap.closed:
        mmap.close()


def _load_fold_axis_v4(
    *,
    fold: int,
    input_root: Path,
    store: object,
    montage_lookup: np.ndarray,
) -> _FoldAxisV4:
    manifest_path = input_root / f"inner{fold}" / "manifest.json"
    manifest = v1._load_json(
        manifest_path, EXPECTED_FOLD_MANIFEST_SHA256[fold]
    )
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version")
        != "convnext_transformer_balanced_oof_stage_artifact_v1"
        or manifest.get("scope") != "train_only_outer2_balanced_inner_oof_stage_v1"
        or manifest.get("source_split") != "train"
        or manifest.get("outer_fold") != OUTER_FOLD
        or manifest.get("inner_fold") != fold
        or manifest.get("promotable") is not False
    ):
        raise ValueError(f"fold {fold} input manifest contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    row_path = input_root / f"inner{fold}" / "row_indices.i64.npy"
    expected_row = EXPECTED_FOLD_ROW_SHA256[fold]
    if (
        not isinstance(artifacts, Mapping)
        or artifacts.get("row_indices.i64.npy") != expected_row
        or _sha256(row_path) != expected_row
    ):
        raise ValueError(f"fold {fold} row artifact fingerprint mismatch")
    rows_mmap = np.load(row_path, mmap_mode="r", allow_pickle=False)
    try:
        if (
            rows_mmap.ndim != 1
            or rows_mmap.size == 0
            or rows_mmap.dtype != np.dtype("<i8")
            or np.any(np.diff(rows_mmap) <= 0)
            or int(rows_mmap[-1]) >= int(store.rows)
        ):
            raise ValueError(f"fold {fold} row axis is invalid")
        sequence = validate_fold_sequence_boundaries_v1(
            rows_mmap, timeline_record_codes=store.record_codes
        )
        if not sequence.get("complete_records"):
            raise ValueError(f"fold {fold} does not contain complete records")
        rows = np.asarray(rows_mmap, dtype=np.int64).copy()
    finally:
        _close_mmap(rows_mmap)
    outer = np.asarray(store.outer_folds[rows], dtype=np.int8)
    if np.any(outer == OUTER_FOLD):
        raise ValueError(f"fold {fold} contains outer-held rows")
    record_codes = np.asarray(store.record_codes[rows], dtype=np.int64)
    return _FoldAxisV4(
        fold=fold,
        rows=rows,
        labels=np.asarray(store.labels[rows], dtype=np.int8),
        patient_codes=np.asarray(store.patient_codes[rows], dtype=np.int64),
        record_codes=record_codes,
        montage_codes=montage_lookup[record_codes].astype(np.uint8, copy=False),
        starts_seconds=np.asarray(store.starts[rows], dtype=np.float64),
        used_sha256={
            "manifest.json": EXPECTED_FOLD_MANIFEST_SHA256[fold],
            "row_indices.i64.npy": expected_row,
        },
    )


def _load_events_for_axes_v4(
    store: object, axes: Mapping[int, _FoldAxisV4]
) -> tuple[list[object], dict[int, list[object]], Mapping[str, object]]:
    selected_codes = set().union(
        *(
            {int(value) for value in np.unique(axis.record_codes)}
            for axis in axes.values()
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
    events, audit = load_selected_train_events_v1(
        source_contract.DEFAULT_TRAIN_EVENTS,
        expected_sha256=FROZEN_TRAIN_EVENTS_SHA256,
        selected_records=selected_records,
        known_record_patients=known_record_patients,
    )
    by_fold = {
        fold: v1.metric_runtime._events_for_records(
            events,
            {int(value) for value in np.unique(axis.record_codes)},
        )
        for fold, axis in axes.items()
    }
    if not events or any(not by_fold[fold] for fold in axes):
        raise ValueError("selected event truth coverage is incomplete")
    return events, by_fold, audit


def _event_arrays(events: Sequence[object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray([int(event.record_id) for event in events], dtype=np.int64),
        np.asarray([float(event.start_seconds) for event in events], dtype=np.float64),
        np.asarray([float(event.end_seconds) for event in events], dtype=np.float64),
    )


def _load_candidate_cache_v4(
    *,
    fold: int,
    cache_root: Path,
    axis: _FoldAxisV4,
    events: Sequence[object],
    expected: Mapping[str, str],
) -> _CandidateCacheV4:
    paths = {
        "rows": cache_root / f"fold{fold}_candidate_rows.i64.npy",
        "features": cache_root / f"fold{fold}_candidate_features.f32.npy",
        "montage": cache_root / f"fold{fold}_candidate_montage.u8.npy",
    }
    for name, path in paths.items():
        if _sha256(path) != expected[name]:
            raise ValueError(f"fold {fold} cached {name} fingerprint mismatch")
    opened = {
        name: np.load(path, mmap_mode="r", allow_pickle=False)
        for name, path in paths.items()
    }
    try:
        rows = np.asarray(opened["rows"], dtype=np.int64).copy()
        base = np.asarray(opened["features"], dtype=np.float32)
        montage = np.asarray(opened["montage"], dtype=np.uint8).copy()
        positions = np.searchsorted(axis.rows, rows).astype(np.int64)
        if (
            opened["rows"].dtype != np.dtype("<i8")
            or rows.ndim != 1
            or rows.size == 0
            or np.any(np.diff(rows) <= 0)
            or np.any(positions >= axis.rows.size)
            or not np.array_equal(axis.rows[positions], rows)
            or opened["features"].dtype != np.dtype("<f4")
            or base.shape != (rows.size, 49)
            or opened["montage"].dtype != np.dtype("u1")
            or montage.shape != rows.shape
            or not np.array_equal(montage, axis.montage_codes[positions])
            or not np.isfinite(base).all()
        ):
            raise ValueError(f"fold {fold} candidate cache contract mismatch")
        logit = base[:, -1].astype(np.float64)
        probabilities = (
            1.0 / (1.0 + np.exp(-np.clip(logit, -80.0, 80.0)))
        ).astype(np.float32)
        records = axis.record_codes[positions]
        feature_batch = build_causal_episode_features_v4(
            row_indices=rows,
            record_codes=records,
            base_features=base,
            convnext_probabilities=probabilities,
        )
    finally:
        for value in opened.values():
            _close_mmap(value)
    event_records, event_starts, event_ends = _event_arrays(events)
    label_batch = build_notification_relevance_labels_v4(
        candidate_starts_seconds=axis.starts_seconds[positions],
        record_codes=records,
        event_record_codes=event_records,
        event_starts_seconds=event_starts,
        event_ends_seconds=event_ends,
        early_tolerance_seconds=30.0,
    )
    return _CandidateCacheV4(
        fold=fold,
        positions=positions,
        rows=rows,
        features=feature_batch.features,
        montage_codes=montage,
        patient_codes=axis.patient_codes[positions],
        record_codes=records,
        starts_seconds=axis.starts_seconds[positions],
        timeline_labels=axis.labels[positions],
        relevance_labels=label_batch.labels,
        convnext_probabilities=probabilities,
        episode_ids=feature_batch.episode_ids,
        episode_start_mask=feature_batch.episode_start_mask,
        feature_audit=feature_batch.audit,
        label_audit=label_batch.audit,
        used_sha256=dict(expected),
    )


def _validate_patient_isolation_v4(axes: Mapping[int, _FoldAxisV4]) -> dict[str, object]:
    patients = {
        fold: {int(value) for value in np.unique(axis.patient_codes)}
        for fold, axis in axes.items()
    }
    overlap = {
        f"{left}-{right}": len(patients[left] & patients[right])
        for left in sorted(patients)
        for right in sorted(patients)
        if left < right
    }
    if any(overlap.values()):
        raise ValueError("one patient appears in multiple episode folds")
    return {
        "schema_version": "convnext1d_episode_notification_partition_audit_v4",
        "patients_by_fold": {
            str(fold): len(values) for fold, values in patients.items()
        },
        "pairwise_patient_overlap": overlap,
        "outer_held_rows": 0,
    }


def _combined(
    folds: Sequence[int],
    axes: Mapping[int, _FoldAxisV4],
    values: Mapping[int, np.ndarray],
    *,
    dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.concatenate([axes[fold].rows for fold in folds])
    combined = np.concatenate([np.asarray(values[fold], dtype=dtype) for fold in folds])
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    combined = combined[order]
    if np.any(np.diff(rows) <= 0):
        raise RuntimeError("pooled fold axes overlap")
    return rows, combined


def _combined_candidate(
    folds: Sequence[int],
    caches: Mapping[int, _CandidateCacheV4],
    values: Mapping[int, np.ndarray],
    *,
    dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.concatenate([caches[fold].rows for fold in folds])
    combined = np.concatenate([np.asarray(values[fold], dtype=dtype) for fold in folds])
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    combined = combined[order]
    if np.any(np.diff(rows) <= 0):
        raise RuntimeError("pooled candidate axes overlap")
    return rows, combined


def _fit_model_v4(
    folds: Sequence[int], caches: Mapping[int, _CandidateCacheV4]
) -> _FitOutcomeV4:
    started = time.perf_counter()
    ordered = tuple(int(fold) for fold in folds)
    rows = np.concatenate([caches[fold].rows for fold in ordered])
    labels = np.concatenate([caches[fold].relevance_labels for fold in ordered])
    patients = np.concatenate([caches[fold].patient_codes for fold in ordered])
    records = np.concatenate([caches[fold].record_codes for fold in ordered])
    montage = np.concatenate([caches[fold].montage_codes for fold in ordered])
    probabilities = np.concatenate(
        [caches[fold].convnext_probabilities for fold in ordered]
    )
    fold_tags = np.concatenate(
        [np.full(caches[fold].rows.size, fold, dtype=np.int8) for fold in ordered]
    )
    local_indices = np.concatenate(
        [np.arange(caches[fold].rows.size, dtype=np.int64) for fold in ordered]
    )
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    labels = labels[order]
    patients = patients[order]
    records = records[order]
    montage = montage[order]
    probabilities = probabilities[order]
    fold_tags = fold_tags[order]
    local_indices = local_indices[order]
    if np.any(np.diff(rows) <= 0):
        raise RuntimeError("episode training rows overlap")
    episode_start = np.r_[
        True,
        (records[1:] != records[:-1]) | (np.diff(rows) != 1),
    ]
    episode_ids = np.cumsum(episode_start, dtype=np.int64) - 1
    plan = build_episode_notification_sample_plan_v4(
        row_indices=rows,
        labels=labels,
        patient_codes=patients,
        record_codes=records,
        episode_ids=episode_ids,
        convnext_probabilities=probabilities,
        montage_codes=montage,
        allowed_patient_codes={int(value) for value in np.unique(patients)},
        config=build_episode_sample_config_v4(),
    )
    selected = plan.selected_indices
    selected_features = np.empty(
        (selected.size, len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4)),
        dtype=np.float32,
    )
    selected_tags = fold_tags[selected]
    selected_local = local_indices[selected]
    for fold in ordered:
        mask = selected_tags == fold
        selected_features[mask] = caches[fold].features[selected_local[mask]]
    model = fit_episode_notification_ranker_v4(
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
        "strict_patient_isolation": True,
    }
    del (
        rows,
        labels,
        patients,
        records,
        montage,
        probabilities,
        fold_tags,
        local_indices,
        selected_features,
        plan,
    )
    gc.collect()
    return _FitOutcomeV4(
        model=model,
        sample_audit=audit,
        elapsed_seconds=time.perf_counter() - started,
    )


def _durations_for_axes_v4(
    store: object, axes: Mapping[int, _FoldAxisV4]
) -> dict[str, float]:
    selected = set().union(
        *(
            {int(value) for value in np.unique(axis.record_codes)}
            for axis in axes.values()
        )
    )
    return {
        str(int(record["record_code"])): float(record["duration_seconds"])
        for record in store.records
        if int(record["record_code"]) in selected
    }


def _full_decision(cache: _CandidateCacheV4, axis: _FoldAxisV4, pulses: np.ndarray) -> np.ndarray:
    result = np.zeros(axis.rows.size, dtype=np.uint8)
    if pulses.shape != cache.rows.shape or not np.isin(pulses, [0, 1]).all():
        raise ValueError("candidate pulse vector is invalid")
    result[cache.positions] = pulses
    return result


def _sparse_metrics_v4(
    *,
    folds: Sequence[int],
    caches: Mapping[int, _CandidateCacheV4],
    pulses: Mapping[int, np.ndarray],
    events: Sequence[object],
    durations: Mapping[str, float],
) -> object:
    intervals = sorted(
        interval
        for fold in folds
        for interval in build_refractory_notification_intervals_v4(
            notification_pulses=pulses[fold],
            record_codes=caches[fold].record_codes,
            starts_seconds=caches[fold].starts_seconds,
            record_durations_seconds=durations,
            refractory_seconds=30.0,
            window_seconds=1.0,
        )
    )
    return v1.metric_runtime.event_metrics(events, intervals, durations, 30.0)


def _finite_event(metrics: object) -> dict[str, object]:
    result = metrics.to_dict()
    latency = result.get("median_detection_latency_seconds")
    if latency is not None and not np.isfinite(float(latency)):
        result["median_detection_latency_seconds"] = None
    return result


def _tcp_le_negative_fpr_v4(
    *,
    folds: Sequence[int],
    axes: Mapping[int, _FoldAxisV4],
    caches: Mapping[int, _CandidateCacheV4],
    pulses: Mapping[int, np.ndarray],
) -> float:
    denominator = sum(
        int(
            np.count_nonzero(
                (axes[fold].labels == 0) & (axes[fold].montage_codes == 1)
            )
        )
        for fold in folds
    )
    numerator = sum(
        int(
            np.count_nonzero(
                (np.asarray(pulses[fold]) == 1)
                & (caches[fold].timeline_labels == 0)
                & (caches[fold].montage_codes == 1)
            )
        )
        for fold in folds
    )
    if denominator <= 0:
        raise ValueError("TCP-LE negative source denominator is empty")
    return float(numerator / denominator)


def _baseline_tcp_le_negative_fpr_v4(
    *,
    folds: Sequence[int],
    axes: Mapping[int, _FoldAxisV4],
    caches: Mapping[int, _CandidateCacheV4],
) -> float:
    ones = {
        fold: np.ones(caches[fold].rows.size, dtype=np.uint8) for fold in folds
    }
    return _tcp_le_negative_fpr_v4(
        folds=folds,
        axes=axes,
        caches=caches,
        pulses=ones,
    )


def _metric_projection(metrics: Mapping[str, object]) -> dict[str, object]:
    projection = v1.metric_runtime._metric_projection(metrics)
    return projection


def _resource_gate(resource: Mapping[str, object]) -> dict[str, object]:
    delta = int(resource["sampled_peak_rss_delta_bytes"])
    return {
        **dict(resource),
        "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
        "preferred_passed": bool(delta <= PREFERRED_RSS_DELTA_BYTES),
        "hard_passed": bool(delta < HARD_RSS_DELTA_BYTES),
    }


def _source_probability_grid_v4(probabilities: np.ndarray) -> tuple[float, ...]:
    scores = np.asarray(probabilities)
    if (
        scores.ndim != 1
        or scores.size == 0
        or not np.isfinite(scores).all()
        or np.any((scores < 0.0) | (scores > 1.0))
    ):
        raise ValueError("source episode probability grid input is invalid")
    quantiles = np.linspace(
        0.02, 0.999, THRESHOLD_QUANTILE_POINTS, dtype=np.float64
    )
    values = np.quantile(scores.astype(np.float64), quantiles, method="linear")
    lower = max(
        1e-12,
        float(np.nextafter(float(np.min(scores)), -math.inf)),
    )
    upper = min(
        1.0 - 1e-12,
        float(np.nextafter(float(np.max(scores)), math.inf)),
    )
    return tuple(
        sorted(
            {
                lower,
                upper,
                *(float(value) for value in values),
            }
        )
    )


def source_refinement_thresholds_v4(
    probabilities: np.ndarray,
    metric_rows: Sequence[Mapping[str, float]],
    *,
    sensitivity_floor: float,
    maximum_false_alarms_per_hour: float,
    points: int = THRESHOLD_REFINEMENT_POINTS,
) -> tuple[float, ...]:
    """Refine only the source bracket separating sensitivity and FA gates."""

    scores = np.asarray(probabilities)
    if (
        scores.ndim != 1
        or scores.size == 0
        or not np.isfinite(scores).all()
        or np.any((scores < 0.0) | (scores > 1.0))
        or not metric_rows
        or not math.isfinite(sensitivity_floor)
        or not 0.0 <= sensitivity_floor <= 1.0
        or not math.isfinite(maximum_false_alarms_per_hour)
        or maximum_false_alarms_per_hour < 0.0
        or isinstance(points, bool)
        or not isinstance(points, int)
        or points <= 0
    ):
        raise ValueError("source threshold refinement contract is invalid")
    normalized = [
        {
            "threshold": float(row["threshold"]),
            "event_sensitivity": float(row["event_sensitivity"]),
            "false_alarms_per_hour": float(row["false_alarms_per_hour"]),
        }
        for row in metric_rows
    ]
    if not all(
        all(math.isfinite(value) for value in row.values()) for row in normalized
    ):
        raise ValueError("source threshold refinement metrics are nonfinite")
    sensitivity_side = [
        row["threshold"]
        for row in normalized
        if row["event_sensitivity"] >= sensitivity_floor - 1e-12
    ]
    false_alarm_side = [
        row["threshold"]
        for row in normalized
        if row["false_alarms_per_hour"]
        <= maximum_false_alarms_per_hour + 1e-12
    ]
    if not sensitivity_side or not false_alarm_side:
        return ()
    lower = max(sensitivity_side)
    upper = min(false_alarm_side)
    if not lower < upper:
        return ()
    local = scores[(scores > lower) & (scores < upper)].astype(np.float64)
    if local.size == 0:
        return (float((lower + upper) * 0.5),)
    quantiles = np.linspace(0.0, 1.0, points + 2, dtype=np.float64)[1:-1]
    values = np.quantile(local, quantiles, method="linear")
    existing = {float(row["threshold"]) for row in normalized}
    return tuple(
        sorted(
            {
                float(value)
                for value in values
                if lower < float(value) < upper and float(value) not in existing
            }
        )
    )


def _model_mapping(outcome: _FitOutcomeV4) -> dict[str, object]:
    return {
        "model": asdict(outcome.model),
        "sample_audit": dict(outcome.sample_audit),
        "elapsed_seconds": float(outcome.elapsed_seconds),
    }


def _montage_metrics_v4(
    *,
    folds: Sequence[int],
    axes: Mapping[int, _FoldAxisV4],
    baseline: Mapping[int, np.ndarray],
    candidate: Mapping[int, np.ndarray],
) -> list[dict[str, object]]:
    names = {0: "01_tcp_ar", 1: "02_tcp_le", 2: "03_tcp_ar_a"}
    result: list[dict[str, object]] = []
    for code in range(3):
        negative = sum(
            int(
                np.count_nonzero(
                    (axes[fold].labels == 0) & (axes[fold].montage_codes == code)
                )
            )
            for fold in folds
        )
        baseline_count = sum(
            int(
                np.count_nonzero(
                    (axes[fold].labels == 0)
                    & (axes[fold].montage_codes == code)
                    & (np.asarray(baseline[fold]) == 1)
                )
            )
            for fold in folds
        )
        candidate_count = sum(
            int(
                np.count_nonzero(
                    (axes[fold].labels == 0)
                    & (axes[fold].montage_codes == code)
                    & (np.asarray(candidate[fold]) == 1)
                )
            )
            for fold in folds
        )
        if negative <= 0 or baseline_count <= 0:
            raise ValueError(f"montage {names[code]} reference is empty")
        result.append(
            {
                "montage": names[code],
                "negative_windows": negative,
                "baseline_positive_negative_windows": baseline_count,
                "candidate_positive_negative_windows": candidate_count,
                "baseline_negative_fpr": baseline_count / negative,
                "candidate_negative_fpr": candidate_count / negative,
                "relative_fpr_reduction": 1.0 - candidate_count / baseline_count,
            }
        )
    return result


def _failure_publish(
    staging: Path,
    output: Path,
    *,
    error: BaseException,
    source_resource: Mapping[str, object] | None,
) -> Path:
    failure = {
        "schema_version": "convnext1d_episode_notification_failure_v4",
        "error_type": type(error).__name__,
        "error": str(error),
        "source_resource": source_resource,
        **{
            key: _RUN_CONTRACT[key]
            for key in (
                "source_split",
                "transformer_probability_files_opened",
                "xgboost_accessed",
                "tcn_accessed",
                "dev_eval_accessed",
                "outer_held_accessed",
                "promotable",
            )
        },
    }
    if staging.exists():
        _write_json(staging / "failure.json", failure)
        failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
        staging.replace(failed)
        return failed
    return output


def _oracle_episode_pulses(cache: _CandidateCacheV4) -> np.ndarray:
    output = np.zeros(cache.rows.size, dtype=np.uint8)
    episode_starts = np.r_[
        0,
        np.flatnonzero(cache.episode_ids[1:] != cache.episode_ids[:-1]) + 1,
    ]
    episode_stops = np.r_[episode_starts[1:], cache.rows.size]
    for start_raw, stop_raw in zip(episode_starts, episode_stops):
        start = int(start_raw)
        stop = int(stop_raw)
        relevant = np.flatnonzero(cache.relevance_labels[start:stop] == 1)
        if relevant.size:
            output[start + int(relevant[0])] = 1
    return output


def _full_metrics_v4(
    *,
    store: object,
    folds: Sequence[int],
    axes: Mapping[int, _FoldAxisV4],
    decisions: Mapping[int, np.ndarray],
    events: Sequence[object],
    include_per_patient: bool,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    rows, pooled = _combined(
        folds, axes, decisions, dtype=np.dtype("u1")
    )
    metrics = v1.metric_runtime._evaluate_operating_point(
        store,
        rows,
        pooled,
        true_events=events,
        alarm_config=v1.metric_runtime._base_alarm(0.5),
        include_per_patient=include_per_patient,
    )
    return metrics, rows, pooled


def _reference_matches(projection: Mapping[str, object]) -> bool:
    return all(
        math.isclose(
            float(projection[key]), float(expected), rel_tol=0.0, abs_tol=1e-10
        )
        for key, expected in SOURCE_CONVNEXT_BASELINE.items()
    )


def run_v4(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
    cache_root: Path = DEFAULT_V1_CACHE_ROOT,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    input_root = Path(input_root).resolve()
    cache_root = Path(cache_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite episode notification output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    source_monitor = source_contract._PeakRSSMonitor()
    source_monitor.__enter__()
    source_monitor_finished = False
    source_resource: Mapping[str, object] | None = None
    target_resource: Mapping[str, object] | None = None
    target_accessed = False
    try:
        code_sha256 = {
            "runner": _sha256(Path(__file__).resolve()),
            "core_module": _sha256(
                REPO_ROOT
                / "Seizure_Detection"
                / "optimized_pipeline"
                / "convnext1d_episode_notification_v4.py"
            ),
            "core_tests": _sha256(
                REPO_ROOT / "tests" / "test_tusz_convnext1d_episode_notification_v4.py"
            ),
            "runner_tests": _sha256(
                REPO_ROOT
                / "tests"
                / "test_train_tusz_convnext1d_episode_notification_source_v4.py"
            ),
        }
        _progress("episode_notification_source_authentication_started")
        with load_train_timeline_store(
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        ) as store:
            montage_by_record, train_audit_sha = v1._load_montage_codes_by_record_v1(store)
            montage_lookup = np.empty(len(store.records), dtype=np.uint8)
            for code, montage in montage_by_record.items():
                montage_lookup[int(code)] = np.uint8(montage)
            axes: dict[int, _FoldAxisV4] = {
                fold: _load_fold_axis_v4(
                    fold=fold,
                    input_root=input_root,
                    store=store,
                    montage_lookup=montage_lookup,
                )
                for fold in SOURCE_FOLDS
            }
            partition_audit = _validate_patient_isolation_v4(axes)
            source_events, events_by_fold, source_truth_audit = _load_events_for_axes_v4(
                store, axes
            )
            caches: dict[int, _CandidateCacheV4] = {
                fold: _load_candidate_cache_v4(
                    fold=fold,
                    cache_root=cache_root,
                    axis=axes[fold],
                    events=events_by_fold[fold],
                    expected=SOURCE_CACHE_SHA256[fold],
                )
                for fold in SOURCE_FOLDS
            }
            _progress(
                "episode_notification_source_authentication_complete",
                full_rows={str(fold): int(axes[fold].rows.size) for fold in SOURCE_FOLDS},
                candidate_rows={
                    str(fold): int(caches[fold].rows.size) for fold in SOURCE_FOLDS
                },
                episodes={
                    str(fold): int(caches[fold].feature_audit["episodes"])
                    for fold in SOURCE_FOLDS
                },
                events=len(source_events),
            )

            baseline_candidate_pulses = {
                fold: np.ones(caches[fold].rows.size, dtype=np.uint8)
                for fold in SOURCE_FOLDS
            }
            baseline_full = {
                fold: _full_decision(
                    caches[fold], axes[fold], baseline_candidate_pulses[fold]
                )
                for fold in SOURCE_FOLDS
            }
            baseline_metrics, source_full_rows, _baseline_pooled = _full_metrics_v4(
                store=store,
                folds=SOURCE_FOLDS,
                axes=axes,
                decisions=baseline_full,
                events=source_events,
                include_per_patient=False,
            )
            baseline_projection = _metric_projection(baseline_metrics)
            if not _reference_matches(baseline_projection):
                raise RuntimeError(
                    "source ConvNeXt baseline no longer matches the frozen nested OOF reference"
                )
            baseline_tcp_le_fpr = _baseline_tcp_le_negative_fpr_v4(
                folds=SOURCE_FOLDS,
                axes=axes,
                caches=caches,
            )

            raw_scores: dict[int, np.ndarray] = {}
            nested_models: dict[str, object] = {}
            _progress("episode_notification_source_nested_fit_started")
            for validation_fold in SOURCE_FOLDS:
                training_folds = tuple(
                    fold for fold in SOURCE_FOLDS if fold != validation_fold
                )
                outcome = _fit_model_v4(training_folds, caches)
                score_started = time.perf_counter()
                raw_scores[validation_fold] = outcome.model.predict_proba(
                    caches[validation_fold].features,
                    caches[validation_fold].montage_codes,
                )
                nested_models[str(validation_fold)] = {
                    **_model_mapping(outcome),
                    "application_fold": validation_fold,
                    "application_fold_used_for_fit": False,
                    "application_fold_used_for_threshold": False,
                    "scoring_seconds": time.perf_counter() - score_started,
                    "scoring_rows": int(caches[validation_fold].rows.size),
                }
                _progress(
                    "episode_notification_nested_fold_complete",
                    validation_fold=validation_fold,
                    training_folds=list(training_folds),
                    training_rows=outcome.model.training_rows,
                    scoring_rows=int(caches[validation_fold].rows.size),
                )
                del outcome
                gc.collect()
            calibrator = fit_platt_scaler_v1(
                tuple(raw_scores[fold] for fold in SOURCE_FOLDS),
                tuple(caches[fold].relevance_labels for fold in SOURCE_FOLDS),
            )
            scores = {
                fold: apply_platt_scaler_v1(raw_scores[fold], calibrator)
                for fold in SOURCE_FOLDS
            }
            source_candidate_rows, source_oof_scores = _combined_candidate(
                SOURCE_FOLDS,
                caches,
                scores,
                dtype=np.dtype("<f4"),
            )
            thresholds = _source_probability_grid_v4(source_oof_scores)
            durations = _durations_for_axes_v4(store, axes)
            threshold_grid: list[dict[str, float]] = []
            _progress(
                "episode_notification_source_threshold_grid_started",
                thresholds=len(thresholds),
            )

            def evaluate_threshold(threshold: float) -> dict[str, float]:
                threshold_pulses = {
                    fold: causal_single_notification_pulses_v4(
                        scores=scores[fold],
                        row_indices=caches[fold].rows,
                        record_codes=caches[fold].record_codes,
                        threshold=float(threshold),
                    )
                    for fold in SOURCE_FOLDS
                }
                event = _sparse_metrics_v4(
                    folds=SOURCE_FOLDS,
                    caches=caches,
                    pulses=threshold_pulses,
                    events=source_events,
                    durations=durations,
                )
                return {
                    "threshold": float(threshold),
                    "event_sensitivity": float(event.event_sensitivity),
                    "false_alarms_per_hour": float(event.false_alarms_per_hour),
                    "duty_cycle": float(event.alarm_duty_cycle),
                    "tcp_le_negative_fpr": _tcp_le_negative_fpr_v4(
                        folds=SOURCE_FOLDS,
                        axes=axes,
                        caches=caches,
                        pulses=threshold_pulses,
                    ),
                }

            threshold_grid.extend(
                evaluate_threshold(float(threshold)) for threshold in thresholds
            )
            refinement_thresholds = source_refinement_thresholds_v4(
                source_oof_scores,
                threshold_grid,
                sensitivity_floor=float(baseline_projection["event_sensitivity"])
                - EpisodeNotificationGateV4().maximum_sensitivity_drop,
                maximum_false_alarms_per_hour=float(
                    baseline_projection["false_alarms_per_hour"]
                )
                * (1.0 - EpisodeNotificationGateV4().minimum_false_alarm_reduction),
            )
            if refinement_thresholds:
                _progress(
                    "episode_notification_source_threshold_refinement_started",
                    thresholds=len(refinement_thresholds),
                    lower=min(refinement_thresholds),
                    upper=max(refinement_thresholds),
                )
                threshold_grid.extend(
                    evaluate_threshold(float(threshold))
                    for threshold in refinement_thresholds
                )
            threshold_grid.sort(key=lambda row: float(row["threshold"]))
            selection = select_source_notification_threshold_v4(
                threshold_grid,
                baseline_event_sensitivity=float(
                    baseline_projection["event_sensitivity"]
                ),
                baseline_false_alarms_per_hour=float(
                    baseline_projection["false_alarms_per_hour"]
                ),
                baseline_tcp_le_negative_fpr=baseline_tcp_le_fpr,
                gate=EpisodeNotificationGateV4(),
            )
            selected_threshold = float(selection["threshold"])
            selected_pulses = {
                fold: causal_single_notification_pulses_v4(
                    scores=scores[fold],
                    row_indices=caches[fold].rows,
                    record_codes=caches[fold].record_codes,
                    threshold=selected_threshold,
                )
                for fold in SOURCE_FOLDS
            }
            selected_full = {
                fold: _full_decision(caches[fold], axes[fold], selected_pulses[fold])
                for fold in SOURCE_FOLDS
            }
            source_metrics, source_full_rows_check, source_full_decisions = _full_metrics_v4(
                store=store,
                folds=SOURCE_FOLDS,
                axes=axes,
                decisions=selected_full,
                events=source_events,
                include_per_patient=True,
            )
            if not np.array_equal(source_full_rows, source_full_rows_check):
                raise RuntimeError("source full metric axis drifted")
            source_projection = _metric_projection(source_metrics)
            source_patient_distribution = v1.metric_runtime._patient_distribution(
                source_metrics
            )
            source_montage = _montage_metrics_v4(
                folds=SOURCE_FOLDS,
                axes=axes,
                baseline=baseline_full,
                candidate=selected_full,
            )
            tcp_row = next(
                row for row in source_montage if row["montage"] == "02_tcp_le"
            )
            source_gate = evaluate_episode_notification_gate_v4(
                baseline_event_sensitivity=float(
                    baseline_projection["event_sensitivity"]
                ),
                candidate_event_sensitivity=float(
                    source_projection["event_sensitivity"]
                ),
                baseline_false_alarms_per_hour=float(
                    baseline_projection["false_alarms_per_hour"]
                ),
                candidate_false_alarms_per_hour=float(
                    source_projection["false_alarms_per_hour"]
                ),
                candidate_duty_cycle=float(source_projection["duty_cycle"]),
                baseline_tcp_le_negative_fpr=float(
                    tcp_row["baseline_negative_fpr"]
                ),
                candidate_tcp_le_negative_fpr=float(
                    tcp_row["candidate_negative_fpr"]
                ),
            )
            if bool(source_gate["passed"]) != bool(selection["source_gate_passed"]):
                raise RuntimeError("sparse and complete-axis source gates disagree")

            oracle_pulses = {
                fold: _oracle_episode_pulses(caches[fold]) for fold in SOURCE_FOLDS
            }
            first_pulses = {
                fold: caches[fold].episode_start_mask for fold in SOURCE_FOLDS
            }
            oracle_event = _sparse_metrics_v4(
                folds=SOURCE_FOLDS,
                caches=caches,
                pulses=oracle_pulses,
                events=source_events,
                durations=durations,
            )
            first_event = _sparse_metrics_v4(
                folds=SOURCE_FOLDS,
                caches=caches,
                pulses=first_pulses,
                events=source_events,
                durations=durations,
            )

            source_resource = _resource_gate(source_monitor.finish())
            source_monitor_finished = True
            _progress(
                "episode_notification_source_gate_complete",
                passed=bool(source_gate["passed"]),
                threshold=selected_threshold,
                sensitivity=float(source_projection["event_sensitivity"]),
                false_alarms_per_hour=float(
                    source_projection["false_alarms_per_hour"]
                ),
                duty_cycle=float(source_projection["duty_cycle"]),
                resource_hard_passed=bool(source_resource["hard_passed"]),
            )

            target_payload: dict[str, object] | None = None
            target_arrays: dict[str, np.ndarray] = {}
            target_gate: Mapping[str, object] | None = None
            target_allowed = bool(
                source_gate_allows_target_v4(selection)
                and source_gate["passed"]
                and source_resource["hard_passed"]
            )
            if target_allowed:
                target_accessed = True
                target_monitor = source_contract._PeakRSSMonitor()
                target_monitor.__enter__()
                target_monitor_finished = False
                try:
                    _progress("episode_notification_target_fold0_authentication_started")
                    target_axis = _load_fold_axis_v4(
                        fold=TARGET_FOLD,
                        input_root=input_root,
                        store=store,
                        montage_lookup=montage_lookup,
                    )
                    axes[TARGET_FOLD] = target_axis
                    all_partition_audit = _validate_patient_isolation_v4(axes)
                    _target_events, target_events_by_fold, target_truth_audit = (
                        _load_events_for_axes_v4(
                            store, {TARGET_FOLD: target_axis}
                        )
                    )
                    target_cache = _load_candidate_cache_v4(
                        fold=TARGET_FOLD,
                        cache_root=cache_root,
                        axis=target_axis,
                        events=target_events_by_fold[TARGET_FOLD],
                        expected=TARGET_CACHE_SHA256[TARGET_FOLD],
                    )
                    caches[TARGET_FOLD] = target_cache
                    final_outcome = _fit_model_v4(SOURCE_FOLDS, caches)
                    target_raw_score = final_outcome.model.predict_proba(
                        target_cache.features, target_cache.montage_codes
                    )
                    target_score = apply_platt_scaler_v1(
                        target_raw_score, calibrator
                    )
                    target_pulse = causal_single_notification_pulses_v4(
                        scores=target_score,
                        row_indices=target_cache.rows,
                        record_codes=target_cache.record_codes,
                        threshold=selected_threshold,
                    )
                    target_baseline_full = {
                        TARGET_FOLD: _full_decision(
                            target_cache,
                            target_axis,
                            np.ones(target_cache.rows.size, dtype=np.uint8),
                        )
                    }
                    target_candidate_full = {
                        TARGET_FOLD: _full_decision(
                            target_cache, target_axis, target_pulse
                        )
                    }
                    target_baseline_metrics, target_rows, target_baseline_decision = (
                        _full_metrics_v4(
                            store=store,
                            folds=(TARGET_FOLD,),
                            axes=axes,
                            decisions=target_baseline_full,
                            events=target_events_by_fold[TARGET_FOLD],
                            include_per_patient=False,
                        )
                    )
                    target_metrics, target_rows_check, target_decision = _full_metrics_v4(
                        store=store,
                        folds=(TARGET_FOLD,),
                        axes=axes,
                        decisions=target_candidate_full,
                        events=target_events_by_fold[TARGET_FOLD],
                        include_per_patient=True,
                    )
                    if not np.array_equal(target_rows, target_rows_check):
                        raise RuntimeError("target metric row axis drifted")
                    target_baseline_projection = _metric_projection(
                        target_baseline_metrics
                    )
                    target_projection = _metric_projection(target_metrics)
                    target_montage = _montage_metrics_v4(
                        folds=(TARGET_FOLD,),
                        axes=axes,
                        baseline=target_baseline_full,
                        candidate=target_candidate_full,
                    )
                    target_tcp = next(
                        row
                        for row in target_montage
                        if row["montage"] == "02_tcp_le"
                    )
                    target_gate = evaluate_episode_notification_gate_v4(
                        baseline_event_sensitivity=float(
                            target_baseline_projection["event_sensitivity"]
                        ),
                        candidate_event_sensitivity=float(
                            target_projection["event_sensitivity"]
                        ),
                        baseline_false_alarms_per_hour=float(
                            target_baseline_projection["false_alarms_per_hour"]
                        ),
                        candidate_false_alarms_per_hour=float(
                            target_projection["false_alarms_per_hour"]
                        ),
                        candidate_duty_cycle=float(target_projection["duty_cycle"]),
                        baseline_tcp_le_negative_fpr=float(
                            target_tcp["baseline_negative_fpr"]
                        ),
                        candidate_tcp_le_negative_fpr=float(
                            target_tcp["candidate_negative_fpr"]
                        ),
                    )
                    target_payload = {
                        "baseline": target_baseline_projection,
                        "candidate": target_projection,
                        "patient_distribution": v1.metric_runtime._patient_distribution(
                            target_metrics
                        ),
                        "montage": target_montage,
                        "gate": target_gate,
                        "threshold": selected_threshold,
                        "threshold_source": "source_nested_oof_frozen",
                        "target_fold_used_for_fit": False,
                        "target_fold_used_for_threshold": False,
                        "truth_audit": target_truth_audit,
                        "partition_audit": all_partition_audit,
                        "feature_audit": target_cache.feature_audit,
                        "label_audit": target_cache.label_audit,
                        "final_model": _model_mapping(final_outcome),
                    }
                    target_arrays = {
                        "target_candidate_rows.i64.npy": target_cache.rows.astype(
                            "<i8", copy=False
                        ),
                        "target_notification_scores.f32.npy": target_score.astype(
                            "<f4", copy=False
                        ),
                        "target_notification_pulses.u8.npy": target_pulse.astype(
                            "u1", copy=False
                        ),
                        "target_full_rows.i64.npy": target_rows.astype(
                            "<i8", copy=False
                        ),
                        "target_full_decisions.u8.npy": target_decision.astype(
                            "u1", copy=False
                        ),
                    }
                    target_resource = _resource_gate(target_monitor.finish())
                    target_monitor_finished = True
                    target_payload["resource"] = target_resource
                    _progress(
                        "episode_notification_target_fold0_complete",
                        gate_passed=bool(target_gate["passed"]),
                        sensitivity=float(target_projection["event_sensitivity"]),
                        false_alarms_per_hour=float(
                            target_projection["false_alarms_per_hour"]
                        ),
                    )
                    del (
                        target_raw_score,
                        target_baseline_decision,
                        final_outcome,
                    )
                finally:
                    if not target_monitor_finished:
                        target_resource = _resource_gate(target_monitor.finish())
            else:
                _progress(
                    "episode_notification_target_fold0_skipped",
                    source_gate_passed=bool(source_gate["passed"]),
                    resource_hard_passed=bool(source_resource["hard_passed"]),
                )

            source_candidate_rows_check, source_pulses = _combined_candidate(
                SOURCE_FOLDS,
                caches,
                selected_pulses,
                dtype=np.dtype("u1"),
            )
            if not np.array_equal(source_candidate_rows, source_candidate_rows_check):
                raise RuntimeError("source candidate output axis drifted")
            source_payload = {
                "baseline": baseline_projection,
                "candidate": source_projection,
                "patient_distribution": source_patient_distribution,
                "montage": source_montage,
                "selection": selection,
                "gate": source_gate,
                "baseline_tcp_le_negative_fpr": baseline_tcp_le_fpr,
                "nested_models": nested_models,
                "oof_calibrator": asdict(calibrator),
                "feature_audit": {
                    str(fold): dict(caches[fold].feature_audit)
                    for fold in SOURCE_FOLDS
                },
                "label_audit": {
                    str(fold): dict(caches[fold].label_audit)
                    for fold in SOURCE_FOLDS
                },
                "candidate_rows_by_fold": {
                    str(fold): int(caches[fold].rows.size) for fold in SOURCE_FOLDS
                },
                "episodes_by_fold": {
                    str(fold): int(caches[fold].feature_audit["episodes"])
                    for fold in SOURCE_FOLDS
                },
                "oracle_one_notification_per_episode": _finite_event(oracle_event),
                "first_candidate_row_per_episode": _finite_event(first_event),
                "truth_audit": source_truth_audit,
                "partition_audit": partition_audit,
                "resource": source_resource,
            }
            if not bool(source_gate["passed"]):
                decision = "controlled_reject_source_gate_failed_v4"
            elif not bool(source_resource["hard_passed"]):
                decision = "controlled_reject_source_resource_gate_failed_v4"
            elif target_gate is not None and bool(target_gate["passed"]):
                decision = "diagnostic_target_gate_pass_nonpromotable_v4"
            else:
                decision = "controlled_reject_target_gate_failed_v4"
            result = {
                "schema_version": "convnext1d_episode_notification_result_v4",
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "decision": decision,
                "source": source_payload,
                "target": target_payload,
                "target_fold_accessed": target_accessed,
                "target_access_allowed_by_source_gate": target_allowed,
                "threshold": selected_threshold,
                "threshold_frozen_before_target_access": True,
                "source_gate_passed": bool(source_gate["passed"]),
                "target_gate_passed": (
                    bool(target_gate["passed"]) if target_gate is not None else None
                ),
                "source_resource_gate_passed": bool(source_resource["hard_passed"]),
                "formal_nested_oof_authorized": False,
                "promotable": False,
                "transformer_probability_files_opened": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "dev_eval_accessed": False,
                "outer_held_accessed": False,
                "v1_result_sha256_not_opened_before_source_gate": (
                    EXPECTED_V1_RESULT_SHA256_NOT_OPENED_BEFORE_SOURCE_GATE
                ),
                "train_audit_sha256": train_audit_sha,
                "timeline_schema_sha256": store.schema_sha256,
                "code_sha256": code_sha256,
                "environment": {
                    "python": sys.version.split()[0],
                    "numpy": np.__version__,
                    "platform": sys.platform,
                },
                "elapsed_seconds": time.perf_counter() - started,
            }
            comparison_partition = (
                "balanced_oof_inner0_source_gated_nonpromotable"
                if target_payload is not None
                else "source_nested_oof_train_only"
            )
            comparison_baseline = (
                target_payload["baseline"] if target_payload is not None else baseline_projection
            )
            comparison_candidate = (
                target_payload["candidate"] if target_payload is not None else source_projection
            )
            comparison_gate = (
                target_payload["gate"] if target_payload is not None else source_gate
            )
            comparison = {
                "schema_version": "convnext1d_confirmation_unified_comparison_v1",
                "scope": _RUN_CONTRACT["scope"],
                "source_split": "train",
                "model_family": "convnext1d_plus_causal_episode_notification_linear_ranker",
                "outer_fold": OUTER_FOLD,
                "inner_fold": TARGET_FOLD if target_payload is not None else None,
                "evaluation_partition": comparison_partition,
                "candidate_baseline": comparison_baseline,
                "metrics": comparison_candidate,
                "stage_a_gate": comparison_gate,
                "source_nested_oof": {
                    "baseline": baseline_projection,
                    "candidate": source_projection,
                    "gate": source_gate,
                },
                "parameter_count": {
                    "convnext1d": 30_433,
                    "episode_ranker_increment": len(
                        EPISODE_NOTIFICATION_FEATURE_NAMES_V4
                    )
                    + 1,
                    "total": 30_433
                    + len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4)
                    + 1,
                },
                "resource": target_resource or source_resource,
                "decision": decision,
                "promotable": False,
                "transformer_accessed": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
            }

            _write_npy(
                staging / "source_candidate_rows.i64.npy",
                source_candidate_rows.astype("<i8", copy=False),
            )
            _write_npy(
                staging / "source_oof_notification_scores.f32.npy",
                source_oof_scores.astype("<f4", copy=False),
            )
            _write_npy(
                staging / "source_notification_pulses.u8.npy",
                source_pulses.astype("u1", copy=False),
            )
            _write_npy(
                staging / "source_full_rows.i64.npy",
                source_full_rows.astype("<i8", copy=False),
            )
            _write_npy(
                staging / "source_full_decisions.u8.npy",
                source_full_decisions.astype("u1", copy=False),
            )
            _write_json(staging / "source_nested_models.json", nested_models)
            _write_json(staging / "source_threshold_grid.json", threshold_grid)
            for filename, values in target_arrays.items():
                _write_npy(staging / filename, values)
            if target_payload is not None:
                _write_json(
                    staging / "target_final_model.json",
                    target_payload["final_model"],
                )
            _write_json(staging / "comparison_result.json", comparison)
            _write_json(staging / "result.json", result)

        artifact_names = sorted(
            path.name for path in staging.iterdir() if path.is_file()
        )
        artifacts_sha256 = {
            name: _sha256(staging / name) for name in artifact_names
        }
        manifest = {
            "schema_version": "convnext1d_episode_notification_artifact_v4",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "decision": result["decision"],
            "source_gate_passed": result["source_gate_passed"],
            "target_fold_accessed": result["target_fold_accessed"],
            "target_gate_passed": result["target_gate_passed"],
            "promotable": False,
            "formal_nested_oof_authorized": False,
            "result_sha256": artifacts_sha256["result.json"],
            "comparison_result_sha256": artifacts_sha256["comparison_result.json"],
            "artifacts_sha256": artifacts_sha256,
            "source_fold_manifest_sha256": {
                str(fold): EXPECTED_FOLD_MANIFEST_SHA256[fold]
                for fold in SOURCE_FOLDS
            },
            "source_cache_sha256": SOURCE_CACHE_SHA256,
            "code_sha256": code_sha256,
            "source_resource": source_resource,
            "target_resource": target_resource,
            "transformer_probability_files_opened": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "dev_eval_accessed": False,
            "outer_held_accessed": False,
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "episode_notification_run_complete",
            output=str(output),
            decision=result["decision"],
            manifest_sha256=_sha256(output / "manifest.json"),
        )
        return result
    except BaseException as error:
        if not source_monitor_finished:
            source_resource = _resource_gate(source_monitor.finish())
            source_monitor_finished = True
        failed = _failure_publish(
            staging,
            output,
            error=error,
            source_resource=source_resource,
        )
        _progress(
            "episode_notification_run_failed",
            failed_output=str(failed),
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not source_monitor_finished:
            source_monitor.finish()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_V1_CACHE_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        print(json.dumps(build_dry_run_contract(), indent=2, ensure_ascii=False))
        return 0
    result = run_v4(
        args.output,
        input_root=args.input_root,
        cache_root=args.cache_root,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
