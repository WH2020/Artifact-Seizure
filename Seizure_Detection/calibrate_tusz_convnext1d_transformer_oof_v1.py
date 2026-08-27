"""Cross-fit calibration of four published train-only ConvNeXt probability axes.

This is a bounded post-hoc diagnostic.  Each target fold is calibrated and has
its alarm threshold selected using the other three folds only.  The runner
never loads a model checkpoint or waveform and never accesses XGBoost, TCN,
TUSZ dev/eval, or outer2-held interval values.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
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
    _duration_stratified_metrics,
    alarms_from_complete_records,
)
from Seizure_Detection.optimized_pipeline.convnext1d_oof_calibration_v1 import (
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
from Seizure_Detection.optimized_pipeline.metrics import event_metrics, window_metrics
from Seizure_Detection.optimized_pipeline.postprocessing import AlarmConfig, Interval
from Seizure_Detection.prepare_tusz_convnext1d_nested_store import (
    FROZEN_TRAIN_EVENTS_SHA256,
)


OUTER_FOLD = 2
INNER_FOLDS = (0, 1, 2, 3)
SEED = 43
FROZEN_RAW_THRESHOLD = 0.40237473249435424
MINIMUM_SOURCE_EVENT_SENSITIVITY = 0.80
MAXIMUM_SOURCE_DUTY_CYCLE = 0.10
THRESHOLD_QUANTILE_POINTS = 17
PLATT_CHUNK_ROWS = 131_072
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024
EXPECTED_EVENT_COUNTS = {0: 592, 1: 209, 2: 332, 3: 369}


@dataclass(frozen=True)
class InputProbabilitySpecV1:
    inner_fold: int
    directory_name: str
    probability_filename: str
    expected_manifest_sha256: str
    expected_manifest_schema: str
    expected_result_schema: str
    expected_scope: str


INPUT_SPECS = (
    InputProbabilitySpecV1(
        inner_fold=0,
        directory_name="outer2_inner0_maximum_fresh_confirmation_v1_seed43",
        probability_filename="fused_probabilities.f32.npy",
        expected_manifest_sha256=(
            "ccf1cc3a9d56f3d3374e6a71311240f911e6d106527b6b947b931641e89236f6"
        ),
        expected_manifest_schema=(
            "cnn_transformer_fresh_inner_confirmation_recovered_artifact_v1"
        ),
        expected_result_schema="cnn_transformer_fresh_inner_confirmation_result_v1",
        expected_scope="train_only_outer2_fresh_inner0_cnn_transformer_confirmation_v1",
    ),
    InputProbabilitySpecV1(
        inner_fold=1,
        directory_name="outer2_inner1_fixed_late_fusion_v1_seed43",
        probability_filename="selected_probabilities.f32.npy",
        expected_manifest_sha256=(
            "f8a11d071b9df8529ca1d2a875978fe433a7244cbb7f11317024c8315bd423fe"
        ),
        expected_manifest_schema="convnext1d_transformer_fixed_late_fusion_artifact_v1",
        expected_result_schema="convnext1d_transformer_fixed_late_fusion_result_v1",
        expected_scope="train_only_outer2_inner1_fixed_late_fusion_v1",
    ),
    InputProbabilitySpecV1(
        inner_fold=2,
        directory_name="outer2_inner2_maximum_expanded_train_confirmation_v1_seed43",
        probability_filename="fused_probabilities.f32.npy",
        expected_manifest_sha256=(
            "8156436f7556379def6156153618fdfdd1db04828aabc306066e4b0f47fbcbb4"
        ),
        expected_manifest_schema="cnn_transformer_fresh_inner_confirmation_artifact_v1",
        expected_result_schema="cnn_transformer_fresh_inner_confirmation_result_v1",
        expected_scope="train_only_outer2_inner2_expanded_train_confirmation_v1",
    ),
    InputProbabilitySpecV1(
        inner_fold=3,
        directory_name="outer2_inner3_maximum_bce_counterfactual_v1_seed43",
        probability_filename="fused_probabilities.f32.npy",
        expected_manifest_sha256=(
            "92903880b6bfc0780082b1a7915d0aea1c0a16bbd813d7bcdbf834ebbe84b5a5"
        ),
        expected_manifest_schema="cnn_transformer_fresh_inner_confirmation_artifact_v1",
        expected_result_schema="cnn_transformer_fresh_inner_confirmation_result_v1",
        expected_scope="train_only_outer2_inner3_bce_counterfactual_v1",
    ),
)


DEFAULT_INPUT_ROOT = REPO_ROOT / "output" / "convnext1d_transformer"
DEFAULT_OUTPUT = (
    DEFAULT_INPUT_ROOT / "outer2_oof_crossfit_calibration_diagnostic_v1_seed43"
)


_RUN_CONTRACT = {
    "schema_version": "convnext1d_crossfit_calibration_run_contract_v1",
    "scope": "train_only_outer2_crossfit_calibration_diagnostic_v1",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "inner_folds": list(INNER_FOLDS),
    "seed": SEED,
    "calibration": "leave_one_inner_fold_out_monotone_platt_v1",
    "threshold_selection": (
        "source_three_folds_only_event_sensitivity_0p80_duty_0p10_v1"
    ),
    "threshold_quantile_points": THRESHOLD_QUANTILE_POINTS,
    "training_performed": False,
    "model_scoring_performed": False,
    "model_checkpoints_opened": False,
    "waveforms_read": False,
    "probability_payloads_reused": True,
    "target_fold_used_for_own_calibration": False,
    "target_fold_used_for_own_threshold": False,
    "future_dependency_samples_added": 0,
    "candidate_gate_used": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "outer_held_accessed": False,
    "outer_held_interval_values_used": False,
    "dev_eval_accessed": False,
    "posthoc_diagnostic_only": True,
    "held_partitions_previously_evaluated": True,
    "heterogeneous_parent_training_protocols": True,
    "pooled_auc_ap_full_sort_performed": False,
    "exact_pooled_brier_computed": True,
    "alarm_intervals_persisted": False,
    "promotable": False,
    "input_manifest_sha256": {
        str(spec.inner_fold): spec.expected_manifest_sha256 for spec in INPUT_SPECS
    },
    "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
    "hard_rss_delta_limit_bytes": HARD_RSS_DELTA_BYTES,
    "resource_gate_enforced": False,
}


def build_dry_run_contract() -> dict[str, object]:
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


def _row_sha256(rows: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(rows, dtype="<i8").tobytes(order="C")
    ).hexdigest()


def _probability_sha256(probabilities: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(probabilities, dtype="<f4").tobytes(order="C")
    ).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("wb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _load_json(path: Path, label: str) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"{label} is missing")
    try:
        value = json.loads(path.read_text("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is invalid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _coalesce(result: Mapping[str, object], field: str) -> object:
    value = result.get(field)
    if value is not None:
        return value
    contract = result.get("run_contract")
    return contract.get(field) if isinstance(contract, Mapping) else None


def _any_true(result: Mapping[str, object], fields: Sequence[str]) -> bool:
    contract = result.get("run_contract")
    for field in fields:
        if result.get(field) is True:
            return True
        if isinstance(contract, Mapping) and contract.get(field) is True:
            return True
    return False


def _authenticate_input_v1(
    spec: InputProbabilitySpecV1,
    *,
    input_root: Path,
) -> dict[str, object]:
    directory = (input_root / spec.directory_name).resolve()
    manifest_path = directory / "manifest.json"
    result_path = directory / "result.json"
    rows_path = directory / "row_indices.i64.npy"
    probabilities_path = directory / spec.probability_filename
    if _sha256(manifest_path) != spec.expected_manifest_sha256:
        raise ValueError(f"inner{spec.inner_fold} manifest fingerprint mismatch")
    manifest = _load_json(manifest_path, f"inner{spec.inner_fold} manifest")
    result = _load_json(result_path, f"inner{spec.inner_fold} result")
    if (
        manifest.get("schema_version") != spec.expected_manifest_schema
        or result.get("schema_version") != spec.expected_result_schema
        or manifest.get("scope") != spec.expected_scope
        or result.get("scope") != spec.expected_scope
        or manifest.get("promotable") is not False
        or result.get("promotable") is not False
    ):
        raise ValueError(f"inner{spec.inner_fold} artifact contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ValueError(f"inner{spec.inner_fold} artifact hash map is missing")
    for path in (result_path, rows_path, probabilities_path):
        if artifacts.get(path.name) != _sha256(path):
            raise ValueError(f"inner{spec.inner_fold} {path.name} fingerprint mismatch")
    if manifest.get("result_sha256") != _sha256(result_path):
        raise ValueError(f"inner{spec.inner_fold} result binding mismatch")
    if (
        str(_coalesce(result, "source_split")) != "train"
        or int(_coalesce(result, "outer_fold")) != OUTER_FOLD
        or int(_coalesce(result, "inner_fold")) != spec.inner_fold
        or _any_true(
            result,
            (
                "outer_held_accessed",
                "outer_held_scores_computed",
                "outer_held_truth_used",
                "outer_held_waveforms_read",
                "dev_eval_accessed",
                "tcn_accessed",
                "xgboost_accessed",
                "xgboost_scores_accessed",
                "candidate_gate_used",
            ),
        )
    ):
        raise ValueError(f"inner{spec.inner_fold} source isolation mismatch")
    fusion = result.get("fusion")
    operator = (
        fusion.get("operator")
        if isinstance(fusion, Mapping)
        else result.get("selected_operator")
    )
    if operator != "maximum":
        raise ValueError(f"inner{spec.inner_fold} did not publish maximum fusion")
    rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
    probabilities = np.load(probabilities_path, mmap_mode="r", allow_pickle=False)
    if (
        rows.dtype != np.dtype("<i8")
        or probabilities.dtype != np.dtype("<f4")
        or rows.ndim != 1
        or probabilities.shape != rows.shape
        or rows.size == 0
        or np.any(np.diff(rows) <= 0)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0.0) | (probabilities > 1.0))
    ):
        raise ValueError(f"inner{spec.inner_fold} probability payload is invalid")
    return {
        "spec": spec,
        "directory": directory,
        "manifest": manifest,
        "result": result,
        "rows": rows,
        "probabilities": probabilities,
        "audit": {
            "inner_fold": spec.inner_fold,
            "scope": spec.expected_scope,
            "manifest_sha256": spec.expected_manifest_sha256,
            "result_sha256": _sha256(result_path),
            "row_file_sha256": _sha256(rows_path),
            "probability_file_sha256": _sha256(probabilities_path),
            "rows": int(rows.size),
            "row_sha256": _row_sha256(rows),
            "probability_sha256": _probability_sha256(probabilities),
            "operator": "maximum",
            "outer_held_accessed": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
        },
    }


def _close_memmap(value: np.ndarray) -> None:
    mmap = getattr(value, "_mmap", None)
    if mmap is not None:
        mmap.close()


def _combine_fold_values(
    folds: Sequence[int],
    rows_by_fold: Mapping[int, np.ndarray],
    values_by_fold: Mapping[int, np.ndarray],
    *,
    value_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.concatenate(
        [np.asarray(rows_by_fold[fold], dtype=np.int64) for fold in folds]
    )
    values = np.concatenate(
        [np.asarray(values_by_fold[fold], dtype=value_dtype) for fold in folds]
    )
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    values = values[order]
    if np.any(np.diff(rows) <= 0):
        raise RuntimeError("combined fold row axis is not strictly increasing")
    return rows, values


def _pool_values_on_axis(
    union_rows: np.ndarray,
    rows_by_fold: Mapping[int, np.ndarray],
    values_by_fold: Mapping[int, np.ndarray],
    *,
    value_dtype: np.dtype,
) -> np.ndarray:
    union = np.asarray(union_rows, dtype=np.int64)
    output = np.empty(union.size, dtype=value_dtype)
    filled = np.zeros(union.size, dtype=bool)
    for fold in INNER_FOLDS:
        rows = np.asarray(rows_by_fold[fold], dtype=np.int64)
        positions = np.searchsorted(union, rows)
        if (
            np.any(positions >= union.size)
            or not np.array_equal(union[positions], rows)
            or np.any(filled[positions])
        ):
            raise RuntimeError("fold values do not map uniquely onto the pooled axis")
        output[positions] = np.asarray(values_by_fold[fold], dtype=value_dtype)
        filled[positions] = True
    if not np.all(filled):
        raise RuntimeError("pooled value axis is incomplete")
    return output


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


def _evaluate_threshold_grid(
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    true_events: Sequence[Interval],
    thresholds: Sequence[float],
) -> list[dict[str, float]]:
    scores = np.asarray(probabilities, dtype=np.float64)
    result: list[dict[str, float]] = []
    for threshold in thresholds:
        alarms, durations, _records = alarms_from_complete_records(
            store,
            rows,
            scores,
            _base_alarm(float(threshold)),
        )
        metrics = event_metrics(true_events, alarms, durations, 30.0)
        result.append(
            {
                "threshold": float(threshold),
                "event_sensitivity": float(metrics.event_sensitivity),
                "false_alarms_per_hour": float(metrics.false_alarms_per_hour),
                "duty_cycle": float(metrics.alarm_duty_cycle),
            }
        )
    return result


def _finite_metric_dict(metrics: object) -> dict[str, object]:
    result = metrics.to_dict()
    latency = result.get("median_detection_latency_seconds")
    if latency is not None and not np.isfinite(float(latency)):
        result["median_detection_latency_seconds"] = None
    return result


def _exact_probability_summary(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    chunk_rows: int = PLATT_CHUNK_ROWS,
) -> dict[str, object]:
    truth = np.asarray(labels)
    scores = np.asarray(probabilities)
    if truth.shape != scores.shape or truth.ndim != 1 or truth.size == 0:
        raise ValueError("probability summary inputs must be aligned and nonempty")
    squared_error_sum = 0.0
    for start in range(0, int(truth.size), int(chunk_rows)):
        stop = min(start + int(chunk_rows), int(truth.size))
        local_truth = np.asarray(truth[start:stop], dtype=np.float64)
        local_scores = np.asarray(scores[start:stop], dtype=np.float64)
        squared_error_sum += float(
            np.dot(local_scores - local_truth, local_scores - local_truth)
        )
    return {
        "windows": int(truth.size),
        "positive_windows": int(np.sum(truth == 1)),
        "negative_windows": int(np.sum(truth == 0)),
        "brier_score": float(squared_error_sum / float(truth.size)),
        "roc_auc": None,
        "average_precision": None,
        "ranking_metrics_omitted_reason": (
            "resource_bounded_run_avoids_full_axis_sort_auc_ap"
        ),
    }


def _evaluate_operating_point(
    store: object,
    row_indices: np.ndarray,
    probabilities: np.ndarray,
    *,
    true_events: Sequence[Interval],
    alarm_config: AlarmConfig,
    include_per_patient: bool,
) -> dict[str, object]:
    rows = np.asarray(row_indices, dtype=np.int64)
    scores = np.asarray(probabilities)
    alarms, durations, selected_records = alarms_from_complete_records(
        store, rows, scores, alarm_config
    )
    truth = sorted(event for event in true_events if event.record_id in durations)
    labels = np.asarray(store.labels[rows], dtype=np.int8)
    overall = event_metrics(truth, alarms, durations, 30.0)
    patient_rows: list[dict[str, object]] = []
    if include_per_patient:
        for patient_code in sorted(
            int(value) for value in np.unique(store.patient_codes[rows])
        ):
            patient_records = [
                record
                for record in selected_records
                if int(record["patient_code"]) == patient_code
            ]
            patient_tokens = {
                str(int(record["record_code"])) for record in patient_records
            }
            patient_metrics = event_metrics(
                [event for event in truth if event.record_id in patient_tokens],
                [alarm for alarm in alarms if alarm.record_id in patient_tokens],
                {token: durations[token] for token in patient_tokens},
                30.0,
            )
            patient_rows.append(
                {
                    "patient_id": str(patient_records[0]["patient_id"]),
                    "records": len(patient_records),
                    **_finite_metric_dict(patient_metrics),
                }
            )
    result = {
        "event": _finite_metric_dict(overall),
        "window": window_metrics(
            labels, scores >= alarm_config.seizure_threshold
        ).to_dict(),
        "probability": _exact_probability_summary(labels, scores),
        "duration_strata": _duration_stratified_metrics(
            truth, alarms, durations, 30.0
        ),
        "per_patient": patient_rows,
        "per_patient_computed": bool(include_per_patient),
        "alarm_count": len(alarms),
        "alarm_intervals_persisted": False,
        "records": len(selected_records),
        "timeline_rows": int(rows.size),
        "candidate_rows": None,
        "candidate_policy": "none_full_timeline_dense_scan",
        "decision_time_semantics": "window_end_available_time_no_backfill",
    }
    del alarms
    return result


def _events_for_records(
    true_events: Sequence[Interval], record_codes: set[int]
) -> list[Interval]:
    tokens = {str(value) for value in record_codes}
    return sorted(event for event in true_events if event.record_id in tokens)


def _metric_projection(metrics: Mapping[str, object]) -> dict[str, object]:
    event = metrics["event"]
    strata = metrics["duration_strata"]
    return {
        "event_sensitivity": float(event["event_sensitivity"]),
        "false_alarms_per_hour": float(event["false_alarms_per_hour"]),
        "duty_cycle": float(event["alarm_duty_cycle"]),
        "median_detection_latency_seconds": event[
            "median_detection_latency_seconds"
        ],
        "events": int(event["events"]),
        "detected_events": int(event["detected_events"]),
        "duration_sensitivity": {
            key: float(strata[key]["event_sensitivity"])
            for key in ("le_10", "10_30", "30_60", "gt_60")
        },
        "window": metrics["window"],
        "probability": metrics["probability"],
    }


def _patient_distribution(metrics: Mapping[str, object]) -> dict[str, object]:
    rows = metrics.get("per_patient")
    if not isinstance(rows, list):
        raise ValueError("per-patient metrics are missing")
    result: dict[str, object] = {"patients": len(rows)}
    for field in (
        "event_sensitivity",
        "false_alarms_per_hour",
        "alarm_duty_cycle",
        "median_detection_latency_seconds",
    ):
        values = np.asarray(
            [
                float(row[field])
                for row in rows
                if row.get(field) is not None and np.isfinite(float(row[field]))
            ],
            dtype=np.float64,
        )
        result[field] = {
            "finite_patients": int(values.size),
            "minimum": float(np.min(values)) if values.size else None,
            "p25": float(np.percentile(values, 25)) if values.size else None,
            "median": float(np.percentile(values, 50)) if values.size else None,
            "p75": float(np.percentile(values, 75)) if values.size else None,
            "maximum": float(np.max(values)) if values.size else None,
        }
    return result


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
        raise FileExistsError(f"refusing to overwrite calibration output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    store = None
    inputs: dict[int, dict[str, object]] = {}
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    try:
        _progress("input_authentication_started")
        for spec in INPUT_SPECS:
            inputs[spec.inner_fold] = _authenticate_input_v1(
                spec, input_root=input_root
            )
        rows_by_fold = {
            fold: inputs[fold]["rows"] for fold in INNER_FOLDS
        }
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
                rows_by_fold[fold],
                timeline_record_codes=store.record_codes,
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
            fold: _events_for_records(true_events, records_by_fold[fold])
            for fold in INNER_FOLDS
        }
        observed_event_counts = {
            fold: len(events_by_fold[fold]) for fold in INNER_FOLDS
        }
        if observed_event_counts != EXPECTED_EVENT_COUNTS:
            raise ValueError("selected official event counts changed from published folds")
        _progress(
            "input_authentication_complete",
            rows=axis_audit["union_rows"],
            patients=axis_audit["union_patients"],
            events=len(true_events),
        )

        crossfit: dict[str, dict[str, object]] = {}
        calibrated_by_fold: dict[int, np.ndarray] = {}
        decisions_by_fold: dict[int, np.ndarray] = {}
        calibration_started = time.perf_counter()
        for route in build_crossfit_routes_v1(INNER_FOLDS):
            target = route.target_fold
            _progress(
                "crossfit_target_started",
                target_fold=target,
                source_folds=list(route.source_folds),
            )
            fold_started = time.perf_counter()
            scaler = fit_platt_scaler_v1(
                tuple(probabilities_by_fold[fold] for fold in route.source_folds),
                tuple(labels_by_fold[fold] for fold in route.source_folds),
                chunk_rows=PLATT_CHUNK_ROWS,
            )
            source_calibrated = {
                fold: apply_platt_scaler_v1(probabilities_by_fold[fold], scaler)
                for fold in route.source_folds
            }
            source_rows, source_probabilities = _combine_fold_values(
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
            metric_grid = _evaluate_threshold_grid(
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
            target_metrics = _evaluate_operating_point(
                store,
                rows_by_fold[target],
                target_probabilities,
                true_events=events_by_fold[target],
                alarm_config=_base_alarm(target_threshold),
                include_per_patient=False,
            )
            calibrated_by_fold[target] = target_probabilities
            decisions = np.asarray(
                target_probabilities >= target_threshold, dtype=np.uint8
            )
            decisions.flags.writeable = False
            decisions_by_fold[target] = decisions
            crossfit[str(target)] = {
                "schema_version": "convnext1d_crossfit_target_result_v1",
                "target_fold": target,
                "source_folds": list(route.source_folds),
                "target_fold_used_for_calibration": False,
                "target_fold_used_for_threshold": False,
                "calibrator": asdict(scaler),
                "threshold_grid": metric_grid,
                "selection": selection,
                "target_metrics": target_metrics,
                "target_projection": _metric_projection(target_metrics),
                "elapsed_seconds": time.perf_counter() - fold_started,
            }
            _progress(
                "crossfit_target_complete",
                target_fold=target,
                threshold=target_threshold,
                source_gate_passed=selection["joint_gate_passed"],
                event_sensitivity=target_metrics["event"]["event_sensitivity"],
                false_alarms_per_hour=target_metrics["event"][
                    "false_alarms_per_hour"
                ],
                elapsed_seconds=crossfit[str(target)]["elapsed_seconds"],
            )
            del source_rows, source_probabilities, source_calibrated
            gc.collect()
        calibration_elapsed = time.perf_counter() - calibration_started

        union_rows = np.flatnonzero(
            np.asarray(store.outer_folds) != OUTER_FOLD
        ).astype(np.int64)
        union_raw_probabilities = _pool_values_on_axis(
            union_rows,
            rows_by_fold,
            probabilities_by_fold,
            value_dtype=np.dtype("<f4"),
        )
        union_calibrated_probabilities = _pool_values_on_axis(
            union_rows,
            rows_by_fold,
            calibrated_by_fold,
            value_dtype=np.dtype("<f4"),
        )
        union_decisions = _pool_values_on_axis(
            union_rows,
            rows_by_fold,
            decisions_by_fold,
            value_dtype=np.dtype("u1"),
        )
        pooled_started = time.perf_counter()
        baseline_metrics = _evaluate_operating_point(
            store,
            union_rows,
            union_raw_probabilities,
            true_events=true_events,
            alarm_config=_base_alarm(FROZEN_RAW_THRESHOLD),
            include_per_patient=False,
        )
        crossfit_metrics = _evaluate_operating_point(
            store,
            union_rows,
            union_decisions.astype(np.float32),
            true_events=true_events,
            alarm_config=_base_alarm(0.5),
            include_per_patient=True,
        )
        pooled_labels = np.asarray(store.labels[union_rows], dtype=np.int8)
        calibrated_probability_metrics = _exact_probability_summary(
            pooled_labels,
            union_calibrated_probabilities,
        )
        crossfit_metrics["probability"] = calibrated_probability_metrics
        pooled_elapsed = time.perf_counter() - pooled_started

        baseline_projection = _metric_projection(baseline_metrics)
        crossfit_projection = _metric_projection(crossfit_metrics)
        baseline_fa = float(baseline_projection["false_alarms_per_hour"])
        crossfit_fa = float(crossfit_projection["false_alarms_per_hour"])
        fa_reduction = (
            1.0 - crossfit_fa / baseline_fa if baseline_fa > 0.0 else 0.0
        )
        diagnostic_gate = {
            "reference": "same_four_published_inner_axes_raw_maximum_at_frozen_threshold",
            "event_sensitivity_noninferior": bool(
                crossfit_projection["event_sensitivity"]
                >= baseline_projection["event_sensitivity"]
            ),
            "false_alarm_reduction_fraction": float(fa_reduction),
            "false_alarm_reduction_at_least_20_percent": bool(fa_reduction >= 0.20),
            "duty_cycle_at_most_0p10": bool(
                crossfit_projection["duty_cycle"] <= 0.10
            ),
        }
        diagnostic_gate["passed"] = bool(
            diagnostic_gate["event_sensitivity_noninferior"]
            and diagnostic_gate["false_alarm_reduction_at_least_20_percent"]
            and diagnostic_gate["duty_cycle_at_most_0p10"]
        )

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
                "hard_limit_bytes": HARD_RSS_DELTA_BYTES,
                "preferred_passed": rss_delta <= PREFERRED_RSS_DELTA_BYTES,
                "hard_passed": rss_delta <= HARD_RSS_DELTA_BYTES,
                "gate_enforced": False,
                "estimate": memory_estimate,
            }
        )
        elapsed = time.perf_counter() - started

        input_audit = {
            str(fold): inputs[fold]["audit"] for fold in INNER_FOLDS
        }
        result = {
            "schema_version": "convnext1d_crossfit_calibration_result_v1",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_folds": list(INNER_FOLDS),
            "seed": SEED,
            "model_family": (
                "causal_convnext1d_cnn_tiny_transformer_fixed_maximum_crossfit_calibrated"
            ),
            "decision": "controlled_reject_posthoc_nonpromotable",
            "promotable": False,
            "posthoc_diagnostic_only": True,
            "formal_acceptance_assessable": False,
            "formal_acceptance_blocker": (
                "all_four_inner_partitions_were_previously_observed_and_parent_training_protocols_differ"
            ),
            "run_contract": build_dry_run_contract(),
            "input_artifacts": input_audit,
            "axis_audit": axis_audit,
            "sequence_boundary_audit": sequence_audit,
            "truth_audit": truth_audit,
            "event_counts_by_fold": {
                str(key): value for key, value in observed_event_counts.items()
            },
            "crossfit": crossfit,
            "pooled": {
                "raw_frozen_baseline": baseline_metrics,
                "crossfit_calibrated": crossfit_metrics,
                "raw_projection": baseline_projection,
                "crossfit_projection": crossfit_projection,
                "crossfit_patient_distribution": _patient_distribution(
                    crossfit_metrics
                ),
                "diagnostic_gate": diagnostic_gate,
            },
            "causality": {
                "probability_transform": "row_local_monotone_logit_affine_sigmoid",
                "future_dependency_samples_added": 0,
                "record_postprocessing": "causal_1_of_1_vote_merge_gap_0_refractory_30s",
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
            "runtime": _runtime(),
            "phase_timing": {
                "crossfit_calibration_and_threshold_seconds": calibration_elapsed,
                "pooled_evaluation_seconds": pooled_elapsed,
                "total_elapsed_seconds": elapsed,
            },
        }
        comparison = {
            "schema_version": "causal_seizure_confirmation_comparison_v1",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "inner_fold": None,
            "evaluation_partition": "cross_fitted_outer2_train_oof",
            "model_family": result["model_family"],
            "operator": "maximum_then_leave_one_inner_fold_out_platt",
            "threshold": {
                "per_target_fold": {
                    key: value["selection"]["threshold"]
                    for key, value in crossfit.items()
                },
                "target_fold_used_for_selection": False,
            },
            "metrics": crossfit_projection,
            "raw_reference_metrics": baseline_projection,
            "gate": diagnostic_gate,
            "resource": resource,
            "parameter_count": 105_122,
            "candidate_gate_used": False,
            "xgboost_model_input": False,
            "tcn_accessed": False,
            "outer_held_accessed": False,
            "posthoc_diagnostic_only": True,
            "promotable": False,
            "decision": result["decision"],
        }

        _write_npy(staging / "row_indices.i64.npy", union_rows.astype("<i8"))
        _write_npy(
            staging / "crossfit_calibrated_probabilities.f32.npy",
            union_calibrated_probabilities.astype("<f4"),
        )
        _write_npy(
            staging / "crossfit_decisions.u8.npy", union_decisions.astype("u1")
        )
        _write_json(staging / "result.json", result)
        _write_json(staging / "comparison_result.json", comparison)
        artifacts = {
            path.name: _sha256(path)
            for path in sorted(staging.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_crossfit_calibration_artifact_v1",
            "scope": _RUN_CONTRACT["scope"],
            "decision": result["decision"],
            "promotable": False,
            "posthoc_diagnostic_only": True,
            "result_sha256": artifacts["result.json"],
            "comparison_result_sha256": artifacts["comparison_result.json"],
            "artifacts_sha256": artifacts,
            "input_manifest_sha256": _RUN_CONTRACT["input_manifest_sha256"],
            "resource": resource,
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "crossfit_calibration_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=result["decision"],
            diagnostic_gate_passed=diagnostic_gate["passed"],
            elapsed_seconds=elapsed,
        )
        return result
    except Exception as error:
        failure = {
            "schema_version": "convnext1d_crossfit_calibration_failure_v1",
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
                    _close_memmap(value)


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
