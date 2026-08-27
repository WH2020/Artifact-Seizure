"""Bounded train-OOF calibration helpers for causal ConvNeXt experiments.

The functions in this module are deliberately model-agnostic.  They only
consume already-produced, row-aligned probabilities and train timeline labels.
No waveform, model checkpoint, XGBoost score, TCN score, or future sample is
read here.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .postprocessing import Interval


TRAIN_EVENT_COLUMNS_V1 = (
    "split",
    "patient_token",
    "patient_id",
    "record_id",
    "event_ordinal",
    "start_seconds",
    "stop_seconds",
    "duration_seconds",
    "record_coverage",
    "event_class",
)


@dataclass(frozen=True)
class CrossFitRouteV1:
    target_fold: int
    source_folds: tuple[int, ...]


@dataclass(frozen=True)
class PlattScalerV1:
    slope: float
    intercept: float
    iterations: int
    converged: bool
    epsilon: float
    l2: float
    training_rows: int
    positive_rows: int
    objective: float


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _validate_probability_label_sources(
    probability_sources: Sequence[np.ndarray],
    label_sources: Sequence[np.ndarray],
) -> tuple[int, int]:
    if not probability_sources or len(probability_sources) != len(label_sources):
        raise ValueError("probability and label sources must be aligned and nonempty")
    rows = 0
    positives = 0
    for probabilities, labels in zip(probability_sources, label_sources):
        scores = np.asarray(probabilities)
        truth = np.asarray(labels)
        if scores.ndim != 1 or truth.shape != scores.shape or scores.size == 0:
            raise ValueError("each probability/label source must be aligned and one-dimensional")
        if not np.isfinite(scores).all() or np.any((scores < 0.0) | (scores > 1.0)):
            raise ValueError("calibration probabilities must be finite and in [0, 1]")
        if not np.all((truth == 0) | (truth == 1)):
            raise ValueError("calibration labels must be binary")
        rows += int(scores.size)
        positives += int(np.sum(truth == 1))
    if positives == 0 or positives == rows:
        raise ValueError("calibration requires both classes")
    return rows, positives


def _platt_pass_v1(
    probability_sources: Sequence[np.ndarray],
    label_sources: Sequence[np.ndarray],
    *,
    slope: float,
    intercept: float,
    epsilon: float,
    l2: float,
    chunk_rows: int,
    derivatives: bool,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    total_rows = sum(int(np.asarray(values).size) for values in probability_sources)
    loss_sum = 0.0
    gradient = np.zeros(2, dtype=np.float64) if derivatives else None
    hessian = np.zeros((2, 2), dtype=np.float64) if derivatives else None
    for probabilities, labels in zip(probability_sources, label_sources):
        count = int(np.asarray(probabilities).size)
        for start in range(0, count, chunk_rows):
            stop = min(start + chunk_rows, count)
            score = np.asarray(probabilities[start:stop], dtype=np.float64)
            truth = np.asarray(labels[start:stop], dtype=np.float64)
            score = np.clip(score, epsilon, 1.0 - epsilon)
            feature = np.log(score) - np.log1p(-score)
            logit = slope * feature + intercept
            loss_sum += float(np.sum(np.logaddexp(0.0, logit) - truth * logit))
            if derivatives:
                clipped = np.clip(logit, -50.0, 50.0)
                fitted = 1.0 / (1.0 + np.exp(-clipped))
                residual = fitted - truth
                weight = fitted * (1.0 - fitted)
                gradient[0] += float(np.dot(residual, feature))
                gradient[1] += float(np.sum(residual))
                hessian[0, 0] += float(np.dot(weight, feature * feature))
                hessian[0, 1] += float(np.dot(weight, feature))
                hessian[1, 1] += float(np.sum(weight))
    normalizer = float(total_rows)
    objective = loss_sum / normalizer + 0.5 * l2 * (
        slope * slope + intercept * intercept
    )
    if derivatives:
        gradient /= normalizer
        gradient += l2 * np.asarray([slope, intercept], dtype=np.float64)
        hessian /= normalizer
        hessian[1, 0] = hessian[0, 1]
        hessian += l2 * np.eye(2, dtype=np.float64)
    return float(objective), gradient, hessian


def fit_platt_scaler_v1(
    probability_sources: Sequence[np.ndarray],
    label_sources: Sequence[np.ndarray],
    *,
    epsilon: float = 1e-6,
    l2: float = 1e-6,
    chunk_rows: int = 131_072,
    maximum_iterations: int = 32,
    tolerance: float = 1e-9,
) -> PlattScalerV1:
    """Fit deterministic monotone Platt scaling using bounded-memory Newton steps."""

    rows, positives = _validate_probability_label_sources(
        probability_sources, label_sources
    )
    if (
        not math.isfinite(epsilon)
        or not 0.0 < epsilon < 0.5
        or not math.isfinite(l2)
        or l2 <= 0.0
        or chunk_rows < 1
        or maximum_iterations < 1
        or not math.isfinite(tolerance)
        or tolerance <= 0.0
    ):
        raise ValueError("Platt optimization settings are invalid")
    slope = 1.0
    intercept = 0.0
    converged = False
    objective = math.inf
    iterations = 0
    for iteration in range(1, maximum_iterations + 1):
        objective, gradient, hessian = _platt_pass_v1(
            probability_sources,
            label_sources,
            slope=slope,
            intercept=intercept,
            epsilon=epsilon,
            l2=l2,
            chunk_rows=chunk_rows,
            derivatives=True,
        )
        if gradient is None or hessian is None or not np.isfinite(
            np.r_[objective, gradient, hessian.ravel()]
        ).all():
            raise RuntimeError("Platt optimization became non-finite")
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as error:
            raise RuntimeError("Platt optimization Hessian is singular") from error
        if float(np.max(np.abs(step))) <= tolerance:
            converged = True
            iterations = iteration
            break
        accepted = False
        scale = 1.0
        for _ in range(40):
            proposed_slope = slope - scale * float(step[0])
            proposed_intercept = intercept - scale * float(step[1])
            if proposed_slope <= 1e-8:
                scale *= 0.5
                continue
            proposed_objective, _, _ = _platt_pass_v1(
                probability_sources,
                label_sources,
                slope=proposed_slope,
                intercept=proposed_intercept,
                epsilon=epsilon,
                l2=l2,
                chunk_rows=chunk_rows,
                derivatives=False,
            )
            if proposed_objective <= objective + 1e-15:
                slope = proposed_slope
                intercept = proposed_intercept
                objective = proposed_objective
                accepted = True
                break
            scale *= 0.5
        iterations = iteration
        if not accepted:
            if float(np.max(np.abs(step))) <= 1e-7:
                converged = True
                break
            raise RuntimeError("Platt optimization line search failed")
    if not converged:
        final_objective, final_gradient, _ = _platt_pass_v1(
            probability_sources,
            label_sources,
            slope=slope,
            intercept=intercept,
            epsilon=epsilon,
            l2=l2,
            chunk_rows=chunk_rows,
            derivatives=True,
        )
        objective = final_objective
        if final_gradient is not None and float(np.max(np.abs(final_gradient))) <= 1e-7:
            converged = True
    if not converged or slope <= 0.0 or not np.isfinite(
        [slope, intercept, objective]
    ).all():
        raise RuntimeError("Platt optimization did not converge to a monotone solution")
    return PlattScalerV1(
        slope=float(slope),
        intercept=float(intercept),
        iterations=int(iterations),
        converged=True,
        epsilon=float(epsilon),
        l2=float(l2),
        training_rows=int(rows),
        positive_rows=int(positives),
        objective=float(objective),
    )


def apply_platt_scaler_v1(
    probabilities: np.ndarray, scaler: PlattScalerV1
) -> np.ndarray:
    scores = np.asarray(probabilities)
    if scores.ndim != 1 or not np.isfinite(scores).all() or np.any(
        (scores < 0.0) | (scores > 1.0)
    ):
        raise ValueError("probabilities must be one-dimensional, finite, and in [0, 1]")
    clipped = np.clip(scores.astype(np.float64), scaler.epsilon, 1.0 - scaler.epsilon)
    feature = np.log(clipped) - np.log1p(-clipped)
    logit = np.clip(scaler.slope * feature + scaler.intercept, -80.0, 80.0)
    calibrated = (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
    return _readonly(calibrated)


def build_crossfit_routes_v1(folds: Sequence[int]) -> tuple[CrossFitRouteV1, ...]:
    ordered = tuple(sorted(int(value) for value in folds))
    if ordered != (0, 1, 2, 3) or len(set(ordered)) != len(ordered):
        raise ValueError("cross-fitting requires exactly inner folds 0,1,2,3")
    return tuple(
        CrossFitRouteV1(
            target_fold=target,
            source_folds=tuple(value for value in ordered if value != target),
        )
        for target in ordered
    )


def validate_crossfit_axes_v1(
    rows_by_fold: Mapping[int, np.ndarray],
    *,
    timeline_patient_codes: np.ndarray,
    timeline_outer_folds: np.ndarray,
    excluded_outer_fold: int,
) -> dict[str, object]:
    patient_codes = np.asarray(timeline_patient_codes)
    outer_folds = np.asarray(timeline_outer_folds)
    if patient_codes.ndim != 1 or outer_folds.shape != patient_codes.shape:
        raise ValueError("timeline patient and outer-fold axes must align")
    if set(int(key) for key in rows_by_fold) != {0, 1, 2, 3}:
        raise ValueError("crossfit row axes must contain inner folds 0,1,2,3")
    owner = np.full(patient_codes.size, -1, dtype=np.int8)
    patient_sets: dict[int, set[int]] = {}
    fold_audit: dict[str, dict[str, object]] = {}
    for fold in (0, 1, 2, 3):
        rows = np.asarray(rows_by_fold[fold])
        if (
            rows.ndim != 1
            or rows.size == 0
            or rows.dtype.kind not in "iu"
            or np.any(np.diff(rows) <= 0)
            or np.any((rows < 0) | (rows >= patient_codes.size))
        ):
            raise ValueError(f"fold {fold} row axis is invalid")
        if np.any(owner[rows] >= 0):
            raise ValueError("crossfit row axes overlap")
        if np.any(outer_folds[rows] == int(excluded_outer_fold)):
            raise ValueError("crossfit row axis contains excluded outer rows")
        owner[rows] = np.int8(fold)
        patient_sets[fold] = set(int(value) for value in np.unique(patient_codes[rows]))
        fold_audit[str(fold)] = {
            "rows": int(rows.size),
            "patients": len(patient_sets[fold]),
            "timeline_outer_values": sorted(
                int(value) for value in np.unique(outer_folds[rows])
            ),
        }
    patient_overlap_pairs = sum(
        len(patient_sets[left] & patient_sets[right])
        for left in range(4)
        for right in range(left + 1, 4)
    )
    if patient_overlap_pairs:
        raise ValueError("one patient appears in multiple crossfit folds")
    expected = outer_folds != int(excluded_outer_fold)
    if not np.array_equal(owner >= 0, expected):
        raise ValueError("crossfit axes do not form the complete outer-training union")
    return {
        "schema_version": "convnext1d_crossfit_axis_audit_v1",
        "folds": fold_audit,
        "union_rows": int(np.sum(owner >= 0)),
        "union_patients": len(set().union(*patient_sets.values())),
        "union_exact": True,
        "patient_overlap_pairs": 0,
        "excluded_outer_fold": int(excluded_outer_fold),
        "excluded_outer_rows": 0,
    }


def validate_fold_sequence_boundaries_v1(
    row_indices: np.ndarray,
    *,
    timeline_record_codes: np.ndarray,
) -> dict[str, object]:
    rows = np.asarray(row_indices)
    record_codes = np.asarray(timeline_record_codes)
    if (
        record_codes.ndim != 1
        or rows.ndim != 1
        or rows.size == 0
        or rows.dtype.kind not in "iu"
        or np.any(np.diff(rows) <= 0)
        or np.any((rows < 0) | (rows >= record_codes.size))
        or record_codes.dtype.kind not in "iu"
        or np.any(record_codes < 0)
    ):
        raise ValueError("record-bound row axis is invalid")
    selected_codes = np.unique(record_codes[rows]).astype(np.int64)
    total_counts = np.bincount(record_codes.astype(np.int64))
    selected_counts = np.bincount(
        record_codes[rows].astype(np.int64), minlength=total_counts.size
    )
    if np.any(selected_counts[selected_codes] != total_counts[selected_codes]):
        raise ValueError("fold row axis must contain complete records")
    return {
        "schema_version": "convnext1d_sequence_boundary_audit_v1",
        "rows": int(rows.size),
        "records": int(selected_codes.size),
        "complete_records": True,
    }


def probability_quantile_grid_v1(
    probabilities: np.ndarray, *, quantile_points: int = 17
) -> tuple[float, ...]:
    scores = np.asarray(probabilities)
    if (
        scores.ndim != 1
        or scores.size == 0
        or quantile_points < 5
        or not np.isfinite(scores).all()
        or np.any((scores < 0.0) | (scores > 1.0))
    ):
        raise ValueError("probability threshold source is invalid")
    quantiles = np.linspace(0.5, 0.999, int(quantile_points), dtype=np.float64)
    values = np.quantile(scores.astype(np.float64), quantiles, method="linear")
    minimum = float(np.min(scores))
    maximum = float(np.max(scores))
    lower = max(1e-12, float(np.nextafter(minimum, -math.inf)))
    upper = min(1.0 - 1e-12, float(np.nextafter(maximum, math.inf)))
    grid = {lower, upper, *(float(value) for value in values)}
    return tuple(sorted(value for value in grid if 0.0 < value < 1.0))


def select_threshold_metric_v1(
    metric_rows: Sequence[Mapping[str, float]],
    *,
    minimum_event_sensitivity: float,
    maximum_duty_cycle: float,
) -> dict[str, object]:
    if (
        not metric_rows
        or not 0.0 <= minimum_event_sensitivity <= 1.0
        or not 0.0 <= maximum_duty_cycle <= 1.0
    ):
        raise ValueError("threshold selection contract is invalid")
    normalized: list[dict[str, float]] = []
    for raw in metric_rows:
        row = {
            key: float(raw[key])
            for key in (
                "threshold",
                "event_sensitivity",
                "false_alarms_per_hour",
                "duty_cycle",
            )
        }
        if (
            not np.isfinite(list(row.values())).all()
            or not 0.0 <= row["threshold"] <= 1.0
            or not 0.0 <= row["event_sensitivity"] <= 1.0
            or row["false_alarms_per_hour"] < 0.0
            or not 0.0 <= row["duty_cycle"] <= 1.0
        ):
            raise ValueError("threshold metric row is invalid")
        normalized.append(row)
    feasible = [
        row
        for row in normalized
        if row["event_sensitivity"] >= minimum_event_sensitivity
        and row["duty_cycle"] <= maximum_duty_cycle
    ]
    if feasible:
        selected = min(
            feasible,
            key=lambda row: (
                row["false_alarms_per_hour"],
                row["duty_cycle"],
                -row["event_sensitivity"],
                -row["threshold"],
            ),
        )
        policy = "joint_gate_min_fa_then_duty_then_max_sensitivity_threshold_v1"
        gate_passed = True
    else:
        duty_feasible = [
            row for row in normalized if row["duty_cycle"] <= maximum_duty_cycle
        ]
        pool = duty_feasible or normalized
        selected = max(
            pool,
            key=lambda row: (
                row["event_sensitivity"],
                -row["false_alarms_per_hour"],
                -row["duty_cycle"],
                row["threshold"],
            ),
        )
        policy = "controlled_fallback_max_sensitivity_then_min_fa_duty_v1"
        gate_passed = False
    return {
        **selected,
        "minimum_event_sensitivity": float(minimum_event_sensitivity),
        "maximum_duty_cycle": float(maximum_duty_cycle),
        "joint_gate_passed": gate_passed,
        "fallback_used": not gate_passed,
        "selection_policy": policy,
    }


def estimate_calibration_peak_bytes_v1(
    *, total_rows: int, largest_fold_rows: int, chunk_rows: int
) -> dict[str, int]:
    if total_rows < 1 or not 1 <= largest_fold_rows <= total_rows or chunk_rows < 1:
        raise ValueError("calibration memory dimensions are invalid")
    pooled_axes_and_outputs = total_rows * (8 + 4 + 1 + 1)
    largest_fold_temporary = largest_fold_rows * 4
    optimizer_chunk = chunk_rows * (8 * 6 + 1)
    fixed_overhead = 16 * 1024 * 1024
    return {
        "schema_version": "convnext1d_calibration_memory_estimate_v1",
        "estimated_peak_bytes": int(
            pooled_axes_and_outputs
            + largest_fold_temporary
            + optimizer_chunk
            + fixed_overhead
        ),
        "total_rows": int(total_rows),
        "largest_fold_rows": int(largest_fold_rows),
        "chunk_rows": int(chunk_rows),
        "copies_of_full_probability_matrix": 0,
    }


def _file_state(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return int(stat.st_size), int(stat.st_mtime_ns)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_selected_train_events_v1(
    events_csv: str | Path,
    *,
    expected_sha256: str,
    selected_records: Mapping[str, tuple[str, int, float]],
    known_record_patients: Mapping[str, str],
) -> tuple[list[Interval], dict[str, object]]:
    """Load official intervals only for selected records after authenticating the file.

    Identity columns are checked for every row.  Numeric interval fields are
    converted and validated only after a record is known to be selected, so
    excluded-outer interval values never enter calibration or evaluation.
    """

    path = Path(events_csv)
    if not path.is_file():
        raise ValueError("train event truth CSV is missing")
    selected = {
        str(record): (str(patient), int(code), float(duration))
        for record, (patient, code, duration) in selected_records.items()
    }
    known = {str(record): str(patient) for record, patient in known_record_patients.items()}
    if (
        not selected
        or not set(selected).issubset(known)
        or any(
            not patient
            or code < 0
            or not math.isfinite(duration)
            or duration <= 0.0
            or known[record] != patient
            for record, (patient, code, duration) in selected.items()
        )
    ):
        raise ValueError("selected event record binding is invalid")
    before = _file_state(path)
    source_bytes = path.read_bytes()
    actual_sha256 = _sha256_bytes(source_bytes)
    if actual_sha256 != str(expected_sha256).lower():
        raise ValueError("train event truth fingerprint mismatch")
    parsed: list[tuple[str, int, float, float]] = []
    selected_rows = 0
    skipped_rows = 0
    with io.StringIO(source_bytes.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != TRAIN_EVENT_COLUMNS_V1:
            raise ValueError("train event truth columns are not the frozen schema")
        for line_number, row in enumerate(reader, start=2):
            if row.get("split") != "train":
                raise ValueError(f"event truth row {line_number} is not train")
            patient = str(row.get("patient_id", ""))
            record = str(row.get("record_id", ""))
            token = str(row.get("patient_token", ""))
            if (
                record not in known
                or known[record] != patient
                or not token
                or patient != f"tusz::{token}"
            ):
                raise ValueError(
                    f"event truth row {line_number} is outside the known identity universe"
                )
            binding = selected.get(record)
            if binding is None:
                skipped_rows += 1
                continue
            selected_rows += 1
            _bound_patient, record_code, record_duration = binding
            try:
                ordinal = int(row["event_ordinal"])
                start = float(row["start_seconds"])
                stop = float(row["stop_seconds"])
                duration = float(row["duration_seconds"])
                coverage = float(row["record_coverage"])
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(
                    f"selected event truth row {line_number} is not numeric"
                ) from error
            if (
                ordinal < 1
                or not np.isfinite([start, stop, duration, coverage]).all()
                or start < 0.0
                or stop <= start
                or stop > record_duration + 1e-9
                or abs((stop - start) - duration) > 1e-6
                or coverage < 0.0
                or coverage > 1.0
                or abs(coverage - duration / record_duration) > 1e-6
                or str(row.get("event_class", ""))
                not in {"regular", "short", "near_full_record"}
            ):
                raise ValueError(
                    f"selected event truth row {line_number} has an invalid interval"
                )
            parsed.append((record, ordinal, start, stop))
    if not parsed:
        raise ValueError("selected train event truth is empty")
    if len({(record, ordinal) for record, ordinal, _, _ in parsed}) != len(parsed):
        raise ValueError("selected event truth contains duplicate ordinals")
    ordinals_by_record: dict[str, list[int]] = {}
    for record, ordinal, _start, _stop in parsed:
        ordinals_by_record.setdefault(record, []).append(ordinal)
    if any(
        sorted(ordinals) != list(range(1, len(ordinals) + 1))
        for ordinals in ordinals_by_record.values()
    ):
        raise ValueError("selected event ordinals are not contiguous")
    parsed.sort(key=lambda value: (value[0], value[2], value[3], value[1]))
    merged: list[Interval] = []
    for record, _ordinal, start, stop in parsed:
        record_code = selected[record][1]
        interval = Interval(str(record_code), start, stop)
        if (
            merged
            and merged[-1].record_id == interval.record_id
            and interval.start_seconds <= merged[-1].end_seconds
        ):
            previous = merged[-1]
            merged[-1] = Interval(
                interval.record_id,
                previous.start_seconds,
                max(previous.end_seconds, interval.end_seconds),
            )
        else:
            merged.append(interval)
    if _file_state(path) != before or _sha256_bytes(path.read_bytes()) != actual_sha256:
        raise ValueError("train event truth changed during selected loading")
    return merged, {
        "schema_version": "selected_train_event_truth_audit_v1",
        "source_sha256": actual_sha256,
        "selected_records": len(selected),
        "selected_rows": int(selected_rows),
        "skipped_rows": int(skipped_rows),
        "merged_events": len(merged),
        "skipped_interval_values_used": False,
        "excluded_outer_truth_used": False,
    }


__all__ = [
    "CrossFitRouteV1",
    "PlattScalerV1",
    "apply_platt_scaler_v1",
    "build_crossfit_routes_v1",
    "estimate_calibration_peak_bytes_v1",
    "fit_platt_scaler_v1",
    "load_selected_train_events_v1",
    "probability_quantile_grid_v1",
    "select_threshold_metric_v1",
    "validate_crossfit_axes_v1",
    "validate_fold_sequence_boundaries_v1",
]
