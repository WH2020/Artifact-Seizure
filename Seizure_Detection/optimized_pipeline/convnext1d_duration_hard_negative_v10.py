"""Fold-isolated hard-negative planning for duration-recall ConvNeXt v10."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Mapping

import numpy as np

from .convnext1d_end_to_end import TrainingSamplePlan


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


@dataclass(frozen=True)
class DurationHardNegativeConfigV10:
    seed: int = 45
    hard_negative_fraction: float = 0.40
    max_hard_negative_per_record: int = 4
    max_hard_negative_per_patient: int = 32
    min_hard_negative_spacing_seconds: int = 10
    pre_event_guard_seconds: int = 30
    post_event_guard_seconds: int = 60
    hard_negative_weight: float = 1.5

    def __post_init__(self) -> None:
        integers = (
            self.seed,
            self.max_hard_negative_per_record,
            self.max_hard_negative_per_patient,
            self.min_hard_negative_spacing_seconds,
            self.pre_event_guard_seconds,
            self.post_event_guard_seconds,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in integers):
            raise ValueError("v10 hard-negative integer settings are invalid")
        if (
            self.max_hard_negative_per_record <= 0
            or self.max_hard_negative_per_patient <= 0
            or any(value < 0 for value in integers[3:])
            or not math.isfinite(float(self.hard_negative_fraction))
            or not 0.0 < float(self.hard_negative_fraction) < 1.0
            or not math.isfinite(float(self.hard_negative_weight))
            or float(self.hard_negative_weight) < 1.0
        ):
            raise ValueError("v10 hard-negative caps, fraction, guard, or weight is invalid")


@dataclass(frozen=True)
class DurationHardNegativePlanV10:
    plan: TrainingSamplePlan
    hard_negative_rows: np.ndarray
    background_negative_rows: np.ndarray
    audit: Mapping[str, object]


def _record_groups(rows: np.ndarray, record_codes: np.ndarray) -> list[np.ndarray]:
    boundaries = np.flatnonzero(np.diff(record_codes[rows]) != 0) + 1
    groups = [group for group in np.split(np.arange(rows.size), boundaries) if group.size]
    for group in groups:
        global_rows = rows[group]
        if np.any(np.diff(global_rows) != 1) or np.unique(record_codes[global_rows]).size != 1:
            raise ValueError("v10 teacher axis is not record contiguous")
    return groups


def _guarded_negative_positions(
    train_labels: np.ndarray,
    groups: list[np.ndarray],
    *,
    pre_seconds: int,
    post_seconds: int,
) -> np.ndarray:
    guarded = np.zeros(train_labels.size, dtype=bool)
    for group in groups:
        local = train_labels[group]
        changes = np.diff(np.pad(local, (1, 1), constant_values=0))
        starts = np.flatnonzero(changes == 1)
        stops = np.flatnonzero(changes == -1)
        for start, stop in zip(starts.tolist(), stops.tolist()):
            begin = max(0, int(start) - pre_seconds)
            end = min(local.size, int(stop) + post_seconds)
            guarded[group[begin:end]] = True
    return guarded & (train_labels == 0)


def _record_diverse_background(
    rows: np.ndarray,
    record_codes: np.ndarray,
    *,
    target: int,
    seed: int,
) -> np.ndarray:
    if target == 0:
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    records = np.unique(record_codes[rows])
    records = records[rng.permutation(records.size)]
    selected: list[int] = []
    remainder: list[int] = []
    for code in records.tolist():
        local = rows[record_codes[rows] == code]
        local = local[rng.permutation(local.size)]
        selected.append(int(local[0]))
        remainder.extend(int(value) for value in local[1:])
    if len(selected) > target:
        selected = selected[:target]
    elif len(selected) < target:
        rest = np.asarray(remainder, dtype=np.int64)
        if rest.size:
            rest = rest[rng.permutation(rest.size)]
        selected.extend(int(value) for value in rest[: target - len(selected)])
    if len(selected) != target or len(selected) != len(set(selected)):
        raise RuntimeError("v10 background budget cannot be met")
    return np.asarray(selected, dtype=np.int64)


def _summary(scores: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "minimum": float(np.min(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def build_duration_hard_negative_plan_v10(
    labels: object,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    outer_folds: np.ndarray,
    *,
    base_plan: TrainingSamplePlan,
    teacher_row_indices: np.ndarray,
    teacher_probabilities: np.ndarray,
    train_patient_codes: set[int],
    held_patient_codes: set[int],
    config: DurationHardNegativeConfigV10 = DurationHardNegativeConfigV10(),
) -> DurationHardNegativePlanV10:
    """Replace base negatives with high-scoring train-only, guarded examples.

    Identity columns may be scanned globally, but the label object is indexed
    only once and only with the complete folds-1/2 teacher axis.
    """

    label_ndim = getattr(labels, "ndim", None)
    label_size = getattr(labels, "size", None)
    identities = [np.asarray(patient_codes), np.asarray(record_codes), np.asarray(outer_folds)]
    if (
        label_ndim != 1
        or isinstance(label_size, bool)
        or not isinstance(label_size, (int, np.integer))
        or int(label_size) <= 0
        or any(value.ndim != 1 or value.size != int(label_size) for value in identities)
    ):
        raise ValueError("v10 timeline columns are not aligned")
    patient_i = identities[0].astype(np.int64, copy=False)
    record_i = identities[1].astype(np.int64, copy=False)
    outer_i = identities[2].astype(np.int64, copy=False)
    train = {int(value) for value in train_patient_codes}
    held = {int(value) for value in held_patient_codes}
    if (
        not train
        or not held
        or train & held
        or np.any(patient_i < 0)
        or np.any(record_i < 0)
        or np.any((outer_i < 0) | (outer_i > 4))
    ):
        raise ValueError("v10 identity or train/held partition is invalid")
    eligible = np.flatnonzero(
        np.isin(patient_i, np.fromiter(sorted(train), dtype=np.int64))
    ).astype(np.int64, copy=False)
    groups = _record_groups(eligible, record_i)
    for group in groups:
        rows = eligible[group]
        if np.unique(patient_i[rows]).size != 1 or np.unique(outer_i[rows]).size != 1:
            raise ValueError("v10 record crosses a patient or outer-fold boundary")

    teacher_rows = np.asarray(teacher_row_indices)
    teacher_scores = np.asarray(teacher_probabilities)
    if (
        teacher_rows.ndim != 1
        or teacher_scores.shape != teacher_rows.shape
        or not np.issubdtype(teacher_rows.dtype, np.integer)
        or not np.array_equal(teacher_rows.astype(np.int64, copy=False), eligible)
        or not np.isfinite(teacher_scores).all()
        or np.any((teacher_scores < 0) | (teacher_scores > 1))
    ):
        raise ValueError("v10 teacher scores must exactly cover folds 1 and 2")
    teacher_scores = teacher_scores.astype(np.float32, copy=False)
    train_labels = np.asarray(labels[eligible], dtype=np.int8)
    if train_labels.shape != eligible.shape or not np.isin(train_labels, (0, 1)).all():
        raise ValueError("v10 folds-1/2 labels are invalid")

    if not isinstance(base_plan, TrainingSamplePlan):
        raise TypeError("v10 base plan must be TrainingSamplePlan")
    base_rows = np.asarray(base_plan.row_indices)
    base_weights = np.asarray(base_plan.sample_weights)
    if (
        base_rows.ndim != 1
        or base_weights.shape != base_rows.shape
        or base_rows.size == 0
        or np.unique(base_rows).size != base_rows.size
        or not np.isfinite(base_weights).all()
        or np.any(base_weights <= 0)
        or np.any(np.isin(patient_i[base_rows], np.fromiter(sorted(held), dtype=np.int64)))
        or not np.isin(patient_i[base_rows], np.fromiter(sorted(train), dtype=np.int64)).all()
    ):
        raise ValueError("v10 base duration plan is invalid or leaked")
    base_positions = np.searchsorted(eligible, base_rows)
    if not np.array_equal(eligible[base_positions], base_rows):
        raise ValueError("v10 base rows are outside the teacher axis")
    base_labels = train_labels[base_positions]
    positive_rows = base_rows[base_labels == 1].astype(np.int64, copy=False)
    positive_weights = base_weights[base_labels == 1].astype(np.float32, copy=False)
    base_negative_rows = base_rows[base_labels == 0].astype(np.int64, copy=False)
    if positive_rows.size == 0 or base_negative_rows.size < 2:
        raise ValueError("v10 base plan must contain both classes")

    hard_target = max(1, int(round(base_negative_rows.size * config.hard_negative_fraction)))
    hard_target = min(hard_target, base_negative_rows.size - 1)
    background_target = int(base_negative_rows.size - hard_target)
    background = _record_diverse_background(
        base_negative_rows,
        record_i,
        target=background_target,
        seed=config.seed,
    )
    guarded = _guarded_negative_positions(
        train_labels,
        groups,
        pre_seconds=config.pre_event_guard_seconds,
        post_seconds=config.post_event_guard_seconds,
    )
    candidate = (train_labels == 0) & ~guarded
    if background.size:
        background_positions = np.searchsorted(eligible, background)
        candidate[background_positions] = False
    positions = np.flatnonzero(candidate)
    candidate_rows = eligible[positions]
    candidate_scores = teacher_scores[positions]
    order = np.lexsort((candidate_rows, -candidate_scores.astype(np.float64)))
    selected: list[int] = []
    by_record: dict[int, list[int]] = {}
    by_patient: dict[int, int] = {}
    for index in order.tolist():
        row = int(candidate_rows[index])
        record = int(record_i[row])
        patient = int(patient_i[row])
        record_rows = by_record.setdefault(record, [])
        if (
            len(record_rows) >= config.max_hard_negative_per_record
            or by_patient.get(patient, 0) >= config.max_hard_negative_per_patient
            or (
                config.min_hard_negative_spacing_seconds
                and any(abs(row - previous) < config.min_hard_negative_spacing_seconds for previous in record_rows)
            )
        ):
            continue
        record_rows.append(row)
        by_patient[patient] = by_patient.get(patient, 0) + 1
        selected.append(row)
        if len(selected) == hard_target:
            break
    if len(selected) != hard_target:
        raise RuntimeError("v10 capped hard-negative pool cannot meet its exact budget")
    hard = np.asarray(selected, dtype=np.int64)
    if (
        np.unique(hard).size != hard.size
        or np.intersect1d(hard, background).size
        or np.any(train_labels[np.searchsorted(eligible, hard)] != 0)
    ):
        raise RuntimeError("v10 selected invalid hard-negative rows")
    rows = np.concatenate((positive_rows, background, hard)).astype(np.int64, copy=False)
    weights = np.concatenate(
        (
            positive_weights,
            np.ones(background.size, dtype=np.float32),
            np.full(hard.size, config.hard_negative_weight, dtype=np.float32),
        )
    )
    hard_scores = teacher_scores[np.searchsorted(eligible, hard)]
    background_scores = teacher_scores[np.searchsorted(eligible, background)]
    audit: dict[str, object] = {
        "schema_version": "convnext1d_duration_hard_negative_audit_v10",
        "teacher_scope": "complete_folds_1_and_2_timeline_only",
        "teacher_rows": int(eligible.size),
        "teacher_row_sha256": hashlib.sha256(eligible.astype("<i8", copy=False).tobytes()).hexdigest(),
        "teacher_probability_sha256": hashlib.sha256(teacher_scores.astype("<f4", copy=False).tobytes()).hexdigest(),
        "positive_rows": int(positive_rows.size),
        "base_negative_rows": int(base_negative_rows.size),
        "background_negative_rows": int(background.size),
        "hard_negative_rows": int(hard.size),
        "hard_negative_fraction_realized": float(hard.size / base_negative_rows.size),
        "guard_excluded_negative_rows": int(np.count_nonzero(guarded)),
        "eligible_hard_negative_rows": int(candidate_rows.size),
        "hard_negative_records": len([rows for rows in by_record.values() if rows]),
        "hard_negative_patients": len(by_patient),
        "max_selected_per_record": max((len(value) for value in by_record.values()), default=0),
        "max_selected_per_patient": max(by_patient.values(), default=0),
        "hard_negative_score": _summary(hard_scores),
        "background_negative_score": _summary(background_scores),
        "hard_minus_background_median_score": float(np.median(hard_scores) - np.median(background_scores)),
        "sealed_label_rows_accessed": 0,
        "candidate_gate_used": False,
        "xgboost_scores_used": False,
        "config": {
            "seed": config.seed,
            "hard_negative_fraction": config.hard_negative_fraction,
            "max_hard_negative_per_record": config.max_hard_negative_per_record,
            "max_hard_negative_per_patient": config.max_hard_negative_per_patient,
            "min_hard_negative_spacing_seconds": config.min_hard_negative_spacing_seconds,
            "pre_event_guard_seconds": config.pre_event_guard_seconds,
            "post_event_guard_seconds": config.post_event_guard_seconds,
            "hard_negative_weight": config.hard_negative_weight,
        },
    }
    plan = TrainingSamplePlan(
        row_indices=_readonly(rows.copy()),
        sample_weights=_readonly(weights.astype(np.float32, copy=True)),
        provenance=tuple(base_plan.provenance)
        + (
            "complete_folds_1_and_2_model_native_hard_negatives_v10",
            "fold0_and_fold3_labels_not_indexed_for_mining_v10",
            "patient_and_record_capped_hard_negatives_v10",
        ),
    )
    return DurationHardNegativePlanV10(
        plan=plan,
        hard_negative_rows=_readonly(hard.copy()),
        background_negative_rows=_readonly(background.copy()),
        audit=audit,
    )


__all__ = [
    "DurationHardNegativeConfigV10",
    "DurationHardNegativePlanV10",
    "build_duration_hard_negative_plan_v10",
]
