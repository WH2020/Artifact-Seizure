"""Train-only model-native hard-negative sampling for pure ConvNeXt1D v3."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Mapping

import numpy as np

from .convnext1d_end_to_end import TrainingSamplePlan


@dataclass(frozen=True)
class ModelNativeHardNegativeConfigV3:
    """Controls a budget-neutral replacement of background negatives."""

    seed: int = 43
    hard_negative_fraction: float = 0.60
    max_hard_negative_per_record: int = 8
    min_hard_negative_spacing_seconds: int = 10
    pre_event_guard_seconds: int = 30
    post_event_guard_seconds: int = 60

    def __post_init__(self) -> None:
        integers = (
            self.seed,
            self.max_hard_negative_per_record,
            self.min_hard_negative_spacing_seconds,
            self.pre_event_guard_seconds,
            self.post_event_guard_seconds,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in integers):
            raise ValueError("hard-negative integer settings must be integers")
        if self.max_hard_negative_per_record <= 0:
            raise ValueError("hard-negative per-record cap must be positive")
        if any(value < 0 for value in integers[2:]):
            raise ValueError("hard-negative spacing and guards must be nonnegative")
        if (
            not np.isfinite(self.hard_negative_fraction)
            or self.hard_negative_fraction <= 0
            or self.hard_negative_fraction > 1
        ):
            raise ValueError("hard-negative fraction must be in (0, 1]")


@dataclass(frozen=True)
class ModelNativeHardNegativePlanV3:
    plan: TrainingSamplePlan
    hard_negative_rows: np.ndarray
    background_negative_rows: np.ndarray
    audit: Mapping[str, object]


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _sha256_axis(value: np.ndarray, dtype: str) -> str:
    canonical = np.asarray(value, dtype=np.dtype(dtype))
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _score_summary(value: np.ndarray) -> dict[str, float | int]:
    scores = np.asarray(value, dtype=np.float64)
    if scores.size == 0:
        return {"count": 0}
    quantiles = np.quantile(scores, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "count": int(scores.size),
        "minimum": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "maximum": float(quantiles[4]),
        "mean": float(np.mean(scores)),
    }


def _record_groups(rows: np.ndarray, record_codes: np.ndarray) -> list[np.ndarray]:
    codes = record_codes[rows]
    boundaries = np.flatnonzero(np.diff(codes) != 0) + 1
    groups = [group for group in np.split(np.arange(rows.size), boundaries) if group.size]
    for group in groups:
        global_rows = rows[group]
        if np.any(np.diff(global_rows) != 1) or np.unique(codes[group]).size != 1:
            raise ValueError("inner-train timeline is not record-contiguous")
    return groups


def _guarded_negative_positions(
    labels: np.ndarray,
    eligible_rows: np.ndarray,
    groups: list[np.ndarray],
    *,
    pre_seconds: int,
    post_seconds: int,
) -> np.ndarray:
    guarded = np.zeros(eligible_rows.size, dtype=bool)
    eligible_labels = labels[eligible_rows]
    for group in groups:
        local = eligible_labels[group]
        changes = np.diff(np.pad(local, (1, 1), constant_values=0))
        starts = np.flatnonzero(changes == 1)
        stops = np.flatnonzero(changes == -1)
        if starts.size != stops.size:
            raise RuntimeError("positive-run boundary extraction failed")
        for start, stop in zip(starts.tolist(), stops.tolist()):
            guard_start = max(0, int(start) - pre_seconds)
            guard_stop = min(local.size, int(stop) + post_seconds)
            guarded[group[guard_start:guard_stop]] = True
    return guarded & (eligible_labels == 0)


def _choose_background_rows(
    base_negative_rows: np.ndarray,
    record_codes: np.ndarray,
    *,
    target: int,
    seed: int,
) -> np.ndarray:
    if target == 0:
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    records = np.unique(record_codes[base_negative_rows])
    record_order = records[rng.permutation(records.size)]
    selected: list[int] = []
    remaining: list[int] = []
    for code in record_order.tolist():
        rows = base_negative_rows[record_codes[base_negative_rows] == code]
        rows = rows[rng.permutation(rows.size)]
        selected.append(int(rows[0]))
        remaining.extend(int(row) for row in rows[1:])
    if len(selected) > target:
        selected = selected[:target]
    elif len(selected) < target:
        remaining_array = np.asarray(remaining, dtype=np.int64)
        if remaining_array.size:
            remaining_array = remaining_array[rng.permutation(remaining_array.size)]
        selected.extend(int(row) for row in remaining_array[: target - len(selected)])
    if len(selected) != target or len(selected) != len(set(selected)):
        raise RuntimeError("background-negative selection did not meet its exact budget")
    return np.asarray(selected, dtype=np.int64)


def build_model_native_hard_negative_plan_v3(
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    outer_folds: np.ndarray,
    *,
    base_plan: TrainingSamplePlan,
    teacher_row_indices: np.ndarray,
    teacher_probabilities: np.ndarray,
    train_patient_codes: set[int],
    held_patient_codes: set[int],
    config: ModelNativeHardNegativeConfigV3 = ModelNativeHardNegativeConfigV3(),
) -> ModelNativeHardNegativePlanV3:
    """Replace background negatives with high-scoring train-only negatives.

    The teacher axis must be the complete timeline of the inner-training
    patients.  Positive endpoints and the total negative budget from
    ``base_plan`` are preserved exactly.  No threshold or held score is used.
    """

    columns = [
        np.asarray(labels),
        np.asarray(patient_codes),
        np.asarray(record_codes),
        np.asarray(outer_folds),
    ]
    if any(column.ndim != 1 for column in columns) or len(
        {column.size for column in columns}
    ) != 1:
        raise ValueError("hard-negative timeline columns must be aligned vectors")
    if columns[0].size == 0 or not np.isin(columns[0], (0, 1)).all():
        raise ValueError("hard-negative labels must be nonempty and binary")
    labels_i = columns[0].astype(np.int8, copy=False)
    patient_i = columns[1].astype(np.int64, copy=False)
    record_i = columns[2].astype(np.int64, copy=False)
    outer_i = columns[3].astype(np.int64, copy=False)
    if (
        np.any(patient_i < 0)
        or np.any(record_i < 0)
        or np.any((outer_i < 0) | (outer_i > 4))
    ):
        raise ValueError("hard-negative identity or fold columns are invalid")

    train = {int(value) for value in train_patient_codes}
    held = {int(value) for value in held_patient_codes}
    if not train or not held or train & held:
        raise ValueError("hard-negative train/held patient sets are invalid")
    eligible_rows = np.flatnonzero(
        np.isin(patient_i, np.fromiter(sorted(train), dtype=np.int64))
    ).astype(np.int64, copy=False)
    if eligible_rows.size == 0:
        raise ValueError("hard-negative inner-train axis is empty")
    groups = _record_groups(eligible_rows, record_i)
    for group in groups:
        rows = eligible_rows[group]
        if np.unique(patient_i[rows]).size != 1 or np.unique(outer_i[rows]).size != 1:
            raise ValueError("hard-negative record crosses patient or fold boundaries")

    teacher_rows = np.asarray(teacher_row_indices)
    teacher_scores = np.asarray(teacher_probabilities)
    if (
        teacher_rows.ndim != 1
        or teacher_scores.ndim != 1
        or teacher_rows.shape != teacher_scores.shape
        or not np.issubdtype(teacher_rows.dtype, np.integer)
        or not np.array_equal(teacher_rows.astype(np.int64, copy=False), eligible_rows)
    ):
        raise ValueError("teacher scores must cover the complete inner-train axis exactly")
    teacher_scores = teacher_scores.astype(np.float32, copy=False)
    if (
        not np.isfinite(teacher_scores).all()
        or np.any(teacher_scores < 0)
        or np.any(teacher_scores > 1)
    ):
        raise ValueError("teacher scores must be finite probabilities in [0, 1]")

    if not isinstance(base_plan, TrainingSamplePlan):
        raise TypeError("hard-negative base plan must be a TrainingSamplePlan")
    base_rows = np.asarray(base_plan.row_indices)
    base_weights = np.asarray(base_plan.sample_weights)
    if (
        base_rows.ndim != 1
        or base_weights.shape != base_rows.shape
        or base_rows.size == 0
        or not np.issubdtype(base_rows.dtype, np.integer)
        or np.any((base_rows < 0) | (base_rows >= labels_i.size))
        or np.unique(base_rows).size != base_rows.size
        or not np.isfinite(base_weights).all()
        or np.any(base_weights <= 0)
    ):
        raise ValueError("hard-negative base plan is invalid")
    base_rows = base_rows.astype(np.int64, copy=False)
    if np.any(np.isin(patient_i[base_rows], np.fromiter(sorted(held), dtype=np.int64))):
        raise ValueError("hard-negative base plan contains a held patient row")
    if not np.isin(patient_i[base_rows], np.fromiter(sorted(train), dtype=np.int64)).all():
        raise ValueError("hard-negative base plan contains a non-training patient row")
    positive_mask = labels_i[base_rows] == 1
    base_positive_rows = base_rows[positive_mask]
    base_positive_weights = base_weights[positive_mask].astype(np.float32, copy=False)
    base_negative_rows = base_rows[~positive_mask]
    if base_positive_rows.size == 0 or base_negative_rows.size == 0:
        raise ValueError("hard-negative base plan must contain both classes")

    hard_target = int(round(base_negative_rows.size * config.hard_negative_fraction))
    hard_target = min(base_negative_rows.size, max(1, hard_target))
    background_target = int(base_negative_rows.size - hard_target)
    background_rows = _choose_background_rows(
        base_negative_rows,
        record_i,
        target=background_target,
        seed=config.seed,
    )

    guarded = _guarded_negative_positions(
        labels_i,
        eligible_rows,
        groups,
        pre_seconds=config.pre_event_guard_seconds,
        post_seconds=config.post_event_guard_seconds,
    )
    candidate_mask = (labels_i[eligible_rows] == 0) & ~guarded
    if background_rows.size:
        background_positions = np.searchsorted(eligible_rows, background_rows)
        if not np.array_equal(eligible_rows[background_positions], background_rows):
            raise RuntimeError("background negatives are outside the teacher axis")
        candidate_mask[background_positions] = False
    candidate_positions = np.flatnonzero(candidate_mask)
    candidate_rows = eligible_rows[candidate_positions]
    candidate_scores = teacher_scores[candidate_positions]
    order = np.lexsort((candidate_rows, -candidate_scores.astype(np.float64)))

    selected_hard: list[int] = []
    selected_by_record: dict[int, list[int]] = {}
    for index in order.tolist():
        row = int(candidate_rows[index])
        code = int(record_i[row])
        record_rows = selected_by_record.setdefault(code, [])
        if len(record_rows) >= config.max_hard_negative_per_record:
            continue
        if config.min_hard_negative_spacing_seconds and any(
            abs(row - previous) < config.min_hard_negative_spacing_seconds
            for previous in record_rows
        ):
            continue
        record_rows.append(row)
        selected_hard.append(row)
        if len(selected_hard) == hard_target:
            break
    if len(selected_hard) != hard_target:
        raise RuntimeError(
            "hard-negative candidate pool cannot satisfy the requested exact budget"
        )
    hard_rows = np.asarray(selected_hard, dtype=np.int64)
    if (
        np.unique(hard_rows).size != hard_rows.size
        or np.intersect1d(hard_rows, background_rows).size
        or np.any(labels_i[hard_rows] != 0)
    ):
        raise RuntimeError("hard-negative selection produced duplicate or invalid rows")

    output_rows = np.concatenate(
        [base_positive_rows, background_rows, hard_rows]
    ).astype(np.int64, copy=False)
    output_weights = np.concatenate(
        [
            base_positive_weights,
            np.ones(background_rows.size + hard_rows.size, dtype=np.float32),
        ]
    )
    if (
        np.unique(output_rows).size != output_rows.size
        or np.sum(labels_i[output_rows] == 1) != base_positive_rows.size
        or np.sum(labels_i[output_rows] == 0) != base_negative_rows.size
        or np.any(np.isin(patient_i[output_rows], np.fromiter(sorted(held), dtype=np.int64)))
    ):
        raise RuntimeError("hard-negative plan did not preserve its class or isolation budget")

    hard_positions = np.searchsorted(eligible_rows, hard_rows)
    background_positions = np.searchsorted(eligible_rows, background_rows)
    hard_scores = teacher_scores[hard_positions]
    background_scores = teacher_scores[background_positions]
    hard_record_counts = [len(value) for value in selected_by_record.values() if value]
    audit: dict[str, object] = {
        "schema_version": "convnext1d_model_native_hard_negative_audit_v3",
        "teacher_scope": "inner_train_complete_timeline_only",
        "candidate_gate_used": False,
        "xgboost_scores_used": False,
        "teacher_timeline_rows": int(eligible_rows.size),
        "teacher_row_sha256": _sha256_axis(eligible_rows, "<i8"),
        "teacher_probability_sha256": _sha256_axis(teacher_scores, "<f4"),
        "base_positive_rows": int(base_positive_rows.size),
        "base_negative_rows": int(base_negative_rows.size),
        "background_negative_rows": int(background_rows.size),
        "hard_negative_rows": int(hard_rows.size),
        "hard_negative_fraction_realized": float(hard_rows.size / base_negative_rows.size),
        "eligible_hard_negative_rows": int(candidate_rows.size),
        "guard_excluded_negative_rows": int(np.count_nonzero(guarded)),
        "hard_negative_records": int(len(hard_record_counts)),
        "max_selected_hard_negatives_per_record": int(max(hard_record_counts, default=0)),
        "hard_negative_score": _score_summary(hard_scores),
        "background_negative_score": _score_summary(background_scores),
        "config": {
            "seed": int(config.seed),
            "hard_negative_fraction": float(config.hard_negative_fraction),
            "max_hard_negative_per_record": int(config.max_hard_negative_per_record),
            "min_hard_negative_spacing_seconds": int(
                config.min_hard_negative_spacing_seconds
            ),
            "pre_event_guard_seconds": int(config.pre_event_guard_seconds),
            "post_event_guard_seconds": int(config.post_event_guard_seconds),
        },
    }
    if hard_scores.size and background_scores.size:
        audit["hard_minus_background_median_score"] = float(
            np.median(hard_scores) - np.median(background_scores)
        )

    plan = TrainingSamplePlan(
        row_indices=_readonly(output_rows.copy()),
        sample_weights=_readonly(output_weights.astype(np.float32, copy=True)),
        provenance=tuple(base_plan.provenance)
        + (
            "model_native_teacher_inner_train_complete_timeline_v3",
            f"hard_negative_fraction_{config.hard_negative_fraction:.3f}",
            "positive_and_negative_budgets_preserved_v3",
            "no_xgboost_candidate_gate_v3",
        ),
    )
    return ModelNativeHardNegativePlanV3(
        plan=plan,
        hard_negative_rows=_readonly(hard_rows.copy()),
        background_negative_rows=_readonly(background_rows.copy()),
        audit=audit,
    )


__all__ = [
    "ModelNativeHardNegativeConfigV3",
    "ModelNativeHardNegativePlanV3",
    "build_model_native_hard_negative_plan_v3",
]
