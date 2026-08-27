"""Teacher-aligned fine-tuning plans for ConvNeXt1D hard negatives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .convnext1d_end_to_end import TrainingSamplePlan
from .convnext1d_end_to_end_hard_negative_v3 import (
    ModelNativeHardNegativeConfigV3,
    build_model_native_hard_negative_plan_v3,
)


@dataclass(frozen=True)
class TeacherAlignedFineTuneConfigV3:
    seed: int = 43
    negative_budget_fraction: float = 0.40
    hard_fraction_within_budget: float = 0.50
    max_hard_negative_per_record: int = 4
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
            raise ValueError("teacher-aligned integer settings must be integers")
        if self.max_hard_negative_per_record <= 0 or any(
            value < 0 for value in integers[2:]
        ):
            raise ValueError("teacher-aligned caps, spacing and guards are invalid")
        fractions = (self.negative_budget_fraction, self.hard_fraction_within_budget)
        if any(
            not np.isfinite(value) or value <= 0 or value >= 1
            for value in fractions
        ):
            raise ValueError("teacher-aligned fractions must be in (0, 1)")


@dataclass(frozen=True)
class TeacherAlignedFineTunePlanV3:
    plan: TrainingSamplePlan
    hard_negative_rows: np.ndarray
    background_negative_rows: np.ndarray
    audit: Mapping[str, object]


def _record_diverse_subset(
    rows: np.ndarray,
    record_codes: np.ndarray,
    *,
    target: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    records = np.unique(record_codes[rows])
    record_order = records[rng.permutation(records.size)]
    first_pass: list[int] = []
    remainder: list[int] = []
    for code in record_order.tolist():
        local = rows[record_codes[rows] == code]
        local = local[rng.permutation(local.size)]
        first_pass.append(int(local[0]))
        remainder.extend(int(row) for row in local[1:])
    selected = first_pass[:target]
    if len(selected) < target:
        remaining = np.asarray(remainder, dtype=np.int64)
        if remaining.size:
            remaining = remaining[rng.permutation(remaining.size)]
        selected.extend(int(row) for row in remaining[: target - len(selected)])
    if len(selected) != target or len(selected) != len(set(selected)):
        raise RuntimeError("teacher-aligned negative reduction missed its exact budget")
    return np.asarray(selected, dtype=np.int64)


def build_teacher_aligned_finetune_plan_v3(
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
    config: TeacherAlignedFineTuneConfigV3 = TeacherAlignedFineTuneConfigV3(),
) -> TeacherAlignedFineTunePlanV3:
    """Build a smaller second-stage plan for a warm-started teacher.

    All event-balanced positive endpoints are retained.  The negative budget
    is reduced before half of that budget is replaced with teacher-aligned
    hard negatives.  This plan is invalid as a random-initialization plan; the
    audit records the warm-start requirement explicitly.
    """

    labels_i = np.asarray(labels)
    record_i = np.asarray(record_codes)
    base_rows = np.asarray(base_plan.row_indices)
    base_weights = np.asarray(base_plan.sample_weights)
    if (
        labels_i.ndim != 1
        or record_i.shape != labels_i.shape
        or base_rows.ndim != 1
        or base_weights.shape != base_rows.shape
        or base_rows.size == 0
        or np.any((base_rows < 0) | (base_rows >= labels_i.size))
        or not np.isin(labels_i, (0, 1)).all()
        or not np.isfinite(base_weights).all()
        or np.any(base_weights <= 0)
    ):
        raise ValueError("teacher-aligned base plan or timeline is invalid")
    base_rows = base_rows.astype(np.int64, copy=False)
    record_i = record_i.astype(np.int64, copy=False)
    positive_mask = labels_i[base_rows] == 1
    positive_rows = base_rows[positive_mask]
    positive_weights = base_weights[positive_mask].astype(np.float32, copy=False)
    negative_rows = base_rows[~positive_mask]
    if positive_rows.size == 0 or negative_rows.size < 2:
        raise ValueError("teacher-aligned base plan must contain both classes")
    fine_tune_negative_count = int(
        round(negative_rows.size * config.negative_budget_fraction)
    )
    fine_tune_negative_count = min(
        negative_rows.size, max(2, fine_tune_negative_count)
    )
    reduced_negatives = _record_diverse_subset(
        negative_rows,
        record_i,
        target=fine_tune_negative_count,
        seed=config.seed,
    )
    reduced_plan = TrainingSamplePlan(
        row_indices=np.concatenate([positive_rows, reduced_negatives]).astype(
            np.int64, copy=False
        ),
        sample_weights=np.concatenate(
            [positive_weights, np.ones(reduced_negatives.size, dtype=np.float32)]
        ),
        provenance=tuple(base_plan.provenance)
        + (
            f"teacher_aligned_negative_budget_fraction_{config.negative_budget_fraction:.3f}",
            "warm_start_only_finetune_plan_v3",
        ),
    )
    mined = build_model_native_hard_negative_plan_v3(
        labels,
        patient_codes,
        record_codes,
        outer_folds,
        base_plan=reduced_plan,
        teacher_row_indices=teacher_row_indices,
        teacher_probabilities=teacher_probabilities,
        train_patient_codes=train_patient_codes,
        held_patient_codes=held_patient_codes,
        config=ModelNativeHardNegativeConfigV3(
            seed=config.seed,
            hard_negative_fraction=config.hard_fraction_within_budget,
            max_hard_negative_per_record=config.max_hard_negative_per_record,
            min_hard_negative_spacing_seconds=config.min_hard_negative_spacing_seconds,
            pre_event_guard_seconds=config.pre_event_guard_seconds,
            post_event_guard_seconds=config.post_event_guard_seconds,
        ),
    )
    audit = dict(mined.audit)
    audit.update(
        {
            "schema_version": "convnext1d_teacher_aligned_finetune_audit_v3",
            "warm_start_required": True,
            "original_positive_rows": int(positive_rows.size),
            "original_negative_rows": int(negative_rows.size),
            "fine_tune_positive_rows": int(positive_rows.size),
            "fine_tune_negative_rows": int(fine_tune_negative_count),
            "negative_budget_fraction_realized": float(
                fine_tune_negative_count / negative_rows.size
            ),
            "hard_fraction_within_budget": float(
                mined.hard_negative_rows.size / fine_tune_negative_count
            ),
        }
    )
    return TeacherAlignedFineTunePlanV3(
        plan=mined.plan,
        hard_negative_rows=mined.hard_negative_rows,
        background_negative_rows=mined.background_negative_rows,
        audit=audit,
    )


__all__ = [
    "TeacherAlignedFineTuneConfigV3",
    "TeacherAlignedFineTunePlanV3",
    "build_teacher_aligned_finetune_plan_v3",
]
