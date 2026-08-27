"""Event-balanced train-only timeline sampling for pure ConvNeXt1D v3."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .convnext1d_end_to_end import TrainingSamplePlan


@dataclass(frozen=True)
class EventBalancedSamplingConfigV3:
    seed: int = 42
    positive_samples_per_run: int = 3
    max_negative_per_record: int = 24
    background_negative_per_record: int = 1
    negative_to_positive_ratio: float = 2.0
    short_event_weight: float = 2.0
    medium_event_weight: float = 1.5

    def __post_init__(self) -> None:
        integers = (
            self.positive_samples_per_run,
            self.max_negative_per_record,
            self.background_negative_per_record,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in integers
        ):
            raise ValueError("event-balanced sampling counts must be nonnegative integers")
        if self.positive_samples_per_run <= 0 or self.max_negative_per_record <= 0:
            raise ValueError("event-balanced positive/negative caps must be positive")
        if self.background_negative_per_record > self.max_negative_per_record:
            raise ValueError("background negative count exceeds the record cap")
        if (
            not np.isfinite(self.negative_to_positive_ratio)
            or self.negative_to_positive_ratio < 0
            or not np.isfinite(self.short_event_weight)
            or not np.isfinite(self.medium_event_weight)
            or self.short_event_weight < 1
            or self.medium_event_weight < 1
        ):
            raise ValueError("event-balanced sampling ratios or weights are invalid")


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _positive_runs(labels: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    cursor = 0
    while cursor < labels.size:
        if labels[cursor] == 0:
            cursor += 1
            continue
        stop = cursor + 1
        while stop < labels.size and labels[stop] == 1:
            stop += 1
        runs.append((cursor, stop))
        cursor = stop
    return runs


def _run_anchors(start: int, stop: int, count: int) -> np.ndarray:
    length = stop - start
    selected = min(length, count)
    if selected == 1:
        return np.asarray([start + length // 2], dtype=np.int64)
    anchors = np.rint(
        np.linspace(start, stop - 1, selected, dtype=np.float64)
    ).astype(np.int64)
    anchors = np.unique(anchors)
    if anchors.size != selected:
        raise RuntimeError("event-balanced run anchors are not unique")
    return anchors


def build_event_balanced_sample_plan_v3(
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    outer_folds: np.ndarray,
    *,
    train_patient_codes: set[int],
    held_patient_codes: set[int],
    config: EventBalancedSamplingConfigV3 = EventBalancedSamplingConfigV3(),
) -> TrainingSamplePlan:
    """Guarantee causal endpoint coverage for every positive run.

    A run receives up to ``positive_samples_per_run`` uniformly spaced
    endpoints.  This keeps the positive sample count near the v2 budget while
    preventing long events in a record from consuming every positive slot.
    Negatives remain record-local and deterministic.
    """

    arrays = [
        np.asarray(labels),
        np.asarray(patient_codes),
        np.asarray(record_codes),
        np.asarray(outer_folds),
    ]
    if any(value.ndim != 1 for value in arrays) or len({value.size for value in arrays}) != 1:
        raise ValueError("event-balanced timeline columns must be aligned vectors")
    if arrays[0].size == 0 or not np.isin(arrays[0], (0, 1)).all():
        raise ValueError("event-balanced labels must be nonempty and binary")
    train = {int(value) for value in train_patient_codes}
    held = {int(value) for value in held_patient_codes}
    if not train or train & held:
        raise ValueError("event-balanced train/held patient sets are invalid")
    labels_i = arrays[0].astype(np.int8, copy=False)
    patient_i = arrays[1].astype(np.int64, copy=False)
    record_i = arrays[2].astype(np.int64, copy=False)
    outer_i = arrays[3].astype(np.int64, copy=False)
    if (
        np.any(patient_i < 0)
        or np.any(record_i < 0)
        or np.any((outer_i < 0) | (outer_i > 4))
    ):
        raise ValueError("event-balanced identity or fold codes are invalid")
    eligible = np.isin(patient_i, np.fromiter(sorted(train), dtype=np.int64))
    eligible_rows = np.flatnonzero(eligible)
    if eligible_rows.size == 0:
        raise ValueError("event-balanced train patients contain no rows")
    eligible_records = record_i[eligible_rows]
    boundaries = np.flatnonzero(np.diff(eligible_records) != 0) + 1
    groups = [group for group in np.split(eligible_rows, boundaries) if group.size]
    rng = np.random.default_rng(config.seed)
    groups = [groups[index] for index in rng.permutation(len(groups))]
    selected_rows: list[int] = []
    selected_weights: list[float] = []
    expected_runs = 0
    covered_runs = 0
    for positions in groups:
        if (
            np.any(np.diff(positions) != 1)
            or np.unique(record_i[positions]).size != 1
            or np.unique(patient_i[positions]).size != 1
            or np.unique(outer_i[positions]).size != 1
        ):
            raise ValueError("event-balanced record crosses an identity boundary")
        local_labels = labels_i[positions]
        local_positive: list[int] = []
        local_positive_weights: list[float] = []
        runs = _positive_runs(local_labels)
        expected_runs += len(runs)
        for start, stop in runs:
            anchors = _run_anchors(
                start, stop, config.positive_samples_per_run
            )
            if anchors.size == 0:
                raise RuntimeError("event-balanced positive run has no endpoint")
            covered_runs += 1
            length = stop - start
            weight = (
                config.short_event_weight
                if length <= 10
                else config.medium_event_weight if length <= 30 else 1.0
            )
            local_positive.extend(int(value) for value in anchors)
            local_positive_weights.extend([float(weight)] * int(anchors.size))
        if len(local_positive) != len(set(local_positive)):
            raise RuntimeError("event-balanced positive endpoints are duplicated")
        desired_negative = max(
            config.background_negative_per_record,
            int(math.ceil(len(local_positive) * config.negative_to_positive_ratio)),
        )
        desired_negative = min(config.max_negative_per_record, desired_negative)
        local_negative = np.flatnonzero(local_labels == 0)
        if local_negative.size > desired_negative:
            local_negative = np.sort(
                rng.choice(local_negative, size=desired_negative, replace=False)
            )
        for local, weight in zip(local_positive, local_positive_weights):
            selected_rows.append(int(positions[local]))
            selected_weights.append(weight)
        for local in local_negative.tolist():
            selected_rows.append(int(positions[local]))
            selected_weights.append(1.0)
    if not selected_rows or expected_runs != covered_runs:
        raise RuntimeError("event-balanced sampling did not cover every positive run")
    rows = np.asarray(selected_rows, dtype=np.int64)
    weights = np.asarray(selected_weights, dtype=np.float32)
    if (
        rows.size != np.unique(rows).size
        or np.any(np.isin(patient_i[rows], np.fromiter(sorted(held), dtype=np.int64)))
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise RuntimeError("event-balanced sampling leaked or duplicated timeline rows")
    return TrainingSamplePlan(
        row_indices=_readonly(rows),
        sample_weights=_readonly(weights),
        provenance=(
            "complete_one_second_timeline_labels",
            "patient_level_train_only",
            "record_bounded_sampling",
            f"deterministic_seed_{config.seed}",
            f"up_to_{config.positive_samples_per_run}_endpoints_per_positive_run_v3",
            "positive_run_coverage_100_percent_v3",
        ),
    )


__all__ = [
    "EventBalancedSamplingConfigV3",
    "build_event_balanced_sample_plan_v3",
]
