"""Fold-isolated duration-aware sampling for ConvNeXt1D recall ablations.

The sampler indexes labels only after patient identities have placed a whole
record in the explicit training set.  It therefore supports a sealed fold
whose labels, waveforms, and probabilities must remain unused while assigning
more causal endpoints to events longer than ten seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


@dataclass(frozen=True)
class DurationRecallSamplingConfigV9:
    seed: int = 43
    anchors_le_10: int = 3
    anchors_10_30: int = 6
    anchors_30_60: int = 9
    anchors_gt_60: int = 12
    weight_le_10: float = 1.0
    weight_10_30: float = 1.25
    weight_30_60: float = 1.5
    weight_gt_60: float = 1.75
    max_negative_per_record: int = 32
    background_negative_per_record: int = 1
    negative_to_positive_ratio: float = 2.0

    def __post_init__(self) -> None:
        anchors = (
            self.anchors_le_10,
            self.anchors_10_30,
            self.anchors_30_60,
            self.anchors_gt_60,
        )
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or any(isinstance(value, bool) or not isinstance(value, int) for value in anchors)
            or any(value <= 0 for value in anchors)
            or tuple(sorted(anchors)) != anchors
        ):
            raise ValueError("duration anchor counts must be positive monotonic integers")
        counts = (self.max_negative_per_record, self.background_negative_per_record)
        if (
            any(isinstance(value, bool) or not isinstance(value, int) for value in counts)
            or self.max_negative_per_record <= 0
            or not 0 <= self.background_negative_per_record <= self.max_negative_per_record
        ):
            raise ValueError("duration negative sampling counts are invalid")
        weights = (
            float(self.weight_le_10),
            float(self.weight_10_30),
            float(self.weight_30_60),
            float(self.weight_gt_60),
        )
        if (
            not np.isfinite(weights).all()
            or any(value < 1.0 for value in weights)
            or tuple(sorted(weights)) != weights
            or not math.isfinite(float(self.negative_to_positive_ratio))
            or float(self.negative_to_positive_ratio) < 0.0
        ):
            raise ValueError("duration weights or negative ratio are invalid")


@dataclass(frozen=True)
class DurationRecallSamplePlanV9:
    row_indices: np.ndarray
    sample_weights: np.ndarray
    provenance: tuple[str, ...]
    audit: Mapping[str, object]


@dataclass(frozen=True)
class DurationRecallRouteV9:
    train_patients: tuple[str, ...]
    validation_patients: tuple[str, ...]
    sealed_fold0_patients: tuple[str, ...]
    outer_held_patients: tuple[str, ...]
    train_codes: frozenset[int]
    validation_codes: frozenset[int]
    sealed_fold0_codes: frozenset[int]
    outer_held_codes: frozenset[int]
    train_record_codes: frozenset[int]
    validation_record_codes: frozenset[int]
    sealed_fold0_record_codes: frozenset[int]
    outer_held_record_codes: frozenset[int]

    def to_artifact(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": "convnext1d_duration_recall_route_v9",
            "source_split": "train",
            "training_inner_folds": [1, 2],
            "validation_inner_fold": 3,
            "sealed_inner_fold": 0,
            "train_patients": list(self.train_patients),
            "validation_patients": list(self.validation_patients),
            "sealed_fold0_patients": list(self.sealed_fold0_patients),
            "outer_held_patients": list(self.outer_held_patients),
            "train_codes": sorted(self.train_codes),
            "validation_codes": sorted(self.validation_codes),
            "sealed_fold0_codes": sorted(self.sealed_fold0_codes),
            "outer_held_codes": sorted(self.outer_held_codes),
            "train_record_codes": sorted(self.train_record_codes),
            "validation_record_codes": sorted(self.validation_record_codes),
            "sealed_fold0_record_codes": sorted(self.sealed_fold0_record_codes),
            "outer_held_record_codes": sorted(self.outer_held_record_codes),
            "fold0_labels_waveforms_probabilities_accessed": False,
            "outer_held_labels_waveforms_truth_accessed": False,
            "promotable": False,
        }
        payload["route_sha256"] = _canonical_sha256(payload)
        return payload


def derive_duration_recall_route_v9(
    *,
    inner_assignment: Mapping[str, int],
    outer_training: set[str],
    outer_held: set[str],
    patient_codes: Mapping[str, int],
    record_codes: Mapping[str, Sequence[int]],
) -> DurationRecallRouteV9:
    """Use folds 1+2 for fitting, fold 3 for development, and seal fold 0."""

    assignment = {str(patient): int(fold) for patient, fold in inner_assignment.items()}
    training = {str(patient) for patient in outer_training}
    outer = {str(patient) for patient in outer_held}
    codes = {str(patient): int(code) for patient, code in patient_codes.items()}
    records = {
        str(patient): frozenset(int(code) for code in values)
        for patient, values in record_codes.items()
    }
    if (
        not training
        or not outer
        or training & outer
        or set(assignment) != training
        or set(assignment.values()) != {0, 1, 2, 3}
        or set(codes) != training | outer
        or set(records) != training | outer
        or len(set(codes.values())) != len(codes)
        or any(code < 0 for code in codes.values())
        or any(not values or any(code < 0 for code in values) for values in records.values())
    ):
        raise ValueError("duration-recall patient partition is invalid")
    flattened = [code for values in records.values() for code in values]
    if len(flattened) != len(set(flattened)):
        raise ValueError("duration-recall record codes overlap across patients")

    train = {patient for patient, fold in assignment.items() if fold in {1, 2}}
    validation = {patient for patient, fold in assignment.items() if fold == 3}
    sealed = {patient for patient, fold in assignment.items() if fold == 0}
    if not train or not validation or not sealed:
        raise ValueError("duration-recall route requires populated folds 0 through 3")

    def code_union(patients: set[str]) -> frozenset[int]:
        return frozenset(codes[patient] for patient in patients)

    def record_union(patients: set[str]) -> frozenset[int]:
        return frozenset(code for patient in patients for code in records[patient])

    partitions = (train, validation, sealed, outer)
    patient_union = set().union(*partitions)
    if patient_union != training | outer or sum(len(value) for value in partitions) != len(patient_union):
        raise RuntimeError("duration-recall patient partitions overlap or are incomplete")
    record_partitions = tuple(record_union(partition) for partition in partitions)
    record_flat = set().union(*record_partitions)
    if sum(len(value) for value in record_partitions) != len(record_flat):
        raise RuntimeError("duration-recall record partitions overlap")
    return DurationRecallRouteV9(
        train_patients=tuple(sorted(train)),
        validation_patients=tuple(sorted(validation)),
        sealed_fold0_patients=tuple(sorted(sealed)),
        outer_held_patients=tuple(sorted(outer)),
        train_codes=code_union(train),
        validation_codes=code_union(validation),
        sealed_fold0_codes=code_union(sealed),
        outer_held_codes=code_union(outer),
        train_record_codes=record_partitions[0],
        validation_record_codes=record_partitions[1],
        sealed_fold0_record_codes=record_partitions[2],
        outer_held_record_codes=record_partitions[3],
    )


def _positive_runs(labels: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero((labels == 1) & np.concatenate(([True], labels[:-1] == 0)))
    stops = np.flatnonzero((labels == 1) & np.concatenate((labels[1:] == 0, [True]))) + 1
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _anchors(start: int, stop: int, requested: int) -> np.ndarray:
    count = min(stop - start, requested)
    if count == 1:
        return np.asarray([start + (stop - start) // 2], dtype=np.int64)
    result = np.unique(
        np.rint(np.linspace(start, stop - 1, count, dtype=np.float64)).astype(np.int64)
    )
    if result.size != count:
        raise RuntimeError("duration-recall anchors are not unique")
    return result


def _stratum(length: int) -> str:
    if length <= 10:
        return "le_10"
    if length <= 30:
        return "10_30"
    if length <= 60:
        return "30_60"
    return "gt_60"


def build_duration_recall_sample_plan_v9(
    labels: object,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    outer_folds: np.ndarray,
    *,
    train_patient_codes: set[int],
    held_patient_codes: set[int],
    config: DurationRecallSamplingConfigV9 = DurationRecallSamplingConfigV9(),
) -> DurationRecallSamplePlanV9:
    """Build a deterministic record-bounded plan without indexing held labels."""

    label_ndim = getattr(labels, "ndim", None)
    label_size = getattr(labels, "size", None)
    identities = [
        np.asarray(patient_codes),
        np.asarray(record_codes),
        np.asarray(outer_folds),
    ]
    if (
        label_ndim != 1
        or isinstance(label_size, bool)
        or not isinstance(label_size, (int, np.integer))
        or int(label_size) <= 0
        or any(value.ndim != 1 or value.size != int(label_size) for value in identities)
    ):
        raise ValueError("duration-recall timeline columns must align")
    train = {int(value) for value in train_patient_codes}
    held = {int(value) for value in held_patient_codes}
    if not train or train & held:
        raise ValueError("duration-recall train and held patient codes are invalid")
    patient_i = identities[0].astype(np.int64, copy=False)
    record_i = identities[1].astype(np.int64, copy=False)
    outer_i = identities[2].astype(np.int64, copy=False)
    universe = set(np.unique(patient_i).astype(int).tolist())
    if (
        not train <= universe
        or not held <= universe
        or np.any(patient_i < 0)
        or np.any(record_i < 0)
        or np.any((outer_i < 0) | (outer_i > 4))
    ):
        raise ValueError("duration-recall identities or outer folds are invalid")

    eligible_rows = np.flatnonzero(
        np.isin(patient_i, np.fromiter(sorted(train), dtype=np.int64))
    )
    if eligible_rows.size == 0:
        raise ValueError("duration-recall training patients contain no rows")
    boundaries = np.flatnonzero(np.diff(record_i[eligible_rows]) != 0) + 1
    groups = [group for group in np.split(eligible_rows, boundaries) if group.size]
    rng = np.random.default_rng(config.seed)
    groups = [groups[index] for index in rng.permutation(len(groups))]

    anchors_by_stratum = {
        "le_10": config.anchors_le_10,
        "10_30": config.anchors_10_30,
        "30_60": config.anchors_30_60,
        "gt_60": config.anchors_gt_60,
    }
    weights_by_stratum = {
        "le_10": float(config.weight_le_10),
        "10_30": float(config.weight_10_30),
        "30_60": float(config.weight_30_60),
        "gt_60": float(config.weight_gt_60),
    }
    run_counts = {key: 0 for key in anchors_by_stratum}
    sample_counts = {key: 0 for key in anchors_by_stratum}
    selected_rows: list[int] = []
    selected_weights: list[float] = []
    negative_rows = 0
    for positions in groups:
        if (
            np.any(np.diff(positions) != 1)
            or np.unique(record_i[positions]).size != 1
            or np.unique(patient_i[positions]).size != 1
            or np.unique(outer_i[positions]).size != 1
        ):
            raise ValueError("duration-recall record crosses an identity boundary")
        local_labels = np.asarray(labels[positions], dtype=np.int8)
        if local_labels.shape != positions.shape or not np.isin(local_labels, (0, 1)).all():
            raise ValueError("duration-recall training labels are invalid")
        local_positive: list[int] = []
        local_positive_weights: list[float] = []
        for start, stop in _positive_runs(local_labels):
            key = _stratum(stop - start)
            chosen = _anchors(start, stop, anchors_by_stratum[key])
            run_counts[key] += 1
            sample_counts[key] += int(chosen.size)
            local_positive.extend(int(value) for value in chosen)
            local_positive_weights.extend([weights_by_stratum[key]] * int(chosen.size))
        if len(local_positive) != len(set(local_positive)):
            raise RuntimeError("duration-recall positive endpoints are duplicated")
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
            selected_weights.append(float(weight))
        for local in local_negative.tolist():
            selected_rows.append(int(positions[local]))
            selected_weights.append(1.0)
        negative_rows += int(local_negative.size)

    rows = np.asarray(selected_rows, dtype=np.int64)
    weights = np.asarray(selected_weights, dtype=np.float32)
    if (
        rows.size == 0
        or rows.size != np.unique(rows).size
        or np.any(np.isin(patient_i[rows], np.fromiter(sorted(held), dtype=np.int64)))
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or sum(run_counts.values()) == 0
    ):
        raise RuntimeError("duration-recall sample plan is empty, leaked, or malformed")
    positive_rows = int(rows.size - negative_rows)
    audit: dict[str, object] = {
        "schema_version": "convnext1d_duration_recall_sample_audit_v9",
        "sampled_rows": int(rows.size),
        "positive_rows": positive_rows,
        "negative_rows": int(negative_rows),
        "positive_runs": int(sum(run_counts.values())),
        "positive_runs_by_stratum": run_counts,
        "positive_samples_by_stratum": sample_counts,
        "longer_than_10_positive_samples": int(
            sample_counts["10_30"] + sample_counts["30_60"] + sample_counts["gt_60"]
        ),
        "train_patients": len(set(patient_i[rows].astype(int).tolist())),
        "train_records": len(set(record_i[rows].astype(int).tolist())),
        "sealed_label_rows_accessed": 0,
        "row_sha256": hashlib.sha256(rows.astype("<i8", copy=False).tobytes(order="C")).hexdigest(),
        "weight_sha256": hashlib.sha256(weights.astype("<f4", copy=False).tobytes(order="C")).hexdigest(),
    }
    return DurationRecallSamplePlanV9(
        row_indices=_readonly(rows),
        sample_weights=_readonly(weights),
        provenance=(
            "complete_one_second_train_timeline",
            "patient_folds_1_and_2_only",
            "fold0_labels_not_indexed",
            "fold3_labels_not_indexed_for_training",
            "outer_held_labels_not_indexed",
            "record_bounded_duration_stratified_sampling_v9",
            f"deterministic_seed_{config.seed}",
        ),
        audit=audit,
    )


__all__ = [
    "DurationRecallRouteV9",
    "DurationRecallSamplePlanV9",
    "DurationRecallSamplingConfigV9",
    "build_duration_recall_sample_plan_v9",
    "derive_duration_recall_route_v9",
]
