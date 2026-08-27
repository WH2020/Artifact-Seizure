"""Deterministic patient-balanced inner folds for ConvNeXt train-only OOF.

This module is deliberately independent of the shared v11-v16 manifests.  It
uses only aggregate one-second timeline labels from the outer-training
patients and never consumes event truth or the outer-held labels.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class PatientBalanceStatsV1:
    """Aggregate, record-boundary-safe load statistics for one patient."""

    patient_id: str
    rows: int
    positive_rows: int
    positive_runs: int
    records: int


@dataclass(frozen=True)
class RestrictedTrainingSamplePlanV1:
    """Duck-typed training plan whose labels were read only on train rows."""

    row_indices: np.ndarray
    sample_weights: np.ndarray
    provenance: tuple[str, ...]


@dataclass(frozen=True)
class BalancedInnerRouteV1:
    """Exact patient/record route for one balanced inner OOF stage."""

    outer_fold: int
    inner_fold: int
    seed: int
    inner_train_patients: tuple[str, ...]
    inner_held_patients: tuple[str, ...]
    outer_held_patients: tuple[str, ...]
    inner_train_codes: frozenset[int]
    inner_held_codes: frozenset[int]
    outer_held_codes: frozenset[int]
    inner_train_record_codes: frozenset[int]
    inner_held_record_codes: frozenset[int]
    outer_held_record_codes: frozenset[int]

    def to_artifact(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": "convnext_balanced_inner_route_v1",
            "source_split": "train",
            "outer_fold": self.outer_fold,
            "inner_fold": self.inner_fold,
            "seed": self.seed,
            "inner_train_patients": list(self.inner_train_patients),
            "inner_held_patients": list(self.inner_held_patients),
            "outer_held_patients": list(self.outer_held_patients),
            "inner_train_codes": sorted(self.inner_train_codes),
            "inner_held_codes": sorted(self.inner_held_codes),
            "outer_held_codes": sorted(self.outer_held_codes),
            "inner_train_record_codes": sorted(self.inner_train_record_codes),
            "inner_held_record_codes": sorted(self.inner_held_record_codes),
            "outer_held_record_codes": sorted(self.outer_held_record_codes),
            "outer_held_accessed": False,
            "promotable": False,
        }
        payload["route_sha256"] = _canonical_sha256(payload)
        return payload


def derive_balanced_inner_route_v1(
    *,
    inner_assignment: Mapping[str, int],
    outer_training: set[str],
    outer_held: set[str],
    patient_codes: Mapping[str, int],
    record_codes: Mapping[str, Sequence[int]],
    outer_fold: int,
    inner_fold: int,
    seed: int,
) -> BalancedInnerRouteV1:
    """Derive a generic one-of-four route while rejecting all leakage."""

    if outer_fold != 2:
        raise ValueError("balanced OOF route outer fold must remain 2")
    if isinstance(inner_fold, bool) or not isinstance(inner_fold, int) or not 0 <= inner_fold < 4:
        raise ValueError("balanced OOF route inner_fold must be in [0, 3]")
    if seed != 43:
        raise ValueError("balanced OOF route seed must remain 43")
    training = {str(value) for value in outer_training}
    outer = {str(value) for value in outer_held}
    assignment = {str(patient): int(fold) for patient, fold in inner_assignment.items()}
    codes = {str(patient): int(code) for patient, code in patient_codes.items()}
    records = {
        str(patient): frozenset(int(value) for value in values)
        for patient, values in record_codes.items()
    }
    if not training or not outer or training & outer:
        raise ValueError("outer training/held sets are empty or overlap")
    if set(assignment) != training or set(assignment.values()) != {0, 1, 2, 3}:
        raise ValueError("balanced inner assignment must cover four outer-training folds")
    universe = training | outer
    if set(codes) != universe or set(records) != universe:
        raise ValueError("patient and record maps must exactly cover the outer universe")
    if (
        len(set(codes.values())) != len(codes)
        or any(code < 0 for code in codes.values())
        or any(not values or any(code < 0 for code in values) for values in records.values())
    ):
        raise ValueError("patient or record codes are invalid")
    flattened = [code for values in records.values() for code in values]
    if len(flattened) != len(set(flattened)):
        raise ValueError("record codes overlap across patients")
    inner_held = {patient for patient, fold in assignment.items() if fold == inner_fold}
    inner_train = training - inner_held
    if not inner_held or not inner_train:
        raise ValueError("balanced inner train/held sets must be nonempty")

    def record_union(patients: set[str]) -> frozenset[int]:
        return frozenset(code for patient in patients for code in records[patient])

    train_records = record_union(inner_train)
    held_records = record_union(inner_held)
    outer_records = record_union(outer)
    if train_records & held_records or train_records & outer_records or held_records & outer_records:
        raise ValueError("balanced inner or outer record partitions overlap")
    return BalancedInnerRouteV1(
        outer_fold=outer_fold,
        inner_fold=inner_fold,
        seed=seed,
        inner_train_patients=tuple(sorted(inner_train)),
        inner_held_patients=tuple(sorted(inner_held)),
        outer_held_patients=tuple(sorted(outer)),
        inner_train_codes=frozenset(codes[patient] for patient in inner_train),
        inner_held_codes=frozenset(codes[patient] for patient in inner_held),
        outer_held_codes=frozenset(codes[patient] for patient in outer),
        inner_train_record_codes=train_records,
        inner_held_record_codes=held_records,
        outer_held_record_codes=outer_records,
    )


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validated_stats(
    patient_stats: Sequence[PatientBalanceStatsV1],
) -> tuple[PatientBalanceStatsV1, ...]:
    rows = tuple(patient_stats)
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, PatientBalanceStatsV1):
            raise ValueError("invalid patient balance stats type")
        values = (row.rows, row.positive_rows, row.positive_runs, row.records)
        if (
            not row.patient_id
            or any(isinstance(value, bool) or not isinstance(value, int) for value in values)
            or row.rows <= 0
            or row.records <= 0
            or not 0 <= row.positive_rows <= row.rows
            or row.positive_runs < 0
            or row.positive_runs > row.positive_rows
            or (row.positive_rows == 0) != (row.positive_runs == 0)
        ):
            raise ValueError(f"invalid patient balance stats: {row.patient_id!r}")
        if row.patient_id in seen:
            raise ValueError(f"duplicate patient balance stats: {row.patient_id}")
        seen.add(row.patient_id)
    return rows


def _seeded_token(seed: int, patient_id: str, fold: int | None = None) -> str:
    suffix = "" if fold is None else f"|{fold}"
    return hashlib.sha256(f"{seed}|{patient_id}{suffix}".encode("utf-8")).hexdigest()


def _totals(rows: Sequence[PatientBalanceStatsV1]) -> dict[str, int]:
    return {
        "patients": len(rows),
        "records": sum(row.records for row in rows),
        "rows": sum(row.rows for row in rows),
        "positive_rows": sum(row.positive_rows for row in rows),
        "positive_runs": sum(row.positive_runs for row in rows),
        "positive_patients": sum(row.positive_rows > 0 for row in rows),
    }


def _positive_runs_local(labels: np.ndarray) -> list[tuple[int, int]]:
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


def _run_anchors_local(start: int, stop: int, count: int) -> np.ndarray:
    length = stop - start
    selected = min(length, count)
    if selected == 1:
        return np.asarray([start + length // 2], dtype=np.int64)
    anchors = np.rint(
        np.linspace(start, stop - 1, selected, dtype=np.float64)
    ).astype(np.int64)
    anchors = np.unique(anchors)
    if anchors.size != selected:
        raise RuntimeError("restricted event-balanced run anchors are not unique")
    return anchors


def build_restricted_event_balanced_sample_plan_v1(
    labels: object,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    outer_folds: np.ndarray,
    *,
    train_patient_codes: set[int],
    held_patient_codes: set[int],
    config: object,
) -> RestrictedTrainingSamplePlanV1:
    """Match v3 event-balanced sampling without indexing held labels.

    Identity columns may be scanned to derive record boundaries, but the label
    object is indexed only after rows are proven to belong to train patients.
    This keeps a pre-registered outer holdout genuinely unseen.
    """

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
        raise ValueError("restricted event-balanced timeline columns must align")
    train = {int(value) for value in train_patient_codes}
    held = {int(value) for value in held_patient_codes}
    if not train or train & held:
        raise ValueError("restricted event-balanced train/held sets are invalid")
    patient_i = identities[0].astype(np.int64, copy=False)
    record_i = identities[1].astype(np.int64, copy=False)
    outer_i = identities[2].astype(np.int64, copy=False)
    if (
        np.any(patient_i < 0)
        or np.any(record_i < 0)
        or np.any((outer_i < 0) | (outer_i > 4))
        or not train <= set(np.unique(patient_i).astype(int).tolist())
    ):
        raise ValueError("restricted event-balanced identity columns are invalid")

    required_config = (
        "seed",
        "positive_samples_per_run",
        "max_negative_per_record",
        "background_negative_per_record",
        "negative_to_positive_ratio",
        "short_event_weight",
        "medium_event_weight",
    )
    if any(not hasattr(config, field) for field in required_config):
        raise ValueError("restricted event-balanced config is incomplete")
    positive_samples_per_run = int(config.positive_samples_per_run)
    max_negative_per_record = int(config.max_negative_per_record)
    background_negative_per_record = int(config.background_negative_per_record)
    negative_to_positive_ratio = float(config.negative_to_positive_ratio)
    short_event_weight = float(config.short_event_weight)
    medium_event_weight = float(config.medium_event_weight)
    if (
        positive_samples_per_run <= 0
        or max_negative_per_record <= 0
        or not 0 <= background_negative_per_record <= max_negative_per_record
        or not np.isfinite(negative_to_positive_ratio)
        or negative_to_positive_ratio < 0
        or not np.isfinite(short_event_weight)
        or not np.isfinite(medium_event_weight)
        or short_event_weight < 1
        or medium_event_weight < 1
    ):
        raise ValueError("restricted event-balanced config is invalid")

    eligible = np.isin(patient_i, np.fromiter(sorted(train), dtype=np.int64))
    eligible_rows = np.flatnonzero(eligible)
    if eligible_rows.size == 0:
        raise ValueError("restricted event-balanced train patients contain no rows")
    eligible_records = record_i[eligible_rows]
    boundaries = np.flatnonzero(np.diff(eligible_records) != 0) + 1
    groups = [group for group in np.split(eligible_rows, boundaries) if group.size]
    rng = np.random.default_rng(int(config.seed))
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
            raise ValueError("restricted event-balanced record crosses a boundary")
        # This is the only label access.  Every position was selected from the
        # explicit train-patient identity mask above.
        local_labels = np.asarray(labels[positions], dtype=np.int8)
        if (
            local_labels.ndim != 1
            or local_labels.size != positions.size
            or not np.isin(local_labels, (0, 1)).all()
        ):
            raise ValueError("restricted train labels must be binary and aligned")
        local_positive: list[int] = []
        local_positive_weights: list[float] = []
        runs = _positive_runs_local(local_labels)
        expected_runs += len(runs)
        for start, stop in runs:
            anchors = _run_anchors_local(start, stop, positive_samples_per_run)
            if anchors.size == 0:
                raise RuntimeError("restricted positive run has no endpoint")
            covered_runs += 1
            length = stop - start
            weight = (
                short_event_weight
                if length <= 10
                else medium_event_weight if length <= 30 else 1.0
            )
            local_positive.extend(int(value) for value in anchors)
            local_positive_weights.extend([weight] * int(anchors.size))
        if len(local_positive) != len(set(local_positive)):
            raise RuntimeError("restricted positive endpoints are duplicated")
        desired_negative = max(
            background_negative_per_record,
            int(math.ceil(len(local_positive) * negative_to_positive_ratio)),
        )
        desired_negative = min(max_negative_per_record, desired_negative)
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
    if not selected_rows or expected_runs != covered_runs:
        raise RuntimeError("restricted sampling did not cover every train positive run")
    rows = np.asarray(selected_rows, dtype=np.int64)
    weights = np.asarray(selected_weights, dtype=np.float32)
    if (
        rows.size != np.unique(rows).size
        or np.any(np.isin(patient_i[rows], np.fromiter(sorted(held), dtype=np.int64)))
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise RuntimeError("restricted sampling leaked or duplicated timeline rows")
    rows.flags.writeable = False
    weights.flags.writeable = False
    return RestrictedTrainingSamplePlanV1(
        row_indices=rows,
        sample_weights=weights,
        provenance=(
            "complete_one_second_timeline_train_labels_only",
            "patient_level_train_only",
            "record_bounded_sampling",
            f"deterministic_seed_{int(config.seed)}",
            f"up_to_{positive_samples_per_run}_endpoints_per_positive_run_v3",
            "positive_run_coverage_100_percent_v3",
            "outer_held_labels_not_indexed",
        ),
    )


def assign_balanced_inner_folds_v1(
    patient_stats: Sequence[PatientBalanceStatsV1],
    *,
    folds: int = 4,
    seed: int = 43,
) -> tuple[dict[str, int], dict[str, object]]:
    """Assign exact-size folds while greedily balancing seizure and I/O load.

    The sort and every tie break are hash-stable, so input order cannot affect
    the result.  Exact patient capacity is a hard constraint; aggregate label
    burden, record count, and row count are soft balancing objectives.
    """

    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError("folds must be an integer of at least two")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    stats = _validated_stats(patient_stats)
    if not stats or len(stats) % folds:
        raise ValueError("patient count must be positive and divisible by folds")
    positive_patients = sum(row.positive_rows > 0 for row in stats)
    if positive_patients < folds:
        raise ValueError("insufficient positive patients to populate every fold")

    capacity = len(stats) // folds
    grand = _totals(stats)
    targets = {
        "rows": grand["rows"] / folds,
        "positive_rows": grand["positive_rows"] / folds,
        "positive_runs": grand["positive_runs"] / folds,
        "records": grand["records"] / folds,
        "positive_patients": grand["positive_patients"] / folds,
    }
    weights = {
        "positive_rows": 4.0,
        "positive_runs": 4.0,
        "rows": 1.0,
        "records": 1.0,
        "positive_patients": 2.0,
    }
    ordered = sorted(
        stats,
        key=lambda row: (
            -row.positive_runs,
            -row.positive_rows,
            -row.rows,
            -row.records,
            _seeded_token(seed, row.patient_id),
            row.patient_id,
        ),
    )
    loads = [
        {
            "patients": 0,
            "records": 0,
            "rows": 0,
            "positive_rows": 0,
            "positive_runs": 0,
            "positive_patients": 0,
        }
        for _ in range(folds)
    ]
    assignment: dict[str, int] = {}
    for row in ordered:
        increments = {
            "rows": row.rows,
            "positive_rows": row.positive_rows,
            "positive_runs": row.positive_runs,
            "records": row.records,
            "positive_patients": int(row.positive_rows > 0),
        }
        candidates: list[tuple[float, int, str, int]] = []
        for fold in range(folds):
            if loads[fold]["patients"] >= capacity:
                continue
            score = 0.0
            for metric, weight in weights.items():
                target = targets[metric]
                if target > 0:
                    projected = loads[fold][metric] + increments[metric]
                    score += weight * (projected / target) ** 2
            projected_patients = loads[fold]["patients"] + 1
            score += 0.5 * (projected_patients / capacity) ** 2
            candidates.append(
                (
                    score,
                    loads[fold]["patients"],
                    _seeded_token(seed, row.patient_id, fold),
                    fold,
                )
            )
        if not candidates:
            raise RuntimeError("balanced assignment exhausted all fold capacity")
        fold = min(candidates)[-1]
        assignment[row.patient_id] = fold
        loads[fold]["patients"] += 1
        for metric, increment in increments.items():
            loads[fold][metric] += increment

    fold_patient_sets = [
        {patient for patient, assigned in assignment.items() if assigned == fold}
        for fold in range(folds)
    ]
    overlap_pairs = sum(
        bool(fold_patient_sets[left] & fold_patient_sets[right])
        for left in range(folds)
        for right in range(left + 1, folds)
    )
    patient_count_exact = all(len(values) == capacity for values in fold_patient_sets)
    positive_patient_folds = sum(load["positive_patients"] > 0 for load in loads)
    if not patient_count_exact or overlap_pairs or positive_patient_folds != folds:
        raise RuntimeError("balanced assignment invariants failed")

    ratios: dict[str, float | None] = {}
    for metric in ("rows", "positive_rows", "positive_runs", "records"):
        values = [int(load[metric]) for load in loads]
        ratios[f"{metric}_max_to_min"] = (
            float(max(values) / min(values)) if min(values) > 0 else None
        )
    normalized_assignment = {
        patient: int(assignment[patient]) for patient in sorted(assignment)
    }
    audit: dict[str, object] = {
        "scope": "train_only_balanced_inner_assignment_v1",
        "folds": folds,
        "seed": seed,
        "patients_per_fold": capacity,
        "patient_count_exact": patient_count_exact,
        "patient_overlap_pairs": overlap_pairs,
        "positive_patient_folds": positive_patient_folds,
        "source_totals": grand,
        "fold_totals": [dict(load) for load in loads],
        "balance_ratios": ratios,
        "assignment_sha256": _canonical_sha256(normalized_assignment),
    }
    return normalized_assignment, audit


def build_balanced_outer_manifest_v1(
    source: Mapping[str, object],
    *,
    assignment: Mapping[str, int],
    patient_stats: Mapping[str, PatientBalanceStatsV1],
    outer_fold: int = 2,
    seed: int = 43,
) -> dict[str, object]:
    """Return an independent manifest with only one inner descriptor replaced."""

    if not isinstance(source, Mapping):
        raise ValueError("source manifest must be a mapping")
    built = deepcopy(dict(source))
    outer_folds = built.get("outer_folds")
    folds = built.get("inner_folds_count")
    if (
        isinstance(outer_fold, bool)
        or not isinstance(outer_fold, int)
        or not isinstance(outer_folds, list)
        or not 0 <= outer_fold < len(outer_folds)
        or isinstance(folds, bool)
        or not isinstance(folds, int)
        or folds < 2
    ):
        raise ValueError("source manifest outer/inner fold descriptor is invalid")
    entry = outer_folds[outer_fold]
    if not isinstance(entry, dict) or int(entry.get("fold", -1)) != outer_fold:
        raise ValueError("requested outer fold descriptor is invalid")
    training_list = [str(value) for value in entry.get("training_patients", ())]
    held_list = [str(value) for value in entry.get("held_out_patients", ())]
    training = set(training_list)
    held = set(held_list)
    normalized_assignment = {str(key): int(value) for key, value in assignment.items()}
    if (
        not training
        or not held
        or training & held
        or len(training) != len(training_list)
        or set(normalized_assignment) != training
        or set(normalized_assignment.values()) != set(range(folds))
    ):
        raise ValueError("balanced assignment disagrees with outer-training patients")
    normalized_stats: dict[str, PatientBalanceStatsV1] = {}
    for key, value in patient_stats.items():
        patient = str(key)
        if not isinstance(value, PatientBalanceStatsV1) or value.patient_id != patient:
            raise ValueError("patient stats mapping is invalid")
        normalized_stats[patient] = value
    _validated_stats(tuple(normalized_stats.values()))
    if set(normalized_stats) != training:
        raise ValueError("patient stats do not cover the outer-training partition")

    inner_folds: list[dict[str, object]] = []
    for fold in range(folds):
        inner_held = sorted(
            patient for patient, assigned in normalized_assignment.items() if assigned == fold
        )
        inner_train = sorted(training - set(inner_held))
        held_stats = [normalized_stats[patient] for patient in inner_held]
        train_stats = [normalized_stats[patient] for patient in inner_train]
        held_totals = _totals(held_stats)
        train_totals = _totals(train_stats)
        held_totals["seconds"] = float(held_totals["rows"])
        train_totals["seconds"] = float(train_totals["rows"])
        inner_folds.append(
            {
                "fold": fold,
                "held_out_patients": inner_held,
                "held_out_totals": held_totals,
                "training_patients": inner_train,
                "training_totals": train_totals,
            }
        )

    entry["inner_assignment"] = {
        patient: normalized_assignment[patient] for patient in sorted(normalized_assignment)
    }
    entry["inner_folds"] = inner_folds
    built["convnext_balanced_inner_assignment"] = {
        "scope": "train_only_outer2_balanced_inner_manifest_v1",
        "outer_fold": outer_fold,
        "inner_folds": folds,
        "seed": seed,
        "training_patient_count": len(training),
        "outer_held_patient_count": len(held),
        "assignment_sha256": _canonical_sha256(entry["inner_assignment"]),
        "timeline_aggregate_fields": [
            "rows",
            "positive_rows",
            "positive_runs",
            "records",
        ],
        "event_truth_used": False,
        "outer_held_labels_used": False,
    }
    return built


__all__ = [
    "BalancedInnerRouteV1",
    "PatientBalanceStatsV1",
    "RestrictedTrainingSamplePlanV1",
    "assign_balanced_inner_folds_v1",
    "build_restricted_event_balanced_sample_plan_v1",
    "build_balanced_outer_manifest_v1",
    "derive_balanced_inner_route_v1",
]
