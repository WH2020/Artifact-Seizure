"""Frozen route contract for the untouched inner2 expanded-training check."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping, Sequence

from Seizure_Detection.optimized_pipeline.convnext1d_transformer_fresh_confirmation_v1 import (
    FROZEN_OPERATOR,
    FROZEN_THRESHOLD,
    FrozenFreshInnerRouteV1,
)


FROZEN_OUTER_FOLD = 2
FROZEN_INNER_FOLD = 2
FROZEN_SEED = 43


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _integer_set(values: Sequence[int], label: str) -> frozenset[int]:
    result: set[int] = set()
    for value in values:
        if isinstance(value, bool):
            raise ValueError(f"{label} must contain integer codes")
        try:
            number = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} must contain integer codes") from error
        if number != value or number < 0:
            raise ValueError(f"{label} must contain nonnegative integer codes")
        result.add(number)
    return frozenset(result)


def derive_expanded_train_inner2_route_v1(
    *,
    inner_assignment: Mapping[str, int],
    outer_training: set[str],
    outer_held: set[str],
    patient_codes: Mapping[str, int],
    record_codes: Mapping[str, Sequence[int]],
    outer_fold: int,
    inner_fold: int,
    seed: int,
    threshold: float,
) -> FrozenFreshInnerRouteV1:
    """Derive exactly outer2/inner2 without reading held labels or metrics."""

    if outer_fold != FROZEN_OUTER_FOLD:
        raise ValueError("expanded-training route outer fold must remain 2")
    if inner_fold != FROZEN_INNER_FOLD:
        raise ValueError("expanded-training route inner fold must remain 2")
    if seed != FROZEN_SEED:
        raise ValueError("expanded-training route seed must remain 43")
    if float(threshold) != FROZEN_THRESHOLD:
        raise ValueError("expanded-training route threshold drift")
    training = {str(value) for value in outer_training}
    outer = {str(value) for value in outer_held}
    assignment = {str(patient): int(fold) for patient, fold in inner_assignment.items()}
    codes = {str(patient): int(code) for patient, code in patient_codes.items()}
    records = {
        str(patient): _integer_set(tuple(values), "record code map")
        for patient, values in record_codes.items()
    }
    if not training or not outer or training & outer:
        raise ValueError("outer training and outer-held partitions must be nonempty and disjoint")
    if set(assignment) != training:
        raise ValueError("inner assignments must exactly cover outer training")
    if any(fold not in (0, 1, 2, 3) for fold in assignment.values()):
        raise ValueError("inner assignment contains an invalid fold")
    all_patients = training | outer
    if set(codes) != all_patients or set(records) != all_patients:
        raise ValueError("patient and record maps must exactly cover all patients")
    if len(set(codes.values())) != len(codes) or any(code < 0 for code in codes.values()):
        raise ValueError("patient codes must be unique nonnegative integers")
    if any(not values for values in records.values()):
        raise ValueError("each patient must own at least one record")
    flattened_records = [code for values in records.values() for code in values]
    if len(flattened_records) != len(set(flattened_records)):
        raise ValueError("record codes must be unique across patients")
    inner_held = {
        patient for patient, fold in assignment.items() if fold == FROZEN_INNER_FOLD
    }
    inner_train = training - inner_held
    if not inner_train or not inner_held:
        raise ValueError("expanded inner-train and inner-held must be nonempty")
    if inner_train & outer or inner_held & outer:
        raise ValueError("outer-held patient entered expanded inner route")

    def record_union(patients: set[str]) -> frozenset[int]:
        return frozenset(code for patient in patients for code in records[patient])

    train_records = record_union(inner_train)
    held_records = record_union(inner_held)
    outer_records = record_union(outer)
    if train_records & held_records or train_records & outer_records or held_records & outer_records:
        raise ValueError("expanded route record partitions overlap")
    return FrozenFreshInnerRouteV1(
        outer_fold=FROZEN_OUTER_FOLD,
        inner_fold=FROZEN_INNER_FOLD,
        seed=FROZEN_SEED,
        threshold=FROZEN_THRESHOLD,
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


def validate_expanded_train_inner2_route_v1(
    artifact: Mapping[str, object], *, expected_threshold: float
) -> FrozenFreshInnerRouteV1:
    """Authenticate the exact inner2 route, including re-signed drift attacks."""

    if not isinstance(artifact, Mapping):
        raise ValueError("expanded route artifact must be a mapping")
    payload = dict(artifact)
    declared_sha = str(payload.pop("route_sha256", ""))
    if declared_sha != hashlib.sha256(_canonical(payload)).hexdigest():
        raise ValueError("expanded route artifact drift detected")
    if payload.get("schema_version") != "frozen_fresh_inner_route_v1":
        raise ValueError("expanded route schema drift")
    if payload.get("source_split") != "train":
        raise ValueError("expanded route must use TUSZ train")
    if payload.get("operator") != FROZEN_OPERATOR:
        raise ValueError("expanded route operator drift")
    if float(expected_threshold) != FROZEN_THRESHOLD or float(
        payload.get("threshold", float("nan"))
    ) != FROZEN_THRESHOLD:
        raise ValueError("expanded route threshold drift")
    if payload.get("outer_held_accessed") is not False or payload.get("promotable") is not False:
        raise ValueError("expanded route violates outer-held isolation")
    try:
        route = FrozenFreshInnerRouteV1(
            outer_fold=int(payload["outer_fold"]),
            inner_fold=int(payload["inner_fold"]),
            seed=int(payload["seed"]),
            threshold=float(payload["threshold"]),
            inner_train_patients=tuple(str(value) for value in payload["inner_train_patients"]),
            inner_held_patients=tuple(str(value) for value in payload["inner_held_patients"]),
            outer_held_patients=tuple(str(value) for value in payload["outer_held_patients"]),
            inner_train_codes=_integer_set(payload["inner_train_codes"], "inner-train codes"),
            inner_held_codes=_integer_set(payload["inner_held_codes"], "inner-held codes"),
            outer_held_codes=_integer_set(payload["outer_held_codes"], "outer-held codes"),
            inner_train_record_codes=_integer_set(
                payload["inner_train_record_codes"], "inner-train records"
            ),
            inner_held_record_codes=_integer_set(
                payload["inner_held_record_codes"], "inner-held records"
            ),
            outer_held_record_codes=_integer_set(
                payload["outer_held_record_codes"], "outer-held records"
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("expanded route artifact is incomplete or invalid") from error
    if route.outer_fold != FROZEN_OUTER_FOLD:
        raise ValueError("expanded route outer fold must remain 2")
    if route.inner_fold != FROZEN_INNER_FOLD:
        raise ValueError("expanded route inner fold must remain 2")
    if route.seed != FROZEN_SEED:
        raise ValueError("expanded route seed must remain 43")
    patient_sets = (
        set(route.inner_train_patients),
        set(route.inner_held_patients),
        set(route.outer_held_patients),
    )
    code_sets = (
        set(route.inner_train_codes),
        set(route.inner_held_codes),
        set(route.outer_held_codes),
    )
    record_sets = (
        set(route.inner_train_record_codes),
        set(route.inner_held_record_codes),
        set(route.outer_held_record_codes),
    )
    for label, partitions in (
        ("patient", patient_sets),
        ("patient-code", code_sets),
        ("record", record_sets),
    ):
        if (
            any(not partition for partition in partitions)
            or partitions[0] & partitions[1]
            or partitions[0] & partitions[2]
            or partitions[1] & partitions[2]
        ):
            raise ValueError(f"expanded route {label} partitions must be disjoint")
    if any(
        tuple(values) != tuple(sorted(set(values)))
        for values in (
            route.inner_train_patients,
            route.inner_held_patients,
            route.outer_held_patients,
        )
    ):
        raise ValueError("expanded route patient partitions must be sorted and unique")
    if any(
        len(patients) != len(codes)
        for patients, codes in zip(patient_sets, code_sets)
    ):
        raise ValueError("expanded route patient and patient-code sizes differ")
    return route


__all__ = [
    "FROZEN_INNER_FOLD",
    "FROZEN_OUTER_FOLD",
    "FROZEN_SEED",
    "FROZEN_THRESHOLD",
    "derive_expanded_train_inner2_route_v1",
    "validate_expanded_train_inner2_route_v1",
]
