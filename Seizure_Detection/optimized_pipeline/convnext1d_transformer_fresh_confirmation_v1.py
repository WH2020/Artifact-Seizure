"""Frozen train-only fresh-inner confirmation contracts.

The helpers in this module deliberately contain no model training, threshold
search, or dataset I/O.  They make the one allowed route explicit and reject
patient/record leakage before the expensive confirmation runner starts.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping, Sequence

import numpy as np


OUTER_FOLD = 2
FRESH_INNER_FOLD = 0
SEED = 43
FROZEN_OPERATOR = "maximum"
FROZEN_THRESHOLD = 0.40237473249435424
MINIMUM_EVENT_SENSITIVITY = 0.86124
MAXIMUM_FALSE_ALARMS_PER_HOUR = 32.8292
MAXIMUM_DUTY_CYCLE = 0.10
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _finite_probability(value: object, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a finite probability") from error
    if not np.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{label} must be a finite probability")
    return number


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


@dataclass(frozen=True)
class FrozenFreshInnerRouteV1:
    """Exact patient, record, seed, and operating-point route for confirmation."""

    outer_fold: int
    inner_fold: int
    seed: int
    threshold: float
    inner_train_patients: tuple[str, ...]
    inner_held_patients: tuple[str, ...]
    outer_held_patients: tuple[str, ...]
    inner_train_codes: frozenset[int]
    inner_held_codes: frozenset[int]
    outer_held_codes: frozenset[int]
    inner_train_record_codes: frozenset[int]
    inner_held_record_codes: frozenset[int]
    outer_held_record_codes: frozenset[int]

    def _payload(self) -> dict[str, object]:
        return {
            "schema_version": "frozen_fresh_inner_route_v1",
            "source_split": "train",
            "outer_fold": self.outer_fold,
            "inner_fold": self.inner_fold,
            "seed": self.seed,
            "operator": FROZEN_OPERATOR,
            "threshold": self.threshold,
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

    def to_artifact(self) -> dict[str, object]:
        payload = self._payload()
        payload["route_sha256"] = hashlib.sha256(_canonical(payload)).hexdigest()
        return payload


def derive_fresh_inner_partition_v1(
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
    """Derive the only train/held route permitted by the frozen experiment."""

    if outer_fold != OUTER_FOLD or inner_fold != FRESH_INNER_FOLD:
        raise ValueError("fresh confirmation is frozen to outer2/inner0")
    if seed != SEED:
        raise ValueError("fresh confirmation seed drift")
    if float(threshold) != FROZEN_THRESHOLD:
        raise ValueError("frozen threshold drift")
    training = {str(value) for value in outer_training}
    outer = {str(value) for value in outer_held}
    assignment = {str(patient): int(fold) for patient, fold in inner_assignment.items()}
    codes = {str(patient): int(code) for patient, code in patient_codes.items()}
    records = {
        str(patient): _integer_set(tuple(values), "record code map")
        for patient, values in record_codes.items()
    }
    if not training or not outer:
        raise ValueError("outer training and outer-held partitions must be nonempty")
    if training & outer:
        raise ValueError("outer-held patients overlap outer training")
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
    flattened = [code for values in records.values() for code in values]
    if len(flattened) != len(set(flattened)):
        raise ValueError("record codes must be unique across patients")
    inner_held = {patient for patient, fold in assignment.items() if fold == inner_fold}
    inner_train = training - inner_held
    if not inner_train or not inner_held:
        raise ValueError("inner-train and fresh inner-held partitions must be nonempty")
    if inner_train & outer or inner_held & outer:
        raise ValueError("outer-held patient entered a fresh inner partition")

    def record_union(patients: set[str]) -> frozenset[int]:
        return frozenset(code for patient in patients for code in records[patient])

    train_records = record_union(inner_train)
    held_records = record_union(inner_held)
    outer_records = record_union(outer)
    if train_records & held_records or train_records & outer_records or held_records & outer_records:
        raise ValueError("outer-held or inner record partitions overlap")
    return FrozenFreshInnerRouteV1(
        outer_fold=outer_fold,
        inner_fold=inner_fold,
        seed=seed,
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


def validate_frozen_inner1_route_v1(
    artifact: Mapping[str, object], *, expected_threshold: float
) -> FrozenFreshInnerRouteV1:
    """Authenticate the frozen operating point attached to a fresh route.

    The function name records that the operator/threshold originated on inner1;
    the patient and record axes carried by the artifact are the fresh inner0
    execution route.
    """

    if not isinstance(artifact, Mapping):
        raise ValueError("frozen route artifact must be a mapping")
    payload = dict(artifact)
    declared_sha = str(payload.pop("route_sha256", ""))
    actual_sha = hashlib.sha256(_canonical(payload)).hexdigest()
    if declared_sha != actual_sha:
        raise ValueError("route artifact drift detected")
    if payload.get("schema_version") != "frozen_fresh_inner_route_v1":
        raise ValueError("route artifact schema drift")
    if payload.get("source_split") != "train":
        raise ValueError("route artifact must use TUSZ train")
    if payload.get("operator") != FROZEN_OPERATOR:
        raise ValueError("route artifact operator drift")
    if float(expected_threshold) != FROZEN_THRESHOLD:
        raise ValueError("expected frozen threshold drift")
    if float(payload.get("threshold", float("nan"))) != FROZEN_THRESHOLD:
        raise ValueError("route artifact frozen threshold drift")
    if payload.get("outer_held_accessed") is not False or payload.get("promotable") is not False:
        raise ValueError("route artifact violates outer-held isolation")
    try:
        route = FrozenFreshInnerRouteV1(
            outer_fold=int(payload["outer_fold"]),
            inner_fold=int(payload["inner_fold"]),
            seed=int(payload["seed"]),
            threshold=float(payload["threshold"]),
            inner_train_patients=tuple(str(v) for v in payload["inner_train_patients"]),
            inner_held_patients=tuple(str(v) for v in payload["inner_held_patients"]),
            outer_held_patients=tuple(str(v) for v in payload["outer_held_patients"]),
            inner_train_codes=_integer_set(payload["inner_train_codes"], "inner-train codes"),
            inner_held_codes=_integer_set(payload["inner_held_codes"], "inner-held codes"),
            outer_held_codes=_integer_set(payload["outer_held_codes"], "outer-held codes"),
            inner_train_record_codes=_integer_set(payload["inner_train_record_codes"], "inner-train records"),
            inner_held_record_codes=_integer_set(payload["inner_held_record_codes"], "inner-held records"),
            outer_held_record_codes=_integer_set(payload["outer_held_record_codes"], "outer-held records"),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("route artifact is incomplete or invalid") from error
    if route.outer_fold != OUTER_FOLD:
        raise ValueError("route outer fold must remain 2")
    if route.inner_fold != FRESH_INNER_FOLD:
        raise ValueError("route inner fold must remain 0")
    if route.seed != SEED:
        raise ValueError("route seed must remain 43")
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
    for label, values in (
        ("patient", patient_sets),
        ("patient-code", code_sets),
        ("record", record_sets),
    ):
        if (
            any(not value for value in values)
            or values[0] & values[1]
            or values[0] & values[2]
            or values[1] & values[2]
        ):
            raise ValueError(f"route {label} partitions must be nonempty and disjoint")
    if any(
        tuple(values) != tuple(sorted(set(values)))
        for values in (
            route.inner_train_patients,
            route.inner_held_patients,
            route.outer_held_patients,
        )
    ):
        raise ValueError("route patient partitions must be sorted and unique")
    if any(
        len(patients) != len(codes)
        for patients, codes in zip(patient_sets, code_sets)
    ):
        raise ValueError("route patient and patient-code partition sizes differ")
    return route


def validate_fresh_training_scoring_scope_v1(
    route: FrozenFreshInnerRouteV1,
    *,
    source_split: str,
    sampled_patient_codes: Sequence[int],
    sampled_record_codes: Sequence[int],
    sampled_row_patient_codes: Sequence[int],
    sampled_row_record_codes: Sequence[int],
    scored_patient_codes: Sequence[int],
    scored_record_codes: Sequence[int],
    scored_row_patient_codes: Sequence[int],
    scored_row_record_codes: Sequence[int],
    outer_held_accessed: bool,
    truth_loaded_after_both_model_scores: bool,
) -> None:
    """Reject training/scoring axes that are not the declared fresh route."""

    if source_split != "train":
        raise ValueError("fresh confirmation must use TUSZ train")
    if outer_held_accessed:
        raise ValueError("outer-held access is forbidden")
    sampled_patients = _integer_set(sampled_patient_codes, "sampled patients")
    sampled_records = _integer_set(sampled_record_codes, "sampled records")
    sampled_row_patients = _integer_set(sampled_row_patient_codes, "sampled row patients")
    sampled_row_records = _integer_set(sampled_row_record_codes, "sampled row records")
    scored_patients = _integer_set(scored_patient_codes, "scored patients")
    scored_records = _integer_set(scored_record_codes, "scored records")
    scored_row_patients = _integer_set(scored_row_patient_codes, "scored row patients")
    scored_row_records = _integer_set(scored_row_record_codes, "scored row records")
    if not sampled_patients or not sampled_patients <= route.inner_train_codes:
        raise ValueError("sampling patients must remain inside inner-train")
    if not sampled_records or not sampled_records <= route.inner_train_record_codes:
        raise ValueError("sampling records must remain inside inner-train")
    if not sampled_row_patients or not sampled_row_patients <= route.inner_train_codes:
        raise ValueError("sampled row patients must remain inside inner-train")
    if not sampled_row_records or not sampled_row_records <= route.inner_train_record_codes:
        raise ValueError("sampled row records must remain inside inner-train")
    if scored_row_patients & route.outer_held_codes:
        raise ValueError("outer-held row entered scored patient axis")
    if scored_row_records & route.outer_held_record_codes:
        raise ValueError("outer-held row entered scored record axis")
    if scored_patients != route.inner_held_codes:
        raise ValueError("scored patients must equal the exact inner-held set")
    if scored_records != route.inner_held_record_codes:
        raise ValueError("scored records must equal the exact inner-held set")
    if scored_row_patients != route.inner_held_codes:
        raise ValueError("scored row patients must equal the exact inner-held set")
    if scored_row_records != route.inner_held_record_codes:
        raise ValueError("scored row records must equal the exact inner-held set")
    if not truth_loaded_after_both_model_scores:
        raise ValueError("event truth must load after both model scores")


def evaluate_fresh_confirmation_gate_v1(
    *,
    selected_metrics: Mapping[str, object],
    resource: Mapping[str, object],
    threshold: float,
    thresholds_evaluated: Sequence[float],
) -> dict[str, object]:
    """Evaluate one frozen threshold; multiple thresholds are a hard error."""

    values = tuple(float(value) for value in thresholds_evaluated)
    if len(values) != 1:
        raise ValueError("exactly one frozen threshold is allowed; threshold search is forbidden")
    if float(threshold) != FROZEN_THRESHOLD or values[0] != FROZEN_THRESHOLD:
        raise ValueError("frozen threshold drift detected")
    sensitivity = _finite_probability(selected_metrics.get("event_sensitivity"), "event sensitivity")
    false_alarms = float(selected_metrics.get("false_alarms_per_hour", float("nan")))
    duty = _finite_probability(selected_metrics.get("duty_cycle"), "duty cycle")
    if not np.isfinite(false_alarms) or false_alarms < 0.0:
        raise ValueError("false alarms per hour must be finite and nonnegative")
    try:
        rss = int(resource["sampled_peak_rss_delta_bytes"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("resource evidence is incomplete") from error
    if rss < 0:
        raise ValueError("resource evidence is invalid")
    checks = {
        "event_sensitivity_passed": sensitivity >= MINIMUM_EVENT_SENSITIVITY,
        "false_alarms_per_hour_passed": false_alarms <= MAXIMUM_FALSE_ALARMS_PER_HOUR,
        "duty_cycle_passed": duty <= MAXIMUM_DUTY_CYCLE,
        "preferred_resource_passed": rss <= PREFERRED_RSS_DELTA_BYTES,
        "resource_hard_limit_passed": rss < HARD_RSS_DELTA_BYTES,
    }
    all_required = bool(
        checks["event_sensitivity_passed"]
        and checks["false_alarms_per_hour_passed"]
        and checks["duty_cycle_passed"]
        and checks["resource_hard_limit_passed"]
    )
    return {
        **checks,
        "all_required_passed": all_required,
        "threshold": FROZEN_THRESHOLD,
        "threshold_count": 1,
        "threshold_search_used": False,
        "limits": {
            "minimum_event_sensitivity": MINIMUM_EVENT_SENSITIVITY,
            "maximum_false_alarms_per_hour": MAXIMUM_FALSE_ALARMS_PER_HOUR,
            "maximum_duty_cycle": MAXIMUM_DUTY_CYCLE,
            "preferred_rss_delta_bytes": PREFERRED_RSS_DELTA_BYTES,
            "hard_rss_delta_bytes_exclusive": HARD_RSS_DELTA_BYTES,
        },
        "decision": (
            "fresh_inner_confirmation_pass_nonpromotable"
            if all_required
            else "controlled_stop_no_outer_access"
        ),
    }


__all__ = [
    "FROZEN_OPERATOR",
    "FROZEN_THRESHOLD",
    "FrozenFreshInnerRouteV1",
    "derive_fresh_inner_partition_v1",
    "evaluate_fresh_confirmation_gate_v1",
    "validate_fresh_training_scoring_scope_v1",
    "validate_frozen_inner1_route_v1",
]
