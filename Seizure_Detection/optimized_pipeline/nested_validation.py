"""Deterministic patient folds and statistical gates for TUSZ v16."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import numpy as np
import scipy.stats


_STATISTIC_FIELDS = ("tier30", "tier10", "seconds", "records")


def _validated_statistics(patient_statistics: dict[str, dict]) -> dict[str, dict]:
    if not isinstance(patient_statistics, dict) or not patient_statistics:
        raise ValueError("patient_statistics must be a non-empty dictionary")
    validated: dict[str, dict] = {}
    for patient, row in patient_statistics.items():
        if not isinstance(patient, str) or not patient:
            raise ValueError("patient IDs must be non-empty strings")
        if not isinstance(row, dict):
            raise ValueError(f"patient {patient!r} statistics must be a dictionary")
        missing = set(_STATISTIC_FIELDS) - set(row)
        if missing:
            raise ValueError(
                f"patient {patient!r} missing statistics: {sorted(missing)}"
            )
        tier30 = int(row["tier30"])
        tier10 = int(row["tier10"])
        records = int(row["records"])
        seconds = float(row["seconds"])
        if (
            isinstance(row["tier30"], bool)
            or isinstance(row["tier10"], bool)
            or isinstance(row["records"], bool)
            or tier30 != row["tier30"]
            or tier10 != row["tier10"]
            or records != row["records"]
            or min(tier30, tier10, records) < 0
            or not math.isfinite(seconds)
            or seconds < 0.0
        ):
            raise ValueError(
                f"patient {patient!r} statistics must be finite and non-negative"
            )
        validated[patient] = {
            "tier30": tier30,
            "tier10": tier10,
            "seconds": seconds,
            "records": records,
        }
    return validated


def _validated_fold_count(folds: int, patient_count: int) -> int:
    if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)):
        raise ValueError("folds must be an integer")
    folds = int(folds)
    if folds < 2 or folds > patient_count:
        raise ValueError("folds must be between 2 and the patient count")
    return folds


def stratified_patient_assignment(
    patient_statistics: dict[str, dict], folds: int
) -> dict[str, int]:
    """Assign whole patients by the frozen v16 lexicographic balance rule."""
    statistics = _validated_statistics(patient_statistics)
    folds = _validated_fold_count(folds, len(statistics))
    return _stratified_patient_assignment(statistics, folds, "patient assignment")


def _stratified_patient_assignment(
    statistics: dict[str, dict], folds: int, context: str
) -> dict[str, int]:
    ordered = sorted(
        statistics,
        key=lambda patient: (
            -statistics[patient]["tier30"],
            -statistics[patient]["tier10"],
            -statistics[patient]["seconds"],
            -statistics[patient]["records"],
            patient,
        ),
    )
    totals = [
        {"tier30": 0, "tier10": 0, "seconds": 0.0, "patients": 0}
        for _ in range(folds)
    ]
    assignment: dict[str, int] = {}
    for patient in ordered:
        fold = min(
            range(folds),
            key=lambda value: (
                totals[value]["tier30"],
                totals[value]["tier10"],
                totals[value]["seconds"],
                totals[value]["patients"],
                value,
            ),
        )
        assignment[patient] = fold
        row = statistics[patient]
        totals[fold]["tier30"] += row["tier30"]
        totals[fold]["tier10"] += row["tier10"]
        seconds = totals[fold]["seconds"] + row["seconds"]
        if not math.isfinite(seconds):
            raise ValueError(f"{context} fold {fold} seconds total must be finite")
        totals[fold]["seconds"] = seconds
        totals[fold]["patients"] += 1
    return assignment


def _fold_totals(
    patient_statistics: dict[str, dict], patients: list[str], context: str
) -> dict[str, int | float]:
    seconds = 0.0
    for patient in patients:
        seconds += patient_statistics[patient]["seconds"]
        if not math.isfinite(seconds):
            raise ValueError(f"{context} seconds total must be finite")
    totals = {
        "tier30": sum(patient_statistics[patient]["tier30"] for patient in patients),
        "tier10": sum(patient_statistics[patient]["tier10"] for patient in patients),
        "seconds": seconds,
        "records": sum(patient_statistics[patient]["records"] for patient in patients),
        "patients": len(patients),
    }
    if not math.isfinite(float(totals["seconds"])):
        raise ValueError(f"{context} seconds total must be finite")
    return totals


def _fold_entries(
    statistics: dict[str, dict], assignment: dict[str, int], folds: int, context: str
) -> list[dict[str, Any]]:
    all_patients = set(statistics)
    entries = []
    for fold in range(folds):
        held_out = sorted(
            patient
            for patient, assigned_fold in assignment.items()
            if assigned_fold == fold
        )
        entries.append(
            {
                "fold": fold,
                "held_out_patients": held_out,
                "training_patients": sorted(all_patients - set(held_out)),
                "held_out_totals": _fold_totals(
                    statistics, held_out, f"{context} fold {fold}"
                ),
            }
        )
    return entries


def build_nested_fold_manifest(
    patient_statistics: dict[str, dict], outer_folds: int = 5, inner_folds: int = 4
) -> dict:
    """Build outer folds and recompute inner folds from each outer training set."""
    statistics = _validated_statistics(patient_statistics)
    outer_folds = _validated_fold_count(outer_folds, len(statistics))
    outer_assignment = _stratified_patient_assignment(
        statistics, outer_folds, "outer"
    )
    outer_entries = _fold_entries(
        statistics, outer_assignment, outer_folds, "outer"
    )
    for outer in outer_entries:
        training_statistics = {
            patient: statistics[patient] for patient in outer["training_patients"]
        }
        validated_inner_folds = _validated_fold_count(
            inner_folds, len(training_statistics)
        )
        inner_context = f"outer fold {outer['fold']} inner"
        inner_assignment = _stratified_patient_assignment(
            training_statistics, validated_inner_folds, inner_context
        )
        outer["inner_assignment"] = inner_assignment
        outer["inner_folds"] = _fold_entries(
            training_statistics,
            inner_assignment,
            validated_inner_folds,
            inner_context,
        )
    return {
        "outer_folds_count": outer_folds,
        "inner_folds_count": int(inner_folds),
        "outer_assignment": outer_assignment,
        "outer_folds": outer_entries,
    }


def row_fold_ids(
    patient_ids: np.ndarray, assignment: dict[str, int]
) -> np.ndarray:
    """Expand a patient assignment to one integer fold ID per input row."""
    values = np.asarray(patient_ids)
    if values.ndim != 1:
        raise ValueError("patient_ids must be a one-dimensional array")
    if not isinstance(assignment, dict):
        raise ValueError("assignment must be a dictionary")
    invalid_folds = [
        fold
        for fold in assignment.values()
        if isinstance(fold, bool)
        or not isinstance(fold, (int, np.integer))
        or int(fold) < 0
    ]
    if invalid_folds:
        raise ValueError("assignment fold IDs must be non-negative integers")
    missing = sorted({str(patient) for patient in values if patient not in assignment})
    if missing:
        raise ValueError(f"assignment missing patient IDs: {missing}")
    return np.asarray([int(assignment[patient]) for patient in values], dtype=np.int64)


def _validated_identity_set(
    values: set[str], name: str, context: str
) -> set[str]:
    if not isinstance(values, set):
        raise ValueError(f"{context}: {name} must be a set")
    if not values:
        raise ValueError(f"{context}: {name} provenance must not be empty")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{context}: {name} must contain non-empty strings")
    return values


def _validated_context(context: str) -> str:
    if not isinstance(context, str) or not context:
        raise ValueError("context must be a non-empty string")
    return context


def assert_patient_record_isolation(
    train_patients: set[str],
    held_patients: set[str],
    train_records: set[str],
    held_records: set[str],
    context: str,
) -> bool:
    """Fail closed when either patient or record identities cross a split."""
    context = _validated_context(context)
    train_patients = _validated_identity_set(
        train_patients, "train_patients", context
    )
    held_patients = _validated_identity_set(held_patients, "held_patients", context)
    train_records = _validated_identity_set(train_records, "train_records", context)
    held_records = _validated_identity_set(held_records, "held_records", context)
    patient_overlap = sorted(train_patients & held_patients)
    if patient_overlap:
        raise ValueError(f"{context}: patient overlap: {patient_overlap}")
    record_overlap = sorted(train_records & held_records)
    if record_overlap:
        raise ValueError(f"{context}: record overlap: {record_overlap}")
    return True


def assert_training_audit(
    expected_training_patients: set[str],
    actual_training_patients: set[str],
    held_patients: set[str],
    context: str,
) -> bool:
    """Require an exact training provenance set with no held-out patient."""
    context = _validated_context(context)
    expected = _validated_identity_set(
        expected_training_patients, "expected_training_patients", context
    )
    actual = _validated_identity_set(
        actual_training_patients, "actual_training_patients", context
    )
    held = _validated_identity_set(held_patients, "held_patients", context)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"{context}: audit patient set mismatch; missing={missing}, extra={extra}"
        )
    overlap = sorted(actual & held)
    if overlap:
        raise ValueError(f"{context}: held-out patient overlap: {overlap}")
    return True


def _validated_probability(value: float, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite probability") from error
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be strictly between zero and one")
    return value


def _validated_nonnegative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def wilson_lower_bound(
    successes: int, trials: int, confidence: float = 0.90
) -> float | None:
    """Return the one-sided Wilson lower confidence bound."""
    successes = _validated_nonnegative_integer(successes, "successes")
    trials = _validated_nonnegative_integer(trials, "trials")
    confidence = _validated_probability(confidence, "confidence")
    if successes > trials:
        raise ValueError("successes cannot exceed trials")
    if trials == 0:
        return None
    z = (
        1.2815515655
        if confidence == 0.90
        else float(scipy.stats.norm.ppf(confidence))
    )
    proportion = successes / trials
    z_squared = z * z
    denominator = 1.0 + z_squared / trials
    center = proportion + z_squared / (2.0 * trials)
    margin = z * math.sqrt(
        proportion * (1.0 - proportion) / trials
        + z_squared / (4.0 * trials * trials)
    )
    result = (center - margin) / denominator
    if not math.isfinite(result):
        raise ValueError("Wilson bound is not finite")
    return min(1.0, max(0.0, result))


def poisson_rate_upper_bound(
    count: int, exposure_hours: float, confidence: float = 0.90
) -> float:
    """Return the frozen chi-square one-sided Poisson rate upper bound."""
    count = _validated_nonnegative_integer(count, "count")
    confidence = _validated_probability(confidence, "confidence")
    try:
        exposure_hours = float(exposure_hours)
    except (TypeError, ValueError) as error:
        raise ValueError("exposure_hours must be finite and positive") from error
    if not math.isfinite(exposure_hours) or exposure_hours <= 0.0:
        raise ValueError("exposure_hours must be finite and positive")
    result = (
        0.5
        * float(scipy.stats.chi2.ppf(confidence, 2 * (count + 1)))
        / exposure_hours
    )
    if not math.isfinite(result):
        raise ValueError("Poisson rate upper bound is not finite")
    return result


_COUNT_FIELDS = ("reference", "detected", "false", "points", "high_points")
_FLOAT_FIELDS = (
    "hours",
    "error_sum",
    "absolute_error_sum",
    "high_error_sum",
)
_PATIENT_ROW_FIELDS = {"patient_id", *_COUNT_FIELDS, *_FLOAT_FIELDS}


def _validated_patient_rows(rows: list[dict]) -> list[dict]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    validated = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {index} must be a dictionary")
        missing = _PATIENT_ROW_FIELDS - set(row)
        if missing:
            raise ValueError(f"row {index} missing fields: {sorted(missing)}")
        patient = row["patient_id"]
        if not isinstance(patient, str) or not patient:
            raise ValueError(f"row {index} patient_id must be a non-empty string")
        output = {"patient_id": patient}
        for field in _COUNT_FIELDS:
            output[field] = _validated_nonnegative_integer(row[field], field)
        for field in _FLOAT_FIELDS:
            try:
                output[field] = float(row[field])
            except (TypeError, ValueError) as error:
                raise ValueError(f"row {index} {field} must be finite") from error
            if not math.isfinite(output[field]):
                raise ValueError(f"row {index} {field} must be finite")
        if output["detected"] > output["reference"]:
            raise ValueError(f"row {index} detected cannot exceed reference")
        if output["hours"] <= 0.0 or output["points"] <= 0:
            raise ValueError(f"row {index} hours and points must be positive")
        if output["absolute_error_sum"] < 0.0 or output["high_error_sum"] < 0.0:
            raise ValueError(f"row {index} absolute error sums must be non-negative")
        if output["high_points"] > output["points"]:
            raise ValueError(f"row {index} high_points cannot exceed points")
        validated.append(output)
    return validated


def aggregate_patient_statistics(rows: list[dict]) -> dict:
    """Pool complete patient statistics, then derive pooled metrics."""
    validated = _validated_patient_rows(rows)
    totals: dict[str, int | float | None] = {
        field: sum(row[field] for row in validated)
        for field in (*_COUNT_FIELDS, *_FLOAT_FIELDS)
    }
    reference = int(totals["reference"])
    hours = float(totals["hours"])
    points = int(totals["points"])
    high_points = int(totals["high_points"])
    totals.update(
        {
            "sensitivity": (
                float(totals["detected"]) / reference if reference else None
            ),
            "false_per_hour": float(totals["false"]) / hours,
            "bias": float(totals["error_sum"]) / points,
            "mae": float(totals["absolute_error_sum"]) / points,
            "high_mae": (
                float(totals["high_error_sum"]) / high_points
                if high_points
                else None
            ),
        }
    )
    for name, value in totals.items():
        if value is not None and isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"aggregate {name} is not finite")
    return totals


def _quantiles_or_none(
    values: list[float | None], quantiles: dict[str, float]
) -> dict[str, int | float | None]:
    finite = [float(value) for value in values if value is not None]
    result: dict[str, int | float | None] = {"valid_samples": len(finite)}
    if len(finite) != len(values):
        result.update({name: None for name in quantiles})
        return result
    array = np.asarray(finite, dtype=np.float64)
    result.update(
        {
            name: float(np.quantile(array, quantile))
            for name, quantile in quantiles.items()
        }
    )
    return result


def patient_cluster_bootstrap(
    rows: list[dict], samples: int = 2000, random_state: int = 42
) -> dict:
    """Bootstrap complete per-patient rows with replacement."""
    validated = _validated_patient_rows(rows)
    patient_ids = [row["patient_id"] for row in validated]
    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("bootstrap requires exactly one complete row per patient")
    samples = _validated_nonnegative_integer(samples, "samples")
    if samples == 0:
        raise ValueError("samples must be positive")
    random_state = _validated_nonnegative_integer(random_state, "random_state")
    generator = np.random.default_rng(random_state)
    metrics: dict[str, list[float | None]] = {
        name: []
        for name in ("sensitivity", "false_per_hour", "bias", "mae", "high_mae")
    }
    patient_count = len(validated)
    for _ in range(samples):
        indices = generator.integers(0, patient_count, size=patient_count)
        aggregate = aggregate_patient_statistics(
            [validated[int(index)] for index in indices]
        )
        for name in metrics:
            metrics[name].append(aggregate[name])
    return {
        "samples": samples,
        "random_state": random_state,
        "patients": patient_count,
        "sensitivity": _quantiles_or_none(
            metrics["sensitivity"], {"p10": 0.10, "p50": 0.50, "p90": 0.90}
        ),
        "false_per_hour": _quantiles_or_none(
            metrics["false_per_hour"], {"p10": 0.10, "p50": 0.50, "p90": 0.90}
        ),
        "bias": _quantiles_or_none(
            metrics["bias"], {"p05": 0.05, "p50": 0.50, "p95": 0.95}
        ),
        "mae": _quantiles_or_none(
            metrics["mae"], {"p05": 0.05, "p50": 0.50, "p95": 0.95}
        ),
        "high_mae": _quantiles_or_none(
            metrics["high_mae"], {"p05": 0.05, "p50": 0.50, "p95": 0.95}
        ),
    }


def _assert_finite_choice(value: Any) -> None:
    if isinstance(value, dict):
        for nested in value.values():
            _assert_finite_choice(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _assert_finite_choice(nested)
    elif isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        raise ValueError("choice contains a non-finite value")


def stable_choice(outer_choices: list[dict], required: int = 4) -> dict | None:
    """Return a choice only from exactly five complete outer-fold results."""
    if not isinstance(outer_choices, list):
        raise ValueError("outer_choices must be a list")
    required = _validated_nonnegative_integer(required, "required")
    if required == 0:
        raise ValueError("required must be positive")
    if len(outer_choices) != 5:
        return None
    for choice in outer_choices:
        if not isinstance(choice, dict):
            raise ValueError("every outer choice must be a dictionary")
        _assert_finite_choice(choice)
    for choice in outer_choices:
        if sum(candidate == choice for candidate in outer_choices) >= required:
            return deepcopy(choice)
    return None
