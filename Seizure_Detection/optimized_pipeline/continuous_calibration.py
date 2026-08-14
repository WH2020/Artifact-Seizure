"""Leakage-safe continuous burden calibration utilities for TUSZ v16."""

from __future__ import annotations

from copy import deepcopy

import numpy as np


_CANDIDATE_NAMES = ("identity", "intercept_only")
_HIGH_BURDEN_THRESHOLD = 0.30
_MAXIMUM_MAE = 0.060
_MAXIMUM_ABSOLUTE_BIAS = 0.010
_MAXIMUM_HIGH_BURDEN_DEGRADATION = 0.005
_IDENTITY_MAE_TIE_TOLERANCE = 1e-6


def _validated_unit_vector(values: np.ndarray, name: str) -> np.ndarray:
    try:
        vector = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite one-dimensional vector") from error
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    if vector.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite values")
    if np.any((vector < 0.0) | (vector > 1.0)):
        raise ValueError(f"{name} must be within [0, 1]")
    return vector


def _validated_vectors(
    target: np.ndarray, prediction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned, finite unit-interval target and prediction vectors."""
    target_values = _validated_unit_vector(target, "target")
    prediction_values = _validated_unit_vector(prediction, "prediction")
    if target_values.shape != prediction_values.shape:
        raise ValueError("target and prediction must have the same shape")
    return target_values, prediction_values


def fit_intercept_delta(target: np.ndarray, prediction: np.ndarray) -> float:
    """Fit the micro residual mean used by the intercept-only candidate."""
    target_values, prediction_values = _validated_vectors(target, prediction)
    delta = float(np.mean(target_values - prediction_values))
    if not np.isfinite(delta):
        raise ValueError("intercept delta must be finite")
    return delta


def apply_intercept_calibration(
    prediction: np.ndarray, delta: float
) -> np.ndarray:
    """Add a finite intercept and clip calibrated predictions to ``[0, 1]``."""
    prediction_values = _validated_unit_vector(prediction, "prediction")
    try:
        delta_value = float(delta)
    except (TypeError, ValueError) as error:
        raise ValueError("continuous predictions and delta must be finite") from error
    if not np.isfinite(delta_value):
        raise ValueError("continuous predictions and delta must be finite")
    return np.clip(prediction_values + delta_value, 0.0, 1.0).astype(np.float32)


def _validated_fold_ids(fold_ids: np.ndarray, rows: int) -> np.ndarray:
    values = np.asarray(fold_ids)
    if values.ndim != 1:
        raise ValueError("fold_ids must be a one-dimensional vector")
    if values.shape != (rows,):
        raise ValueError("fold_ids must have the same shape as target")
    if values.dtype.kind not in "iu" or values.dtype.kind == "b":
        raise ValueError("fold_ids must contain integers")
    values = values.astype(np.int64, copy=False)
    if np.any(values < 0):
        raise ValueError("fold_ids must be non-negative")
    labels = np.unique(values)
    expected = np.arange(int(labels[-1]) + 1, dtype=np.int64)
    if not np.array_equal(labels, expected):
        raise ValueError("fold_ids must use contiguous labels starting at zero")
    return values


def cross_fitted_continuous_candidates(
    target: np.ndarray,
    base_prediction: np.ndarray,
    fold_ids: np.ndarray,
) -> dict:
    """Build identity and held-fold-safe intercept-only candidate predictions."""
    target_values, base_values = _validated_vectors(target, base_prediction)
    folds = _validated_fold_ids(fold_ids, target_values.size)
    identity = base_values.astype(np.float32)
    intercept_only = np.full(target_values.shape, np.nan, dtype=np.float32)
    score_counts = np.zeros(target_values.shape, dtype=np.int8)
    audit = []

    for fold in np.unique(folds):
        score_indices = np.flatnonzero(folds == fold)
        fit_indices = np.flatnonzero(folds != fold)
        if fit_indices.size == 0:
            raise ValueError(f"fold {int(fold)} has an empty training partition")
        if score_indices.size == 0:
            raise ValueError(f"fold {int(fold)} has an empty scoring partition")
        delta = fit_intercept_delta(
            target_values[fit_indices], base_values[fit_indices]
        )
        intercept_only[score_indices] = apply_intercept_calibration(
            base_values[score_indices], delta
        )
        score_counts[score_indices] += 1
        audit.append(
            {
                "fold": int(fold),
                "fit_indices": fit_indices.tolist(),
                "score_indices": score_indices.tolist(),
                "delta": delta,
            }
        )

    if not np.all(score_counts == 1):
        raise ValueError("every row must be scored exactly once")
    if not np.isfinite(intercept_only).all() or np.any(
        (intercept_only < 0.0) | (intercept_only > 1.0)
    ):
        raise ValueError("cross-fitted predictions must be finite and within [0, 1]")
    return {
        "identity": identity,
        "intercept_only": intercept_only,
        "audit": audit,
    }


def _validated_patient_ids(patient_ids: np.ndarray, rows: int) -> np.ndarray:
    values = np.asarray(patient_ids)
    if values.ndim != 1:
        raise ValueError("patient_ids must be a one-dimensional vector")
    if values.shape != (rows,):
        raise ValueError("patient_ids must have the same shape as target")
    if any(
        not isinstance(value, (str, np.str_)) or not str(value)
        for value in values
    ):
        raise ValueError("patient_ids must contain non-empty strings")
    return values.astype(str)


def _metric_summary(
    patient_ids: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    name: str,
) -> dict:
    errors = prediction - target
    absolute_errors = np.abs(errors)
    high_mask = target >= _HIGH_BURDEN_THRESHOLD
    per_patient = []
    ordered_patients = list(dict.fromkeys(patient_ids.tolist()))
    for patient in ordered_patients:
        patient_mask = patient_ids == patient
        patient_high_mask = patient_mask & high_mask
        high_points = int(np.count_nonzero(patient_high_mask))
        per_patient.append(
            {
                "patient_id": patient,
                "points": int(np.count_nonzero(patient_mask)),
                "mae": float(np.mean(absolute_errors[patient_mask])),
                "bias": float(np.mean(errors[patient_mask])),
                "high_burden_points": high_points,
                "high_burden_mae": (
                    float(np.mean(absolute_errors[patient_high_mask]))
                    if high_points
                    else None
                ),
            }
        )
    return {
        "name": name,
        "points": int(target.size),
        "mae": float(np.mean(absolute_errors)),
        "bias": float(np.mean(errors)),
        "high_burden_points": int(np.count_nonzero(high_mask)),
        "high_burden_mae": float(np.mean(absolute_errors[high_mask])),
        "finite": True,
        "in_range": True,
        "per_patient": per_patient,
    }


def continuous_candidate_metrics(
    patient_ids: np.ndarray,
    target: np.ndarray,
    candidate_predictions: dict[str, np.ndarray],
) -> dict[str, dict]:
    """Compute micro and complete per-patient metrics for both candidates."""
    target_values = _validated_unit_vector(target, "target")
    patients = _validated_patient_ids(patient_ids, target_values.size)
    candidate_keys = (
        set(candidate_predictions) if isinstance(candidate_predictions, dict) else set()
    )
    if candidate_keys not in (
        set(_CANDIDATE_NAMES),
        {*_CANDIDATE_NAMES, "audit"},
    ):
        raise ValueError(
            "candidate_predictions must contain exactly identity and intercept_only"
        )
    if not np.any(target_values >= _HIGH_BURDEN_THRESHOLD):
        raise ValueError("at least one high-burden target row is required")
    high_mask = target_values >= _HIGH_BURDEN_THRESHOLD
    missing_high_burden = [
        patient
        for patient in dict.fromkeys(patients.tolist())
        if not np.any(high_mask[patients == patient])
    ]
    if missing_high_burden:
        raise ValueError(
            "high-burden denominator is zero for patient IDs: "
            f"{missing_high_burden}"
        )

    result = {}
    for name in _CANDIDATE_NAMES:
        _, prediction = _validated_vectors(
            target_values, candidate_predictions[name]
        )
        result[name] = _metric_summary(
            patients, target_values, prediction, name
        )
    return result


def _validated_candidate_metrics(candidate_metrics: dict) -> dict[str, dict]:
    if not isinstance(candidate_metrics, dict) or set(candidate_metrics) != set(
        _CANDIDATE_NAMES
    ):
        raise ValueError(
            "candidate_metrics must contain exactly identity and intercept_only"
        )
    required = {
        "name",
        "mae",
        "bias",
        "high_burden_mae",
        "finite",
        "in_range",
    }
    validated = {}
    for name in _CANDIDATE_NAMES:
        row = candidate_metrics[name]
        if not isinstance(row, dict):
            raise ValueError(f"{name} metrics must be a dictionary")
        missing = required - set(row)
        if missing:
            raise ValueError(f"{name} metrics missing fields: {sorted(missing)}")
        if row["name"] != name:
            raise ValueError(f"{name} metric name does not match its candidate key")
        numeric = {}
        for field in ("mae", "bias", "high_burden_mae"):
            if isinstance(row[field], (bool, np.bool_)):
                raise ValueError(f"{name} {field} must be finite")
            try:
                numeric[field] = float(row[field])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name} {field} must be finite") from error
            if not np.isfinite(numeric[field]):
                raise ValueError(f"{name} {field} must be finite")
        if not 0.0 <= numeric["mae"] <= 1.0:
            raise ValueError(f"{name} mae must be within [0, 1]")
        if not -1.0 <= numeric["bias"] <= 1.0:
            raise ValueError(f"{name} bias must be within [-1, 1]")
        if not 0.0 <= numeric["high_burden_mae"] <= 1.0:
            raise ValueError(f"{name} high_burden_mae must be within [0, 1]")
        if not isinstance(row["finite"], (bool, np.bool_)) or not isinstance(
            row["in_range"], (bool, np.bool_)
        ):
            raise ValueError(f"{name} numeric validity flags must be boolean")
        validated[name] = {
            **row,
            **numeric,
            "finite": bool(row["finite"]),
            "in_range": bool(row["in_range"]),
        }
    return validated


def select_continuous_candidate(candidate_metrics: dict) -> dict | None:
    """Apply preregistered numeric gates and the identity simplicity tie-break."""
    metrics = _validated_candidate_metrics(candidate_metrics)
    if not metrics["identity"]["finite"] or not metrics["identity"]["in_range"]:
        return None
    identity_high_mae = metrics["identity"]["high_burden_mae"]
    eligible = []
    for name in _CANDIDATE_NAMES:
        row = metrics[name]
        if (
            row["finite"]
            and row["in_range"]
            and row["mae"] <= _MAXIMUM_MAE
            and abs(row["bias"]) <= _MAXIMUM_ABSOLUTE_BIAS
            and row["high_burden_mae"] - identity_high_mae
            <= _MAXIMUM_HIGH_BURDEN_DEGRADATION
        ):
            eligible.append(name)
    if not eligible:
        return None
    if len(eligible) == 2 and (
        abs(metrics["identity"]["mae"] - metrics["intercept_only"]["mae"])
        <= _IDENTITY_MAE_TIE_TOLERANCE
    ):
        return deepcopy(metrics["identity"])
    selected = min(eligible, key=lambda name: metrics[name]["mae"])
    return deepcopy(metrics[selected])
