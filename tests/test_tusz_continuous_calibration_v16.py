import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.continuous_calibration import (
    apply_intercept_calibration,
    continuous_candidate_metrics,
    cross_fitted_continuous_candidates,
    fit_intercept_delta,
    select_continuous_candidate,
)


def test_intercept_delta_is_mean_target_minus_prediction():
    target = np.array([0.0, 0.2, 0.4])
    prediction = np.array([0.1, 0.1, 0.1])
    assert fit_intercept_delta(target, prediction) == pytest.approx(0.1)


def test_apply_intercept_clips_and_rejects_nonfinite_values():
    assert np.array_equal(
        apply_intercept_calibration(np.array([0.0, 0.5, 1.0]), -0.1),
        np.array([0.0, 0.4, 0.9], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="finite"):
        apply_intercept_calibration(np.array([np.nan]), 0.0)


@pytest.mark.parametrize(
    ("target", "prediction", "message"),
    [
        (np.array([[0.0]]), np.array([0.0]), "one-dimensional"),
        (np.array([0.0]), np.array([0.0, 0.1]), "same shape"),
        (np.array([]), np.array([]), "non-empty"),
        (np.array([np.inf]), np.array([0.0]), "finite"),
        (np.array([0.0]), np.array([1.1]), r"\[0, 1\]"),
    ],
)
def test_fit_intercept_rejects_invalid_public_vectors(target, prediction, message):
    with pytest.raises(ValueError, match=message):
        fit_intercept_delta(target, prediction)


@pytest.mark.parametrize("delta", [np.nan, np.inf, -np.inf])
def test_apply_intercept_rejects_nonfinite_delta(delta):
    with pytest.raises(ValueError, match="finite"):
        apply_intercept_calibration(np.array([0.5]), delta)


def test_cross_fitted_delta_uses_only_other_folds():
    target = np.array([0.0, 0.2, 0.7, 1.0])
    base = np.array([0.1, 0.1, 0.9, 0.9])
    folds = np.array([0, 0, 1, 1])

    result = cross_fitted_continuous_candidates(target, base, folds)

    # Fold 0 uses fold 1 residual mean -0.05, while fold 1 uses fold 0
    # residual mean 0.0. These literals independently expose self-fit leakage.
    assert np.allclose(result["intercept_only"], [0.05, 0.05, 0.9, 0.9])
    assert np.array_equal(result["identity"], base.astype(np.float32))
    assert result["audit"] == [
        {
            "fold": 0,
            "fit_indices": [2, 3],
            "score_indices": [0, 1],
            "delta": pytest.approx(-0.05),
        },
        {
            "fold": 1,
            "fit_indices": [0, 1],
            "score_indices": [2, 3],
            "delta": pytest.approx(0.0),
        },
    ]


def test_cross_fitted_candidates_reject_noncontiguous_fold_labels():
    with pytest.raises(ValueError, match="contiguous"):
        cross_fitted_continuous_candidates(
            np.array([0.0, 1.0]),
            np.array([0.1, 0.9]),
            np.array([0, 2]),
        )


def test_cross_fitted_candidates_reject_empty_training_partition():
    with pytest.raises(ValueError, match="training partition"):
        cross_fitted_continuous_candidates(
            np.array([0.0, 1.0]),
            np.array([0.1, 0.9]),
            np.array([0, 0]),
        )


@pytest.mark.parametrize(
    "fold_ids",
    [
        np.array([0]),
        np.array([[0, 1]]),
        np.array([0.0, 1.5]),
        np.array([0.0, np.nan]),
    ],
)
def test_cross_fitted_candidates_reject_invalid_fold_vectors(fold_ids):
    with pytest.raises(ValueError):
        cross_fitted_continuous_candidates(
            np.array([0.0, 1.0]), np.array([0.1, 0.9]), fold_ids
        )


def test_continuous_metrics_report_micro_and_complete_patient_statistics():
    result = continuous_candidate_metrics(
        patient_ids=np.array(["a", "a", "b", "b"]),
        target=np.array([0.0, 0.4, 0.2, 0.8]),
        candidate_predictions={
            "identity": np.array([0.1, 0.3, 0.2, 0.7]),
            "intercept_only": np.array([0.0, 0.4, 0.3, 0.9]),
        },
    )

    assert result["identity"] == {
        "name": "identity",
        "points": 4,
        "mae": pytest.approx(0.075),
        "bias": pytest.approx(-0.025),
        "high_burden_points": 2,
        "high_burden_mae": pytest.approx(0.1),
        "finite": True,
        "in_range": True,
        "per_patient": [
            {
                "patient_id": "a",
                "points": 2,
                "mae": pytest.approx(0.1),
                "bias": pytest.approx(0.0),
                "high_burden_points": 1,
                "high_burden_mae": pytest.approx(0.1),
            },
            {
                "patient_id": "b",
                "points": 2,
                "mae": pytest.approx(0.05),
                "bias": pytest.approx(-0.05),
                "high_burden_points": 1,
                "high_burden_mae": pytest.approx(0.1),
            },
        ],
    }
    assert result["intercept_only"]["mae"] == pytest.approx(0.05)
    assert result["intercept_only"]["bias"] == pytest.approx(0.05)
    assert result["intercept_only"]["high_burden_mae"] == pytest.approx(0.05)


def test_continuous_metrics_consumes_cross_fitted_result_with_audit_metadata():
    target = np.array([0.0, 0.4, 0.6, 0.8])
    candidates = cross_fitted_continuous_candidates(
        target,
        np.array([0.1, 0.3, 0.7, 0.7]),
        np.array([0, 0, 1, 1]),
    )
    result = continuous_candidate_metrics(
        np.array(["a", "a", "b", "b"]), target, candidates
    )
    assert set(result) == {"identity", "intercept_only"}


def test_continuous_metrics_reject_unknown_candidate_or_missing_high_burden():
    with pytest.raises(ValueError, match="exactly"):
        continuous_candidate_metrics(
            np.array(["a"]),
            np.array([0.3]),
            {
                "identity": np.array([0.3]),
                "intercept_only": np.array([0.3]),
                "affine": np.array([0.3]),
            },
        )
    with pytest.raises(ValueError, match="high-burden"):
        continuous_candidate_metrics(
            np.array(["a"]),
            np.array([0.2]),
            {
                "identity": np.array([0.2]),
                "intercept_only": np.array([0.2]),
            },
        )


def test_continuous_metrics_reject_patient_with_zero_high_burden_denominator():
    with pytest.raises(ValueError, match="high-burden.*patient.*a"):
        continuous_candidate_metrics(
            np.array(["a", "b"]),
            np.array([0.2, 0.3]),
            {
                "identity": np.array([0.2, 0.3]),
                "intercept_only": np.array([0.2, 0.3]),
            },
        )


def test_selection_rejects_bias_fix_that_harms_high_burden_mae():
    metrics = {
        "identity": {
            "name": "identity",
            "mae": 0.04,
            "bias": 0.012,
            "high_burden_mae": 0.10,
            "finite": True,
            "in_range": True,
        },
        "intercept_only": {
            "name": "intercept_only",
            "mae": 0.03,
            "bias": 0.001,
            "high_burden_mae": 0.106,
            "finite": True,
            "in_range": True,
        },
    }
    assert select_continuous_candidate(metrics) is None


def test_selection_prefers_identity_within_one_e_minus_six_mae():
    metrics = {
        "identity": {
            "name": "identity",
            "mae": 0.0300000,
            "bias": 0.005,
            "high_burden_mae": 0.10,
            "finite": True,
            "in_range": True,
        },
        "intercept_only": {
            "name": "intercept_only",
            "mae": 0.0299995,
            "bias": 0.004,
            "high_burden_mae": 0.10,
            "finite": True,
            "in_range": True,
        },
    }
    assert select_continuous_candidate(metrics)["name"] == "identity"


def test_selection_uses_inclusive_gates_and_lower_mae_beyond_tie_tolerance():
    metrics = {
        "identity": {
            "name": "identity",
            "mae": 0.060,
            "bias": -0.010,
            "high_burden_mae": 0.100,
            "finite": True,
            "in_range": True,
        },
        "intercept_only": {
            "name": "intercept_only",
            "mae": 0.050,
            "bias": 0.010,
            "high_burden_mae": 0.105,
            "finite": True,
            "in_range": True,
        },
    }
    assert select_continuous_candidate(metrics)["name"] == "intercept_only"


def test_selection_rejects_nonfinite_metrics_and_unregistered_candidates():
    valid = {
        "name": "identity",
        "mae": 0.03,
        "bias": 0.0,
        "high_burden_mae": 0.1,
        "finite": True,
        "in_range": True,
    }
    with pytest.raises(ValueError, match="finite"):
        select_continuous_candidate(
            {
                "identity": {**valid, "mae": np.nan},
                "intercept_only": {**valid, "name": "intercept_only"},
            }
        )
    with pytest.raises(ValueError, match="exactly"):
        select_continuous_candidate(
            {
                "identity": valid,
                "intercept_only": {**valid, "name": "intercept_only"},
                "isotonic": {**valid, "name": "isotonic"},
            }
        )


def test_selection_fails_closed_when_identity_guardrail_baseline_is_invalid():
    assert (
        select_continuous_candidate(
            {
                "identity": {
                    "name": "identity",
                    "mae": 0.03,
                    "bias": 0.0,
                    "high_burden_mae": 0.1,
                    "finite": False,
                    "in_range": True,
                },
                "intercept_only": {
                    "name": "intercept_only",
                    "mae": 0.02,
                    "bias": 0.0,
                    "high_burden_mae": 0.1,
                    "finite": True,
                    "in_range": True,
                },
            }
        )
        is None
    )
