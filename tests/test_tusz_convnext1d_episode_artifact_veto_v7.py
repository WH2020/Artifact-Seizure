from __future__ import annotations

import numpy as np

from Seizure_Detection.optimized_pipeline.convnext1d_episode_artifact_veto_v7 import (
    ARTIFACT_VETO_FEATURES_V7,
    apply_episode_artifact_veto_v7,
    fit_leave_one_fold_thresholds_v7,
)


def _fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    names = (*ARTIFACT_VETO_FEATURES_V7, "unused_future_feature")
    features = np.asarray(
        [
            [1.0, 2.0, 0.0],
            [2.0, 3.0, 0.0],
            [3.0, 4.0, 0.0],
            [4.0, 5.0, 0.0],
            [5.0, 6.0, 0.0],
            [6.0, 7.0, 0.0],
        ],
        dtype=np.float32,
    )
    classes = np.asarray([1, 0, 2, 0, 1, 0], dtype=np.uint8)
    folds = np.asarray([1, 1, 2, 2, 3, 3], dtype=np.int8)
    return features, classes, folds, names


def test_leave_one_fold_threshold_fit_never_uses_held_fold():
    features, classes, folds, names = _fixture()
    first = fit_leave_one_fold_thresholds_v7(
        features=features,
        alarm_classes=classes,
        fold_codes=folds,
        feature_names=names,
        held_fold=3,
    )
    changed = features.copy()
    changed[folds == 3, :2] = 1_000_000.0
    second = fit_leave_one_fold_thresholds_v7(
        features=changed,
        alarm_classes=classes,
        fold_codes=folds,
        feature_names=names,
        held_fold=3,
    )
    assert first == second
    assert first.training_folds == (1, 2)
    assert first.associated_training_alarms == 2


def test_veto_is_strict_at_boundary_and_can_only_remove_notifications():
    names = (*ARTIFACT_VETO_FEATURES_V7,)
    features = np.asarray(
        [[3.0, 4.0], [3.0001, 1.0], [1.0, 4.0001], [1.0, 1.0]],
        dtype=np.float32,
    )
    pulses = np.asarray([1, 1, 1, 0], dtype=np.uint8)
    result = apply_episode_artifact_veto_v7(
        notification_pulses=pulses,
        features=features,
        feature_names=names,
        thresholds=(3.0, 4.0),
    )
    np.testing.assert_array_equal(result, np.asarray([1, 0, 0, 0], dtype=np.uint8))
    assert np.all(result <= pulses)
    assert result.flags.writeable is False


def test_future_feature_perturbation_cannot_change_past_veto_output():
    names = (*ARTIFACT_VETO_FEATURES_V7,)
    features = np.asarray(
        [[1.0, 1.0], [4.0, 1.0], [1.0, 1.0], [2.0, 2.0]],
        dtype=np.float32,
    )
    pulses = np.ones(4, dtype=np.uint8)
    first = apply_episode_artifact_veto_v7(
        notification_pulses=pulses,
        features=features,
        feature_names=names,
        thresholds=(3.0, 3.0),
    )
    changed = features.copy()
    changed[2:] = 1_000_000.0
    second = apply_episode_artifact_veto_v7(
        notification_pulses=pulses,
        features=changed,
        feature_names=names,
        thresholds=(3.0, 3.0),
    )
    np.testing.assert_array_equal(first[:2], second[:2])


def test_veto_is_deterministic_and_rejects_nonfinite_inputs():
    names = (*ARTIFACT_VETO_FEATURES_V7,)
    features = np.ones((3, 2), dtype=np.float32)
    pulses = np.asarray([1, 0, 1], dtype=np.uint8)
    first = apply_episode_artifact_veto_v7(
        notification_pulses=pulses,
        features=features,
        feature_names=names,
        thresholds=(2.0, 2.0),
    )
    second = apply_episode_artifact_veto_v7(
        notification_pulses=pulses,
        features=features,
        feature_names=names,
        thresholds=(2.0, 2.0),
    )
    np.testing.assert_array_equal(first, second)
    broken = features.copy()
    broken[0, 0] = np.nan
    try:
        apply_episode_artifact_veto_v7(
            notification_pulses=pulses,
            features=broken,
            feature_names=names,
            thresholds=(2.0, 2.0),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite features must fail closed")
