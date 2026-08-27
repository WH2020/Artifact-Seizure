from __future__ import annotations

import numpy as np

from Seizure_Detection.optimized_pipeline.convnext1d_episode_artifact_veto_confirmation_v8 import (
    build_target_confirmation_gate_v8,
    fit_frozen_target_thresholds_v8,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_artifact_veto_v7 import (
    ARTIFACT_VETO_FEATURES_V7,
)


def test_target_thresholds_use_all_and_only_source_associated_alarms():
    names = (*ARTIFACT_VETO_FEATURES_V7, "unused")
    features = np.asarray(
        [[1.0, 2.0, 0.0], [9.0, 9.0, 0.0], [3.0, 4.0, 0.0], [5.0, 6.0, 0.0]],
        dtype=np.float32,
    )
    classes = np.asarray([1, 0, 2, 1], dtype=np.uint8)
    folds = np.asarray([1, 1, 2, 3], dtype=np.int8)
    result = fit_frozen_target_thresholds_v8(
        features=features,
        alarm_classes=classes,
        fold_codes=folds,
        feature_names=names,
    )
    assert result.training_folds == (1, 2, 3)
    assert result.associated_training_alarms == 3
    assert result.thresholds == (5.0, 6.0)


def test_target_threshold_fit_rejects_any_target_fold_row():
    names = (*ARTIFACT_VETO_FEATURES_V7,)
    try:
        fit_frozen_target_thresholds_v8(
            features=np.ones((4, 2), dtype=np.float32),
            alarm_classes=np.asarray([1, 1, 1, 1], dtype=np.uint8),
            fold_codes=np.asarray([0, 1, 2, 3], dtype=np.int8),
            feature_names=names,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("target fold must never enter threshold fitting")


def test_confirmation_gate_requires_zero_event_loss_and_fixed_total_gate():
    passed = build_target_confirmation_gate_v8(
        fusion_detected_events=100,
        candidate_detected_events=100,
        fusion_false_alarms_per_hour=20.0,
        candidate_false_alarms_per_hour=19.0,
        target_operating_gate_passed=True,
        resource_gate_passed=True,
    )
    assert passed["passed"] is True
    lost_event = build_target_confirmation_gate_v8(
        fusion_detected_events=100,
        candidate_detected_events=99,
        fusion_false_alarms_per_hour=20.0,
        candidate_false_alarms_per_hour=18.0,
        target_operating_gate_passed=True,
        resource_gate_passed=True,
    )
    assert lost_event["passed"] is False
    assert lost_event["zero_event_loss_passed"] is False


def test_confirmation_gate_rejects_no_false_alarm_improvement():
    result = build_target_confirmation_gate_v8(
        fusion_detected_events=100,
        candidate_detected_events=100,
        fusion_false_alarms_per_hour=20.0,
        candidate_false_alarms_per_hour=20.0,
        target_operating_gate_passed=True,
        resource_gate_passed=True,
    )
    assert result["passed"] is False
    assert result["incremental_false_alarm_improvement_passed"] is False
