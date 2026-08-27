"""Frozen target-confirmation helpers for the ConvNeXt v7 artifact veto."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .convnext1d_episode_artifact_veto_v7 import ARTIFACT_VETO_FEATURES_V7


SOURCE_FOLDS_V8 = (1, 2, 3)


@dataclass(frozen=True)
class FrozenTargetArtifactThresholdsV8:
    feature_names: tuple[str, ...]
    thresholds: tuple[float, ...]
    training_folds: tuple[int, ...]
    associated_training_alarms: int


def fit_frozen_target_thresholds_v8(
    *,
    features: np.ndarray,
    alarm_classes: np.ndarray,
    fold_codes: np.ndarray,
    feature_names: Sequence[str],
) -> FrozenTargetArtifactThresholdsV8:
    """Fit target thresholds from all source-associated alarms and no target row."""

    values = np.asarray(features)
    classes = np.asarray(alarm_classes)
    folds = np.asarray(fold_codes)
    names = tuple(str(value) for value in feature_names)
    if len(names) == 0 or len(set(names)) != len(names):
        raise ValueError("feature names must be non-empty and unique")
    try:
        indices = tuple(names.index(name) for name in ARTIFACT_VETO_FEATURES_V7)
    except ValueError as error:
        raise ValueError("frozen artifact-veto feature is missing") from error
    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] != len(names)
        or classes.shape != (values.shape[0],)
        or folds.shape != classes.shape
        or classes.dtype.kind not in "iu"
        or folds.dtype.kind not in "iu"
        or not np.isin(classes, [0, 1, 2]).all()
        or not np.isin(folds, SOURCE_FOLDS_V8).all()
        or set(int(value) for value in np.unique(folds)) != set(SOURCE_FOLDS_V8)
    ):
        raise ValueError("target threshold source axis is invalid")
    associated = classes != 0
    selected = values[
        np.ix_(associated, np.asarray(indices, dtype=np.int64))
    ]
    if selected.shape[0] == 0 or not np.isfinite(selected).all():
        raise ValueError("source-associated target threshold features are invalid")
    thresholds = tuple(float(value) for value in np.max(selected, axis=0))
    if not all(math.isfinite(value) for value in thresholds):
        raise ValueError("target thresholds must be finite")
    return FrozenTargetArtifactThresholdsV8(
        feature_names=ARTIFACT_VETO_FEATURES_V7,
        thresholds=thresholds,
        training_folds=SOURCE_FOLDS_V8,
        associated_training_alarms=int(np.count_nonzero(associated)),
    )


def build_target_confirmation_gate_v8(
    *,
    fusion_detected_events: int,
    candidate_detected_events: int,
    fusion_false_alarms_per_hour: float,
    candidate_false_alarms_per_hour: float,
    target_operating_gate_passed: bool,
    resource_gate_passed: bool,
) -> dict[str, object]:
    """Require strict incremental value without any event loss on target."""

    if (
        isinstance(fusion_detected_events, bool)
        or isinstance(candidate_detected_events, bool)
        or int(fusion_detected_events) < 0
        or int(candidate_detected_events) < 0
        or not math.isfinite(fusion_false_alarms_per_hour)
        or not math.isfinite(candidate_false_alarms_per_hour)
        or fusion_false_alarms_per_hour < 0.0
        or candidate_false_alarms_per_hour < 0.0
        or not isinstance(target_operating_gate_passed, bool)
        or not isinstance(resource_gate_passed, bool)
    ):
        raise ValueError("target confirmation gate inputs are invalid")
    event_change = int(candidate_detected_events) - int(fusion_detected_events)
    false_alarm_change = float(
        candidate_false_alarms_per_hour - fusion_false_alarms_per_hour
    )
    zero_event_loss = event_change >= 0
    incremental_false_alarm = false_alarm_change < -1e-12
    passed = bool(
        zero_event_loss
        and incremental_false_alarm
        and target_operating_gate_passed
        and resource_gate_passed
    )
    return {
        "schema_version": "convnext1d_episode_artifact_veto_target_gate_v8",
        "detected_event_change_vs_fixed_fusion": event_change,
        "false_alarms_per_hour_change_vs_fixed_fusion": false_alarm_change,
        "zero_event_loss_passed": bool(zero_event_loss),
        "incremental_false_alarm_improvement_passed": bool(
            incremental_false_alarm
        ),
        "target_operating_gate_passed": target_operating_gate_passed,
        "resource_gate_passed": resource_gate_passed,
        "passed": passed,
    }
