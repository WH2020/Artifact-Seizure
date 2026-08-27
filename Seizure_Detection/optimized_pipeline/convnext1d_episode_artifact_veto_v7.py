"""Strictly causal source-fold artifact veto for ConvNeXt notifications.

The veto is intentionally tiny: it may cancel an already selected episode
notification from current/past-only waveform features, but it can never create,
advance, or reorder a notification.  Thresholds for a held source fold are fit
only from true-associated alarms in the other source folds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


ARTIFACT_VETO_FEATURES_V7 = (
    "log_lead_rms_max_median_2s",
    "lead2_log_line_2s",
)
SOURCE_FOLDS_V7 = (1, 2, 3)


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _feature_indices(
    feature_names: Sequence[str],
) -> tuple[int, ...]:
    names = tuple(str(value) for value in feature_names)
    if len(names) == 0 or len(set(names)) != len(names):
        raise ValueError("feature names must be non-empty and unique")
    try:
        return tuple(names.index(name) for name in ARTIFACT_VETO_FEATURES_V7)
    except ValueError as error:
        raise ValueError("artifact-veto feature is missing") from error


@dataclass(frozen=True)
class FrozenArtifactVetoThresholdsV7:
    feature_names: tuple[str, ...]
    thresholds: tuple[float, ...]
    held_fold: int
    training_folds: tuple[int, ...]
    associated_training_alarms: int


def fit_leave_one_fold_thresholds_v7(
    *,
    features: np.ndarray,
    alarm_classes: np.ndarray,
    fold_codes: np.ndarray,
    feature_names: Sequence[str],
    held_fold: int,
) -> FrozenArtifactVetoThresholdsV7:
    """Fit upper-tail limits without reading the held fold's outcomes/features."""

    values = np.asarray(features)
    classes = np.asarray(alarm_classes)
    folds = np.asarray(fold_codes)
    indices = _feature_indices(feature_names)
    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] != len(tuple(feature_names))
        or classes.shape != (values.shape[0],)
        or folds.shape != classes.shape
        or classes.dtype.kind not in "iu"
        or folds.dtype.kind not in "iu"
        or not np.isin(classes, [0, 1, 2]).all()
        or not np.isin(folds, SOURCE_FOLDS_V7).all()
        or int(held_fold) not in SOURCE_FOLDS_V7
    ):
        raise ValueError("leave-one-fold artifact-veto inputs are invalid")
    training_folds = tuple(fold for fold in SOURCE_FOLDS_V7 if fold != held_fold)
    training = np.isin(folds, training_folds) & (classes != 0)
    if int(np.count_nonzero(training)) == 0:
        raise ValueError("artifact-veto training association set is empty")
    selected = values[np.ix_(training, np.asarray(indices, dtype=np.int64))]
    if not np.isfinite(selected).all():
        raise ValueError("artifact-veto training features must be finite")
    thresholds = tuple(float(value) for value in np.max(selected, axis=0))
    if not all(math.isfinite(value) for value in thresholds):
        raise ValueError("artifact-veto thresholds must be finite")
    return FrozenArtifactVetoThresholdsV7(
        feature_names=ARTIFACT_VETO_FEATURES_V7,
        thresholds=thresholds,
        held_fold=int(held_fold),
        training_folds=training_folds,
        associated_training_alarms=int(np.count_nonzero(training)),
    )


def artifact_veto_mask_v7(
    *,
    features: np.ndarray,
    feature_names: Sequence[str],
    thresholds: Sequence[float],
) -> np.ndarray:
    """Return a current-row-only upper-tail artifact mask."""

    values = np.asarray(features)
    indices = _feature_indices(feature_names)
    limits = np.asarray(tuple(thresholds), dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] != len(tuple(feature_names))
        or limits.shape != (len(indices),)
        or not np.isfinite(limits).all()
    ):
        raise ValueError("artifact-veto feature inputs are invalid")
    selected = values[:, np.asarray(indices, dtype=np.int64)]
    if not np.isfinite(selected).all():
        raise ValueError("artifact-veto features must be finite")
    return _readonly(np.any(selected.astype(np.float64) > limits, axis=1))


def apply_episode_artifact_veto_v7(
    *,
    notification_pulses: np.ndarray,
    features: np.ndarray,
    feature_names: Sequence[str],
    thresholds: Sequence[float],
) -> np.ndarray:
    """Cancel artifact-like episode pulses without creating later retries."""

    pulses = np.asarray(notification_pulses)
    if (
        pulses.ndim != 1
        or pulses.size == 0
        or pulses.dtype.kind not in "iu"
        or not np.isin(pulses, [0, 1]).all()
    ):
        raise ValueError("notification pulse vector is invalid")
    mask = artifact_veto_mask_v7(
        features=features,
        feature_names=feature_names,
        thresholds=thresholds,
    )
    if mask.shape != pulses.shape:
        raise ValueError("artifact-veto features do not align with pulses")
    result = (pulses.astype(np.uint8, copy=False) & (~mask)).astype(
        np.uint8, copy=False
    )
    return _readonly(result)
