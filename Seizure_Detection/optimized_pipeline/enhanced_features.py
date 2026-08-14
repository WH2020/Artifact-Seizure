"""Temporal and spatial augmentation for one-second Ceribell features."""

from __future__ import annotations

import numpy as np


BASE_FEATURE_SCHEMA_ID = "ceribell8_robust80_v1"
ENHANCED_FEATURE_SCHEMA_ID = "ceribell8_temporal_spatial460_v1"
BASE_FEATURE_DIM = 80
CHANNEL_COUNT = 8
FEATURES_PER_CHANNEL = 10
SPATIAL_FEATURE_DIM = 60


def _validate_inputs(features, patient_ids, record_ids, starts_seconds):
    features = np.asarray(features, dtype=np.float32)
    patient_ids = np.asarray(patient_ids).astype(str)
    record_ids = np.asarray(record_ids).astype(str)
    starts_seconds = np.asarray(starts_seconds, dtype=float)
    if features.ndim != 2 or features.shape[1] != BASE_FEATURE_DIM:
        raise ValueError(f"features must have shape (windows, {BASE_FEATURE_DIM})")
    size = features.shape[0]
    if any(values.ndim != 1 or values.size != size for values in (patient_ids, record_ids, starts_seconds)):
        raise ValueError("identity and timing arrays must align with features")
    if not np.isfinite(features).all() or not np.isfinite(starts_seconds).all():
        raise ValueError("features and starts_seconds must be finite")
    return features, patient_ids, record_ids, starts_seconds


def _stream_segments(patient_ids, record_ids, starts_seconds):
    """Return contiguous record slices without materializing large string keys."""

    if patient_ids.size == 0:
        return ()
    boundaries = np.flatnonzero(
        (patient_ids[1:] != patient_ids[:-1])
        | (record_ids[1:] != record_ids[:-1])
        | (np.diff(starts_seconds) > 1.000001)
    ) + 1
    return tuple(np.split(np.arange(patient_ids.size), boundaries))


def _history_summary(values, starts, history_seconds):
    """Causal rolling mean/std in O(N), reset when a stream has a timing gap."""

    count = values.shape[0]
    means = np.empty_like(values, dtype=np.float32)
    stds = np.empty_like(values, dtype=np.float32)
    starts = np.asarray(starts, dtype=float)
    if count == 0:
        return means, stds
    # One-second base windows are contiguous within a record. Prefix sums make
    # the 2/5-second summaries linear even for the 2.25M-window TUEP batch.
    sums = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0, dtype=np.float64)])
    squares = np.vstack([
        np.zeros((1, values.shape[1])),
        np.cumsum(np.square(values, dtype=np.float64), axis=0, dtype=np.float64),
    ])
    lower = np.arange(count) - int(history_seconds) + 1
    lower = np.maximum(lower, 0)
    gaps = np.flatnonzero(np.diff(starts) > 1.000001) + 1
    if gaps.size:
        stream_start = np.zeros(count, dtype=int)
        stream_start[gaps] = gaps
        stream_start = np.maximum.accumulate(stream_start)
        lower = np.maximum(lower, stream_start)
    counts = (np.arange(count) + 1 - lower).astype(np.float64)[:, None]
    window_sum = sums[np.arange(count) + 1] - sums[lower]
    window_square = squares[np.arange(count) + 1] - squares[lower]
    means[:] = (window_sum / counts).astype(np.float32)
    variance = np.maximum(window_square / counts - np.square(window_sum / counts), 0.0)
    stds[:] = np.sqrt(variance).astype(np.float32)
    return means, stds


def _spatial_features(base):
    channels = base.reshape(base.shape[0], CHANNEL_COUNT, FEATURES_PER_CHANNEL)
    mean = channels.mean(axis=1, dtype=np.float64)
    std = channels.std(axis=1, dtype=np.float64)
    maximum = channels.max(axis=1)
    minimum = channels.min(axis=1)
    left = channels[:, :4].mean(axis=1, dtype=np.float64)
    right = channels[:, 4:].mean(axis=1, dtype=np.float64)
    left_right_delta = left - right
    left_right_abs_delta = np.abs(left_right_delta)
    return np.concatenate(
        [mean, std, maximum, minimum, left_right_delta, left_right_abs_delta], axis=1
    ).astype(np.float32, copy=False)


def augment_ceribell_features(
    features,
    patient_ids,
    record_ids,
    starts_seconds,
    temporal_windows=(2, 5),
):
    """Add causal 2/5-second and spatial summaries to 80-D base features.

    The result is 460-D: 80 base + 4*80 temporal summaries + 60 spatial
    summaries. Every rolling window uses only the current and past windows and
    resets at record boundaries or timing gaps.
    """

    features, patient_ids, record_ids, starts_seconds = _validate_inputs(
        features, patient_ids, record_ids, starts_seconds
    )
    temporal_windows = tuple(int(window) for window in temporal_windows)
    if not temporal_windows or any(window <= 0 for window in temporal_windows):
        raise ValueError("temporal_windows must contain positive integers")
    if len(set(temporal_windows)) != len(temporal_windows):
        raise ValueError("temporal_windows must not contain duplicates")

    augmented = np.empty(
        (features.shape[0], BASE_FEATURE_DIM * (1 + 2 * len(temporal_windows)) + SPATIAL_FEATURE_DIM),
        dtype=np.float32,
    )
    spatial = _spatial_features(features)
    augmented[:, :BASE_FEATURE_DIM] = features
    cursor = BASE_FEATURE_DIM
    for history_seconds in temporal_windows:
        means = np.empty_like(features, dtype=np.float32)
        stds = np.empty_like(features, dtype=np.float32)
        for indices in _stream_segments(patient_ids, record_ids, starts_seconds):
            order = indices[np.argsort(starts_seconds[indices], kind="stable")]
            sorted_starts = starts_seconds[order]
            stream_values = features[order]
            stream_means, stream_stds = _history_summary(
                stream_values, sorted_starts, float(history_seconds)
            )
            means[order] = stream_means
            stds[order] = stream_stds
        augmented[:, cursor : cursor + BASE_FEATURE_DIM] = means
        cursor += BASE_FEATURE_DIM
        augmented[:, cursor : cursor + BASE_FEATURE_DIM] = stds
        cursor += BASE_FEATURE_DIM
    augmented[:, cursor:] = spatial
    if not np.isfinite(augmented).all():
        raise ValueError("enhanced features must be finite")
    return augmented
