"""Artifact-aware, causal conversion from window scores to alarm events."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AlarmConfig:
    seizure_threshold: float = 0.5
    artifact_suppression: float = 0.75
    seizure_override_threshold: float = 0.9
    vote_window: int = 3
    votes_required: int = 2
    min_alarm_seconds: float = 2.0
    merge_gap_seconds: float = 5.0
    refractory_seconds: float = 30.0

    def __post_init__(self):
        for name in ("seizure_threshold", "artifact_suppression", "seizure_override_threshold"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.vote_window < 1 or not 1 <= self.votes_required <= self.vote_window:
            raise ValueError("votes_required must be between 1 and vote_window")
        if min(self.min_alarm_seconds, self.merge_gap_seconds, self.refractory_seconds) < 0:
            raise ValueError("alarm durations must be non-negative")


@dataclass(frozen=True, order=True)
class Interval:
    record_id: str
    start_seconds: float
    end_seconds: float

    def __post_init__(self):
        if self.end_seconds <= self.start_seconds:
            raise ValueError("interval end must be after start")


def artifact_adjusted_probability(
    seizure_probability,
    artifact_probability,
    artifact_suppression=0.75,
    seizure_override_threshold=0.9,
):
    seizure_probability = np.asarray(seizure_probability, dtype=float)
    artifact_probability = np.asarray(artifact_probability, dtype=float)
    if seizure_probability.shape != artifact_probability.shape:
        raise ValueError("seizure and artifact probabilities must have the same shape")
    if not 0 <= artifact_suppression <= 1:
        raise ValueError("artifact_suppression must be in [0, 1]")

    adjusted = seizure_probability * (1.0 - artifact_suppression * artifact_probability)
    override = seizure_probability >= seizure_override_threshold
    adjusted[override] = seizure_probability[override]
    return np.clip(adjusted, 0.0, 1.0)


def causal_vote(binary_predictions, window_size=3, votes_required=2):
    binary_predictions = np.asarray(binary_predictions, dtype=np.int8)
    if binary_predictions.ndim != 1:
        raise ValueError("binary_predictions must be one-dimensional")
    if window_size < 1 or not 1 <= votes_required <= window_size:
        raise ValueError("invalid causal vote configuration")
    if binary_predictions.size == 0:
        return np.zeros_like(binary_predictions)
    cumulative = np.cumsum(binary_predictions, dtype=np.int64)
    window_sums = cumulative.copy()
    if binary_predictions.size > window_size:
        window_sums[window_size:] -= cumulative[:-window_size]
    return (window_sums >= votes_required).astype(np.int8)


def _positive_runs(record_id, starts_seconds, decisions, window_seconds):
    starts_seconds = np.asarray(starts_seconds, dtype=float)
    decisions = np.asarray(decisions, dtype=bool)
    positive = np.flatnonzero(decisions)
    if positive.size == 0:
        return []
    boundaries = np.flatnonzero(np.diff(positive) != 1)
    run_starts = np.concatenate(([positive[0]], positive[boundaries + 1]))
    run_ends = np.concatenate((positive[boundaries], [positive[-1]]))
    return [
        Interval(
            record_id,
            float(starts_seconds[start]),
            float(starts_seconds[end]) + window_seconds,
        )
        for start, end in zip(run_starts, run_ends)
    ]


def _contiguous_segments(starts_seconds, window_seconds):
    if starts_seconds.size == 0:
        return []
    tolerance = max(1e-6, window_seconds * 1e-6)
    boundaries = np.flatnonzero(
        ~np.isclose(np.diff(starts_seconds), window_seconds, rtol=0.0, atol=tolerance)
    ) + 1
    return np.split(np.arange(starts_seconds.size), boundaries)


def _prepare_alarm_segments(record_ids, starts_seconds, window_seconds):
    """Sort once and return independently processable contiguous stream indices."""

    record_ids = np.asarray(record_ids).astype(str)
    starts_seconds = np.asarray(starts_seconds, dtype=float)
    if record_ids.ndim != 1 or starts_seconds.ndim != 1 or record_ids.shape != starts_seconds.shape:
        raise ValueError("record_ids and starts_seconds must be aligned one-dimensional arrays")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if record_ids.size == 0:
        return ()

    original_order = np.arange(record_ids.size)
    order = np.lexsort((original_order, starts_seconds, record_ids))
    ordered_records = record_ids[order]
    record_boundaries = np.flatnonzero(ordered_records[1:] != ordered_records[:-1]) + 1
    prepared = []
    for record_order in np.split(order, record_boundaries):
        ordered_starts = starts_seconds[record_order]
        for segment in _contiguous_segments(ordered_starts, window_seconds):
            segment_order = record_order[segment]
            prepared.append((str(record_ids[segment_order[0]]), segment_order))
    return tuple(prepared)


def _merge_intervals(intervals, gap_seconds):
    if not intervals:
        return []
    merged = [intervals[0]]
    for interval in intervals[1:]:
        previous = merged[-1]
        if interval.start_seconds - previous.end_seconds <= gap_seconds:
            merged[-1] = Interval(
                previous.record_id,
                previous.start_seconds,
                max(previous.end_seconds, interval.end_seconds),
            )
        else:
            merged.append(interval)
    return merged


def build_alarm_intervals(
    seizure_probability,
    artifact_probability,
    record_ids,
    starts_seconds,
    window_seconds,
    config=AlarmConfig(),
    _prepared_segments=None,
):
    """Build alarms independently per record using past and current windows only."""

    seizure_probability = np.asarray(seizure_probability, dtype=float)
    artifact_probability = np.asarray(artifact_probability, dtype=float)
    record_ids = np.asarray(record_ids).astype(str)
    starts_seconds = np.asarray(starts_seconds, dtype=float)
    size = seizure_probability.size
    if any(values.ndim != 1 or values.size != size for values in (artifact_probability, record_ids, starts_seconds)):
        raise ValueError("all window arrays must be one-dimensional and aligned")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")

    adjusted = artifact_adjusted_probability(
        seizure_probability,
        artifact_probability,
        artifact_suppression=config.artifact_suppression,
        seizure_override_threshold=config.seizure_override_threshold,
    )
    prepared_segments = (
        _prepare_alarm_segments(record_ids, starts_seconds, window_seconds)
        if _prepared_segments is None
        else _prepared_segments
    )
    alarms = []
    for record_id, segment_order in prepared_segments:
        raw = adjusted[segment_order] >= config.seizure_threshold
        voted = causal_vote(raw, config.vote_window, config.votes_required)
        intervals = _positive_runs(
            record_id, starts_seconds[segment_order], voted, window_seconds
        )
        intervals = _merge_intervals(intervals, config.merge_gap_seconds)
        intervals = [
            interval
            for interval in intervals
            if interval.end_seconds - interval.start_seconds >= config.min_alarm_seconds
        ]

        accepted = []
        for interval in intervals:
            if accepted:
                eligible_start = accepted[-1].end_seconds + config.refractory_seconds
                interval = Interval(
                    interval.record_id,
                    max(interval.start_seconds, eligible_start),
                    interval.end_seconds,
                ) if interval.end_seconds > eligible_start else None
            if interval is not None and interval.end_seconds - interval.start_seconds >= config.min_alarm_seconds:
                accepted.append(interval)
        alarms.extend(accepted)
    return sorted(alarms)
