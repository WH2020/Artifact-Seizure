"""Window-level and clinically meaningful event-level metrics."""

from dataclasses import asdict, dataclass
from bisect import bisect_left

import numpy as np

from .postprocessing import Interval, _positive_runs, _prepare_alarm_segments


@dataclass(frozen=True)
class WindowMetrics:
    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int
    sensitivity: float
    specificity: float
    precision: float
    f1: float

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class EventMetrics:
    events: int
    detected_events: int
    missed_events: int
    false_alarms: int
    censored_alarms: int
    event_sensitivity: float
    nonseizure_hours: float
    false_alarms_per_hour: float
    alarm_duty_cycle: float
    median_detection_latency_seconds: float
    ignored_alarms: int = 0

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class BinaryProbabilityMetrics:
    windows: int
    positive_windows: int
    negative_windows: int
    roc_auc: object
    average_precision: object
    brier_score: float
    threshold: float
    threshold_metrics: WindowMetrics

    def to_dict(self):
        return asdict(self)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def window_metrics(labels, predictions):
    labels = np.asarray(labels, dtype=np.int8)
    predictions = np.asarray(predictions, dtype=np.int8)
    if labels.ndim != 1 or labels.shape != predictions.shape:
        raise ValueError("labels and predictions must be aligned one-dimensional arrays")
    if not np.isin(labels, [0, 1]).all() or not np.isin(predictions, [0, 1]).all():
        raise ValueError("labels and predictions must be binary")

    tp = int(np.sum((labels == 1) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    sensitivity = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    precision = _ratio(tp, tp + fp)
    return WindowMetrics(
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        sensitivity=sensitivity,
        specificity=specificity,
        precision=precision,
        f1=_ratio(2 * precision * sensitivity, precision + sensitivity),
    )


def probability_metrics(labels, probabilities, threshold=0.5):
    """Summarize calibrated binary probabilities without tuning on this split."""

    labels = np.asarray(labels, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or labels.shape != probabilities.shape:
        raise ValueError("labels and probabilities must be aligned one-dimensional arrays")
    if labels.size == 0:
        raise ValueError("labels and probabilities must not be empty")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")

    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    has_both_classes = np.unique(labels).size == 2
    return BinaryProbabilityMetrics(
        windows=int(labels.size),
        positive_windows=int(np.sum(labels == 1)),
        negative_windows=int(np.sum(labels == 0)),
        roc_auc=float(roc_auc_score(labels, probabilities)) if has_both_classes else None,
        average_precision=(
            float(average_precision_score(labels, probabilities))
            if has_both_classes
            else None
        ),
        brier_score=float(brier_score_loss(labels, probabilities)),
        threshold=float(threshold),
        threshold_metrics=window_metrics(labels, probabilities >= threshold),
    )


def labels_to_intervals(labels, record_ids, starts_seconds, window_seconds):
    labels = np.asarray(labels, dtype=np.int8)
    record_ids = np.asarray(record_ids).astype(str)
    starts_seconds = np.asarray(starts_seconds, dtype=float)
    if labels.shape != record_ids.shape or labels.shape != starts_seconds.shape:
        raise ValueError("labels, record_ids, and starts_seconds must align")

    intervals = []
    for record_id, segment_order in _prepare_alarm_segments(
        record_ids, starts_seconds, window_seconds
    ):
        intervals.extend(
            _positive_runs(
                record_id,
                starts_seconds[segment_order],
                labels[segment_order],
                window_seconds,
            )
        )
    return sorted(intervals)


def _overlap(left, right):
    return left.record_id == right.record_id and max(left.start_seconds, right.start_seconds) < min(
        left.end_seconds, right.end_seconds
    )


def _alarm_onset_matches(event, alarm, early_detection_tolerance_seconds):
    return (
        event.record_id == alarm.record_id
        and event.start_seconds - early_detection_tolerance_seconds
        <= alarm.start_seconds
        < event.end_seconds
    )


def _union_duration(intervals):
    total = 0.0
    grouped = {}
    for interval in intervals:
        grouped.setdefault(interval.record_id, []).append(interval)
    for record_intervals in grouped.values():
        current_end = None
        for interval in sorted(record_intervals):
            if current_end is None:
                current_start = interval.start_seconds
                current_end = interval.end_seconds
            elif interval.start_seconds <= current_end:
                current_end = max(current_end, interval.end_seconds)
            else:
                total += current_end - current_start
                current_start = interval.start_seconds
                current_end = interval.end_seconds
        if current_end is not None:
            total += current_end - current_start
    return total


def _intersection_duration(left_intervals, right_intervals):
    total = 0.0
    left_by_record = {}
    right_by_record = {}
    for interval in left_intervals:
        left_by_record.setdefault(interval.record_id, []).append(interval)
    for interval in right_intervals:
        right_by_record.setdefault(interval.record_id, []).append(interval)
    for record_id in left_by_record.keys() & right_by_record.keys():
        left = sorted(left_by_record[record_id])
        right = sorted(right_by_record[record_id])
        left_index = 0
        right_index = 0
        while left_index < len(left) and right_index < len(right):
            start = max(left[left_index].start_seconds, right[right_index].start_seconds)
            end = min(left[left_index].end_seconds, right[right_index].end_seconds)
            if start < end:
                total += end - start
            if left[left_index].end_seconds <= right[right_index].end_seconds:
                left_index += 1
            else:
                right_index += 1
    return total


def event_metrics(
    true_events,
    alarms,
    record_durations_seconds,
    early_detection_tolerance_seconds=0.0,
    ignored_events=(),
):
    """Match alarm onsets and events one-to-one with optional ignored events."""

    true_events = sorted(true_events)
    ignored_events = sorted(ignored_events)
    alarms = sorted(alarms)
    if early_detection_tolerance_seconds < 0:
        raise ValueError("early_detection_tolerance_seconds must be non-negative")
    record_durations_seconds = {
        str(record_id): float(duration)
        for record_id, duration in record_durations_seconds.items()
    }
    if any(duration <= 0 for duration in record_durations_seconds.values()):
        raise ValueError("record durations must be positive")
    for interval in true_events + ignored_events + alarms:
        if interval.record_id not in record_durations_seconds:
            raise ValueError(f"missing duration for record {interval.record_id}")
        if interval.start_seconds < 0 or interval.end_seconds > record_durations_seconds[interval.record_id]:
            raise ValueError(f"interval exceeds record duration: {interval}")

    unmatched_alarm_indices = set(range(len(alarms)))
    alarm_indices_by_record = {}
    alarm_starts_by_record = {}
    for index, alarm in enumerate(alarms):
        alarm_indices_by_record.setdefault(alarm.record_id, []).append(index)
        alarm_starts_by_record.setdefault(alarm.record_id, []).append(alarm.start_seconds)
    events_by_record = {}
    for event in true_events:
        events_by_record.setdefault(event.record_id, []).append(event)
    ignored_events_by_record = {}
    for event in ignored_events:
        ignored_events_by_record.setdefault(event.record_id, []).append(event)

    detected = 0
    latencies = []
    for event in true_events:
        record_indices = alarm_indices_by_record.get(event.record_id, ())
        record_starts = alarm_starts_by_record.get(event.record_id, ())
        position = bisect_left(
            record_starts,
            event.start_seconds - early_detection_tolerance_seconds,
        )
        match = None
        while position < len(record_indices):
            index = record_indices[position]
            if alarms[index].start_seconds >= event.end_seconds:
                break
            if index in unmatched_alarm_indices:
                match = index
                break
            position += 1
        if match is not None:
            detected += 1
            latencies.append(alarms[match].start_seconds - event.start_seconds)
            unmatched_alarm_indices.remove(match)

    total_seconds = float(sum(record_durations_seconds.values()))
    scored_event_intervals = [*true_events, *ignored_events]
    seizure_seconds = _union_duration(scored_event_intervals)
    nonseizure_seconds = max(total_seconds - seizure_seconds, 0.0)
    nonseizure_hours = nonseizure_seconds / 3600.0
    alarm_seconds = _union_duration(alarms)
    alarm_during_seizure_seconds = _intersection_duration(
        alarms,
        scored_event_intervals,
    )
    nonseizure_alarm_seconds = max(alarm_seconds - alarm_during_seizure_seconds, 0.0)
    false_alarms = 0
    censored_alarms = 0
    ignored_alarms = 0
    for index in unmatched_alarm_indices:
        matches_target = any(
            _alarm_onset_matches(
                event,
                alarms[index],
                early_detection_tolerance_seconds,
            )
            for event in events_by_record.get(alarms[index].record_id, ())
        )
        matches_ignored = any(
            _alarm_onset_matches(
                event,
                alarms[index],
                early_detection_tolerance_seconds,
            )
            for event in ignored_events_by_record.get(alarms[index].record_id, ())
        )
        if matches_target:
            censored_alarms += 1
        elif matches_ignored:
            ignored_alarms += 1
        else:
            false_alarms += 1
    return EventMetrics(
        events=len(true_events),
        detected_events=detected,
        missed_events=len(true_events) - detected,
        false_alarms=false_alarms,
        censored_alarms=censored_alarms,
        event_sensitivity=_ratio(detected, len(true_events)),
        nonseizure_hours=nonseizure_hours,
        false_alarms_per_hour=_ratio(false_alarms, nonseizure_hours),
        alarm_duty_cycle=_ratio(nonseizure_alarm_seconds, nonseizure_seconds),
        median_detection_latency_seconds=float(np.median(latencies)) if latencies else float("nan"),
        ignored_alarms=ignored_alarms,
    )
