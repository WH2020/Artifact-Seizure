"""Causal sliding confirmation and rolling seizure-burden notifications."""

from dataclasses import dataclass, replace
from bisect import bisect_left

import numpy as np

from .postprocessing import Interval


EVENT_MARK_LEVEL = "EVENT_MARK"


@dataclass(frozen=True)
class BurdenConfig:
    # Kept as ``epoch_seconds`` for compatibility; this is the causal
    # confirmation-window width, not a non-overlapping output epoch.
    epoch_seconds: float = 10.0
    minimum_evidence_seconds: float = 1.0
    burden_window_seconds: float = 300.0
    minimum_history_seconds: float = 60.0
    notification_threshold: float = 0.1
    reset_threshold: float = 0.08
    notification_persistence_epochs: int = 1
    notification_cooldown_seconds: float = 300.0
    step_seconds: float = 1.0

    def __post_init__(self):
        if self.epoch_seconds <= 0:
            raise ValueError("epoch_seconds must be positive")
        if self.step_seconds <= 0:
            raise ValueError("step_seconds must be positive")
        if not np.isclose(
            self.epoch_seconds / self.step_seconds,
            round(self.epoch_seconds / self.step_seconds),
        ):
            raise ValueError("epoch_seconds must be a multiple of step_seconds")
        if not 0 < self.minimum_evidence_seconds <= self.epoch_seconds:
            raise ValueError("minimum_evidence_seconds must be in (0, epoch_seconds]")
        if self.burden_window_seconds < self.step_seconds:
            raise ValueError("burden_window_seconds must span at least one step")
        if not np.isclose(
            self.burden_window_seconds / self.step_seconds,
            round(self.burden_window_seconds / self.step_seconds),
        ):
            raise ValueError("burden_window_seconds must be a multiple of step_seconds")
        if not (
            self.step_seconds
            <= self.minimum_history_seconds
            <= self.burden_window_seconds
        ):
            raise ValueError("minimum_history_seconds must be within the burden window")
        if not 0 <= self.reset_threshold < self.notification_threshold <= 1:
            raise ValueError("burden reset threshold must be below notification threshold")
        if self.notification_persistence_epochs < 1:
            raise ValueError("notification_persistence_epochs must be positive")
        if self.notification_cooldown_seconds < 0:
            raise ValueError("notification_cooldown_seconds must be non-negative")

    def with_notification_threshold(self, threshold):
        threshold = float(threshold)
        return replace(
            self,
            notification_threshold=threshold,
            reset_threshold=max(0.0, threshold * 0.8),
        )


@dataclass(frozen=True, order=True)
class BurdenPoint:
    record_id: str
    epoch_start_seconds: float
    available_at_seconds: float
    evidence_seconds: float
    epoch_positive: bool
    burden_fraction: float
    history_seconds: float
    notification_eligible: bool


@dataclass(frozen=True, order=True)
class Notification:
    record_id: str
    time_seconds: float
    level: str
    burden_fraction: float


@dataclass(frozen=True)
class NotificationMetrics:
    events: int
    detected_events: int
    missed_events: int
    notifications: int
    false_notifications: int
    censored_notifications: int
    ignored_notifications: int
    event_sensitivity: float
    scored_non_target_hours: float
    false_notifications_per_hour: float
    median_detection_latency_seconds: float

    def to_dict(self):
        return self.__dict__.copy()


def _validated_durations(record_durations):
    durations = {
        str(record_id): float(duration)
        for record_id, duration in record_durations.items()
    }
    if not durations or any(
        not np.isfinite(duration) or duration <= 0
        for duration in durations.values()
    ):
        raise ValueError("record durations must be positive and finite")
    return durations


def _validated_intervals(intervals, durations):
    output = []
    for interval in sorted(intervals):
        if interval.record_id not in durations:
            raise ValueError(f"missing duration for record {interval.record_id}")
        if interval.start_seconds < 0 or interval.end_seconds > durations[interval.record_id]:
            raise ValueError(f"interval exceeds record duration: {interval}")
        output.append(interval)
    return output


def _union_duration(intervals):
    total = 0.0
    by_record = {}
    for interval in sorted(intervals):
        by_record.setdefault(interval.record_id, []).append(interval)
    for record_intervals in by_record.values():
        current_start = None
        current_end = None
        for interval in record_intervals:
            if current_end is None or interval.start_seconds > current_end:
                if current_end is not None:
                    total += current_end - current_start
                current_start = interval.start_seconds
                current_end = interval.end_seconds
            else:
                current_end = max(current_end, interval.end_seconds)
        if current_end is not None:
            total += current_end - current_start
    return total


def _expanded_intervals(
    intervals,
    durations,
    early_tolerance_seconds,
    post_event_tolerance_seconds,
):
    return [
        Interval(
            interval.record_id,
            max(0.0, interval.start_seconds - early_tolerance_seconds),
            min(
                durations[interval.record_id],
                interval.end_seconds + post_event_tolerance_seconds,
            ),
        )
        for interval in intervals
    ]


def build_burden_trace(evidence_intervals, record_durations, config=BurdenConfig()):
    """Build a record-local trace from causal sliding confirmation windows.

    The first point is available only after one complete confirmation window.
    A point available at ``t`` uses evidence no later than ``t`` from the
    trailing confirmation window ending at ``t``.  Sliding confirmation drives
    only ``EVENT_MARK``.  Burden independently sums the underlying accepted
    physiologic evidence in the trailing burden window, so a one-second input
    cannot be dilated into ten burden seconds.  The burden denominator is always
    the full configured burden window, including during warm-up.
    """

    durations = _validated_durations(record_durations)
    evidence_intervals = _validated_intervals(evidence_intervals, durations)
    by_record = {}
    for interval in evidence_intervals:
        record_intervals = by_record.setdefault(interval.record_id, [])
        if (
            record_intervals
            and interval.start_seconds <= record_intervals[-1].end_seconds
        ):
            previous = record_intervals[-1]
            record_intervals[-1] = Interval(
                interval.record_id,
                previous.start_seconds,
                max(previous.end_seconds, interval.end_seconds),
            )
        else:
            record_intervals.append(interval)

    confirmation_steps = int(round(config.epoch_seconds / config.step_seconds))
    burden_steps = int(round(config.burden_window_seconds / config.step_seconds))
    points = []
    for record_id, duration in sorted(durations.items()):
        step_count = int(np.floor((duration + 1e-9) / config.step_seconds))
        if step_count == 0:
            continue
        occupancy = np.zeros(step_count, dtype=float)
        for interval in by_record.get(record_id, ()):
            first = max(int(np.floor(interval.start_seconds / config.step_seconds)), 0)
            last = min(
                int(np.ceil(interval.end_seconds / config.step_seconds)),
                step_count,
            )
            for step_index in range(first, last):
                step_start = step_index * config.step_seconds
                step_end = step_start + config.step_seconds
                occupancy[step_index] += max(
                    0.0,
                    min(step_end, interval.end_seconds)
                    - max(step_start, interval.start_seconds),
                )
        occupancy = np.clip(occupancy, 0.0, config.step_seconds)
        occupancy_cumulative = np.concatenate(([0.0], np.cumsum(occupancy)))
        evidence_seconds = np.empty(step_count, dtype=float)
        for step_index in range(step_count):
            lower = max(0, step_index + 1 - confirmation_steps)
            evidence_seconds[step_index] = (
                occupancy_cumulative[step_index + 1]
                - occupancy_cumulative[lower]
            )
        positive = (
            (evidence_seconds + 1e-9 >= config.minimum_evidence_seconds)
            & (occupancy > 1e-9)
        )
        positive[: confirmation_steps - 1] = False
        for step_index in range(confirmation_steps - 1, step_count):
            lower = max(0, step_index + 1 - burden_steps)
            burden_evidence_seconds = (
                occupancy_cumulative[step_index + 1]
                - occupancy_cumulative[lower]
            )
            burden = float(
                burden_evidence_seconds / config.burden_window_seconds
            )
            history_seconds = min(
                (step_index + 1) * config.step_seconds,
                config.burden_window_seconds,
            )
            step_start = step_index * config.step_seconds
            points.append(
                BurdenPoint(
                    record_id=record_id,
                    epoch_start_seconds=float(step_start),
                    available_at_seconds=float(step_start + config.step_seconds),
                    evidence_seconds=float(evidence_seconds[step_index]),
                    epoch_positive=bool(positive[step_index]),
                    burden_fraction=burden,
                    history_seconds=float(history_seconds),
                    notification_eligible=(
                        history_seconds + 1e-9 >= config.minimum_history_seconds
                    ),
                )
            )
    return points


def build_soft_burden_trace(
    record_ids,
    starts_seconds,
    ends_seconds,
    occupancy_probabilities,
    record_durations,
    config=BurdenConfig(epoch_seconds=1.0),
    event_marker_threshold=0.5,
):
    """Build burden from causal probability-weighted occupancy evidence.

    Candidate intervals must not overlap within a record. Time outside a
    candidate interval contributes zero occupancy. The probability attached to
    an interval weights only the duration covered by that interval, so a
    one-second candidate can contribute at most one probability-weighted
    second to the trailing burden window.
    """

    durations = _validated_durations(record_durations)
    record_ids = np.asarray(record_ids).astype(str)
    starts = np.asarray(starts_seconds, dtype=float)
    ends = np.asarray(ends_seconds, dtype=float)
    probabilities = np.asarray(occupancy_probabilities, dtype=float)
    size = probabilities.size
    if any(
        values.ndim != 1 or values.size != size
        for values in (record_ids, starts, ends)
    ):
        raise ValueError("soft occupancy arrays must be aligned and one-dimensional")
    if (
        not np.isfinite(starts).all()
        or not np.isfinite(ends).all()
        or np.any(ends <= starts)
    ):
        raise ValueError("soft occupancy intervals must be finite and non-empty")
    if (
        not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("occupancy probabilities must be finite and in [0, 1]")
    if not 0 <= event_marker_threshold <= 1:
        raise ValueError("event_marker_threshold must be in [0, 1]")

    order = np.lexsort((starts, record_ids))
    by_record = {}
    prior_end = {}
    for index in order:
        record_id = str(record_ids[index])
        if record_id not in durations:
            raise ValueError(f"missing duration for record {record_id}")
        start = float(starts[index])
        end = float(ends[index])
        if start < 0 or end > durations[record_id] + 1e-9:
            raise ValueError(f"soft occupancy interval exceeds record duration: {record_id}")
        if record_id in prior_end and start < prior_end[record_id] - 1e-9:
            raise ValueError(f"soft occupancy intervals overlap for record {record_id}")
        prior_end[record_id] = end
        by_record.setdefault(record_id, []).append(
            (start, end, float(probabilities[index]))
        )

    confirmation_steps = int(round(config.epoch_seconds / config.step_seconds))
    burden_steps = int(round(config.burden_window_seconds / config.step_seconds))
    points = []
    for record_id, duration in sorted(durations.items()):
        step_count = int(np.floor((duration + 1e-9) / config.step_seconds))
        if step_count == 0:
            continue
        occupancy = np.zeros(step_count, dtype=float)
        for start, end, probability in by_record.get(record_id, ()):
            first = max(int(np.floor(start / config.step_seconds)), 0)
            last = min(int(np.ceil(end / config.step_seconds)), step_count)
            for step_index in range(first, last):
                step_start = step_index * config.step_seconds
                step_end = step_start + config.step_seconds
                overlap = max(0.0, min(step_end, end) - max(step_start, start))
                occupancy[step_index] += probability * overlap
        occupancy = np.clip(occupancy, 0.0, config.step_seconds)
        cumulative = np.concatenate(([0.0], np.cumsum(occupancy)))
        for step_index in range(step_count):
            confirmation_lower = max(0, step_index + 1 - confirmation_steps)
            evidence_seconds = cumulative[step_index + 1] - cumulative[confirmation_lower]
            burden_lower = max(0, step_index + 1 - burden_steps)
            burden_evidence = cumulative[step_index + 1] - cumulative[burden_lower]
            history_seconds = min(
                (step_index + 1) * config.step_seconds,
                config.burden_window_seconds,
            )
            step_start = step_index * config.step_seconds
            points.append(
                BurdenPoint(
                    record_id=record_id,
                    epoch_start_seconds=float(step_start),
                    available_at_seconds=float(step_start + config.step_seconds),
                    evidence_seconds=float(evidence_seconds),
                    epoch_positive=bool(
                        occupancy[step_index]
                        + 1e-12
                        >= event_marker_threshold * config.step_seconds
                    ),
                    burden_fraction=float(
                        burden_evidence / config.burden_window_seconds
                    ),
                    history_seconds=float(history_seconds),
                    notification_eligible=(
                        history_seconds + 1e-9 >= config.minimum_history_seconds
                    ),
                )
            )
    return points


def build_event_marker_notifications(points):
    """Emit one EVENT_MARK at the first accepted step in each positive run."""

    output = []
    by_record = {}
    for point in sorted(points):
        by_record.setdefault(point.record_id, []).append(point)
    for record_points in by_record.values():
        active = False
        for point in record_points:
            if point.epoch_positive and not active:
                output.append(
                    Notification(
                        point.record_id,
                        point.available_at_seconds,
                        EVENT_MARK_LEVEL,
                        point.burden_fraction,
                    )
                )
            active = point.epoch_positive
    return sorted(output)


def build_burden_notifications(points, config=BurdenConfig(), level=None):
    """Emit one hysteretic notification per rolling-burden excursion."""

    level = level or f"burden_{int(round(config.notification_threshold * 100))}pct"
    output = []
    by_record = {}
    for point in sorted(points):
        by_record.setdefault(point.record_id, []).append(point)
    for record_points in by_record.values():
        armed = True
        consecutive = 0
        last_notification = -np.inf
        for point in record_points:
            if not point.notification_eligible:
                consecutive = 0
                continue
            if point.burden_fraction < config.reset_threshold:
                armed = True
                consecutive = 0
                continue
            if point.burden_fraction < config.notification_threshold:
                consecutive = 0
                continue
            consecutive += 1
            cooldown_complete = (
                point.available_at_seconds - last_notification
                >= config.notification_cooldown_seconds
            )
            if (
                armed
                and cooldown_complete
                and consecutive >= config.notification_persistence_epochs
            ):
                output.append(
                    Notification(
                        point.record_id,
                        point.available_at_seconds,
                        level,
                        point.burden_fraction,
                    )
                )
                last_notification = point.available_at_seconds
                armed = False
    return sorted(output)


def notifications_from_intervals(intervals, level="source_alarm"):
    return [
        Notification(
            interval.record_id,
            interval.start_seconds,
            level,
            float("nan"),
        )
        for interval in sorted(intervals)
    ]


def _notification_matches(
    event,
    notification,
    early_tolerance_seconds,
    post_event_tolerance_seconds,
):
    return (
        event.record_id == notification.record_id
        and event.start_seconds - early_tolerance_seconds
        <= notification.time_seconds
        < event.end_seconds + post_event_tolerance_seconds
    )


def notification_metrics(
    target_events,
    notifications,
    record_durations,
    early_tolerance_seconds=0.0,
    post_event_tolerance_seconds=0.0,
    ignored_events=(),
):
    """Score point notifications against target events with optional ignored events."""

    if min(early_tolerance_seconds, post_event_tolerance_seconds) < 0:
        raise ValueError("notification tolerances must be non-negative")
    durations = _validated_durations(record_durations)
    target_events = _validated_intervals(target_events, durations)
    ignored_events = _validated_intervals(ignored_events, durations)
    notifications = sorted(notifications)
    for notification in notifications:
        if notification.record_id not in durations:
            raise ValueError(f"missing duration for record {notification.record_id}")
        if not 0 <= notification.time_seconds <= durations[notification.record_id]:
            raise ValueError(f"notification exceeds record duration: {notification}")

    indices_by_record = {}
    times_by_record = {}
    for index, notification in enumerate(notifications):
        indices_by_record.setdefault(notification.record_id, []).append(index)
        times_by_record.setdefault(notification.record_id, []).append(
            notification.time_seconds
        )
    unmatched = set(range(len(notifications)))
    detected = 0
    latencies = []
    for event in target_events:
        indices = indices_by_record.get(event.record_id, ())
        times = times_by_record.get(event.record_id, ())
        position = bisect_left(times, event.start_seconds - early_tolerance_seconds)
        while position < len(indices):
            index = indices[position]
            notification = notifications[index]
            if notification.time_seconds >= event.end_seconds + post_event_tolerance_seconds:
                break
            if index in unmatched:
                detected += 1
                latencies.append(notification.time_seconds - event.start_seconds)
                unmatched.remove(index)
                break
            position += 1

    false_notifications = 0
    censored_notifications = 0
    ignored_notifications = 0
    for index in unmatched:
        notification = notifications[index]
        matches_target = any(
            _notification_matches(
                event,
                notification,
                early_tolerance_seconds,
                post_event_tolerance_seconds,
            )
            for event in target_events
            if event.record_id == notification.record_id
        )
        matches_ignored = any(
            _notification_matches(
                event,
                notification,
                early_tolerance_seconds,
                post_event_tolerance_seconds,
            )
            for event in ignored_events
            if event.record_id == notification.record_id
        )
        if matches_target:
            censored_notifications += 1
        elif matches_ignored:
            ignored_notifications += 1
        else:
            false_notifications += 1

    excluded_seconds = _union_duration(
        _expanded_intervals(
            [*target_events, *ignored_events],
            durations,
            early_tolerance_seconds,
            post_event_tolerance_seconds,
        )
    )
    scored_non_target_hours = max(
        sum(durations.values()) - excluded_seconds, 0.0
    ) / 3600.0
    event_count = len(target_events)
    return NotificationMetrics(
        events=event_count,
        detected_events=detected,
        missed_events=event_count - detected,
        notifications=len(notifications),
        false_notifications=false_notifications,
        censored_notifications=censored_notifications,
        ignored_notifications=ignored_notifications,
        event_sensitivity=(detected / event_count if event_count else float("nan")),
        scored_non_target_hours=scored_non_target_hours,
        false_notifications_per_hour=(
            false_notifications / scored_non_target_hours
            if scored_non_target_hours
            else float("nan")
        ),
        median_detection_latency_seconds=(
            float(np.median(latencies)) if latencies else float("nan")
        ),
    )


def notification_reference_metrics(reference, predicted, tolerance_seconds=10.0):
    """Match predicted and reference notification crossings by record and time."""

    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be non-negative")
    reference = sorted(reference)
    predicted = sorted(predicted)
    if any(
        not np.isfinite(item.time_seconds)
        for item in (*reference, *predicted)
    ):
        raise ValueError("notification crossing times must be finite")

    reference_by_record = {}
    predicted_by_record = {}
    for item in reference:
        reference_by_record.setdefault(item.record_id, []).append(item)
    for item in predicted:
        predicted_by_record.setdefault(item.record_id, []).append(item)

    latencies = []
    detected = 0
    for record_id in sorted(set(reference_by_record) | set(predicted_by_record)):
        expected = reference_by_record.get(record_id, ())
        observed = predicted_by_record.get(record_id, ())
        rows = len(expected)
        columns = len(observed)
        matches = np.zeros((rows + 1, columns + 1), dtype=np.int32)
        costs = np.zeros((rows + 1, columns + 1), dtype=float)
        actions = np.zeros((rows + 1, columns + 1), dtype=np.int8)
        actions[1:, 0] = 1
        actions[0, 1:] = 2
        for row in range(1, rows + 1):
            for column in range(1, columns + 1):
                candidates = [
                    (matches[row - 1, column], costs[row - 1, column], 1),
                    (matches[row, column - 1], costs[row, column - 1], 2),
                ]
                distance = abs(
                    observed[column - 1].time_seconds
                    - expected[row - 1].time_seconds
                )
                if distance <= tolerance_seconds:
                    candidates.append((
                        matches[row - 1, column - 1] + 1,
                        costs[row - 1, column - 1] + distance,
                        3,
                    ))
                count, cost, action = max(
                    candidates,
                    key=lambda item: (
                        item[0],
                        -item[1],
                        item[2] == 3,
                        item[2] == 1,
                    ),
                )
                matches[row, column] = count
                costs[row, column] = cost
                actions[row, column] = action

        row, column = rows, columns
        while row and column:
            action = int(actions[row, column])
            if action == 3:
                latencies.append(
                    observed[column - 1].time_seconds
                    - expected[row - 1].time_seconds
                )
                row -= 1
                column -= 1
            elif action == 1:
                row -= 1
            else:
                column -= 1
        detected += int(matches[rows, columns])
    return {
        "reference_notifications": len(reference),
        "detected_reference_notifications": detected,
        "missed_reference_notifications": len(reference) - detected,
        "reference_sensitivity": (
            detected / len(reference) if reference else None
        ),
        "false_predicted_notifications": len(predicted) - detected,
        "median_crossing_latency_seconds": (
            float(np.median(latencies)) if latencies else None
        ),
    }
