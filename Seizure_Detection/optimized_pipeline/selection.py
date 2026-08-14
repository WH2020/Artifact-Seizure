"""Validation-only operating-point selection."""

from dataclasses import replace

import numpy as np

from .metrics import event_metrics, labels_to_intervals
from .postprocessing import (
    AlarmConfig,
    _merge_intervals,
    _positive_runs,
    _prepare_alarm_segments,
    build_alarm_intervals,
    causal_vote,
)


def _choose_candidate(
    candidates,
    minimum_event_sensitivity,
    maximum_alarm_duty_cycle,
):
    eligible = [
        item
        for item in candidates
        if item[1].event_sensitivity >= minimum_event_sensitivity
        and item[1].alarm_duty_cycle <= maximum_alarm_duty_cycle
    ]
    if not eligible:
        duty_feasible = [
            item[1].event_sensitivity
            for item in candidates
            if item[1].alarm_duty_cycle <= maximum_alarm_duty_cycle
        ]
        best_sensitivity = max(duty_feasible, default=0.0)
        raise ValueError(
            "no alarm configuration reached event sensitivity "
            f"{minimum_event_sensitivity:.3f} with alarm duty cycle at most "
            f"{maximum_alarm_duty_cycle:.3f}; best duty-feasible sensitivity "
            f"was {best_sensitivity:.3f}"
        )
    return min(
        eligible,
        key=lambda item: (
            item[1].false_alarms_per_hour,
            item[1].alarm_duty_cycle,
            -item[1].event_sensitivity,
            abs(item[0].seizure_threshold - 0.5),
        ),
    )


def select_alarm_config(
    labels,
    seizure_probability,
    artifact_probability,
    record_ids,
    starts_seconds,
    window_seconds,
    record_durations_seconds,
    minimum_event_sensitivity=0.8,
    maximum_alarm_duty_cycle=0.1,
    early_detection_tolerance_seconds=30.0,
    base_config=AlarmConfig(),
    seizure_thresholds=(
        0.0005,
        0.00075,
        0.001,
        0.0015,
        0.002,
        0.003,
        0.004,
        0.005,
        0.006,
        0.008,
        0.01,
        0.015,
        0.02,
        0.05,
        0.1,
        0.2,
        0.3,
        0.5,
    ),
    artifact_suppressions=(0.0, 0.5, 0.75, 1.0),
    vote_options=((1, 1), (3, 2), (5, 3)),
    minimum_alarm_seconds=(1.0, 2.0),
    merge_gap_seconds=(0.0, 5.0),
    refractory_seconds=(0.0, 30.0, 60.0),
):
    """Choose the lowest-FA/h non-degenerate validation configuration."""

    if not 0 <= minimum_event_sensitivity <= 1:
        raise ValueError("minimum_event_sensitivity must be in [0, 1]")
    if not 0 <= maximum_alarm_duty_cycle <= 1:
        raise ValueError("maximum_alarm_duty_cycle must be in [0, 1]")

    true_events = labels_to_intervals(labels, record_ids, starts_seconds, window_seconds)
    prepared_segments = _prepare_alarm_segments(record_ids, starts_seconds, window_seconds)
    candidates = []
    for threshold in seizure_thresholds:
        for suppression in artifact_suppressions:
            for vote_window, votes_required in vote_options:
                for min_alarm in minimum_alarm_seconds:
                    for merge_gap in merge_gap_seconds:
                        for refractory in refractory_seconds:
                            config = replace(
                                base_config,
                                seizure_threshold=threshold,
                                artifact_suppression=suppression,
                                vote_window=vote_window,
                                votes_required=votes_required,
                                min_alarm_seconds=min_alarm,
                                merge_gap_seconds=merge_gap,
                                refractory_seconds=refractory,
                            )
                            alarms = build_alarm_intervals(
                                seizure_probability,
                                artifact_probability,
                                record_ids,
                                starts_seconds,
                                window_seconds,
                                config,
                                _prepared_segments=prepared_segments,
                            )
                            metrics = event_metrics(
                                true_events,
                                alarms,
                                record_durations_seconds,
                                early_detection_tolerance_seconds,
                            )
                            candidates.append((config, metrics))

    return _choose_candidate(
        candidates,
        minimum_event_sensitivity,
        maximum_alarm_duty_cycle,
    )


def select_seizure_only_alarm_config(
    labels,
    seizure_probability,
    record_ids,
    starts_seconds,
    window_seconds,
    record_durations_seconds,
    minimum_event_sensitivity=0.8,
    maximum_alarm_duty_cycle=0.1,
    early_detection_tolerance_seconds=30.0,
    base_config=AlarmConfig(),
    seizure_thresholds=(
        0.0005,
        0.00075,
        0.001,
        0.0015,
        0.002,
        0.003,
        0.004,
        0.005,
        0.006,
        0.008,
        0.01,
        0.015,
        0.02,
        0.05,
        0.1,
        0.2,
        0.3,
        0.5,
    ),
    vote_options=((1, 1), (3, 2), (5, 3)),
    minimum_alarm_seconds=(1.0, 2.0),
    merge_gap_seconds=(0.0, 5.0),
    refractory_seconds=(0.0, 30.0, 60.0),
    true_events=None,
):
    """Select an ungated alarm configuration while caching thresholded runs.

    This is equivalent to ``select_alarm_config(..., artifact_suppressions=(0.0,))``
    but avoids rebuilding the same causal vote output for every duration setting.
    The reduced repeated work is material for the 1.5 million-window TUSZ dev set.
    """

    if not 0 <= minimum_event_sensitivity <= 1:
        raise ValueError("minimum_event_sensitivity must be in [0, 1]")
    if not 0 <= maximum_alarm_duty_cycle <= 1:
        raise ValueError("maximum_alarm_duty_cycle must be in [0, 1]")

    labels = np.asarray(labels, dtype=np.int8)
    seizure_probability = np.asarray(seizure_probability, dtype=float)
    record_ids = np.asarray(record_ids).astype(str)
    starts_seconds = np.asarray(starts_seconds, dtype=float)
    if any(
        values.ndim != 1 or values.shape != labels.shape
        for values in (seizure_probability, record_ids, starts_seconds)
    ):
        raise ValueError("all window arrays must be one-dimensional and aligned")
    if not np.isfinite(seizure_probability).all() or np.any(
        (seizure_probability < 0.0) | (seizure_probability > 1.0)
    ):
        raise ValueError("seizure_probability must be finite and in [0, 1]")

    true_events = (
        labels_to_intervals(labels, record_ids, starts_seconds, window_seconds)
        if true_events is None
        else sorted(true_events)
    )
    prepared_segments = _prepare_alarm_segments(record_ids, starts_seconds, window_seconds)
    candidates = []

    for threshold in seizure_thresholds:
        thresholded = seizure_probability >= threshold
        for vote_window, votes_required in vote_options:
            segment_runs = []
            for record_id, segment_order in prepared_segments:
                voted = causal_vote(
                    thresholded[segment_order], vote_window, votes_required
                )
                segment_runs.append(
                    _positive_runs(
                        record_id,
                        starts_seconds[segment_order],
                        voted,
                        window_seconds,
                    )
                )

            merged_by_gap = {
                merge_gap: [
                    _merge_intervals(intervals, merge_gap)
                    for intervals in segment_runs
                ]
                for merge_gap in merge_gap_seconds
            }
            for min_alarm in minimum_alarm_seconds:
                for merge_gap in merge_gap_seconds:
                    duration_filtered = [
                        [
                            interval
                            for interval in intervals
                            if interval.end_seconds - interval.start_seconds >= min_alarm
                        ]
                        for intervals in merged_by_gap[merge_gap]
                    ]
                    for refractory in refractory_seconds:
                        config = replace(
                            base_config,
                            seizure_threshold=threshold,
                            artifact_suppression=0.0,
                            vote_window=vote_window,
                            votes_required=votes_required,
                            min_alarm_seconds=min_alarm,
                            merge_gap_seconds=merge_gap,
                            refractory_seconds=refractory,
                        )
                        alarms = []
                        for intervals in duration_filtered:
                            accepted = []
                            for interval in intervals:
                                if accepted:
                                    eligible_start = (
                                        accepted[-1].end_seconds + refractory
                                    )
                                    interval = (
                                        replace(interval, start_seconds=max(
                                            interval.start_seconds, eligible_start
                                        ))
                                        if interval.end_seconds > eligible_start
                                        else None
                                    )
                                if (
                                    interval is not None
                                    and interval.end_seconds - interval.start_seconds
                                    >= min_alarm
                                ):
                                    accepted.append(interval)
                            alarms.extend(accepted)
                        metrics = event_metrics(
                            true_events,
                            sorted(alarms),
                            record_durations_seconds,
                            early_detection_tolerance_seconds,
                        )
                        candidates.append((config, metrics))

    return _choose_candidate(
        candidates,
        minimum_event_sensitivity,
        maximum_alarm_duty_cycle,
    )
