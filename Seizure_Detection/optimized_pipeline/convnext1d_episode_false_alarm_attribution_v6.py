"""Read-only false-alarm attribution helpers for causal episode notifications."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from Seizure_Detection.optimized_pipeline.metrics import _alarm_onset_matches
from Seizure_Detection.optimized_pipeline.postprocessing import Interval


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


@dataclass(frozen=True)
class AlarmClassificationV6:
    alarms: tuple[Interval, ...]
    detected_indices: np.ndarray
    censored_indices: np.ndarray
    false_indices: np.ndarray
    audit: Mapping[str, object]


def classify_alarm_intervals_v6(
    true_events: Sequence[Interval],
    alarms: Sequence[Interval],
    *,
    tolerance_seconds: float = 30.0,
) -> AlarmClassificationV6:
    """Reproduce the frozen one-to-one event matching and expose alarm classes."""

    if (
        not math.isfinite(tolerance_seconds)
        or tolerance_seconds < 0.0
        or any(not isinstance(value, Interval) for value in true_events)
        or any(not isinstance(value, Interval) for value in alarms)
    ):
        raise ValueError("alarm classification inputs are invalid")
    ordered_events = tuple(sorted(true_events))
    ordered_alarms = tuple(sorted(alarms))
    alarm_indices_by_record: dict[str, list[int]] = {}
    alarm_starts_by_record: dict[str, list[float]] = {}
    events_by_record: dict[str, list[Interval]] = {}
    for index, alarm in enumerate(ordered_alarms):
        alarm_indices_by_record.setdefault(alarm.record_id, []).append(index)
        alarm_starts_by_record.setdefault(alarm.record_id, []).append(
            alarm.start_seconds
        )
    for event in ordered_events:
        events_by_record.setdefault(event.record_id, []).append(event)

    unmatched = set(range(len(ordered_alarms)))
    detected: list[int] = []
    for event in ordered_events:
        indices = alarm_indices_by_record.get(event.record_id, ())
        starts = alarm_starts_by_record.get(event.record_id, ())
        position = bisect_left(starts, event.start_seconds - tolerance_seconds)
        matched: int | None = None
        while position < len(indices):
            index = int(indices[position])
            if ordered_alarms[index].start_seconds >= event.end_seconds:
                break
            if index in unmatched:
                matched = index
                break
            position += 1
        if matched is not None:
            unmatched.remove(matched)
            detected.append(matched)

    censored: list[int] = []
    false: list[int] = []
    for index in sorted(unmatched):
        alarm = ordered_alarms[index]
        if any(
            _alarm_onset_matches(event, alarm, tolerance_seconds)
            for event in events_by_record.get(alarm.record_id, ())
        ):
            censored.append(index)
        else:
            false.append(index)
    detected_array = np.asarray(detected, dtype=np.int64)
    censored_array = np.asarray(censored, dtype=np.int64)
    false_array = np.asarray(false, dtype=np.int64)
    if detected_array.size + censored_array.size + false_array.size != len(
        ordered_alarms
    ):
        raise RuntimeError("alarm classification does not partition all alarms")
    return AlarmClassificationV6(
        alarms=ordered_alarms,
        detected_indices=_readonly(detected_array),
        censored_indices=_readonly(censored_array),
        false_indices=_readonly(false_array),
        audit={
            "schema_version": "convnext1d_episode_alarm_classification_v6",
            "events": len(ordered_events),
            "alarms": len(ordered_alarms),
            "detected_alarms": int(detected_array.size),
            "censored_alarms": int(censored_array.size),
            "false_alarms": int(false_array.size),
            "tolerance_seconds": float(tolerance_seconds),
            "one_to_one_event_matching": True,
        },
    )


def map_alarm_intervals_to_candidate_rows_v6(
    *,
    alarms: Sequence[Interval],
    pulse_row_indices: np.ndarray,
    pulse_record_codes: np.ndarray,
    pulse_starts_seconds: np.ndarray,
    notification_seconds: float = 1.0,
) -> np.ndarray:
    """Map accepted availability-time alarms back to their causal source rows."""

    rows = np.asarray(pulse_row_indices)
    records = np.asarray(pulse_record_codes)
    starts = np.asarray(pulse_starts_seconds)
    if (
        rows.ndim != 1
        or rows.size == 0
        or records.shape != rows.shape
        or starts.shape != rows.shape
        or rows.dtype.kind not in "iu"
        or records.dtype.kind not in "iu"
        or np.any(np.diff(rows) <= 0)
        or not np.isfinite(starts).all()
        or np.any(starts < 0.0)
        or not math.isfinite(notification_seconds)
        or notification_seconds <= 0.0
        or any(not isinstance(value, Interval) for value in alarms)
    ):
        raise ValueError("alarm row mapping inputs are invalid")
    lookup: dict[tuple[str, float], int] = {}
    for row, record, start in zip(rows, records, starts):
        key = (str(int(record)), round(float(start) + notification_seconds, 9))
        if key in lookup:
            raise ValueError("candidate availability-time key is duplicated")
        lookup[key] = int(row)
    mapped: list[int] = []
    for alarm in alarms:
        key = (alarm.record_id, round(float(alarm.start_seconds), 9))
        if key not in lookup:
            raise ValueError(f"alarm has no causal candidate row: {key}")
        mapped.append(lookup[key])
    result = np.asarray(mapped, dtype=np.int64)
    if np.unique(result).size != result.size:
        raise RuntimeError("two alarms map to the same candidate row")
    return _readonly(result)


def quantile_summary_v6(
    values: Sequence[float] | np.ndarray,
) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            "count": 0,
            "minimum": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "maximum": None,
        }
    points = np.quantile(
        array, [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    )
    return {
        "count": int(array.size),
        "minimum": float(points[0]),
        "p25": float(points[1]),
        "median": float(points[2]),
        "p75": float(points[3]),
        "p90": float(points[4]),
        "p95": float(points[5]),
        "p99": float(points[6]),
        "maximum": float(points[7]),
    }


def concentration_summary_v6(
    counts_by_entity: Mapping[str, int],
) -> dict[str, object]:
    if any(
        not isinstance(key, str)
        or isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < 0
        for key, value in counts_by_entity.items()
    ):
        raise ValueError("concentration counts are invalid")
    counts = sorted((int(value) for value in counts_by_entity.values()), reverse=True)
    total = int(sum(counts))
    result: dict[str, object] = {
        "entities": len(counts),
        "active_entities": int(sum(value > 0 for value in counts)),
        "total": total,
        "count_distribution": quantile_summary_v6(counts),
    }
    for take in (1, 5, 10, 20):
        actual = min(take, len(counts))
        subtotal = int(sum(counts[:actual]))
        result[f"top_{take}_entities"] = actual
        result[f"top_{take}_share"] = float(subtotal / total) if total else 0.0
    for percentage in (1, 5, 10, 20):
        actual = (
            max(1, int(math.ceil(len(counts) * percentage / 100.0)))
            if counts
            else 0
        )
        subtotal = int(sum(counts[:actual])) if actual else 0
        result[f"top_{percentage}pct_entities"] = actual
        result[f"top_{percentage}pct_share"] = (
            float(subtotal / total) if total else 0.0
        )
    return result


def feature_contrast_v6(
    *,
    feature_names: Sequence[str],
    alarm_features: np.ndarray,
    false_alarm_mask: np.ndarray,
    detected_alarm_mask: np.ndarray,
    fold_tags: np.ndarray,
) -> list[dict[str, object]]:
    """Compare false and detected alarms and record direction by source fold."""

    names = tuple(str(value) for value in feature_names)
    features = np.asarray(alarm_features)
    false_mask = np.asarray(false_alarm_mask)
    detected_mask = np.asarray(detected_alarm_mask)
    folds = np.asarray(fold_tags)
    if (
        features.ndim != 2
        or features.shape[1] != len(names)
        or features.shape[0] == 0
        or false_mask.shape != (features.shape[0],)
        or detected_mask.shape != false_mask.shape
        or folds.shape != false_mask.shape
        or false_mask.dtype.kind != "b"
        or detected_mask.dtype.kind != "b"
        or folds.dtype.kind not in "iu"
        or not np.isfinite(features).all()
        or np.any(false_mask & detected_mask)
        or not np.any(false_mask)
        or not np.any(detected_mask)
        or len(set(names)) != len(names)
    ):
        raise ValueError("feature contrast inputs are invalid")
    result: list[dict[str, object]] = []
    unique_folds = tuple(int(value) for value in np.unique(folds))
    for index, name in enumerate(names):
        false_values = features[false_mask, index].astype(np.float64)
        detected_values = features[detected_mask, index].astype(np.float64)
        false_median = float(np.median(false_values))
        detected_median = float(np.median(detected_values))
        pooled = features[false_mask | detected_mask, index].astype(np.float64)
        q25, q75 = np.quantile(pooled, [0.25, 0.75])
        scale = max(float(q75 - q25), float(np.std(pooled)), 1e-6)
        fold_rows: dict[str, object] = {}
        positive = 0
        negative = 0
        zero = 0
        for fold in unique_folds:
            local_false = false_mask & (folds == fold)
            local_detected = detected_mask & (folds == fold)
            if not np.any(local_false) or not np.any(local_detected):
                fold_rows[str(fold)] = None
                continue
            delta = float(
                np.median(features[local_false, index])
                - np.median(features[local_detected, index])
            )
            fold_rows[str(fold)] = delta
            if delta > 1e-12:
                positive += 1
            elif delta < -1e-12:
                negative += 1
            else:
                zero += 1
        result.append(
            {
                "feature": name,
                "false": quantile_summary_v6(false_values),
                "detected": quantile_summary_v6(detected_values),
                "false_minus_detected_median": false_median - detected_median,
                "robust_standardized_median_delta": (
                    false_median - detected_median
                )
                / scale,
                "positive_direction_folds": positive,
                "negative_direction_folds": negative,
                "zero_direction_folds": zero,
                "fold_median_deltas": fold_rows,
            }
        )
    result.sort(
        key=lambda row: (
            -max(
                int(row["positive_direction_folds"]),
                int(row["negative_direction_folds"]),
            ),
            -abs(float(row["robust_standardized_median_delta"])),
            str(row["feature"]),
        )
    )
    return result
