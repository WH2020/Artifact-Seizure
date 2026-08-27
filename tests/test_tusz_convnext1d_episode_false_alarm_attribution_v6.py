from __future__ import annotations

import numpy as np

from Seizure_Detection.optimized_pipeline.convnext1d_episode_false_alarm_attribution_v6 import (
    classify_alarm_intervals_v6,
    concentration_summary_v6,
    feature_contrast_v6,
    map_alarm_intervals_to_candidate_rows_v6,
    quantile_summary_v6,
)
from Seizure_Detection.optimized_pipeline.postprocessing import Interval


def test_alarm_classification_matches_frozen_one_to_one_event_semantics():
    events = (
        Interval("1", 100.0, 110.0),
        Interval("1", 200.0, 210.0),
    )
    alarms = (
        Interval("1", 80.0, 81.0),
        Interval("1", 90.0, 91.0),
        Interval("1", 150.0, 151.0),
        Interval("1", 205.0, 206.0),
        Interval("2", 10.0, 11.0),
    )
    classified = classify_alarm_intervals_v6(events, alarms, tolerance_seconds=30.0)
    np.testing.assert_array_equal(classified.detected_indices, [0, 3])
    np.testing.assert_array_equal(classified.censored_indices, [1])
    np.testing.assert_array_equal(classified.false_indices, [2, 4])
    assert classified.audit["detected_alarms"] == 2
    assert classified.audit["censored_alarms"] == 1
    assert classified.audit["false_alarms"] == 2


def test_alarm_to_candidate_row_mapping_uses_availability_time_exactly():
    rows = map_alarm_intervals_to_candidate_rows_v6(
        alarms=(
            Interval("1", 2.0, 3.0),
            Interval("2", 6.0, 7.0),
        ),
        pulse_row_indices=np.asarray([10, 11, 20], dtype=np.int64),
        pulse_record_codes=np.asarray([1, 1, 2], dtype=np.int64),
        pulse_starts_seconds=np.asarray([0.0, 1.0, 5.0]),
        notification_seconds=1.0,
    )
    np.testing.assert_array_equal(rows, [11, 20])
    assert rows.flags.writeable is False


def test_quantiles_and_concentration_are_deterministic():
    summary = quantile_summary_v6(np.asarray([1.0, 2.0, 3.0, 4.0]))
    assert summary["count"] == 4
    assert summary["median"] == 2.5
    assert summary["maximum"] == 4.0
    concentration = concentration_summary_v6({"a": 8, "b": 1, "c": 1})
    assert concentration["total"] == 10
    assert concentration["entities"] == 3
    assert concentration["top_1_entities"] == 1
    assert concentration["top_1_share"] == 0.8


def test_feature_contrast_reports_fold_consistent_false_alarm_direction():
    features = np.asarray(
        [
            [4.0, 0.0],
            [5.0, 0.2],
            [1.0, 0.1],
            [2.0, 0.3],
            [6.0, 0.0],
            [7.0, 0.2],
            [2.0, 0.1],
            [3.0, 0.3],
        ],
        dtype=np.float32,
    )
    classes = np.asarray([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.uint8)
    folds = np.asarray([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int8)
    rows = feature_contrast_v6(
        feature_names=("burden", "noise"),
        alarm_features=features,
        false_alarm_mask=classes == 0,
        detected_alarm_mask=classes == 1,
        fold_tags=folds,
    )
    burden = next(row for row in rows if row["feature"] == "burden")
    assert burden["false_minus_detected_median"] > 0.0
    assert burden["positive_direction_folds"] == 2
    assert burden["negative_direction_folds"] == 0
