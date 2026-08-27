from __future__ import annotations

from collections import Counter

import pytest

from Seizure_Detection.diagnose_tusz_convnext1d_transformer_balanced_oof_false_alarms_v1 import (
    _classify_alarms,
    _concentration,
    _metric_projection,
    _quantiles,
)
from Seizure_Detection.optimized_pipeline.metrics import event_metrics
from Seizure_Detection.optimized_pipeline.postprocessing import Interval


def test_alarm_classification_matches_the_frozen_one_to_one_event_metric_contract():
    events = [
        Interval("r1", 10.0, 20.0),
        Interval("r1", 30.0, 40.0),
        Interval("r2", 5.0, 8.0),
    ]
    alarms = [
        Interval("r1", 9.0, 10.0),
        Interval("r1", 12.0, 13.0),
        Interval("r1", 31.0, 32.0),
        Interval("r1", 100.0, 101.0),
        Interval("r2", 6.0, 7.0),
        Interval("r3", 6.0, 7.0),
    ]

    classified = _classify_alarms(events, alarms, tolerance_seconds=30.0)
    metrics = event_metrics(
        events,
        alarms,
        {"r1": 120.0, "r2": 20.0, "r3": 20.0},
        early_detection_tolerance_seconds=30.0,
    )

    assert len(classified["detected_indices"]) == metrics.detected_events == 3
    assert len(classified["censored_indices"]) == metrics.censored_alarms == 1
    assert len(classified["false_indices"]) == metrics.false_alarms == 2


def test_alarm_classification_is_record_isolated():
    classified = _classify_alarms(
        [Interval("target", 10.0, 20.0)],
        [Interval("other", 10.0, 11.0)],
        tolerance_seconds=30.0,
    )
    assert classified["detected_indices"] == []
    assert classified["censored_indices"] == []
    assert classified["false_indices"] == [0]


def test_concentration_preserves_totals_and_uses_ceil_for_top_slices():
    result = _concentration(Counter({"p1": 50, "p2": 30, "p3": 20}))
    assert result["entities"] == 3
    assert result["total"] == 100
    assert result["top_1pct_entities"] == 1
    assert result["top_10pct_entities"] == 1
    assert result["top_10pct_share"] == pytest.approx(0.5)


def test_probability_projection_does_not_mislabel_binary_decisions_as_calibration():
    projected = _metric_projection(
        {
            "event": {
                "event_sensitivity": 0.5,
                "false_alarms_per_hour": 2.0,
                "alarm_duty_cycle": 0.1,
                "median_detection_latency_seconds": 3.0,
                "events": 10,
                "detected_events": 5,
            },
            "duration_strata": {
                name: {"event_sensitivity": 0.5}
                for name in ("le_10", "10_30", "30_60", "gt_60")
            },
            "window": {"sensitivity": 0.4},
            "probability": {"brier_score": 0.25},
        }
    )
    assert "probability" not in projected


def test_empty_quantiles_are_explicit_and_finite_quantiles_ignore_nonfinite_values():
    assert _quantiles([])["count"] == 0
    result = _quantiles([1.0, 2.0, float("nan"), float("inf")])
    assert result["count"] == 2
    assert result["median"] == pytest.approx(1.5)
