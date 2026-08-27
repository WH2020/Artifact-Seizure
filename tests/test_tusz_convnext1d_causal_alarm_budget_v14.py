from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from Seizure_Detection.optimized_pipeline.convnext1d_causal_alarm_budget_v14 import (
    CausalAlarmBudgetConfig,
    build_causal_alarm_budget_intervals_v14,
    causal_alarm_budget_decisions_v14,
    select_strict_diagnostic_result_v14,
)


def _config(**overrides: object) -> CausalAlarmBudgetConfig:
    values: dict[str, object] = {
        "seizure_threshold": 0.4,
        "override_threshold": 0.9,
        "refill_seconds": 10.0,
        "capacity": 1,
        "initial_tokens": 1,
        "minimum_consecutive": 1,
        "refractory_seconds": 0.0,
    }
    values.update(overrides)
    return CausalAlarmBudgetConfig(**values)


def test_budget_shape_refill_and_read_only_output() -> None:
    times = np.asarray([1.0, 2.0, 3.0, 11.0, 12.0])
    probabilities = np.asarray([0.5, 0.0, 0.5, 0.0, 0.5])

    decisions = causal_alarm_budget_decisions_v14(probabilities, times, _config())

    assert decisions.dtype == np.uint8
    assert decisions.tolist() == [1, 0, 0, 0, 1]
    assert decisions.flags.writeable is False


def test_future_perturbation_cannot_change_past_decisions() -> None:
    times = np.arange(1.0, 13.0)
    probabilities = np.asarray(
        [0.1, 0.5, 0.6, 0.2, 0.7, 0.1, 0.3, 0.8, 0.2, 0.1, 0.5, 0.1]
    )
    changed = probabilities.copy()
    changed[7:] = np.asarray([0.99, 0.99, 0.99, 0.99, 0.99])

    baseline = causal_alarm_budget_decisions_v14(probabilities, times, _config())
    perturbed = causal_alarm_budget_decisions_v14(changed, times, _config())

    np.testing.assert_array_equal(baseline[:7], perturbed[:7])


def test_consecutive_confirmation_has_no_backfill() -> None:
    decisions = causal_alarm_budget_decisions_v14(
        np.asarray([0.6, 0.7, 0.0]),
        np.asarray([1.0, 2.0, 3.0]),
        _config(minimum_consecutive=2),
    )

    assert decisions.tolist() == [0, 1, 0]


def test_high_confidence_entry_can_bypass_empty_token_bucket_once() -> None:
    decisions = causal_alarm_budget_decisions_v14(
        np.asarray([0.5, 0.0, 0.95, 0.96, 0.0, 0.95]),
        np.arange(1.0, 7.0),
        _config(refill_seconds=100.0),
    )

    assert decisions.tolist() == [1, 0, 1, 0, 0, 1]


def test_empty_initial_bucket_requires_refill_or_override() -> None:
    decisions = causal_alarm_budget_decisions_v14(
        np.asarray([0.5, 0.0, 0.95, 0.0, 0.5]),
        np.asarray([1.0, 2.0, 3.0, 10.0, 11.0]),
        _config(initial_tokens=0),
    )

    assert decisions.tolist() == [0, 0, 1, 0, 1]


def test_invalid_shape_time_probability_and_configuration_are_rejected() -> None:
    with pytest.raises(ValueError, match="aligned"):
        causal_alarm_budget_decisions_v14(
            np.asarray([0.1, 0.2]), np.asarray([1.0]), _config()
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        causal_alarm_budget_decisions_v14(
            np.asarray([0.1, 0.2]), np.asarray([1.0, 1.0]), _config()
        )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        causal_alarm_budget_decisions_v14(
            np.asarray([0.1, np.nan]), np.asarray([1.0, 2.0]), _config()
        )
    with pytest.raises(ValueError, match="override_threshold"):
        _config(override_threshold=0.2)
    with pytest.raises(ValueError, match="initial_tokens"):
        _config(initial_tokens=2)


def test_complete_record_builder_resets_state_and_clips_record_end() -> None:
    store = SimpleNamespace(
        starts=np.asarray([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
        records=(
            {
                "record_code": 10,
                "row_start": 0,
                "row_stop": 3,
                "windows": 3,
                "duration_seconds": 3.0,
            },
            {
                "record_code": 20,
                "row_start": 3,
                "row_stop": 6,
                "windows": 3,
                "duration_seconds": 3.0,
            },
        ),
    )
    probabilities = np.asarray([0.5, 0.0, 0.95, 0.5, 0.0, 0.95])

    alarms, durations, records = build_causal_alarm_budget_intervals_v14(
        store,
        np.arange(6, dtype=np.int64),
        probabilities,
        _config(refill_seconds=100.0, override_threshold=1.0),
    )

    assert durations == {"10": 3.0, "20": 3.0}
    assert len(records) == 2
    assert [(a.record_id, a.start_seconds, a.end_seconds) for a in alarms] == [
        ("10", 1.0, 2.0),
        ("20", 1.0, 2.0),
    ]


def test_complete_record_axis_must_not_be_partial_or_reordered() -> None:
    store = SimpleNamespace(
        starts=np.asarray([0.0, 1.0]),
        records=(
            {
                "record_code": 10,
                "row_start": 0,
                "row_stop": 2,
                "windows": 2,
                "duration_seconds": 2.0,
            },
        ),
    )

    with pytest.raises(ValueError, match="complete records"):
        build_causal_alarm_budget_intervals_v14(
            store, np.asarray([1]), np.asarray([0.8]), _config()
        )


def test_policy_is_deterministic_and_linear_size() -> None:
    probabilities = np.resize(np.asarray([0.1, 0.8, 0.2, 0.95]), 100_000)
    times = np.arange(1.0, probabilities.size + 1.0)

    first = causal_alarm_budget_decisions_v14(probabilities, times, _config())
    second = causal_alarm_budget_decisions_v14(probabilities, times, _config())

    np.testing.assert_array_equal(first, second)
    assert first.nbytes == probabilities.size


def test_strict_selector_never_promotes_a_failed_grid() -> None:
    rows = [
        {
            "config_id": "a",
            "event_sensitivity": 0.81,
            "gt_10_event_sensitivity": 0.79,
            "false_alarms_per_hour": 5.0,
            "duty_cycle": 0.02,
        },
        {
            "config_id": "b",
            "event_sensitivity": 0.79,
            "gt_10_event_sensitivity": 0.82,
            "false_alarms_per_hour": 4.0,
            "duty_cycle": 0.02,
        },
    ]

    selected = select_strict_diagnostic_result_v14(rows)

    assert selected["decision"] == "controlled_reject"
    assert selected["promotable"] is False
    assert selected["feasible_configurations"] == 0
    assert selected["selected"]["config_id"] == "a"


def test_strict_selector_chooses_lowest_fa_feasible_configuration() -> None:
    rows = [
        {
            "config_id": "a",
            "event_sensitivity": 0.81,
            "gt_10_event_sensitivity": 0.82,
            "false_alarms_per_hour": 5.5,
            "duty_cycle": 0.04,
        },
        {
            "config_id": "b",
            "event_sensitivity": 0.80,
            "gt_10_event_sensitivity": 0.80,
            "false_alarms_per_hour": 4.5,
            "duty_cycle": 0.05,
        },
    ]

    selected = select_strict_diagnostic_result_v14(rows)

    assert selected["decision"] == "source_feasible_nonpromotable"
    assert selected["promotable"] is False
    assert selected["feasible_configurations"] == 2
    assert selected["selected"]["config_id"] == "b"
