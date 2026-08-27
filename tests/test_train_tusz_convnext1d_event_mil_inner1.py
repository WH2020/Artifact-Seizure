from __future__ import annotations

import inspect

import Seizure_Detection.diagnose_tusz_convnext1d_event_mil_alarm_budget as budget
import Seizure_Detection.train_tusz_convnext1d_event_mil_inner1 as runner


def _row(
    threshold: float,
    sensitivity: float,
    gt_10: float,
    false_alarms: float,
    duty: float = 0.02,
) -> dict[str, float | int]:
    return {
        "threshold": threshold,
        "event_sensitivity": sensitivity,
        "gt_10_event_sensitivity": gt_10,
        "detected_events": int(round(209 * sensitivity)),
        "events": 209,
        "gt_10_detected_events": int(round(205 * gt_10)),
        "gt_10_events": 205,
        "false_alarms": int(round(false_alarms * 10)),
        "false_alarms_per_hour": false_alarms,
        "duty_cycle": duty,
    }


def test_strict_threshold_selector_chooses_lowest_fa_feasible_point() -> None:
    selected = runner._select_threshold(
        [
            _row(0.4, 0.82, 0.83, 5.5),
            _row(0.5, 0.80, 0.81, 4.5),
            _row(0.6, 0.79, 0.82, 3.0),
        ]
    )

    assert selected["decision"] == "source_gate_pass_nonpromotable"
    assert selected["promotable"] is False
    assert selected["feasible_thresholds"] == 2
    assert selected["selected"]["threshold"] == 0.5


def test_selector_controlled_reject_keeps_best_dual_sensitivity_point() -> None:
    selected = runner._select_threshold(
        [
            _row(0.4, 0.83, 0.84, 12.0),
            _row(0.5, 0.81, 0.82, 9.0),
            _row(0.6, 0.70, 0.71, 4.0),
        ]
    )

    assert selected["decision"] == "controlled_reject"
    assert selected["sensitivity_feasible_thresholds"] == 2
    assert selected["selected"]["threshold"] == 0.5


def test_combination_grid_is_predeclared_unique_and_strictly_causal() -> None:
    configurations = budget._grid()

    assert len(configurations) == 576
    assert len(set(configurations)) == len(configurations)
    assert all(c.override_threshold >= c.seizure_threshold for c in configurations)
    assert all(c.refractory_seconds == 30.0 for c in configurations)


def test_runners_have_no_manual_require_guard_or_mutable_fold_dependency() -> None:
    training_source = inspect.getsource(runner)
    budget_source = inspect.getsource(budget)

    assert "--require" not in training_source
    assert "--require" not in budget_source
    assert "DEFAULT_FOLD_MANIFEST" not in training_source
    assert "DEFAULT_FOLD_MANIFEST" not in budget_source
