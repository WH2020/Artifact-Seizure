import math
import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.tier_evidence import (
    build_kofw_notifications,
    contiguous_patient_record_second_groups,
    episode_hard_negative_indices,
    kofw_metric_table,
    select_tier30_inner_candidate,
    tier30_grid,
)
from train_tusz_tiered_burden_persistence import (
    build_persistent_probability_notifications,
)


def test_tier30_grid_is_exact_and_preregistered():
    grid = tier30_grid()

    assert len(grid) == 27
    assert {row["threshold"] for row in grid} == {0.80, 0.82, 0.84}
    assert {row["window_seconds"] for row in grid} == {60, 75, 90}
    assert {row["ratio"] for row in grid} == {0.8, 0.9, 1.0}
    assert all(
        row["k_seconds"] == math.ceil(row["window_seconds"] * row["ratio"])
        for row in grid
    )


def _sampler_inputs(rows=2000):
    target = np.zeros(rows, dtype=np.float32)
    target[1000:1300] = 0.30
    probability = np.zeros(rows, dtype=np.float32)
    probability[100:500] = np.linspace(0.80, 0.99, 400)
    return target, probability


def test_episode_sampler_preserves_all_priority_groups_before_background():
    target, probability = _sampler_inputs()

    selected, audit = episode_hard_negative_indices(
        patient_ids=np.array(["p"] * 2000),
        record_ids=np.array(["r"] * 2000),
        starts_seconds=np.arange(2000, dtype=float),
        target_burden=target,
        baseline_probability=probability,
        crossing_times_by_record={"r": [1000.0]},
        baseline_provenance={"cross_fitted": True, "training_patients": ["p"]},
        maximum_rows_per_patient=1500,
        random_state=42,
    )

    chosen = set(selected.tolist())
    assert set(range(880, 1181)).issubset(chosen)
    assert set(range(200, 500)).issubset(chosen)
    assert set(range(1000, 1300)).issubset(chosen)
    actual_hard_negatives = selected[
        (target[selected] < 0.30) & (probability[selected] >= 0.80)
    ]
    assert actual_hard_negatives.size == 300
    assert selected.size == 1500
    assert audit["patients"][0] == {
        "patient_id": "p",
        "crossing_rows": 301,
        "hard_negative_rows": 300,
        "positive_rows": 119,
        "background_rows": 780,
        "selected_rows": 1500,
    }


def test_episode_sampler_is_seeded_and_enforces_each_patient_cap():
    patients = np.array(["p"] * 40 + ["q"] * 40)
    records = np.array(["rp"] * 40 + ["rq"] * 40)
    starts = np.r_[np.arange(40, dtype=float), np.arange(40, dtype=float)]
    target = np.zeros(80, dtype=float)
    probability = np.zeros(80, dtype=float)
    provenance = {"cross_fitted": True, "training_patients": ["p", "q"]}
    arguments = dict(
        patient_ids=patients,
        record_ids=records,
        starts_seconds=starts,
        target_burden=target,
        baseline_probability=probability,
        crossing_times_by_record={"rp": [], "rq": []},
        baseline_provenance=provenance,
        maximum_rows_per_patient=10,
    )

    first, first_audit = episode_hard_negative_indices(**arguments, random_state=142)
    second, second_audit = episode_hard_negative_indices(**arguments, random_state=142)
    changed, _ = episode_hard_negative_indices(**arguments, random_state=143)

    assert np.array_equal(first, second)
    assert first_audit == second_audit
    assert not np.array_equal(first, changed)
    assert [row["selected_rows"] for row in first_audit["patients"]] == [10, 10]


def test_crossing_priority_is_evenly_reduced_to_nine_hundred_rows():
    rows = 2000
    selected, audit = episode_hard_negative_indices(
        patient_ids=np.array(["p"] * rows),
        record_ids=np.array(["r"] * rows),
        starts_seconds=np.arange(rows, dtype=float),
        target_burden=np.zeros(rows),
        baseline_probability=np.zeros(rows),
        crossing_times_by_record={"r": [300.0, 700.0, 1100.0, 1500.0]},
        baseline_provenance={"cross_fitted": True, "training_patients": ["p"]},
        maximum_rows_per_patient=900,
        random_state=42,
    )

    assert selected.size == 900
    assert audit["patients"][0]["crossing_rows"] == 900
    assert selected[0] == 180
    assert selected[-1] == 1680


def test_episode_sampler_rejects_cap_above_frozen_fifteen_hundred_rows():
    rows = 1601

    with pytest.raises(ValueError, match="maximum_rows_per_patient"):
        episode_hard_negative_indices(
            patient_ids=np.array(["p"] * rows),
            record_ids=np.array(["r"] * rows),
            starts_seconds=np.arange(rows, dtype=float),
            target_burden=np.zeros(rows),
            baseline_probability=np.zeros(rows),
            crossing_times_by_record={"r": []},
            baseline_provenance={
                "cross_fitted": True,
                "training_patients": ["p"],
            },
            maximum_rows_per_patient=1501,
            random_state=42,
        )


@pytest.mark.parametrize(
    "provenance",
    [
        {"cross_fitted": False, "training_patients": ["p"]},
        {"cross_fitted": True, "training_patients": ["q"]},
    ],
)
def test_sampler_rejects_non_fold_safe_hard_negative_provenance(provenance):
    rows = 20
    with pytest.raises(ValueError, match="cross-fitted baseline"):
        episode_hard_negative_indices(
            patient_ids=np.array(["p"] * rows),
            record_ids=np.array(["r"] * rows),
            starts_seconds=np.arange(rows, dtype=float),
            target_burden=np.zeros(rows),
            baseline_probability=np.zeros(rows),
            crossing_times_by_record={"r": []},
            baseline_provenance=provenance,
            maximum_rows_per_patient=1500,
            random_state=42,
        )


def test_contiguous_groups_split_patient_record_and_one_second_gaps():
    groups = contiguous_patient_record_second_groups(
        patient_ids=np.array(["p", "p", "p", "p", "q", "q"]),
        record_ids=np.array(["r", "r", "r", "s", "t", "t"]),
        starts_seconds=np.array([0.0, 1.0, 3.0, 0.0, 1.0, 2.0]),
    )

    assert [group.tolist() for group in groups] == [[0, 1], [2], [3], [4, 5]]


@pytest.mark.parametrize(
    "starts",
    [
        np.array([0.0, 1.0, 1.0]),
        np.array([0.0, 2.0, 1.0]),
    ],
)
def test_timeline_rejects_duplicate_or_backward_time_with_record_context(starts):
    with pytest.raises(ValueError, match="record 'r'.*strictly increasing"):
        contiguous_patient_record_second_groups(
            patient_ids=np.array(["p", "p", "p"]),
            record_ids=np.array(["r", "r", "r"]),
            starts_seconds=starts,
        )


def test_timeline_rejects_record_id_owned_by_multiple_patients():
    with pytest.raises(ValueError, match="record 'r'.*multiple patients"):
        contiguous_patient_record_second_groups(
            patient_ids=np.array(["p", "q"]),
            record_ids=np.array(["r", "r"]),
            starts_seconds=np.array([0.0, 1.0]),
        )


def test_sampler_uses_the_same_record_patient_identity_validation():
    with pytest.raises(ValueError, match="episode sampler.*record 'r'"):
        episode_hard_negative_indices(
            patient_ids=np.array(["p", "q"]),
            record_ids=np.array(["r", "r"]),
            starts_seconds=np.array([0.0, 1.0]),
            target_burden=np.zeros(2),
            baseline_probability=np.zeros(2),
            crossing_times_by_record={"r": []},
            baseline_provenance={
                "cross_fitted": True,
                "training_patients": ["p", "q"],
            },
            maximum_rows_per_patient=10,
            random_state=42,
        )


def test_kofw_fires_on_current_or_past_evidence_only():
    probability = np.r_[np.ones(7), np.zeros(3)]

    alarms = build_kofw_notifications(
        patient_ids=np.array(["p"] * 10),
        record_ids=np.array(["r"] * 10),
        starts_seconds=np.arange(10.0),
        probability=probability,
        threshold=0.8,
        window_seconds=10,
        k_seconds=7,
        level=0.3,
        minimum_history_seconds=1,
        cooldown_seconds=300,
        reset_ratio=0.8,
    )

    assert [alarm.time_seconds for alarm in alarms] == [7.0]


def test_kofw_ratio_one_matches_historical_strict_persistence():
    patients = np.array(["p"] * 410)
    records = np.array(["r"] * 410)
    starts = np.arange(410, dtype=float)
    probability = np.full(410, 0.1)
    probability[60:66] = 0.9
    probability[100:400] = 0.9
    expected = build_persistent_probability_notifications(
        patients,
        records,
        starts,
        probability,
        threshold=0.82,
        level=0.3,
        persistence_seconds=5,
        minimum_history_seconds=60,
        cooldown_seconds=300,
        reset_ratio=0.8,
    )

    actual = build_kofw_notifications(
        patients,
        records,
        starts,
        probability,
        threshold=0.82,
        window_seconds=5,
        k_seconds=5,
        level=0.3,
        minimum_history_seconds=60,
        cooldown_seconds=300,
        reset_ratio=0.8,
    )

    assert actual == expected
    assert [alarm.time_seconds for alarm in actual] == [65.0, 365.0]


def test_gap_record_and_patient_changes_clear_window_and_cooldown():
    patients = np.array(["p"] * 6 + ["q"] * 3)
    records = np.array(["r1"] * 3 + ["r2"] * 3 + ["r3"] * 3)
    starts = np.array([0, 1, 2, 0, 1, 2, 10, 11, 12], dtype=float)

    alarms = build_kofw_notifications(
        patients,
        records,
        starts,
        np.ones(9),
        threshold=0.8,
        window_seconds=3,
        k_seconds=3,
        level=0.3,
        minimum_history_seconds=1,
        cooldown_seconds=300,
        reset_ratio=0.8,
    )

    assert [(item.record_id, item.time_seconds) for item in alarms] == [
        ("r1", 3.0),
        ("r2", 3.0),
        ("r3", 13.0),
    ]


def test_kofw_requires_low_reset_and_complete_cooldown_before_refiring():
    probability = np.array([1, 1, 0.7, 1, 1, 0.5, 1, 1, 1], dtype=float)

    alarms = build_kofw_notifications(
        np.array(["p"] * probability.size),
        np.array(["r"] * probability.size),
        np.arange(probability.size, dtype=float),
        probability,
        threshold=0.8,
        window_seconds=3,
        k_seconds=2,
        level=0.3,
        minimum_history_seconds=1,
        cooldown_seconds=5,
        reset_ratio=0.8,
    )

    assert [alarm.time_seconds for alarm in alarms] == [2.0, 7.0]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"probability": np.array([np.nan])}, "finite"),
        ({"window_seconds": 0}, "window_seconds"),
        ({"k_seconds": 4}, "k_seconds"),
    ],
)
def test_kofw_fails_closed_on_invalid_inputs(changes, message):
    arguments = {
        "patient_ids": np.array(["p"]),
        "record_ids": np.array(["r"]),
        "starts_seconds": np.array([0.0]),
        "probability": np.array([0.0]),
        "threshold": 0.8,
        "window_seconds": 3,
        "k_seconds": 2,
        "level": 0.3,
        "minimum_history_seconds": 1,
        "cooldown_seconds": 300,
        "reset_ratio": 0.8,
    }
    arguments.update(changes)

    with pytest.raises(ValueError, match=message):
        build_kofw_notifications(**arguments)


def test_kofw_metric_table_scores_the_complete_held_out_timeline():
    rows = 140
    probability = np.zeros(rows, dtype=float)
    probability[60:108] = 1.0
    target = np.zeros(rows, dtype=float)
    target[107:115] = 0.30

    table = kofw_metric_table(
        patient_ids=np.array(["p"] * rows),
        record_ids=np.array(["r"] * rows),
        starts_seconds=np.arange(rows, dtype=float),
        probability=probability,
        target_burden=target,
        level=0.30,
        configurations=[
            {
                "threshold": 0.80,
                "window_seconds": 60,
                "ratio": 0.8,
                "k_seconds": 48,
            }
        ],
        recording_hours=2.0,
    )

    assert table == [
        {
            "threshold": 0.8,
            "window_seconds": 60,
            "ratio": 0.8,
            "k_seconds": 48,
            "reference_notifications": 1,
            "detected_reference_notifications": 1,
            "missed_reference_notifications": 0,
            "reference_sensitivity": 1.0,
            "false_predicted_notifications": 0,
            "median_crossing_latency_seconds": 0.0,
            "false_escalations_per_hour": 0.0,
            "pooled_sensitivity": 1.0,
            "pooled_false_per_hour": 0.0,
        }
    ]


def _candidate(name, **changes):
    row = {
        "name": name,
        "model_candidate": "episode_hard_negative_sampler",
        "threshold": 0.82,
        "window_seconds": 75,
        "k_seconds": 68,
        "ratio": 0.9,
        "pooled_sensitivity": 0.08,
        "pooled_false_per_hour": 0.60,
        "tier10_pass": True,
        "tier30_point_pass": True,
        "tier10_threshold": 0.30,
        "tier90_threshold": 0.90,
    }
    row.update(changes)
    return row


def _bootstrap(sensitivity=0.07, false_rate=0.62):
    return {
        "bootstrap_sensitivity_p10": sensitivity,
        "bootstrap_false_p90": false_rate,
    }


@pytest.mark.parametrize(
    "left_changes, right_changes, left_bootstrap, right_bootstrap, expected",
    [
        ({}, {}, _bootstrap(0.08, 0.64), _bootstrap(0.07, 0.60), "left"),
        ({}, {}, _bootstrap(0.07, 0.61), _bootstrap(0.07, 0.62), "left"),
        (
            {"pooled_sensitivity": 0.09},
            {"pooled_sensitivity": 0.08},
            _bootstrap(),
            _bootstrap(),
            "left",
        ),
        (
            {"pooled_false_per_hour": 0.59},
            {"pooled_false_per_hour": 0.60},
            _bootstrap(),
            _bootstrap(),
            "left",
        ),
        (
            {"ratio": 1.0, "k_seconds": 75},
            {"ratio": 0.9, "k_seconds": 68},
            _bootstrap(),
            _bootstrap(),
            "left",
        ),
        (
            {"ratio": 1.0, "window_seconds": 60, "k_seconds": 60},
            {"ratio": 1.0, "window_seconds": 75, "k_seconds": 75},
            _bootstrap(),
            _bootstrap(),
            "left",
        ),
        (
            {"ratio": 1.0, "threshold": 0.84, "k_seconds": 75},
            {"ratio": 1.0, "threshold": 0.82, "k_seconds": 75},
            _bootstrap(),
            _bootstrap(),
            "left",
        ),
        (
            {"model_candidate": "baseline_sampler"},
            {"model_candidate": "episode_hard_negative_sampler"},
            _bootstrap(),
            _bootstrap(),
            "left",
        ),
    ],
)
def test_tier30_selection_applies_every_registered_tie_break_in_order(
    left_changes,
    right_changes,
    left_bootstrap,
    right_bootstrap,
    expected,
):
    candidates = {
        "left": _candidate("left", **left_changes),
        "right": _candidate("right", **right_changes),
    }

    selected = select_tier30_inner_candidate(
        candidates,
        {"left": left_bootstrap, "right": right_bootstrap},
    )

    assert selected["name"] == expected


def test_tier30_selection_uses_bootstrap_before_pooled_statistics():
    candidates = {
        "baseline": _candidate(
            "baseline",
            model_candidate="baseline_sampler",
            threshold=0.84,
            ratio=1.0,
            k_seconds=75,
            pooled_sensitivity=0.10,
            pooled_false_per_hour=0.50,
        ),
        "episode": _candidate(
            "episode",
            threshold=0.84,
            window_seconds=90,
            k_seconds=81,
            pooled_sensitivity=0.09,
            pooled_false_per_hour=0.61,
        ),
    }
    bootstrap = {
        "baseline": _bootstrap(0.07, 0.62),
        "episode": _bootstrap(0.08, 0.63),
    }

    selected = select_tier30_inner_candidate(candidates, bootstrap)

    assert selected["model_candidate"] == "episode_hard_negative_sampler"


@pytest.mark.parametrize(
    "changes",
    [
        {"tier10_pass": False},
        {"tier30_point_pass": False},
        {"pooled_sensitivity": 0.0609},
        {"pooled_false_per_hour": 0.651},
    ],
)
def test_tier30_selection_rejects_point_or_threshold_order_gate_failure(changes):
    candidate = _candidate("only", **changes)

    assert (
        select_tier30_inner_candidate(
            {"only": candidate}, {"only": _bootstrap()}
        )
        is None
    )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda row: row.pop("tier10_threshold"),
        lambda row: row.pop("tier90_threshold"),
        lambda row: row.update(tier10_threshold=-0.01),
        lambda row: row.update(tier90_threshold=1.01),
        lambda row: row.update(tier10_threshold=0.83, tier10_pass=False),
        lambda row: row.update(tier90_threshold=0.81, tier30_point_pass=False),
    ],
)
def test_tier30_selection_rejects_missing_out_of_range_or_reversed_thresholds(
    mutation,
):
    candidate = _candidate("invalid")
    mutation(candidate)

    with pytest.raises(ValueError, match="threshold"):
        select_tier30_inner_candidate(
            {"invalid": candidate}, {"invalid": _bootstrap()}
        )


@pytest.mark.parametrize(
    "source, field, invalid_value",
    [
        ("candidate", "pooled_sensitivity", 2.0),
        ("candidate", "pooled_sensitivity", np.nextafter(1.0, 2.0)),
        ("candidate", "pooled_sensitivity", np.nan),
        ("candidate", "pooled_sensitivity", "missing"),
        ("candidate", "pooled_false_per_hour", -0.01),
        ("candidate", "pooled_false_per_hour", np.inf),
        ("bootstrap", "bootstrap_sensitivity_p10", 1.01),
        (
            "bootstrap",
            "bootstrap_sensitivity_p10",
            np.nextafter(1.0, 2.0),
        ),
        ("bootstrap", "bootstrap_sensitivity_p10", np.nan),
        ("bootstrap", "bootstrap_false_p90", -0.01),
        ("bootstrap", "bootstrap_false_p90", np.inf),
    ],
)
def test_tier30_selection_rejects_invalid_probability_or_rate_metrics(
    source,
    field,
    invalid_value,
):
    candidate = _candidate("invalid")
    bootstrap = _bootstrap()
    row = candidate if source == "candidate" else bootstrap
    if invalid_value == "missing":
        row.pop(field)
        candidate["tier10_pass"] = False
    else:
        row[field] = invalid_value

    with pytest.raises(ValueError, match=field):
        select_tier30_inner_candidate(
            {"invalid": candidate}, {"invalid": bootstrap}
        )
