from __future__ import annotations

import pytest

from Seizure_Detection import train_tusz_convnext1d_episode_notification_source_v4 as runner


def test_v4_contract_is_source_first_train_only_and_independent():
    contract = runner.build_dry_run_contract()
    assert contract["schema_version"] == "convnext1d_episode_notification_run_contract_v4"
    assert contract["source_split"] == "train"
    assert contract["source_folds"] == [1, 2, 3]
    assert contract["target_fold"] == 0
    assert contract["target_access_requires_source_gate"] is True
    assert contract["transformer_probability_files_opened"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["formal_nested_oof_authorized"] is False


def test_source_and_target_cache_hashes_are_separate_and_frozen():
    assert set(runner.SOURCE_CACHE_SHA256) == {1, 2, 3}
    assert set(runner.TARGET_CACHE_SHA256) == {0}
    for fold, artifacts in runner.SOURCE_CACHE_SHA256.items():
        assert fold in (1, 2, 3)
        assert set(artifacts) == {"rows", "features", "montage"}
        assert all(len(value) == 64 for value in artifacts.values())
    assert runner.EXPECTED_V1_RESULT_SHA256_NOT_OPENED_BEFORE_SOURCE_GATE == (
        "175f1d05bef7ba407edcf860ac9a862b553eec99e40c190c1b80c9282b521008"
    )


@pytest.mark.parametrize(
    ("selection", "allowed"),
    [
        (
            {
                "source_gate_passed": True,
                "threshold_frozen_from_source_nested_oof": True,
                "target_metrics_used_for_selection": False,
            },
            True,
        ),
        (
            {
                "source_gate_passed": False,
                "threshold_frozen_from_source_nested_oof": True,
                "target_metrics_used_for_selection": False,
            },
            False,
        ),
        (
            {
                "source_gate_passed": True,
                "threshold_frozen_from_source_nested_oof": False,
                "target_metrics_used_for_selection": False,
            },
            False,
        ),
        (
            {
                "source_gate_passed": True,
                "threshold_frozen_from_source_nested_oof": True,
                "target_metrics_used_for_selection": True,
            },
            False,
        ),
    ],
)
def test_target_access_guard_only_allows_source_frozen_pass(selection, allowed):
    assert runner.source_gate_allows_target_v4(selection) is allowed


def test_source_reference_is_frozen_to_existing_nested_convnext_baseline():
    reference = runner.SOURCE_CONVNEXT_BASELINE
    assert reference["event_sensitivity"] == pytest.approx(0.7219298245614035)
    assert reference["false_alarms_per_hour"] == pytest.approx(43.010408069768296)
    assert reference["duty_cycle"] == pytest.approx(0.08235136893575194)


def test_formal_source_sampling_budget_is_measured_feasible_and_bounded():
    config = runner.build_episode_sample_config_v4()
    assert config.maximum_negative_rows == 20_000
    assert config.maximum_negative_per_patient == 250
    assert config.maximum_negative_per_record == 40


def test_source_refinement_grid_only_uses_bracket_between_gate_boundaries():
    scores = runner.np.linspace(0.05, 0.25, 1000, dtype=runner.np.float32)
    coarse = [
        {
            "threshold": 0.10,
            "event_sensitivity": 0.72,
            "false_alarms_per_hour": 40.0,
        },
        {
            "threshold": 0.20,
            "event_sensitivity": 0.69,
            "false_alarms_per_hour": 30.0,
        },
    ]
    refined = runner.source_refinement_thresholds_v4(
        scores,
        coarse,
        sensitivity_floor=0.70,
        maximum_false_alarms_per_hour=34.0,
        points=9,
    )
    assert len(refined) == 9
    assert all(0.10 < value < 0.20 for value in refined)
    assert tuple(sorted(refined)) == refined
