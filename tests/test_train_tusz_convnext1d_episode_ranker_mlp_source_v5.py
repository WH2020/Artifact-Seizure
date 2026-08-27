from __future__ import annotations

import pytest

from Seizure_Detection import train_tusz_convnext1d_episode_ranker_mlp_source_v5 as runner


def test_v5_contract_is_train_only_source_nested_and_opens_no_target():
    contract = runner.build_dry_run_contract()
    assert contract["schema_version"] == "convnext1d_episode_ranker_mlp_run_contract_v5"
    assert contract["source_split"] == "train"
    assert contract["source_folds"] == [1, 2, 3]
    assert contract["source_nested_routes"] == {
        "1": [2, 3],
        "2": [1, 3],
        "3": [1, 2],
    }
    assert contract["target_fold"] == 0
    assert contract["target_evaluation_enabled"] is False
    assert contract["target_fold_accessed"] is False
    assert contract["transformer_probability_files_opened"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["formal_nested_oof_authorized"] is False


def test_v5_reuses_only_frozen_source_cache_hashes():
    assert set(runner.SOURCE_CACHE_SHA256) == {1, 2, 3}
    assert runner.TARGET_CACHE_SHA256 == {}
    for artifacts in runner.SOURCE_CACHE_SHA256.values():
        assert set(artifacts) == {"rows", "features", "montage"}
        assert all(len(value) == 64 for value in artifacts.values())


def test_v5_model_and_sampling_budgets_are_frozen_and_lightweight():
    model = runner.build_mlp_config_v5()
    sample = runner.build_episode_sample_config_v5()
    assert model.hidden_units == 12
    assert model.maximum_iterations == 48
    assert model.pairwise_loss_weight == pytest.approx(0.45)
    assert model.seed == 43
    assert sample.maximum_negative_episodes == 20_000
    assert sample.maximum_negative_per_patient == 250
    assert sample.maximum_negative_per_record == 40
    assert runner.PREFERRED_RSS_DELTA_BYTES == 480 * 1024 * 1024
    assert runner.HARD_RSS_DELTA_BYTES == 512 * 1024 * 1024


def test_sparse_and_full_metric_projection_must_match_every_gate_metric():
    expected = {
        "event_sensitivity": 0.70,
        "false_alarms_per_hour": 34.0,
        "duty_cycle": 0.01,
        "tcp_le_negative_fpr": 0.02,
    }
    runner.assert_sparse_full_metric_match_v5(expected, dict(expected))
    with pytest.raises(RuntimeError, match="false_alarms_per_hour"):
        runner.assert_sparse_full_metric_match_v5(
            expected,
            {**expected, "false_alarms_per_hour": 34.1},
        )


def test_source_pass_only_authorizes_a_separate_target_run():
    assert runner.source_gate_authorizes_separate_target_v5(
        {
            "source_gate_passed": True,
            "source_resource_gate_passed": True,
            "threshold_frozen_from_source_nested_oof": True,
            "target_metrics_used_for_selection": False,
        }
    )
    assert not runner.source_gate_authorizes_separate_target_v5(
        {
            "source_gate_passed": False,
            "source_resource_gate_passed": True,
            "threshold_frozen_from_source_nested_oof": True,
            "target_metrics_used_for_selection": False,
        }
    )
