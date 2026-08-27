from __future__ import annotations

from Seizure_Detection import (
    evaluate_tusz_convnext1d_episode_artifact_veto_fold0_v8 as runner,
)


def test_v8_contract_is_single_frozen_train_fold0_confirmation():
    contract = runner.build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["training_folds"] == [1, 2, 3]
    assert contract["target_fold"] == 0
    assert contract["target_fold_access_authorized"] is True
    assert contract["target_fold_used_for_fit"] is False
    assert contract["target_fold_used_for_threshold"] is False
    assert contract["weight_search_allowed"] is False
    assert contract["threshold_search_allowed"] is False
    assert contract["feature_search_allowed"] is False
    assert contract["transformer_probability_files_opened"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["outer_held_accessed"] is False


def test_v8_inputs_are_frozen_to_v6r1_and_v7():
    assert runner.EXPECTED_V6R1_MANIFEST_SHA256 == (
        "8b2b57f674215314c59b9ea50dbf66aa52078463898c101f4d6d88eafba508e8"
    )
    assert runner.EXPECTED_V7_MANIFEST_SHA256 == (
        "2aa678c8c41a6edebfbdb29f9a70f8ee724dc8ccaece5d61bc3a2f155cfe86e4"
    )
    assert runner.FROZEN_FUSION_THRESHOLD == 0.075773125
