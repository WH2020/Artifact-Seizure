from __future__ import annotations

from Seizure_Detection import (
    train_tusz_convnext1d_episode_artifact_veto_source_v7 as runner,
)


def test_v7_contract_is_source_only_fold_isolated_and_nonpromotable():
    contract = runner.build_dry_run_contract()
    assert contract["source_split"] == "train"
    assert contract["source_folds"] == [1, 2, 3]
    assert contract["target_fold"] == 0
    assert contract["target_fold_accessed"] is False
    assert contract["leave_one_fold_threshold_fit"] is True
    assert contract["posthoc_feature_route"] is True
    assert contract["promotable"] is False
    assert contract["transformer_probability_files_opened"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["outer_held_accessed"] is False


def test_v7_authenticates_the_corrected_v6r1_attribution():
    assert runner.EXPECTED_V6R1_MANIFEST_SHA256 == (
        "8b2b57f674215314c59b9ea50dbf66aa52078463898c101f4d6d88eafba508e8"
    )
    assert "v6r1" in runner.DEFAULT_V6R1_ROOT.name
    assert runner.TARGET_CACHE_SHA256 == {}
