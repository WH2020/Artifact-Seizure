from __future__ import annotations

import numpy as np

from Seizure_Detection import (
    diagnose_tusz_convnext1d_episode_fusion_false_alarms_v6 as runner,
)


def test_v6_contract_is_fixed_read_only_train_source_diagnostic():
    contract = runner.build_dry_run_contract()
    assert contract["schema_version"] == "convnext1d_episode_fusion_false_alarm_contract_v6"
    assert contract["source_split"] == "train"
    assert contract["source_folds"] == [1, 2, 3]
    assert contract["v4_logit_weight"] == 0.48
    assert contract["v5_logit_weight"] == 0.52
    assert contract["threshold"] == 0.075773125
    assert contract["threshold_search_allowed"] is False
    assert contract["target_fold_accessed"] is False
    assert contract["transformer_probability_files_opened"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["promotable"] is False


def test_v6_authenticates_only_frozen_v4_v5_manifests():
    assert runner.EXPECTED_V4_MANIFEST_SHA256 == (
        "5df751fb9b8e8f21ea9c82c597b076924f28369403b3d64a3c84ec489068ccc1"
    )
    assert runner.EXPECTED_V5_MANIFEST_SHA256 == (
        "03dcb9b7d11018c0fbedddf27d97854be111de87d9200d8e922f6565f50145a3"
    )
    assert runner.TARGET_CACHE_SHA256 == {}


def test_fixed_logit_fusion_is_finite_deterministic_and_not_searchable():
    v4 = np.asarray([0.1, 0.4, 0.9], dtype=np.float32)
    v5 = np.asarray([0.2, 0.5, 0.8], dtype=np.float32)
    first = runner.fixed_fusion_probabilities_v6(v4, v5)
    second = runner.fixed_fusion_probabilities_v6(v4, v5)
    np.testing.assert_array_equal(first, second)
    assert np.isfinite(first).all()
    assert np.all((first > 0.0) & (first < 1.0))
    assert first.flags.writeable is False
