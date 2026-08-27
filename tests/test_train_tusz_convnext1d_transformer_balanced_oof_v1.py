"""TDD contract for patient-balanced ConvNeXt + Transformer OOF stages."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_balanced_oof_v1 as runner,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1 as checkpoint_helper,
)
from Seizure_Detection.optimized_pipeline.convnext1d_balanced_inner_oof_v1 import (  # noqa: E402
    derive_balanced_inner_route_v1,
)


def test_balanced_stage_contract_is_train_only_raw_oof_and_has_no_guard():
    contract = runner.build_dry_run_contract(inner_fold=0)
    assert contract["scope"] == "train_only_outer2_balanced_inner_oof_stage_v1"
    assert contract["source_split"] == "train"
    assert contract["outer_fold"] == 2
    assert contract["inner_fold"] == 0
    assert contract["seed"] == 43
    assert contract["expected_inner_train_patients"] == 420
    assert contract["expected_inner_held_patients"] == 140
    assert contract["expected_outer_held_patients"] == 19
    assert contract["balanced_manifest_sha256"] == runner.BALANCED_MANIFEST_SHA256
    assert contract["training_objective"] == "weighted_binary_cross_entropy"
    assert contract["fusion_operator"] == "maximum"
    assert contract["threshold_search_used"] is False
    assert contract["threshold_applied"] is False
    assert contract["event_truth_used"] is False
    assert contract["outer_held_labels_used"] is False
    assert contract["outer_held_truth_used"] is False
    assert contract["outer_held_waveforms_read"] is False
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["require_guard_present"] is False
    assert contract["promotable"] is False


@pytest.mark.parametrize("inner_fold", [-1, 4, True])
def test_balanced_stage_contract_rejects_invalid_inner_fold(inner_fold):
    with pytest.raises(ValueError, match="inner_fold"):
        runner.build_dry_run_contract(inner_fold=inner_fold)


def test_generic_balanced_route_is_exact_deterministic_and_disjoint():
    assignment = {"p0": 0, "p1": 1, "p2": 2, "p3": 3}
    kwargs = {
        "inner_assignment": assignment,
        "outer_training": set(assignment),
        "outer_held": {"outer"},
        "patient_codes": {"p0": 0, "p1": 1, "p2": 2, "p3": 3, "outer": 9},
        "record_codes": {
            "p0": (10,),
            "p1": (11, 12),
            "p2": (13,),
            "p3": (14,),
            "outer": (99,),
        },
        "outer_fold": 2,
        "inner_fold": 2,
        "seed": 43,
    }
    first = derive_balanced_inner_route_v1(**kwargs)
    second = derive_balanced_inner_route_v1(**kwargs)
    assert first == second
    assert first.inner_held_patients == ("p2",)
    assert first.inner_train_patients == ("p0", "p1", "p3")
    assert first.inner_held_codes == frozenset({2})
    assert first.inner_held_record_codes == frozenset({13})
    assert first.outer_held_codes == frozenset({9})
    assert first.outer_held_record_codes == frozenset({99})
    assert first.to_artifact() == second.to_artifact()

    overlap = dict(kwargs)
    overlap["outer_training"] = {"p0", "p1", "p2", "p3", "outer"}
    with pytest.raises(ValueError, match="overlap|outer"):
        derive_balanced_inner_route_v1(**overlap)


def test_checkpoint_contract_comparison_accepts_json_tuple_list_round_trip_only():
    expected = {
        "model_config": {"local_seconds": (2, 5), "conv_depths": (2, 2, 2)},
        "seed": 43,
    }
    json_round_trip = {
        "model_config": {"local_seconds": [2, 5], "conv_depths": [2, 2, 2]},
        "seed": 43,
    }
    real_drift = {
        "model_config": {"local_seconds": [2, 5], "conv_depths": [2, 2, 3]},
        "seed": 43,
    }

    assert checkpoint_helper._contracts_equivalent_v1(expected, json_round_trip)
    assert not checkpoint_helper._contracts_equivalent_v1(expected, real_drift)
