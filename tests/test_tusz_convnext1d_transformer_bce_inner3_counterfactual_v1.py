"""TDD contracts for the same-cohort inner3 BCE counterfactual."""

from __future__ import annotations

import copy
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_bce_inner3_counterfactual_v1 as runner,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1 as fresh,
)
from Seizure_Detection.optimized_pipeline import (  # noqa: E402
    convnext1d_bce_training_audit_v1 as bce_audit,
)
from Seizure_Detection.optimized_pipeline import (  # noqa: E402
    convnext1d_end_to_end_run_support_v3 as source_loader,
)


def test_bce_audit_wrappers_forward_unchanged_and_add_objective(monkeypatch):
    calls = []

    def fake_convnext(*args, **kwargs):
        calls.append(("convnext", args, kwargs))
        return {"schema_version": "base_convnext", "final_model_sha256": "a" * 64}

    def fake_transformer(*args, **kwargs):
        calls.append(("transformer", args, kwargs))
        return {"schema_version": "base_transformer", "final_model_sha256": "b" * 64}

    monkeypatch.setattr(bce_audit, "_BASE_CONVNEXT_TRAINER", fake_convnext)
    monkeypatch.setattr(bce_audit, "_BASE_TRANSFORMER_TRAINER", fake_transformer)
    convnext = bce_audit.train_model_from_sample_plan_bce_audited_v1(
        "model", "store", "plan", "source", seed=43
    )
    transformer = bce_audit.train_model_from_sample_plan_buffered_bce_audited_v1(
        "model", "store", "plan", "source", seed=43
    )
    assert [entry[0] for entry in calls] == ["convnext", "transformer"]
    assert all(entry[2] == {"seed": 43} for entry in calls)
    assert convnext["training_objective"] == bce_audit.BCE_OBJECTIVE_NAME
    assert transformer["training_objective"] == bce_audit.BCE_OBJECTIVE_NAME
    assert convnext["base_training_schema_version"] == "base_convnext"
    assert transformer["base_training_schema_version"] == "base_transformer"
    assert convnext["schema_version"] == "convnext1d_bce_training_audit_v1"
    assert transformer["schema_version"] == "convnext1d_buffered_bce_training_audit_v1"


def test_dry_contract_freezes_same_inner3_and_bce_only():
    contract = runner.build_dry_run_contract()
    assert contract["scope"] == "train_only_outer2_inner3_bce_counterfactual_v1"
    assert (contract["outer_fold"], contract["inner_fold"], contract["seed"]) == (
        2,
        3,
        43,
    )
    assert contract["training_objective"] == bce_audit.BCE_OBJECTIVE_NAME
    assert contract["counterfactual_against"] == "inner3_focal_gamma2"
    assert contract["held_partition_previously_evaluated"] is True
    assert contract["posthoc_diagnostic_only"] is True
    assert contract["architecture_changed"] is False
    assert contract["sampling_changed"] is False
    assert contract["fusion_changed"] is False
    assert contract["threshold_changed"] is False
    assert contract["inner_train_patients"] == 541
    assert contract["inner_held_patients"] == 19
    assert contract["inner_held_records"] == 426
    assert contract["inner_held_rows"] == 239779
    assert contract["sampled_rows"] == 12346
    assert contract["positive_rows"] == 3398
    assert contract["negative_rows"] == 8948
    assert contract["sample_row_sha256"] == runner.EXPECTED_SAMPLE_ROW_SHA256
    assert contract["sample_weight_sha256"] == runner.EXPECTED_SAMPLE_WEIGHT_SHA256
    assert contract["held_row_sha256"] == runner.EXPECTED_HELD_ROW_SHA256
    assert contract["threshold_count"] == 1
    assert contract["threshold_search_used"] is False
    assert contract["candidate_gate_used"] is False
    assert contract["xgboost_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["outer_held_accessed"] is False
    assert contract["dev_eval_accessed"] is False
    assert contract["promotable"] is False


def test_bce_runner_patch_is_scoped_and_restores_every_shared_binding():
    old = {
        "inner_fold": fresh.INNER_FOLD,
        "train_convnext": fresh.train_model_from_sample_plan,
        "train_transformer": fresh.train_model_from_sample_plan_buffered_v3,
        "small_sources": fresh._small_source_paths,
        "packed_loader": source_loader.load_packed_signal_source,
        "contract": copy.deepcopy(fresh._RUN_CONTRACT),
    }
    with runner.patched_bce_counterfactual_runner_v1():
        assert fresh.INNER_FOLD == 3
        assert fresh._RUN_CONTRACT["training_objective"] == bce_audit.BCE_OBJECTIVE_NAME
        assert fresh.train_model_from_sample_plan is bce_audit.train_model_from_sample_plan_bce_audited_v1
        assert (
            fresh.train_model_from_sample_plan_buffered_v3
            is bce_audit.train_model_from_sample_plan_buffered_bce_audited_v1
        )
        assert fresh._small_source_paths is not old["small_sources"]
        assert source_loader.load_packed_signal_source is not old["packed_loader"]
    assert fresh.INNER_FOLD == old["inner_fold"]
    assert fresh.train_model_from_sample_plan is old["train_convnext"]
    assert fresh.train_model_from_sample_plan_buffered_v3 is old["train_transformer"]
    assert fresh._small_source_paths is old["small_sources"]
    assert source_loader.load_packed_signal_source is old["packed_loader"]
    assert fresh._RUN_CONTRACT == old["contract"]


def test_bce_code_provenance_excludes_focal_training_implementation():
    paths = runner._bce_code_paths()
    assert "bce_training_audit" in paths
    assert "bce_counterfactual_runner" in paths
    assert "same_inner3_route" in paths
    assert "packed_builder_compatibility" in paths
    assert "focal_training" not in paths
    assert all(Path(path).is_file() for path in paths.values())
