from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SEIZURE_DIR = ROOT / "Seizure_Detection"
if str(SEIZURE_DIR) not in sys.path:
    sys.path.insert(0, str(SEIZURE_DIR))

from optimized_pipeline.convnext1d_end_to_end import TrainingSamplePlan  # noqa: E402
from optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
)
from optimized_pipeline.convnext1d_end_to_end_hard_negative_v3 import (  # noqa: E402
    ModelNativeHardNegativeConfigV3,
    build_model_native_hard_negative_plan_v3,
)
from optimized_pipeline.convnext1d_end_to_end_hard_negative_finetune_v3 import (  # noqa: E402
    TeacherAlignedFineTuneConfigV3,
    build_teacher_aligned_finetune_plan_v3,
)
import train_tusz_convnext1d_hard_negative_ablation_v3 as runner  # noqa: E402


def _plan(rows, labels):
    rows = np.asarray(rows, dtype=np.int64)
    weights = np.where(np.asarray(labels)[rows] == 1, 2.0, 1.0).astype(np.float32)
    return TrainingSamplePlan(
        row_indices=rows,
        sample_weights=weights,
        provenance=("event_balanced_unit_base",),
    )


def test_model_native_hard_negatives_preserve_budget_positives_and_isolation():
    labels = np.asarray(
        [0, 1, 1, 0, 0, 0, 0, 0]
        + [0, 0, 0, 1, 0, 0, 0, 0]
        + [0, 1, 0, 0]
        + [0, 0, 0, 0],
        dtype=np.int8,
    )
    patient = np.asarray([0] * 16 + [1] * 4 + [2] * 4, dtype=np.uint16)
    record = np.asarray([0] * 8 + [1] * 8 + [2] * 4 + [3] * 4, dtype=np.uint16)
    outer = np.asarray([0] * 20 + [2] * 4, dtype=np.int8)
    base = _plan([1, 2, 11, 17, 0, 3, 4, 5, 8, 9, 12, 14], labels)
    teacher_rows = np.arange(20, dtype=np.int64)
    scores = np.linspace(0.01, 0.20, 20, dtype=np.float32)
    scores[[6, 7, 15, 13, 18, 19]] = [0.99, 0.98, 0.96, 0.94, 0.93, 0.92]
    config = ModelNativeHardNegativeConfigV3(
        seed=43,
        hard_negative_fraction=0.5,
        max_hard_negative_per_record=2,
        min_hard_negative_spacing_seconds=0,
        pre_event_guard_seconds=0,
        post_event_guard_seconds=0,
    )

    first = build_model_native_hard_negative_plan_v3(
        labels,
        patient,
        record,
        outer,
        base_plan=base,
        teacher_row_indices=teacher_rows,
        teacher_probabilities=scores,
        train_patient_codes={0, 1},
        held_patient_codes={2},
        config=config,
    )
    second = build_model_native_hard_negative_plan_v3(
        labels,
        patient,
        record,
        outer,
        base_plan=base,
        teacher_row_indices=teacher_rows,
        teacher_probabilities=scores,
        train_patient_codes={0, 1},
        held_patient_codes={2},
        config=config,
    )

    np.testing.assert_array_equal(first.plan.row_indices, second.plan.row_indices)
    np.testing.assert_array_equal(first.hard_negative_rows, np.asarray([6, 7, 15, 13]))
    assert set(first.plan.row_indices[labels[first.plan.row_indices] == 1]) == {1, 2, 11, 17}
    assert np.sum(labels[first.plan.row_indices] == 0) == 8
    assert not np.any(np.isin(patient[first.plan.row_indices], [2]))
    assert first.audit["hard_negative_rows"] == 4
    assert first.audit["candidate_gate_used"] is False
    assert first.audit["teacher_scope"] == "inner_train_complete_timeline_only"
    assert first.plan.row_indices.flags.writeable is False
    assert first.hard_negative_rows.flags.writeable is False


def test_hard_negative_guard_excludes_preictal_and_postictal_rows():
    labels = np.asarray([0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0], dtype=np.int8)
    patient = np.zeros(labels.size, dtype=np.uint16)
    record = np.zeros(labels.size, dtype=np.uint16)
    outer = np.zeros(labels.size, dtype=np.int8)
    base = _plan([5, 6, 0, 2, 9, 11], labels)
    scores = np.asarray(
        [0.01, 0.80, 0.02, 0.60, 0.99, 0.10, 0.10, 0.98, 0.50, 0.03, 0.70, 0.04],
        dtype=np.float32,
    )
    result = build_model_native_hard_negative_plan_v3(
        labels,
        patient,
        record,
        outer,
        base_plan=base,
        teacher_row_indices=np.arange(labels.size, dtype=np.int64),
        teacher_probabilities=scores,
        train_patient_codes={0},
        held_patient_codes={1},
        config=ModelNativeHardNegativeConfigV3(
            seed=9,
            hard_negative_fraction=0.5,
            max_hard_negative_per_record=4,
            min_hard_negative_spacing_seconds=0,
            pre_event_guard_seconds=2,
            post_event_guard_seconds=2,
        ),
    )

    assert set(result.hard_negative_rows.tolist()) == {1, 10}
    assert not set(result.hard_negative_rows.tolist()) & {3, 4, 7, 8}
    assert result.audit["guard_excluded_negative_rows"] == 4


def test_hard_negative_plan_rejects_incomplete_teacher_axis_and_held_rows():
    labels = np.asarray([0, 1, 0, 0, 0, 0], dtype=np.int8)
    patient = np.asarray([0, 0, 0, 0, 1, 1], dtype=np.uint16)
    record = np.asarray([0, 0, 0, 0, 1, 1], dtype=np.uint16)
    outer = np.asarray([0, 0, 0, 0, 2, 2], dtype=np.int8)
    base = _plan([1, 0, 2], labels)
    config = ModelNativeHardNegativeConfigV3(
        hard_negative_fraction=0.5,
        max_hard_negative_per_record=2,
        min_hard_negative_spacing_seconds=0,
        pre_event_guard_seconds=0,
        post_event_guard_seconds=0,
    )

    with pytest.raises(ValueError, match="complete inner-train axis"):
        build_model_native_hard_negative_plan_v3(
            labels,
            patient,
            record,
            outer,
            base_plan=base,
            teacher_row_indices=np.asarray([0, 1, 2], dtype=np.int64),
            teacher_probabilities=np.asarray([0.1, 0.9, 0.8], dtype=np.float32),
            train_patient_codes={0},
            held_patient_codes={1},
            config=config,
        )

    leaked = _plan([1, 0, 4], labels)
    with pytest.raises(ValueError, match="held patient"):
        build_model_native_hard_negative_plan_v3(
            labels,
            patient,
            record,
            outer,
            base_plan=leaked,
            teacher_row_indices=np.arange(4, dtype=np.int64),
            teacher_probabilities=np.asarray([0.1, 0.9, 0.8, 0.7], dtype=np.float32),
            train_patient_codes={0},
            held_patient_codes={1},
            config=config,
        )

    with pytest.raises(ValueError, match="finite probabilities"):
        build_model_native_hard_negative_plan_v3(
            labels,
            patient,
            record,
            outer,
            base_plan=base,
            teacher_row_indices=np.arange(4, dtype=np.int64),
            teacher_probabilities=np.asarray([0.1, np.nan, 0.8, 0.7], dtype=np.float32),
            train_patient_codes={0},
            held_patient_codes={1},
            config=config,
        )


def test_authenticated_teacher_rejects_model_artifact_tampering(tmp_path, monkeypatch):
    model = CausalConvNeXt1DEndToEnd(EndToEndConvNeXtConfig(chunk_seconds=60))
    model_path = tmp_path / "model_state.pt"
    torch.save(model.state_dict(), model_path)
    state_sha = runner._state_sha256(model)
    result = {
        "schema_version": "convnext1d_event_sampling_ablation_result_v3",
        "scope": "train_only_outer2_inner1_event_sampling_ablation_v3",
        "promotable": False,
        "candidate_gate_used": False,
        "xgboost_scores_accessed": False,
        "tcn_accessed": False,
        "outer_held_accessed": False,
        "run_contract": {"outer_fold": 2, "inner_fold": 1},
        "training": {
            "future_samples_read": 0,
            "final_model_sha256": state_sha,
            "sampled_rows": 6,
            "positive_rows": 2,
            "negative_rows": 4,
        },
        "model_config": asdict(EndToEndConvNeXtConfig(chunk_seconds=60)),
        "pareto_at_duty_le_0p10": {
            "event_sensitivity": 0.8,
            "false_alarms_per_hour": 10.0,
            "duty_cycle": 0.1,
            "threshold": 0.5,
        },
        "threshold": {"selected_metrics": {"event_sensitivity": 0.8}},
    }
    result_path = tmp_path / "result.json"
    result_path.write_text(
        json.dumps(result, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        "schema_version": "convnext1d_event_sampling_ablation_artifact_v3",
        "scope": "train_only_outer2_inner1_event_sampling_ablation_v3",
        "promotable": False,
        "result_sha256": sha(result_path),
        "artifacts_sha256": {
            "result.json": sha(result_path),
            "model_state.pt": sha(model_path),
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    monkeypatch.setattr(runner, "DEFAULT_TEACHER_ARTIFACT", tmp_path)
    monkeypatch.setattr(runner, "TEACHER_MANIFEST_SHA256", sha(manifest_path))
    loaded, evidence, _posthoc = runner._load_authenticated_teacher()
    assert runner._state_sha256(loaded) == state_sha
    assert evidence["candidate_gate_used"] is False

    with model_path.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="content mismatch"):
        runner._load_authenticated_teacher()


def test_teacher_aligned_finetune_reduces_budget_without_dropping_positives():
    labels = np.asarray(
        [0, 1, 1, 0, 0, 0, 0, 0]
        + [0, 0, 0, 1, 0, 0, 0, 0]
        + [0, 1, 0, 0]
        + [0, 0, 0, 0],
        dtype=np.int8,
    )
    patient = np.asarray([0] * 16 + [1] * 4 + [2] * 4, dtype=np.uint16)
    record = np.asarray([0] * 8 + [1] * 8 + [2] * 4 + [3] * 4, dtype=np.uint16)
    outer = np.asarray([0] * 20 + [2] * 4, dtype=np.int8)
    base = _plan([1, 2, 11, 17, 0, 3, 4, 5, 8, 9, 12, 14], labels)
    teacher_rows = np.arange(20, dtype=np.int64)
    scores = np.linspace(0.01, 0.20, 20, dtype=np.float32)
    scores[[6, 7, 15, 13, 18, 19]] = [0.99, 0.98, 0.96, 0.94, 0.93, 0.92]
    config = TeacherAlignedFineTuneConfigV3(
        seed=43,
        negative_budget_fraction=0.5,
        hard_fraction_within_budget=0.5,
        max_hard_negative_per_record=2,
        min_hard_negative_spacing_seconds=0,
        pre_event_guard_seconds=0,
        post_event_guard_seconds=0,
    )

    first = build_teacher_aligned_finetune_plan_v3(
        labels,
        patient,
        record,
        outer,
        base_plan=base,
        teacher_row_indices=teacher_rows,
        teacher_probabilities=scores,
        train_patient_codes={0, 1},
        held_patient_codes={2},
        config=config,
    )
    second = build_teacher_aligned_finetune_plan_v3(
        labels,
        patient,
        record,
        outer,
        base_plan=base,
        teacher_row_indices=teacher_rows,
        teacher_probabilities=scores,
        train_patient_codes={0, 1},
        held_patient_codes={2},
        config=config,
    )

    np.testing.assert_array_equal(first.plan.row_indices, second.plan.row_indices)
    assert set(first.plan.row_indices[labels[first.plan.row_indices] == 1]) == {1, 2, 11, 17}
    assert np.sum(labels[first.plan.row_indices] == 0) == 4
    assert first.hard_negative_rows.size == 2
    assert first.background_negative_rows.size == 2
    assert first.audit["original_negative_rows"] == 8
    assert first.audit["fine_tune_negative_rows"] == 4
    assert first.audit["warm_start_required"] is True
