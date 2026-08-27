from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SEIZURE_DIR = ROOT / "Seizure_Detection"

from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    TrainingSamplePlan,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_end_to_end import (  # noqa: E402
    CausalConvNeXtTransformer1DEndToEnd,
    ConvNeXtTransformer1DConfig,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_hard_negative_v2 import (  # noqa: E402
    HardNegativeFineTuneConfigV2,
    build_patient_balanced_hard_negative_plan_v2,
    freeze_local_encoder_v2,
    model_state_sha256,
    parameter_partition_sha256_v2,
    score_training_rows_causal_v2,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_hard_negative_inner_ablation_v2 as runner,
)


def _base_plan(rows: list[int], labels: np.ndarray) -> TrainingSamplePlan:
    axis = np.asarray(rows, dtype=np.int64)
    weights = np.where(labels[axis] == 1, 2.0, 1.0).astype(np.float32)
    return TrainingSamplePlan(
        row_indices=axis,
        sample_weights=weights,
        provenance=("unit_event_balanced_base",),
    )


def _timeline():
    labels = np.asarray(
        [0, 1, 0, 0, 0, 0, 0, 0]
        + [0, 0, 1, 1, 0, 0, 0, 0]
        + [0, 1, 0, 0, 0, 0, 0, 0]
        + [0, 0, 0, 0],
        dtype=np.int8,
    )
    patient = np.asarray([0] * 8 + [1] * 8 + [2] * 8 + [9] * 4, dtype=np.uint16)
    record = np.asarray([0] * 8 + [1] * 8 + [2] * 8 + [3] * 4, dtype=np.uint16)
    outer = np.asarray([0] * 24 + [2] * 4, dtype=np.int8)
    positives = np.flatnonzero((labels == 1) & (patient != 9)).tolist()
    negatives = np.flatnonzero((labels == 0) & (patient != 9)).tolist()
    return labels, patient, record, outer, positives, negatives


def _config(**overrides) -> HardNegativeFineTuneConfigV2:
    values = {
        "seed": 43,
        "hard_negative_per_patient": 2,
        "background_negative_per_patient": 2,
        "max_hard_negative_per_record": 2,
        "min_hard_negative_spacing_seconds": 0,
        "pre_event_guard_seconds": 0,
        "post_event_guard_seconds": 0,
        "max_candidate_rows": 64,
        "max_finetune_rows": 64,
        "patient_balance_exponent": 0.5,
        "patient_factor_min": 0.5,
        "patient_factor_max": 2.0,
        "negative_class_multiplier": 1.5,
        "hard_negative_multiplier": 1.5,
        "max_sample_weight": 4.0,
    }
    values.update(overrides)
    return HardNegativeFineTuneConfigV2(**values)


def test_plan_is_deterministic_isolated_budgeted_and_patient_balanced():
    labels, patient, record, outer, positives, negatives = _timeline()
    base = _base_plan(positives + negatives, labels)
    candidates = np.asarray(negatives, dtype=np.int64)
    probabilities = np.linspace(0.01, 0.99, candidates.size, dtype=np.float32)

    first = build_patient_balanced_hard_negative_plan_v2(
        labels,
        patient,
        record,
        outer,
        base_plan=base,
        candidate_negative_rows=candidates,
        candidate_probabilities=probabilities,
        train_patient_codes={0, 1, 2},
        held_patient_codes={9},
        config=_config(),
    )
    second = build_patient_balanced_hard_negative_plan_v2(
        labels,
        patient,
        record,
        outer,
        base_plan=base,
        candidate_negative_rows=candidates,
        candidate_probabilities=probabilities,
        train_patient_codes={0, 1, 2},
        held_patient_codes={9},
        config=_config(),
    )

    np.testing.assert_array_equal(first.plan.row_indices, second.plan.row_indices)
    np.testing.assert_array_equal(first.plan.sample_weights, second.plan.sample_weights)
    np.testing.assert_array_equal(first.hard_negative_rows, second.hard_negative_rows)
    selected = first.plan.row_indices
    assert set(selected[labels[selected] == 1]) == set(positives)
    assert np.sum(labels[selected] == 0) <= 3 * (2 + 2)
    assert max(np.unique(patient[first.hard_negative_rows], return_counts=True)[1]) <= 2
    assert max(
        np.unique(patient[first.background_negative_rows], return_counts=True)[1]
    ) <= 2
    assert not np.any(np.isin(patient[selected], [9]))
    assert first.audit["inner_held_scores_used_for_training"] is False
    assert first.audit["outer_held_rows_used"] is False
    assert first.audit["xgboost_scores_used"] is False
    assert first.audit["tcn_accessed"] is False
    assert first.audit["candidate_scope"] == "inner_train_base_negative_plan_only"
    assert first.plan.row_indices.flags.writeable is False
    assert first.plan.sample_weights.flags.writeable is False

    weights = first.plan.sample_weights.astype(np.float64)
    assert float(weights.min()) >= 0.5
    assert float(weights.max()) <= 4.0
    assert first.audit["patient_balance_exponent"] == 0.5
    assert first.audit["patient_factor_range"]["minimum"] >= 0.5
    assert first.audit["patient_factor_range"]["maximum"] <= 2.0
    assert first.audit["positive_patient_count_imbalance_after"] < first.audit[
        "positive_patient_count_imbalance_before"
    ]


def test_hard_selection_honours_record_patient_caps_and_tie_breaks_by_row():
    labels, patient, record, outer, positives, negatives = _timeline()
    base = _base_plan(positives + negatives, labels)
    candidates = np.asarray(negatives, dtype=np.int64)
    probabilities = np.full(candidates.size, 0.8, dtype=np.float32)
    result = build_patient_balanced_hard_negative_plan_v2(
        labels,
        patient,
        record,
        outer,
        base_plan=base,
        candidate_negative_rows=candidates,
        candidate_probabilities=probabilities,
        train_patient_codes={0, 1, 2},
        held_patient_codes={9},
        config=_config(max_hard_negative_per_record=1, hard_negative_per_patient=1),
    )
    hard = result.hard_negative_rows
    assert np.all(np.diff(hard) > 0)
    assert max(np.unique(record[hard], return_counts=True)[1]) <= 1
    assert max(np.unique(patient[hard], return_counts=True)[1]) <= 1


def test_event_guard_and_same_record_spacing_are_never_relaxed():
    labels = np.asarray(
        [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8
    )
    patient = np.zeros(labels.size, dtype=np.uint16)
    record = np.zeros(labels.size, dtype=np.uint16)
    outer = np.zeros(labels.size, dtype=np.int8)
    positives = np.flatnonzero(labels == 1).tolist()
    negatives = np.flatnonzero(labels == 0).tolist()
    base = _base_plan(positives + negatives, labels)
    candidate = np.asarray(negatives, dtype=np.int64)
    scores = np.full(candidate.size, 0.1, dtype=np.float32)
    score_by_row = {1: 0.91, 3: 0.99, 4: 0.98, 7: 0.97, 8: 0.96, 12: 0.90}
    for row, score in score_by_row.items():
        scores[np.flatnonzero(candidate == row)] = score

    result = build_patient_balanced_hard_negative_plan_v2(
        labels,
        patient,
        record,
        outer,
        base_plan=base,
        candidate_negative_rows=candidate,
        candidate_probabilities=scores,
        train_patient_codes={0},
        held_patient_codes={9},
        config=_config(
            hard_negative_per_patient=2,
            background_negative_per_patient=1,
            max_hard_negative_per_record=2,
            min_hard_negative_spacing_seconds=3,
            pre_event_guard_seconds=2,
            post_event_guard_seconds=2,
        ),
    )
    assert not set(result.hard_negative_rows.tolist()) & {3, 4, 7, 8}
    assert not set(result.background_negative_rows.tolist()) & {3, 4, 7, 8}
    assert np.all(np.diff(np.sort(result.hard_negative_rows)) >= 3)
    assert result.audit["guard_excluded_negative_rows"] == 4


def test_local_encoder_freeze_keeps_cnn_hash_and_updates_trainable_remainder():
    model = CausalConvNeXtTransformer1DEndToEnd(ConvNeXtTransformer1DConfig())
    audit = freeze_local_encoder_v2(model)
    assert audit["frozen_parameters"] == 30_144
    assert audit["trainable_parameters"] == 44_545
    assert all(
        parameter.requires_grad is False
        for name, parameter in model.named_parameters()
        if name.startswith("stem.") or name.startswith("conv_blocks.")
    )
    before = parameter_partition_sha256_v2(model)
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-4,
    )
    optimizer.zero_grad(set_to_none=True)
    loss = sum(parameter.sum() for parameter in model.parameters() if parameter.requires_grad)
    loss.backward()
    optimizer.step()
    after = parameter_partition_sha256_v2(model)
    assert after["local_encoder_sha256"] == before["local_encoder_sha256"]
    assert after["remainder_sha256"] != before["remainder_sha256"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("hard_negative_per_patient", 0),
        ("background_negative_per_patient", 0),
        ("max_hard_negative_per_record", 0),
        ("max_candidate_rows", 0),
        ("max_finetune_rows", 0),
        ("max_sample_weight", float("nan")),
    ],
)
def test_config_rejects_invalid_resource_or_sampling_bounds(field, value):
    with pytest.raises(ValueError):
        _config(**{field: value})


def test_plan_rejects_incomplete_positive_or_held_candidate_axis_and_resource_overflow():
    labels, patient, record, outer, positives, negatives = _timeline()
    base = _base_plan(positives + negatives, labels)
    candidates = np.asarray(negatives, dtype=np.int64)
    probabilities = np.linspace(0.1, 0.9, candidates.size, dtype=np.float32)
    kwargs = dict(
        labels=labels,
        patient_codes=patient,
        record_codes=record,
        outer_folds=outer,
        base_plan=base,
        train_patient_codes={0, 1, 2},
        held_patient_codes={9},
        config=_config(),
    )
    with pytest.raises(ValueError, match="exact base negative axis"):
        build_patient_balanced_hard_negative_plan_v2(
            **kwargs,
            candidate_negative_rows=candidates[:-1],
            candidate_probabilities=probabilities[:-1],
        )
    with pytest.raises(ValueError, match="negative"):
        build_patient_balanced_hard_negative_plan_v2(
            **kwargs,
            candidate_negative_rows=np.concatenate([candidates[:-1], [positives[0]]]),
            candidate_probabilities=probabilities,
        )
    held_row = int(np.flatnonzero(patient == 9)[0])
    leaked = _base_plan(positives + negatives + [held_row], labels)
    with pytest.raises(ValueError, match="held"):
        build_patient_balanced_hard_negative_plan_v2(
            **{**kwargs, "base_plan": leaked},
            candidate_negative_rows=np.asarray(negatives + [held_row], dtype=np.int64),
            candidate_probabilities=np.append(probabilities, 0.95).astype(np.float32),
        )
    with pytest.raises(ValueError, match="candidate resource cap"):
        build_patient_balanced_hard_negative_plan_v2(
            **{**kwargs, "config": _config(max_candidate_rows=4)},
            candidate_negative_rows=candidates,
            candidate_probabilities=probabilities,
        )


class _TinyCausalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.config = SimpleNamespace(
            channels=2,
            sample_rate_hz=2,
            decision_seconds=1,
        )

    @property
    def required_left_context_samples(self):
        return 3

    def forward(self, signal, lead_mask=None, valid_mask=None):
        effective = signal * lead_mask[:, :, None] * valid_mask[:, None, :]
        return effective.sum(dim=(1, 2)) * self.scale


class _TrackingSource:
    def __init__(self):
        self.reads: list[tuple[int, int, int]] = []

    def read_slice(self, record, start, stop):
        self.reads.append((int(record["record_code"]), int(start), int(stop)))
        values = np.full((2, stop - start), float(stop), dtype=np.float32)
        return values, np.ones(2, dtype=np.float32), "a" * 64


def test_candidate_scoring_uses_exact_endpoint_reads_restores_order_and_is_deterministic():
    model = _TinyCausalModel()
    store = SimpleNamespace(
        labels=np.asarray([0, 0, 0, 0], dtype=np.int8),
        starts=np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float64),
        patient_codes=np.asarray([0, 0, 1, 1], dtype=np.uint16),
        record_codes=np.asarray([0, 0, 1, 1], dtype=np.uint16),
        records=[
            {"record_code": 0, "patient_code": 0, "windows": 2},
            {"record_code": 1, "patient_code": 1, "windows": 2},
        ],
    )
    requested = np.asarray([3, 0, 2], dtype=np.int64)
    first_source = _TrackingSource()
    first = score_training_rows_causal_v2(
        model,
        store,
        requested,
        first_source,
        allowed_patient_codes={0, 1},
        forbidden_patient_codes={9},
        batch_size=2,
        max_rows=4,
    )
    second = score_training_rows_causal_v2(
        model,
        store,
        requested,
        _TrackingSource(),
        allowed_patient_codes={0, 1},
        forbidden_patient_codes={9},
        batch_size=2,
        max_rows=4,
    )
    np.testing.assert_array_equal(first.row_indices, requested)
    np.testing.assert_array_equal(first.probabilities, second.probabilities)
    assert first.audit["future_dependency_samples"] == 0
    assert first.audit["source_reads"] == requested.size
    assert first.audit["max_batch_rows_observed"] <= 2
    assert [stop for _record, _start, stop in first_source.reads] == [2, 2, 4]
    assert all(
        stop == (int(store.starts[row]) + 1) * 2
        for row, (_r, _s, stop) in zip([0, 2, 3], first_source.reads)
    )


def test_candidate_scoring_rejects_held_rows_duplicates_and_cap_overflow():
    model = _TinyCausalModel()
    store = SimpleNamespace(
        labels=np.zeros(3, dtype=np.int8),
        starts=np.asarray([0.0, 1.0, 0.0]),
        patient_codes=np.asarray([0, 0, 9], dtype=np.uint16),
        record_codes=np.asarray([0, 0, 1], dtype=np.uint16),
        records=[
            {"record_code": 0, "patient_code": 0, "windows": 2},
            {"record_code": 1, "patient_code": 9, "windows": 1},
        ],
    )
    with pytest.raises(ValueError, match="forbidden"):
        score_training_rows_causal_v2(
            model, store, np.asarray([2]), _TrackingSource(),
            allowed_patient_codes={0}, forbidden_patient_codes={9}, batch_size=1, max_rows=2,
        )
    with pytest.raises(ValueError, match="unique"):
        score_training_rows_causal_v2(
            model, store, np.asarray([0, 0]), _TrackingSource(),
            allowed_patient_codes={0}, forbidden_patient_codes={9}, batch_size=1, max_rows=2,
        )
    with pytest.raises(ValueError, match="resource cap"):
        score_training_rows_causal_v2(
            model, store, np.asarray([0, 1]), _TrackingSource(),
            allowed_patient_codes={0}, forbidden_patient_codes={9}, batch_size=1, max_rows=1,
        )


def test_runner_contract_and_pareto_gate_remain_nonpromotable_and_held_safe():
    contract = runner.build_dry_run_contract()
    assert contract["scope"] == "train_only_outer2_inner1_cnn_transformer_hard_negative_v2"
    assert contract["candidate_pool"] == "inner_train_base_negative_plan_only"
    assert contract["inner_held_scores_used_for_training"] is False
    assert contract["outer_held_scoring_allowed"] is False
    assert contract["outer_held_truth_used"] is False
    assert contract["full_train_truth_file_authenticated_after_scoring"] is True
    assert contract["xgboost_scores_accessed"] is False
    assert contract["tcn_accessed"] is False
    assert contract["promotable"] is False
    assert contract["max_candidate_rows"] == 10_000
    assert contract["max_finetune_rows"] == 7_000

    reference = [
        {"event_sensitivity": 0.87, "false_alarms_per_hour": 50.0, "duty_cycle": 0.09},
        {"event_sensitivity": 0.70, "false_alarms_per_hour": 30.0, "duty_cycle": 0.08},
    ]
    improved = [
        {"event_sensitivity": 0.87, "false_alarms_per_hour": 45.0, "duty_cycle": 0.09},
        {"event_sensitivity": 0.75, "false_alarms_per_hour": 30.0, "duty_cycle": 0.08},
    ]
    summary = runner.compare_pareto_diagnostics(improved, reference)
    assert summary["min_fa_h_at_sensitivity_gate_improved"] is True
    assert summary["max_sensitivity_at_fa_gate_not_worse"] is True
    assert summary["pareto_improved"] is True


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_authenticated_teacher_rejects_artifact_tampering(tmp_path, monkeypatch):
    model = CausalConvNeXtTransformer1DEndToEnd(ConvNeXtTransformer1DConfig())
    model_path = tmp_path / "model_state.pt"
    torch.save(model.state_dict(), model_path)
    state_sha = model_state_sha256(model)
    result = {
        "schema_version": "unified_confirmation_result_v1",
        "scope": "train_only_outer2_inner1_cnn_transformer_diagnostic_v2",
        "promotable": False,
        "candidate_gate_used": False,
        "xgboost_scores_accessed": False,
        "tcn_accessed": False,
        "outer_held_accessed": False,
        "run_contract": {"outer_fold": 2, "inner_fold": 1},
        "model_config": asdict(ConvNeXtTransformer1DConfig()),
        "parameter_count": model.parameter_count,
        "training": {
            "future_samples_read": 0,
            "final_model_sha256": state_sha,
            "sampled_rows": 6,
            "positive_rows": 2,
            "negative_rows": 4,
        },
        "partition_evidence": {
            "sampled_rows": 6,
            "sampled_rows_sha256": "b" * 64,
            "outer_held_waveforms_read": False,
            "outer_held_scores_computed": False,
            "outer_held_truth_used": False,
        },
        "threshold_grid": [],
        "threshold": {"selected_metrics": {}},
    }
    result_path = tmp_path / "result.json"
    result_path.write_text(
        json.dumps(result, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    manifest = {
        "schema_version": "cnn_transformer_inner_diagnostic_artifact_v2",
        "scope": result["scope"],
        "promotable": False,
        "result_sha256": _sha(result_path),
        "artifacts_sha256": {
            "result.json": _sha(result_path),
            "model_state.pt": _sha(model_path),
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    monkeypatch.setattr(runner, "DEFAULT_TEACHER_ARTIFACT", tmp_path)
    monkeypatch.setattr(runner, "TEACHER_MANIFEST_SHA256", _sha(manifest_path))

    loaded, evidence, _reference = runner.load_authenticated_teacher()
    assert model_state_sha256(loaded) == state_sha
    assert evidence["inner_held_scores_used_for_training"] is False
    assert evidence["outer_held_rows_used_for_teacher_fit"] is False

    with model_path.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="content mismatch"):
        runner.load_authenticated_teacher()


def test_reconstructed_base_plan_must_match_authenticated_teacher_axis_hash():
    plan = TrainingSamplePlan(
        row_indices=np.asarray([3, 7, 9], dtype=np.int64),
        sample_weights=np.ones(3, dtype=np.float32),
        provenance=("unit",),
    )
    expected = hashlib.sha256(
        np.asarray(plan.row_indices, dtype="<i8").tobytes(order="C")
    ).hexdigest()
    runner.validate_reconstructed_base_plan(
        plan,
        expected_rows=3,
        expected_row_sha256=expected,
    )
    with pytest.raises(ValueError, match="authenticated teacher"):
        runner.validate_reconstructed_base_plan(
            plan,
            expected_rows=3,
            expected_row_sha256="0" * 64,
        )
