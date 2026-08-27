from __future__ import annotations

import numpy as np
import pytest

from Seizure_Detection.optimized_pipeline.convnext1d_transformer_causal_gate_v2 import (
    CAUSAL_GATE_FEATURE_NAMES_V2,
    CausalGateFeatureConfigV2,
    HardNegativeGateSampleConfigV2,
    build_causal_gate_features_v2,
    build_confirmation_scores_v2,
    build_stratified_hard_negative_plan_v2,
    fit_global_robust_score_scale_v2,
    fit_linear_causal_gate_v2,
)


def _probability_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    convnext = np.asarray(
        [0.10, 0.20, 0.30, 0.25, 0.15, 0.70, 0.60, 0.50, 0.40, 0.30],
        dtype=np.float32,
    )
    transformer = np.asarray(
        [0.15, 0.25, 0.35, 0.30, 0.20, 0.80, 0.70, 0.60, 0.50, 0.40],
        dtype=np.float32,
    )
    record_codes = np.asarray([10] * 5 + [20] * 5, dtype=np.int32)
    return convnext, transformer, record_codes


def test_causal_gate_feature_shape_dtype_and_finiteness():
    convnext, transformer, record_codes = _probability_fixture()
    scale = fit_global_robust_score_scale_v2(convnext, transformer)
    features = build_causal_gate_features_v2(
        convnext, transformer, record_codes, scale
    )
    assert features.shape == (10, len(CAUSAL_GATE_FEATURE_NAMES_V2))
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert features.flags.writeable is False


def test_causal_gate_features_ignore_future_modify_append_and_delete():
    convnext, transformer, record_codes = _probability_fixture()
    scale = fit_global_robust_score_scale_v2(convnext[:5], transformer[:5])
    baseline = build_causal_gate_features_v2(
        convnext[:5], transformer[:5], record_codes[:5], scale
    )

    modified_convnext = convnext.copy()
    modified_transformer = transformer.copy()
    modified_convnext[5:] = np.asarray([0.99, 0.01, 0.99, 0.01, 0.99])
    modified_transformer[5:] = np.asarray([0.01, 0.99, 0.01, 0.99, 0.01])
    modified = build_causal_gate_features_v2(
        modified_convnext, modified_transformer, record_codes, scale
    )
    np.testing.assert_array_equal(baseline, modified[:5])

    appended = build_causal_gate_features_v2(
        np.r_[convnext[:5], np.float32([0.91, 0.09])],
        np.r_[transformer[:5], np.float32([0.92, 0.08])],
        np.asarray([10] * 7, dtype=np.int32),
        scale,
    )
    np.testing.assert_array_equal(baseline, appended[:5])
    deleted = build_causal_gate_features_v2(
        convnext[:4], transformer[:4], record_codes[:4], scale
    )
    np.testing.assert_array_equal(baseline[:4], deleted)


def test_record_boundary_resets_all_history_features():
    convnext, transformer, record_codes = _probability_fixture()
    scale = fit_global_robust_score_scale_v2(convnext, transformer)
    baseline = build_causal_gate_features_v2(
        convnext, transformer, record_codes, scale
    )[5:]
    modified = convnext.copy()
    modified_transformer = transformer.copy()
    modified[:5] = 0.99
    modified_transformer[:5] = 0.01
    after_prior_record_perturbation = build_causal_gate_features_v2(
        modified, modified_transformer, record_codes, scale
    )[5:]
    isolated = build_causal_gate_features_v2(
        convnext[5:], transformer[5:], record_codes[5:], scale
    )
    np.testing.assert_array_equal(baseline, after_prior_record_perturbation)
    np.testing.assert_array_equal(baseline, isolated)


def test_robust_scale_uses_only_explicit_training_rows():
    convnext, transformer, _record_codes = _probability_fixture()
    training = np.asarray([True] * 5 + [False] * 5)
    baseline = fit_global_robust_score_scale_v2(
        convnext, transformer, training_mask=training
    )
    modified_convnext = convnext.copy()
    modified_transformer = transformer.copy()
    modified_convnext[~training] = 0.999
    modified_transformer[~training] = 0.001
    modified = fit_global_robust_score_scale_v2(
        modified_convnext, modified_transformer, training_mask=training
    )
    assert baseline == modified


def _sampling_fixture(rows: int = 240):
    row_indices = np.arange(rows, dtype=np.int64)
    patient_codes = np.repeat(np.arange(6, dtype=np.int32), rows // 6)
    record_codes = np.repeat(np.arange(24, dtype=np.int32), rows // 24)
    labels = np.zeros(rows, dtype=np.int8)
    labels[::17] = 1
    convnext = np.linspace(0.01, 0.8, rows, dtype=np.float32)
    transformer = np.linspace(0.8, 0.01, rows, dtype=np.float32)
    montage_le = (record_codes % 3) == 0
    training = patient_codes < 5
    return {
        "row_indices": row_indices,
        "patient_codes": patient_codes,
        "record_codes": record_codes,
        "labels": labels,
        "convnext_probabilities": convnext,
        "transformer_probabilities": transformer,
        "montage_le_mask": montage_le,
        "training_mask": training,
    }


def test_hard_negative_plan_is_isolated_capped_stratified_and_deterministic():
    values = _sampling_fixture()
    config = HardNegativeGateSampleConfigV2(
        maximum_negative_rows=60,
        hard_fraction=0.6,
        minimum_tcp_le_fraction=0.2,
        minimum_transformer_only_fraction=0.25,
        maximum_negative_per_patient=20,
        maximum_negative_per_record=8,
        minimum_fill_fraction=0.9,
        seed=43,
    )
    first = build_stratified_hard_negative_plan_v2(
        **values, allowed_patient_codes={0, 1, 2, 3, 4}, config=config
    )
    second = build_stratified_hard_negative_plan_v2(
        **values, allowed_patient_codes={0, 1, 2, 3, 4}, config=config
    )
    np.testing.assert_array_equal(first.selected_indices, second.selected_indices)
    np.testing.assert_array_equal(first.sample_weights, second.sample_weights)
    assert len(np.unique(first.selected_indices)) == first.selected_indices.size
    assert set(values["patient_codes"][first.selected_indices]) <= {0, 1, 2, 3, 4}
    assert 5 not in set(values["patient_codes"][first.selected_indices])
    negative = first.selected_indices[
        values["labels"][first.selected_indices] == 0
    ]
    assert negative.size >= 54
    patient_counts = np.bincount(values["patient_codes"][negative], minlength=6)
    record_counts = np.bincount(values["record_codes"][negative], minlength=24)
    assert patient_counts.max() <= 20
    assert record_counts.max() <= 8
    assert np.mean(values["montage_le_mask"][negative]) >= 0.2
    assert np.mean(
        values["transformer_probabilities"][negative]
        > values["convnext_probabilities"][negative]
    ) >= 0.25
    assert first.sample_weights.dtype == np.float32
    assert np.isfinite(first.sample_weights).all()
    assert np.all(first.sample_weights > 0)


def test_hard_negative_plan_rejects_patient_leakage_and_nonfinite_scores():
    values = _sampling_fixture()
    config = HardNegativeGateSampleConfigV2(maximum_negative_rows=30)
    with pytest.raises(ValueError, match="allowed patient"):
        build_stratified_hard_negative_plan_v2(
            **values, allowed_patient_codes={0, 1, 2, 3}, config=config
        )
    values["convnext_probabilities"][3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        build_stratified_hard_negative_plan_v2(
            **values, allowed_patient_codes={0, 1, 2, 3, 4}, config=config
        )


def test_default_hard_negative_caps_support_many_single_record_patients():
    rows = 1_300
    patient_codes = np.repeat(np.arange(13, dtype=np.int32), 100)
    record_codes = patient_codes.copy()
    labels = np.zeros(rows, dtype=np.int8)
    labels[::100] = 1
    convnext = np.linspace(0.02, 0.8, rows, dtype=np.float32)
    transformer = np.linspace(0.9, 0.1, rows, dtype=np.float32)
    plan = build_stratified_hard_negative_plan_v2(
        row_indices=np.arange(rows, dtype=np.int64),
        labels=labels,
        patient_codes=patient_codes,
        record_codes=record_codes,
        convnext_probabilities=convnext,
        transformer_probabilities=transformer,
        montage_le_mask=patient_codes < 3,
        training_mask=np.ones(rows, dtype=bool),
        allowed_patient_codes=set(range(13)),
    )
    negative = plan.selected_indices[labels[plan.selected_indices] == 0]
    assert negative.size == 1_287
    assert np.bincount(patient_codes[negative]).max() <= 600
    assert np.bincount(record_codes[negative]).max() <= 100
    assert np.mean((patient_codes[negative] < 3)) >= 0.22


def test_confirmation_scores_can_only_remove_existing_candidates():
    probabilities = np.asarray([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
    candidates = np.asarray([0, 1, 0, 1], dtype=np.uint8)
    scores = build_confirmation_scores_v2(probabilities, candidates)
    np.testing.assert_array_equal(
        scores, np.asarray([0.0, 0.8, 0.0, 0.6], dtype=np.float32)
    )
    decisions = scores >= 0.65
    assert not np.any(decisions & ~candidates.astype(bool))
    assert scores.dtype == np.float32
    assert scores.flags.writeable is False


def test_linear_gate_is_deterministic_bounded_and_learns_separable_fixture():
    rng = np.random.default_rng(43)
    negative = rng.normal(-1.0, 0.2, size=(160, len(CAUSAL_GATE_FEATURE_NAMES_V2)))
    positive = rng.normal(1.0, 0.2, size=(160, len(CAUSAL_GATE_FEATURE_NAMES_V2)))
    features = np.vstack((negative, positive)).astype(np.float32)
    labels = np.r_[np.zeros(160, dtype=np.int8), np.ones(160, dtype=np.int8)]
    weights = np.ones(labels.size, dtype=np.float32)
    first = fit_linear_causal_gate_v2(features, labels, weights, l2=1e-2)
    second = fit_linear_causal_gate_v2(features, labels, weights, l2=1e-2)
    assert first == second
    assert first.parameter_count == len(CAUSAL_GATE_FEATURE_NAMES_V2) + 1
    probability = first.predict_proba(features)
    assert probability.shape == labels.shape
    assert probability.dtype == np.float32
    assert np.isfinite(probability).all()
    assert np.all((probability >= 0.0) & (probability <= 1.0))
    assert np.mean(probability[labels == 1]) > 0.9
    assert np.mean(probability[labels == 0]) < 0.1


def test_feature_contract_rejects_noncontiguous_record_reentry():
    convnext, transformer, _record_codes = _probability_fixture()
    scale = fit_global_robust_score_scale_v2(convnext, transformer)
    with pytest.raises(ValueError, match="contiguous"):
        build_causal_gate_features_v2(
            convnext,
            transformer,
            np.asarray([1, 1, 2, 2, 1, 1, 3, 3, 3, 3]),
            scale,
            config=CausalGateFeatureConfigV2(),
        )
