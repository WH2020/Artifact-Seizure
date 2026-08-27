from __future__ import annotations

import numpy as np
import pytest

from Seizure_Detection.optimized_pipeline.convnext1d_episode_notification_v4 import (
    EPISODE_NOTIFICATION_FEATURE_NAMES_V4,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_ranker_mlp_v5 import (
    EPISODE_MLP_FEATURE_NAMES_V5,
    EpisodeMLPSampleConfigV5,
    augment_causal_episode_features_v5,
    build_episode_mlp_sample_plan_v5,
    fit_episode_mlp_ranker_v5,
)


def _v4_features(probabilities: np.ndarray, montage: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    montage = np.asarray(montage, dtype=np.int64)
    values = np.zeros(
        (probabilities.size, len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4)),
        dtype=np.float32,
    )
    for code in range(3):
        values[:, EPISODE_NOTIFICATION_FEATURE_NAMES_V4.index(f"montage_{code}")] = (
            montage == code
        )
    clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    values[:, EPISODE_NOTIFICATION_FEATURE_NAMES_V4.index("convnext_logit")] = (
        np.log(clipped) - np.log1p(-clipped)
    )
    return values


def test_v5_features_are_prefix_only_and_include_prior_episode_burden():
    probabilities = np.asarray([0.2, 0.4, 0.8, 0.6, 0.3], dtype=np.float32)
    rows = np.asarray([0, 1, 4, 5, 10], dtype=np.int64)
    records = np.zeros(5, dtype=np.int64)
    features = augment_causal_episode_features_v5(
        row_indices=rows,
        record_codes=records,
        v4_features=_v4_features(probabilities, records),
        convnext_probabilities=probabilities,
    )
    assert features.features.shape == (5, len(EPISODE_MLP_FEATURE_NAMES_V5))
    np.testing.assert_array_equal(features.episode_ids, [0, 0, 1, 1, 2])
    prior_count = EPISODE_MLP_FEATURE_NAMES_V5.index("prior_episode_count_log1p")
    prior_gap = EPISODE_MLP_FEATURE_NAMES_V5.index(
        "gap_from_prior_episode_log1p"
    )
    recent = EPISODE_MLP_FEATURE_NAMES_V5.index(
        "recent_episode_count_60s_log1p"
    )
    np.testing.assert_allclose(
        features.features[:, prior_count],
        [0.0, 0.0, np.log(2.0), np.log(2.0), np.log(3.0)],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        features.features[:, prior_gap],
        [0.0, 0.0, np.log(3.0), np.log(3.0), np.log(5.0)],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        features.features[:, recent],
        [0.0, 0.0, np.log(2.0), np.log(2.0), np.log(3.0)],
        atol=1e-6,
    )
    assert features.audit["future_candidate_rows_read"] == 0
    assert features.audit["future_signal_samples_read"] == 0
    assert features.audit["strictly_causal_prefix_state"] is True
    assert features.features.flags.writeable is False


def test_v5_future_perturbation_cannot_change_past_features():
    probabilities = np.asarray([0.2, 0.4, 0.6, 0.8], dtype=np.float32)
    rows = np.arange(4, dtype=np.int64)
    records = np.zeros(4, dtype=np.int64)
    baseline = augment_causal_episode_features_v5(
        row_indices=rows,
        record_codes=records,
        v4_features=_v4_features(probabilities, records),
        convnext_probabilities=probabilities,
    )
    changed_probabilities = probabilities.copy()
    changed_probabilities[-1] = 0.99
    changed_v4 = _v4_features(changed_probabilities, records)
    changed_v4[-1, 0] = 123.0
    changed = augment_causal_episode_features_v5(
        row_indices=rows,
        record_codes=records,
        v4_features=changed_v4,
        convnext_probabilities=changed_probabilities,
    )
    np.testing.assert_array_equal(baseline.features[:3], changed.features[:3])


def test_v5_history_resets_at_record_boundary_and_preserves_lead_mask():
    probabilities = np.asarray([0.2, 0.4, 0.6, 0.8], dtype=np.float32)
    rows = np.asarray([0, 2, 10, 12], dtype=np.int64)
    records = np.asarray([1, 1, 2, 2], dtype=np.int64)
    v4 = _v4_features(probabilities, np.zeros(4, dtype=np.uint8))
    active = EPISODE_NOTIFICATION_FEATURE_NAMES_V4.index("lead3_active")
    v4[:, active] = 0.0
    features = augment_causal_episode_features_v5(
        row_indices=rows,
        record_codes=records,
        v4_features=v4,
        convnext_probabilities=probabilities,
    )
    prior_count = EPISODE_MLP_FEATURE_NAMES_V5.index("prior_episode_count_log1p")
    np.testing.assert_allclose(
        features.features[:, prior_count], [0.0, np.log(2.0), 0.0, np.log(2.0)]
    )
    np.testing.assert_array_equal(features.features[:, active], 0.0)
    with pytest.raises(ValueError, match="contiguous"):
        augment_causal_episode_features_v5(
            row_indices=np.arange(3, dtype=np.int64),
            record_codes=np.asarray([1, 2, 1], dtype=np.int64),
            v4_features=_v4_features(
                np.asarray([0.2, 0.3, 0.4], dtype=np.float32),
                np.zeros(3, dtype=np.uint8),
            ),
            convnext_probabilities=np.asarray([0.2, 0.3, 0.4], dtype=np.float32),
        )


def test_episode_level_sample_plan_is_deterministic_bounded_and_pairwise():
    rows = np.arange(36, dtype=np.int64)
    episodes = np.repeat(np.arange(18, dtype=np.int64), 2)
    records = np.repeat(np.arange(6, dtype=np.int64), 6)
    patients = np.repeat(np.arange(6, dtype=np.int64), 6)
    labels = np.zeros(36, dtype=np.uint8)
    labels[np.asarray([0, 4, 8, 12, 16, 20, 24, 28, 32])] = 1
    probabilities = np.linspace(0.02, 0.98, 36, dtype=np.float32)
    montage = np.repeat(
        np.resize(np.asarray([0, 1, 2], dtype=np.uint8), 18), 2
    )
    config = EpisodeMLPSampleConfigV5(
        maximum_negative_episodes=6,
        maximum_negative_per_patient=2,
        maximum_negative_per_record=2,
        minimum_fill_fraction=0.5,
        seed=43,
    )
    kwargs = dict(
        row_indices=rows,
        labels=labels,
        patient_codes=patients,
        record_codes=records,
        episode_ids=episodes,
        convnext_probabilities=probabilities,
        montage_codes=montage,
        allowed_patient_codes=set(range(6)),
        config=config,
    )
    first = build_episode_mlp_sample_plan_v5(**kwargs)
    second = build_episode_mlp_sample_plan_v5(**kwargs)
    np.testing.assert_array_equal(first.selected_indices, second.selected_indices)
    np.testing.assert_array_equal(first.sample_weights, second.sample_weights)
    np.testing.assert_array_equal(first.pair_positive_indices, second.pair_positive_indices)
    np.testing.assert_array_equal(first.pair_negative_indices, second.pair_negative_indices)
    selected_labels = labels[first.selected_indices]
    assert first.audit["selected_negative_episodes"] <= 6
    assert first.audit["maximum_negative_per_patient_observed"] <= 2
    assert first.audit["maximum_negative_per_record_observed"] <= 2
    assert np.all(selected_labels[first.pair_positive_indices] == 1)
    assert np.all(selected_labels[first.pair_negative_indices] == 0)
    assert np.sum(first.sample_weights[selected_labels == 1]) == pytest.approx(
        np.sum(first.sample_weights[selected_labels == 0]), rel=1e-6
    )
    with pytest.raises(ValueError, match="allowed"):
        build_episode_mlp_sample_plan_v5(
            **{**kwargs, "allowed_patient_codes": {0, 1, 2, 3, 4}}
        )


def test_tiny_mlp_is_deterministic_small_and_improves_pair_margin():
    rng = np.random.default_rng(43)
    rows = 144
    montage = np.repeat(np.arange(3, dtype=np.uint8), rows // 3)
    features = rng.normal(
        size=(rows, len(EPISODE_MLP_FEATURE_NAMES_V5))
    ).astype(np.float32)
    for code in range(3):
        features[:, EPISODE_MLP_FEATURE_NAMES_V5.index(f"montage_{code}")] = (
            montage == code
        )
    labels = (
        features[:, 0] * features[:, 1] + 0.6 * features[:, -1] > 0.0
    ).astype(np.uint8)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    pairs = min(positive.size, negative.size)
    pair_positive = positive[:pairs]
    pair_negative = negative[:pairs]
    weights = np.where(labels == 1, 0.5 / positive.size, 0.5 / negative.size)
    weights = (weights / np.mean(weights)).astype(np.float32)
    first = fit_episode_mlp_ranker_v5(
        features,
        labels,
        montage,
        weights,
        pair_positive,
        pair_negative,
        hidden_units=12,
        maximum_iterations=48,
        seed=43,
    )
    second = fit_episode_mlp_ranker_v5(
        features,
        labels,
        montage,
        weights,
        pair_positive,
        pair_negative,
        hidden_units=12,
        maximum_iterations=48,
        seed=43,
    )
    expected_parameters = len(EPISODE_MLP_FEATURE_NAMES_V5) * 12 + 12 + 12 + 1
    assert first.parameter_count == expected_parameters
    assert first.parameter_count < 2_000
    np.testing.assert_array_equal(first.input_weights, second.input_weights)
    np.testing.assert_array_equal(first.output_weights, second.output_weights)
    first_probability = first.predict_proba(features, montage)
    second_probability = second.predict_proba(features, montage)
    np.testing.assert_array_equal(first_probability, second_probability)
    assert np.mean(first_probability[pair_positive]) > np.mean(
        first_probability[pair_negative]
    )
    assert first_probability.flags.writeable is False
