from __future__ import annotations

import numpy as np
import pytest

from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_confirmation_v1 import (
    MONTAGE_WAVE_FEATURE_NAMES_V1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_notification_v4 import (
    EPISODE_NOTIFICATION_FEATURE_NAMES_V4,
    EpisodeNotificationGateV4,
    EpisodeNotificationSampleConfigV4,
    build_causal_episode_features_v4,
    build_episode_notification_sample_plan_v4,
    build_notification_relevance_labels_v4,
    build_refractory_notification_intervals_v4,
    causal_single_notification_pulses_v4,
    fit_episode_notification_ranker_v4,
    select_source_notification_threshold_v4,
)


def _base_features(probabilities: np.ndarray, montage: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    montage = np.asarray(montage, dtype=np.int64)
    values = np.zeros(
        (probabilities.size, len(MONTAGE_WAVE_FEATURE_NAMES_V1)), dtype=np.float32
    )
    for code in range(3):
        values[:, MONTAGE_WAVE_FEATURE_NAMES_V1.index(f"montage_{code}")] = (
            montage == code
        )
    clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    values[:, -1] = np.log(clipped) - np.log1p(-clipped)
    return values


def test_episode_features_have_frozen_shape_and_reset_on_gaps_and_records():
    probabilities = np.asarray([0.2, 0.4, 0.8, 0.6, 0.3], dtype=np.float32)
    batch = build_causal_episode_features_v4(
        row_indices=np.asarray([10, 11, 13, 14, 20], dtype=np.int64),
        record_codes=np.asarray([1, 1, 1, 1, 2], dtype=np.int64),
        base_features=_base_features(probabilities, np.zeros(5, dtype=np.uint8)),
        convnext_probabilities=probabilities,
    )
    assert batch.features.shape == (5, len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4))
    np.testing.assert_array_equal(batch.episode_ids, [0, 0, 1, 1, 2])
    np.testing.assert_array_equal(batch.episode_start_mask, [1, 0, 1, 0, 1])
    state = batch.features[:, len(MONTAGE_WAVE_FEATURE_NAMES_V1) :]
    np.testing.assert_allclose(state[:, 0], [0.0, np.log(2.0), 0.0, np.log(2.0), 0.0])
    np.testing.assert_allclose(state[:, 1], [0.2, 0.2, 0.8, 0.8, 0.3], atol=1e-6)
    np.testing.assert_allclose(state[:, 2], [0.2, 0.3, 0.8, 0.7, 0.3], atol=1e-6)
    np.testing.assert_allclose(state[:, 3], [0.2, 0.4, 0.8, 0.8, 0.3], atol=1e-6)
    assert batch.audit["future_candidate_rows_read"] == 0
    assert batch.audit["episodes"] == 3
    assert batch.features.flags.writeable is False


def test_future_perturbation_cannot_change_past_episode_features():
    probabilities = np.asarray([0.2, 0.4, 0.6, 0.8], dtype=np.float32)
    rows = np.arange(4, dtype=np.int64)
    records = np.zeros(4, dtype=np.int64)
    baseline = build_causal_episode_features_v4(
        row_indices=rows,
        record_codes=records,
        base_features=_base_features(probabilities, records),
        convnext_probabilities=probabilities,
    )
    changed_probability = probabilities.copy()
    changed_probability[-1] = 0.99
    changed_base = _base_features(changed_probability, records)
    changed_base[-1, 0] = 123.0
    changed = build_causal_episode_features_v4(
        row_indices=rows,
        record_codes=records,
        base_features=changed_base,
        convnext_probabilities=changed_probability,
    )
    np.testing.assert_array_equal(baseline.features[:3], changed.features[:3])


def test_episode_features_preserve_missing_lead_mask_and_reject_record_reentry():
    probability = np.asarray([0.4, 0.5], dtype=np.float32)
    base = _base_features(probability, np.zeros(2, dtype=np.uint8))
    active_index = MONTAGE_WAVE_FEATURE_NAMES_V1.index("lead3_active")
    base[:, active_index] = 0.0
    batch = build_causal_episode_features_v4(
        row_indices=np.asarray([0, 1], dtype=np.int64),
        record_codes=np.asarray([7, 7], dtype=np.int64),
        base_features=base,
        convnext_probabilities=probability,
    )
    np.testing.assert_array_equal(batch.features[:, active_index], 0.0)
    with pytest.raises(ValueError, match="contiguous"):
        build_causal_episode_features_v4(
            row_indices=np.asarray([0, 1, 2], dtype=np.int64),
            record_codes=np.asarray([7, 8, 7], dtype=np.int64),
            base_features=_base_features(
                np.asarray([0.2, 0.3, 0.4], dtype=np.float32),
                np.zeros(3, dtype=np.uint8),
            ),
            convnext_probabilities=np.asarray([0.2, 0.3, 0.4], dtype=np.float32),
        )


def test_notification_relevance_labels_use_only_frozen_early_tolerance():
    labels = build_notification_relevance_labels_v4(
        candidate_starts_seconds=np.asarray([0.0, 25.0, 30.0, 49.0, 50.0, 4.0]),
        record_codes=np.asarray([1, 1, 1, 1, 1, 2], dtype=np.int64),
        event_record_codes=np.asarray([1], dtype=np.int64),
        event_starts_seconds=np.asarray([40.0]),
        event_ends_seconds=np.asarray([50.0]),
        early_tolerance_seconds=10.0,
    )
    np.testing.assert_array_equal(labels.labels, [0, 0, 1, 1, 0, 0])
    assert labels.audit["event_truth_used_for_training_labels_only"] is True
    assert labels.audit["future_signal_samples_read"] == 0


def test_episode_sample_plan_is_deterministic_capped_and_patient_isolated():
    rows = np.arange(30, dtype=np.int64)
    episodes = np.repeat(np.arange(10, dtype=np.int64), 3)
    records = np.repeat(np.arange(5, dtype=np.int64), 6)
    patients = np.repeat(np.arange(5, dtype=np.int64), 6)
    labels = np.zeros(30, dtype=np.uint8)
    labels[[1, 7, 13, 19, 25]] = 1
    probabilities = np.linspace(0.05, 0.95, 30, dtype=np.float32)
    montage = np.repeat(
        np.resize(np.asarray([0, 1, 2], dtype=np.uint8), 10), 3
    )
    config = EpisodeNotificationSampleConfigV4(
        maximum_negative_rows=12,
        maximum_negative_per_patient=4,
        maximum_negative_per_record=4,
        minimum_tcp_le_fraction=0.15,
        minimum_fill_fraction=0.75,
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
        allowed_patient_codes=set(range(5)),
        config=config,
    )
    first = build_episode_notification_sample_plan_v4(**kwargs)
    second = build_episode_notification_sample_plan_v4(**kwargs)
    np.testing.assert_array_equal(first.selected_indices, second.selected_indices)
    np.testing.assert_array_equal(first.sample_weights, second.sample_weights)
    assert first.audit["selected_negative_rows"] <= 12
    assert first.audit["maximum_negative_per_patient_observed"] <= 4
    assert first.audit["maximum_negative_per_record_observed"] <= 4
    with pytest.raises(ValueError, match="allowed"):
        build_episode_notification_sample_plan_v4(
            **{**kwargs, "allowed_patient_codes": {0, 1, 2, 3}}
        )


def test_linear_episode_ranker_is_small_and_deterministic():
    rng = np.random.default_rng(43)
    montage = np.repeat(np.arange(3, dtype=np.uint8), 32)
    features = rng.normal(
        size=(96, len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4))
    ).astype(np.float32)
    for code in range(3):
        features[:, EPISODE_NOTIFICATION_FEATURE_NAMES_V4.index(f"montage_{code}")] = (
            montage == code
        )
    labels = (features[:, 0] + 0.25 * features[:, -1] > 0.0).astype(np.uint8)
    weights = np.ones(96, dtype=np.float32)
    first = fit_episode_notification_ranker_v4(features, labels, montage, weights)
    second = fit_episode_notification_ranker_v4(features, labels, montage, weights)
    assert first.parameter_count == len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4) + 1
    np.testing.assert_allclose(first.weights, second.weights, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        first.predict_proba(features, montage),
        second.predict_proba(features, montage),
        rtol=0.0,
        atol=0.0,
    )


def test_single_notification_emits_first_crossing_only_without_backfill():
    rows = np.asarray([0, 1, 3, 4, 5, 6], dtype=np.int64)
    records = np.zeros(6, dtype=np.int64)
    scores = np.asarray([0.2, 0.8, 0.7, 0.9, 0.95, 0.1], dtype=np.float32)
    pulses = causal_single_notification_pulses_v4(
        scores=scores,
        row_indices=rows,
        record_codes=records,
        threshold=0.75,
    )
    np.testing.assert_array_equal(pulses, [0, 1, 0, 1, 0, 0])
    changed = scores.copy()
    changed[-1] = 1.0
    changed_pulses = causal_single_notification_pulses_v4(
        scores=changed,
        row_indices=rows,
        record_codes=records,
        threshold=0.75,
    )
    np.testing.assert_array_equal(pulses[:5], changed_pulses[:5])
    assert pulses.flags.writeable is False


def test_sparse_notification_refractory_matches_frozen_one_second_semantics():
    intervals = build_refractory_notification_intervals_v4(
        notification_pulses=np.ones(5, dtype=np.uint8),
        record_codes=np.zeros(5, dtype=np.int64),
        starts_seconds=np.asarray([0.0, 2.0, 31.0, 33.0, 70.0]),
        record_durations_seconds={"0": 100.0},
        refractory_seconds=30.0,
        window_seconds=1.0,
    )
    assert [(item.start_seconds, item.end_seconds) for item in intervals] == [
        (1.0, 2.0),
        (32.0, 33.0),
        (71.0, 72.0),
    ]


def test_sparse_notification_at_record_end_cannot_manufacture_alarm_duration():
    intervals = build_refractory_notification_intervals_v4(
        notification_pulses=np.asarray([0, 1], dtype=np.uint8),
        record_codes=np.zeros(2, dtype=np.int64),
        starts_seconds=np.asarray([8.0, 9.0]),
        record_durations_seconds={"0": 10.0},
    )
    assert intervals == ()


def test_source_threshold_selection_is_frozen_and_requires_every_gate():
    rows = [
        {
            "threshold": 0.2,
            "event_sensitivity": 0.72,
            "false_alarms_per_hour": 34.0,
            "duty_cycle": 0.03,
            "tcp_le_negative_fpr": 0.05,
        },
        {
            "threshold": 0.3,
            "event_sensitivity": 0.69,
            "false_alarms_per_hour": 20.0,
            "duty_cycle": 0.02,
            "tcp_le_negative_fpr": 0.03,
        },
    ]
    selection = select_source_notification_threshold_v4(
        rows,
        baseline_event_sensitivity=0.72,
        baseline_false_alarms_per_hour=43.0,
        baseline_tcp_le_negative_fpr=0.10,
        gate=EpisodeNotificationGateV4(),
    )
    assert selection["threshold"] == pytest.approx(0.2)
    assert selection["source_gate_passed"] is True
    assert selection["threshold_frozen_from_source_nested_oof"] is True
    assert selection["target_metrics_used_for_selection"] is False


def test_controlled_reject_fallback_minimizes_fa_after_preserving_sensitivity():
    rows = [
        {
            "threshold": 0.1,
            "event_sensitivity": 0.72,
            "false_alarms_per_hour": 42.0,
            "duty_cycle": 0.02,
            "tcp_le_negative_fpr": 0.05,
        },
        {
            "threshold": 0.2,
            "event_sensitivity": 0.703,
            "false_alarms_per_hour": 35.5,
            "duty_cycle": 0.01,
            "tcp_le_negative_fpr": 0.04,
        },
        {
            "threshold": 0.3,
            "event_sensitivity": 0.698,
            "false_alarms_per_hour": 34.0,
            "duty_cycle": 0.01,
            "tcp_le_negative_fpr": 0.03,
        },
    ]
    selection = select_source_notification_threshold_v4(
        rows,
        baseline_event_sensitivity=0.72,
        baseline_false_alarms_per_hour=43.0,
        baseline_tcp_le_negative_fpr=0.10,
    )
    assert selection["source_gate_passed"] is False
    assert selection["threshold"] == pytest.approx(0.2)
    assert selection["metrics"]["false_alarms_per_hour"] == pytest.approx(35.5)
