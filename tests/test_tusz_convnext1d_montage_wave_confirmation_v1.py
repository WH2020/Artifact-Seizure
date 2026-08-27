from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_confirmation_v1 import (
    MONTAGE_WAVE_FEATURE_NAMES_V1,
    CausalMontageWaveFeatureConfigV1,
    WaveCandidateSampleConfigV1,
    build_confirmation_scores_v1,
    build_wave_candidate_sample_plan_v1,
    extract_causal_montage_wave_features_v1,
    fit_montage_wave_linear_confirmer_v1,
)


@dataclass
class _Store:
    starts: np.ndarray
    record_codes: np.ndarray
    patient_codes: np.ndarray
    labels: np.ndarray
    records: list[dict[str, object]]


class _Source:
    def __init__(self, signals: dict[int, np.ndarray], masks: dict[int, np.ndarray]):
        self.signals = signals
        self.masks = masks
        self.calls: list[tuple[int, int, int]] = []

    def read_slice(self, record, start: int, stop: int):
        code = int(record["record_code"])
        self.calls.append((code, int(start), int(stop)))
        return (
            np.array(self.signals[code][:, start:stop], dtype=np.float32, copy=True),
            np.array(self.masks[code], dtype=np.float32, copy=True),
            f"{code + 1:064x}",
        )


def _fixture() -> tuple[_Store, _Source]:
    samples = 250
    time = np.arange(samples, dtype=np.float32) / 50.0
    first = np.vstack(
        [np.sin(2.0 * np.pi * (index + 1) * time) for index in range(8)]
    ).astype(np.float32)
    second = first.copy()
    store = _Store(
        starts=np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        record_codes=np.asarray([0, 0, 1, 1], dtype=np.int32),
        patient_codes=np.asarray([10, 10, 20, 20], dtype=np.int32),
        labels=np.asarray([0, 1, 0, 1], dtype=np.int8),
        records=[
            {
                "record_code": 0,
                "record_id": "r0",
                "patient_id": "p0",
                "windows": 5,
            },
            {
                "record_code": 1,
                "record_id": "r1",
                "patient_id": "p1",
                "windows": 5,
            },
        ],
    )
    source = _Source(
        {0: first, 1: second},
        {0: np.ones(8, dtype=np.float32), 1: np.ones(8, dtype=np.float32)},
    )
    return store, source


def test_wave_features_have_frozen_shape_dtype_montage_and_bounded_reads():
    store, source = _fixture()
    batch = extract_causal_montage_wave_features_v1(
        store=store,
        row_indices=np.asarray([0, 1, 2, 3], dtype=np.int64),
        convnext_probabilities=np.asarray([0.2, 0.8, 0.3, 0.7], dtype=np.float32),
        montage_codes_by_record={0: 0, 1: 2},
        source=source,
    )
    assert batch.features.shape == (4, len(MONTAGE_WAVE_FEATURE_NAMES_V1))
    assert batch.features.dtype == np.float32
    assert np.isfinite(batch.features).all()
    assert batch.features.flags.writeable is False
    for row, montage in enumerate((0, 0, 2, 2)):
        one_hot = batch.features[
            row,
            [MONTAGE_WAVE_FEATURE_NAMES_V1.index(f"montage_{index}") for index in range(3)],
        ]
        np.testing.assert_array_equal(one_hot, np.eye(3, dtype=np.float32)[montage])
    assert max(stop - start for _, start, stop in source.calls) <= 30 * 50
    assert batch.audit["future_samples_read"] == 0


def test_future_perturbation_does_not_change_an_earlier_endpoint():
    store, source = _fixture()
    baseline = extract_causal_montage_wave_features_v1(
        store=store,
        row_indices=np.asarray([0, 1], dtype=np.int64),
        convnext_probabilities=np.asarray([0.4, 0.4], dtype=np.float32),
        montage_codes_by_record={0: 1, 1: 1},
        source=source,
    )
    modified_store, modified_source = _fixture()
    modified_source.signals[0][:, 50:100] *= 25.0
    changed = extract_causal_montage_wave_features_v1(
        store=modified_store,
        row_indices=np.asarray([0, 1], dtype=np.int64),
        convnext_probabilities=np.asarray([0.4, 0.4], dtype=np.float32),
        montage_codes_by_record={0: 1, 1: 1},
        source=modified_source,
    )
    np.testing.assert_array_equal(baseline.features[0], changed.features[0])
    assert not np.array_equal(baseline.features[1], changed.features[1])
    assert all(stop <= (row + 1) * 50 for row, (_, _start, stop) in enumerate(modified_source.calls))


def test_dense_long_candidate_run_has_a_bounded_working_span():
    windows = 180
    samples = windows * 50
    time = np.arange(samples, dtype=np.float32) / 50.0
    signal = np.vstack(
        [np.sin(2.0 * np.pi * (index + 1) * time) for index in range(8)]
    ).astype(np.float32)
    store = _Store(
        starts=np.arange(windows, dtype=np.float32),
        record_codes=np.zeros(windows, dtype=np.int32),
        patient_codes=np.zeros(windows, dtype=np.int32),
        labels=np.zeros(windows, dtype=np.int8),
        records=[
            {
                "record_code": 0,
                "record_id": "dense",
                "patient_id": "patient",
                "windows": windows,
            }
        ],
    )
    source = _Source(
        {0: signal},
        {0: np.ones(8, dtype=np.float32)},
    )
    batch = extract_causal_montage_wave_features_v1(
        store=store,
        row_indices=np.arange(windows, dtype=np.int64),
        convnext_probabilities=np.full(windows, 0.5, dtype=np.float32),
        montage_codes_by_record={0: 0},
        source=source,
    )
    assert batch.audit["max_working_span_samples"] <= 2 * 30 * 50
    assert batch.audit["max_slice_samples"] <= 30 * 50
    assert batch.audit["future_samples_read"] == 0


def test_record_history_resets_and_missing_lead_is_masked():
    store, source = _fixture()
    source.masks[0][-1] = 0.0
    source.signals[0][-1] = np.nan
    batch = extract_causal_montage_wave_features_v1(
        store=store,
        row_indices=np.asarray([0, 2], dtype=np.int64),
        convnext_probabilities=np.asarray([0.5, 0.5], dtype=np.float32),
        montage_codes_by_record={0: 0, 1: 0},
        source=source,
    )
    active_index = MONTAGE_WAVE_FEATURE_NAMES_V1.index("lead7_active")
    assert batch.features[0, active_index] == 0.0
    assert batch.features[1, active_index] == 1.0
    for name in MONTAGE_WAVE_FEATURE_NAMES_V1:
        if name.startswith("lead7_") and name != "lead7_active":
            assert batch.features[0, MONTAGE_WAVE_FEATURE_NAMES_V1.index(name)] == 0.0


def _sample_fixture(rows: int = 2_000):
    patients = np.repeat(np.arange(20, dtype=np.int32), rows // 20)
    records = patients.copy()
    labels = np.zeros(rows, dtype=np.int8)
    labels[::31] = 1
    probabilities = np.linspace(0.01, 0.99, rows, dtype=np.float32)
    montage = (records % 3).astype(np.uint8)
    return {
        "row_indices": np.arange(rows, dtype=np.int64),
        "labels": labels,
        "patient_codes": patients,
        "record_codes": records,
        "convnext_probabilities": probabilities,
        "montage_codes": montage,
        "allowed_patient_codes": set(range(20)),
    }


def test_wave_candidate_sampling_is_deterministic_capped_and_montage_stratified():
    values = _sample_fixture()
    config = WaveCandidateSampleConfigV1(
        maximum_negative_rows=500,
        hard_fraction=0.6,
        minimum_tcp_le_fraction=0.2,
        maximum_negative_per_patient=40,
        maximum_negative_per_record=40,
        minimum_fill_fraction=0.9,
        seed=43,
    )
    first = build_wave_candidate_sample_plan_v1(**values, config=config)
    second = build_wave_candidate_sample_plan_v1(**values, config=config)
    np.testing.assert_array_equal(first.selected_indices, second.selected_indices)
    np.testing.assert_array_equal(first.sample_weights, second.sample_weights)
    selected_labels = values["labels"][first.selected_indices]
    negative = first.selected_indices[selected_labels == 0]
    assert negative.size >= 450
    assert np.bincount(values["patient_codes"][negative]).max() <= 40
    assert np.bincount(values["record_codes"][negative]).max() <= 40
    assert np.mean(values["montage_codes"][negative] == 1) >= 0.2
    assert np.all(first.sample_weights > 0.0)


def test_montage_wave_linear_confirmer_is_deterministic_and_separable():
    rng = np.random.default_rng(43)
    dimension = len(MONTAGE_WAVE_FEATURE_NAMES_V1)
    negative = rng.normal(-0.8, 0.25, size=(300, dimension)).astype(np.float32)
    positive = rng.normal(0.8, 0.25, size=(300, dimension)).astype(np.float32)
    features = np.vstack((negative, positive))
    labels = np.r_[np.zeros(300, dtype=np.int8), np.ones(300, dtype=np.int8)]
    montage = np.tile(np.asarray([0, 1, 2], dtype=np.uint8), 200)
    weights = np.ones(labels.size, dtype=np.float32)
    first = fit_montage_wave_linear_confirmer_v1(
        features, labels, montage, weights
    )
    second = fit_montage_wave_linear_confirmer_v1(
        features, labels, montage, weights
    )
    assert first == second
    probability = first.predict_proba(features, montage)
    assert probability.dtype == np.float32
    assert np.mean(probability[labels == 1]) > 0.9
    assert np.mean(probability[labels == 0]) < 0.1


def test_confirmation_scores_never_create_a_non_candidate_alarm():
    probability = np.asarray([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
    candidate = np.asarray([0, 1, 0, 1], dtype=np.uint8)
    scores = build_confirmation_scores_v1(probability, candidate)
    np.testing.assert_array_equal(
        scores, np.asarray([0.0, 0.8, 0.0, 0.6], dtype=np.float32)
    )
    assert not np.any((scores >= 0.65) & (candidate == 0))


def test_feature_contract_rejects_noncontiguous_record_reentry():
    store, source = _fixture()
    store.record_codes = np.asarray([0, 1, 0, 1], dtype=np.int32)
    with pytest.raises(ValueError, match="contiguous"):
        extract_causal_montage_wave_features_v1(
            store=store,
            row_indices=np.asarray([0, 1, 2], dtype=np.int64),
            convnext_probabilities=np.asarray([0.4, 0.4, 0.4], dtype=np.float32),
            montage_codes_by_record={0: 0, 1: 1},
            source=source,
        )
