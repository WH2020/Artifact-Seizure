from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import pytest

from Seizure_Detection.optimized_pipeline.convnext1d_false_alarm_phenotype_v1 import (
    ALARM_CONTEXT_FEATURE_NAMES_V1,
    ALARM_WAVEFORM_FEATURE_NAMES_V1,
    AlarmWaveformFeatureConfigV1,
    extract_causal_alarm_context_features_v1,
    extract_causal_alarm_waveform_features_v1,
    patient_grouped_crossfit_logistic_v1,
    scan_alarm_quality_gates_v1,
)
from Seizure_Detection.optimized_pipeline.postprocessing import Interval


@dataclass
class _Store:
    records: list[dict[str, object]]
    record_codes: np.ndarray
    starts: np.ndarray


class _Source:
    def __init__(
        self,
        signals: dict[int, np.ndarray],
        masks: dict[int, np.ndarray] | None = None,
    ) -> None:
        self.signals = signals
        self.masks = masks or {
            code: np.ones(8, dtype=np.float32) for code in signals
        }
        self.calls: list[tuple[int, int, int]] = []

    def read_slice(self, record, start: int, stop: int):
        code = int(record["record_code"])
        self.calls.append((code, int(start), int(stop)))
        return (
            self.signals[code][:, start:stop].copy(),
            self.masks[code].copy(),
            f"{code:064x}",
        )


def _store(record_windows: tuple[int, ...]) -> _Store:
    records: list[dict[str, object]] = []
    codes: list[np.ndarray] = []
    starts: list[np.ndarray] = []
    cursor = 0
    for code, windows in enumerate(record_windows):
        records.append(
            {
                "record_code": code,
                "record_id": f"record-{code}",
                "patient_id": f"patient-{code}",
                "patient_code": code,
                "row_start": cursor,
                "row_stop": cursor + windows,
                "windows": windows,
                "duration_seconds": float(windows),
            }
        )
        codes.append(np.full(windows, code, dtype=np.int64))
        starts.append(np.arange(windows, dtype=np.float64))
        cursor += windows
    return _Store(records, np.concatenate(codes), np.concatenate(starts))


def _signal(samples: int, offset: float = 0.0) -> np.ndarray:
    time = np.arange(samples, dtype=np.float32) / 50.0
    return np.stack(
        [
            np.sin(2.0 * np.pi * (lead + 1) * time / 8.0) + offset
            for lead in range(8)
        ]
    ).astype(np.float32)


def test_context_features_are_prefix_only_under_future_score_perturbation():
    store = _store((100,))
    rows = np.arange(100, dtype=np.int64)
    scores = np.linspace(0.1, 0.9, 100, dtype=np.float32)
    alarm_rows = np.asarray([20, 50], dtype=np.int64)
    first = extract_causal_alarm_context_features_v1(
        store=store,
        row_indices=rows,
        probabilities=scores,
        alarm_rows=alarm_rows,
        seizure_threshold=0.575,
    )
    perturbed = scores.copy()
    perturbed[51:] = 1.0 - perturbed[51:]
    second = extract_causal_alarm_context_features_v1(
        store=store,
        row_indices=rows,
        probabilities=perturbed,
        alarm_rows=alarm_rows,
        seizure_threshold=0.575,
    )
    np.testing.assert_array_equal(first.features, second.features)
    assert first.audit["future_rows_read"] == 0
    assert not first.features.flags.writeable


def test_context_history_resets_at_record_boundary():
    store = _store((70, 70))
    rows = np.arange(140, dtype=np.int64)
    scores = np.full(140, 0.8, dtype=np.float32)
    alarm_rows = np.asarray([69, 70], dtype=np.int64)
    batch = extract_causal_alarm_context_features_v1(
        store=store,
        row_indices=rows,
        probabilities=scores,
        alarm_rows=alarm_rows,
        seizure_threshold=0.575,
    )
    consecutive = ALARM_CONTEXT_FEATURE_NAMES_V1.index(
        "consecutive_above_threshold_seconds"
    )
    prior = ALARM_CONTEXT_FEATURE_NAMES_V1.index("prior_alarm_count_log1p")
    assert batch.features[0, consecutive] == pytest.approx(60.0)
    assert batch.features[1, consecutive] == pytest.approx(1.0)
    assert batch.features[1, prior] == pytest.approx(0.0)
    assert batch.audit["record_history_resets"] == 2


def test_waveform_features_are_strictly_causal_and_bounded_to_60_seconds():
    store = _store((100,))
    signal = _signal(5_000)
    source = _Source({0: signal})
    alarm_rows = np.asarray([69], dtype=np.int64)
    first = extract_causal_alarm_waveform_features_v1(
        store=store,
        alarm_rows=alarm_rows,
        montage_codes_by_record={0: 1},
        source=source,
    )
    changed = signal.copy()
    changed[:, 3_500:] += 10_000.0
    second_source = _Source({0: changed})
    second = extract_causal_alarm_waveform_features_v1(
        store=store,
        alarm_rows=alarm_rows,
        montage_codes_by_record={0: 1},
        source=second_source,
    )
    np.testing.assert_array_equal(first.features, second.features)
    assert source.calls == [(0, 500, 3_500)]
    assert first.audit["future_samples_read"] == 0
    assert first.audit["maximum_slice_samples"] == 3_000
    assert first.features.shape == (1, len(ALARM_WAVEFORM_FEATURE_NAMES_V1))


def test_waveform_features_left_pad_by_history_fraction_and_mask_missing_leads():
    store = _store((10,))
    mask = np.asarray([1, 0, 1, 1, 1, 1, 1, 1], dtype=np.float32)
    source = _Source({0: _signal(500)}, {0: mask})
    batch = extract_causal_alarm_waveform_features_v1(
        store=store,
        alarm_rows=np.asarray([0], dtype=np.int64),
        montage_codes_by_record={0: 2},
        source=source,
    )
    history = ALARM_WAVEFORM_FEATURE_NAMES_V1.index("history_fraction_60s")
    inactive = ALARM_WAVEFORM_FEATURE_NAMES_V1.index("lead1_active")
    inactive_rms = ALARM_WAVEFORM_FEATURE_NAMES_V1.index("lead1_log_rms_2s")
    assert batch.features[0, history] == pytest.approx(1.0 / 60.0)
    assert batch.features[0, inactive] == 0.0
    assert batch.features[0, inactive_rms] == 0.0
    assert np.isfinite(batch.features).all()
    np.testing.assert_array_equal(batch.lead_masks[0], mask.astype(np.uint8))
    assert source.calls == [(0, 0, 50)]


def test_waveform_features_are_deterministic_readonly_and_reject_cross_record_order():
    store = _store((10, 10))
    source = _Source({0: _signal(500), 1: _signal(500, 0.25)})
    alarm_rows = np.asarray([2, 13], dtype=np.int64)
    first = extract_causal_alarm_waveform_features_v1(
        store=store,
        alarm_rows=alarm_rows,
        montage_codes_by_record={0: 0, 1: 1},
        source=source,
    )
    second = extract_causal_alarm_waveform_features_v1(
        store=store,
        alarm_rows=alarm_rows,
        montage_codes_by_record={0: 0, 1: 1},
        source=_Source({0: _signal(500), 1: _signal(500, 0.25)}),
    )
    np.testing.assert_array_equal(first.features, second.features)
    assert not first.features.flags.writeable
    assert not first.lead_masks.flags.writeable
    with pytest.raises(ValueError, match="strictly increasing"):
        extract_causal_alarm_waveform_features_v1(
            store=store,
            alarm_rows=alarm_rows[::-1],
            montage_codes_by_record={0: 0, 1: 1},
            source=source,
        )


def test_patient_grouped_crossfit_is_isolated_deterministic_and_predictive():
    patients = np.repeat(np.arange(10, dtype=np.int64), 4)
    labels = np.tile(np.asarray([0, 0, 1, 1], dtype=np.uint8), 10)
    base = np.tile(np.asarray([-2.0, -1.0, 1.0, 2.0]), 10)
    features = np.column_stack((base, base * 0.5, np.ones_like(base))).astype(
        np.float32
    )
    first = patient_grouped_crossfit_logistic_v1(
        features=features,
        labels=labels,
        patient_codes=patients,
        folds=5,
    )
    second = patient_grouped_crossfit_logistic_v1(
        features=features,
        labels=labels,
        patient_codes=patients,
        folds=5,
    )
    np.testing.assert_array_equal(first.probabilities, second.probabilities)
    np.testing.assert_array_equal(first.fold_tags, second.fold_tags)
    assert first.audit["patient_overlap_pairs"] == 0
    assert first.audit["pooled_roc_auc"] > 0.99
    for patient in np.unique(patients):
        assert np.unique(first.fold_tags[patients == patient]).size == 1


def test_patient_grouped_crossfit_rejects_a_patient_split_across_supplied_order():
    features = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    labels = np.asarray([0, 1, 0, 1], dtype=np.uint8)
    patients = np.asarray([0, 0, 1, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="at least four patients"):
        patient_grouped_crossfit_logistic_v1(
            features=features,
            labels=labels,
            patient_codes=patients,
            folds=2,
        )


def test_quality_gate_scan_freezes_threshold_and_recomputes_one_to_one_events():
    alarms = (
        Interval("0", 10.0, 11.0),
        Interval("0", 20.0, 21.0),
        Interval("0", 50.0, 51.0),
        Interval("0", 80.0, 81.0),
    )
    truth = (
        Interval("0", 10.0, 25.0),
        Interval("0", 80.0, 100.0),
    )
    scores = np.asarray([0.95, 0.70, 0.05, 0.90], dtype=np.float32)
    result = scan_alarm_quality_gates_v1(
        alarms=alarms,
        quality_probabilities=scores,
        true_events=truth,
        record_durations_seconds={"0": 120.0},
        early_tolerance_seconds=0.0,
        minimum_event_sensitivity=1.0,
        minimum_gt_10_event_sensitivity=1.0,
        maximum_thresholds=32,
    )
    assert result["baseline"]["false_alarms"] == 1
    assert result["selected"]["false_alarms"] == 0
    assert result["selected"]["event_sensitivity"] == 1.0
    assert result["selected"]["gt_10_event_sensitivity"] == 1.0
    assert result["selected"]["threshold_frozen_after_oof_scoring"] is True


def test_quality_gate_scan_rejects_nonfinite_scores():
    with pytest.raises(ValueError, match="quality probabilities"):
        scan_alarm_quality_gates_v1(
            alarms=(Interval("0", 1.0, 2.0),),
            quality_probabilities=np.asarray([np.nan]),
            true_events=(),
            record_durations_seconds={"0": 10.0},
        )


def test_quality_gate_scan_serializes_no_detection_latency_as_null():
    result = scan_alarm_quality_gates_v1(
        alarms=(
            Interval("0", 10.0, 11.0),
            Interval("0", 50.0, 51.0),
        ),
        quality_probabilities=np.asarray([0.1, 0.9], dtype=np.float32),
        true_events=(Interval("0", 10.0, 20.0),),
        record_durations_seconds={"0": 100.0},
        early_tolerance_seconds=0.0,
    )
    assert any(
        row["median_detection_latency_seconds"] is None for row in result["grid"]
    )
    json.dumps(result, allow_nan=False)
