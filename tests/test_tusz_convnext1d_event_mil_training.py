from __future__ import annotations

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
)
from Seizure_Detection.optimized_pipeline.convnext1d_event_mil_training import (
    EventMILSamplingConfig,
    build_event_mil_bag_plan,
    event_mil_loss,
    train_event_mil_model,
)


def _timeline() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(
        [
            0,
            1,
            1,
            0,
            1,
            1,
            1,
            0,  # patient 0, record 0: two events
            0,
            0,
            0,
            0,  # patient 0, record 1: event-free
            1,
            1,
            0,
            0,  # patient 1, record 2: held
            0,
            0,
            0,
            0,  # patient 2, record 3: event-free
        ],
        dtype=np.int8,
    )
    patients = np.asarray([0] * 12 + [1] * 4 + [2] * 4, dtype=np.int64)
    records = np.asarray([0] * 8 + [1] * 4 + [2] * 4 + [3] * 4, dtype=np.int64)
    return labels, patients, records


def _config() -> EventMILSamplingConfig:
    return EventMILSamplingConfig(
        seed=43,
        positive_anchors_per_run=2,
        event_free_negative_records_per_patient=1,
        event_negative_records_per_patient=1,
        negative_anchors_per_record=2,
        short_event_weight=2.0,
        medium_event_weight=1.5,
    )


def test_bag_plan_is_deterministic_patient_isolated_and_record_bounded() -> None:
    labels, patients, records = _timeline()

    first = build_event_mil_bag_plan(
        labels,
        patients,
        records,
        train_patient_codes={0, 2},
        held_patient_codes={1},
        config=_config(),
    )
    second = build_event_mil_bag_plan(
        labels,
        patients,
        records,
        train_patient_codes={0, 2},
        held_patient_codes={1},
        config=_config(),
    )

    np.testing.assert_array_equal(first.row_indices, second.row_indices)
    np.testing.assert_array_equal(first.bag_offsets, second.bag_offsets)
    np.testing.assert_array_equal(first.bag_labels, second.bag_labels)
    assert first.positive_bags == 2
    assert first.negative_bags == 3
    assert first.row_indices.flags.writeable is False
    for bag in range(first.bag_labels.size):
        start, stop = first.bag_offsets[bag : bag + 2]
        rows = first.row_indices[start:stop]
        assert np.unique(patients[rows]).size == 1
        assert np.unique(records[rows]).size == 1
        assert int(patients[rows[0]]) != 1
        assert np.all(labels[rows] == first.bag_labels[bag])


def test_every_positive_run_receives_one_bag() -> None:
    labels, patients, records = _timeline()
    plan = build_event_mil_bag_plan(
        labels,
        patients,
        records,
        train_patient_codes={0, 2},
        held_patient_codes={1},
        config=_config(),
    )

    positive_bags = []
    for bag in np.flatnonzero(plan.bag_labels == 1):
        start, stop = plan.bag_offsets[bag : bag + 2]
        positive_bags.append(plan.row_indices[start:stop].tolist())

    assert positive_bags == [[1, 2], [4, 6]]


def test_sampling_rejects_patient_overlap_and_noncontiguous_record_reentry() -> None:
    labels, patients, records = _timeline()
    with pytest.raises(ValueError, match="overlap"):
        build_event_mil_bag_plan(
            labels,
            patients,
            records,
            train_patient_codes={0, 1},
            held_patient_codes={1},
            config=_config(),
        )

    broken_records = records.copy()
    broken_records[-1] = 0
    with pytest.raises(ValueError, match="contiguous"):
        build_event_mil_bag_plan(
            labels,
            patients,
            broken_records,
            train_patient_codes={0, 2},
            held_patient_codes={1},
            config=_config(),
        )


def test_event_mil_loss_rewards_one_positive_anchor_and_suppresses_negative_max() -> None:
    offsets = torch.tensor([0, 3, 6], dtype=torch.int64)
    bag_labels = torch.tensor([1.0, 0.0])
    weights = torch.ones(2)
    row_labels = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    weak = torch.tensor(
        [-1.0, -1.0, -1.0, -2.0, 2.0, -2.0], requires_grad=True
    )
    improved = torch.tensor(
        [-1.0, 4.0, -1.0, -2.0, -2.0, -2.0], requires_grad=True
    )

    weak_loss, weak_audit = event_mil_loss(
        weak,
        offsets,
        bag_labels,
        weights,
        row_labels,
        positive_pool_temperature=0.25,
        row_bce_weight=0.1,
    )
    improved_loss, improved_audit = event_mil_loss(
        improved,
        offsets,
        bag_labels,
        weights,
        row_labels,
        positive_pool_temperature=0.25,
        row_bce_weight=0.1,
    )

    assert improved_loss < weak_loss
    assert set(weak_audit) == {"bag_loss", "row_bce", "total_loss"}
    assert set(improved_audit) == set(weak_audit)
    improved_loss.backward()
    assert improved.grad is not None
    assert torch.isfinite(improved.grad).all()


def test_event_mil_loss_rejects_misaligned_or_nonfinite_inputs() -> None:
    with pytest.raises(ValueError, match="offset"):
        event_mil_loss(
            torch.zeros(3),
            torch.tensor([0, 2]),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
            torch.ones(3),
        )
    with pytest.raises(ValueError, match="finite"):
        event_mil_loss(
            torch.tensor([0.0, float("nan")]),
            torch.tensor([0, 2]),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
            torch.ones(2),
        )


def test_bounded_training_smoke_updates_model_without_future_reads() -> None:
    class Source:
        def __init__(self) -> None:
            self.signal = np.zeros((8, 40), dtype=np.float32)
            self.signal[:, :20] = 1.0

        def read_slice(self, _record, start: int, stop: int):
            return (
                self.signal[:, start:stop].copy(),
                np.asarray([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.float32),
                "a" * 64,
            )

    labels = np.asarray([1, 1, 0, 0], dtype=np.int8)
    store = SimpleNamespace(
        labels=labels,
        patient_codes=np.zeros(4, dtype=np.int64),
        record_codes=np.zeros(4, dtype=np.int64),
        starts=np.arange(4, dtype=np.float64),
        records=(
            {
                "record_code": 0,
                "patient_code": 0,
                "windows": 4,
                "row_start": 0,
                "row_stop": 4,
            },
        ),
    )
    plan = build_event_mil_bag_plan(
        labels,
        store.patient_codes,
        store.record_codes,
        train_patient_codes={0},
        held_patient_codes={1},
        config=EventMILSamplingConfig(
            positive_anchors_per_run=2,
            event_free_negative_records_per_patient=0,
            event_negative_records_per_patient=1,
            negative_anchors_per_record=2,
        ),
    )
    torch.manual_seed(7)
    model = CausalConvNeXt1DEndToEnd(
        EndToEndConvNeXtConfig(
            sample_rate_hz=10,
            history_seconds=30,
            width=4,
            depths=(1,),
            kernel_size=3,
            expansion=2,
            chunk_seconds=4,
        )
    )

    audit = train_event_mil_model(
        model,
        store,
        plan,
        Source(),
        seed=7,
        epochs=1,
        bags_per_batch=2,
        maximum_endpoints_per_batch=4,
        learning_rate=1e-3,
        weight_decay=0.0,
        positive_pool_temperature=0.25,
        row_bce_weight=0.1,
    )

    assert audit["optimizer_steps"] == 1
    assert audit["future_samples_read"] == 0
    assert audit["max_endpoints_per_batch_observed"] == 4
    assert audit["masked_lead_observations"] == 4
    assert audit["initial_model_sha256"] != audit["final_model_sha256"]
