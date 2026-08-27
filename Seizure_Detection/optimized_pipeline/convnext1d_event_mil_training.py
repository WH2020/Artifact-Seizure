"""Event-level multiple-instance learning for the causal ConvNeXt detector.

Training may group several causal endpoint decisions from one annotated event,
but inference remains one-Hz and strictly prefix-only.  Positive bags optimize
for at least one detectable endpoint per event; negative record bags suppress
their largest sampled false-positive logit.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Callable, Mapping, Protocol

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .convnext1d_end_to_end import CausalConvNeXt1DEndToEnd
from .convnext1d_end_to_end_single_fold_v2 import construct_endpoint_input


@dataclass(frozen=True)
class EventMILSamplingConfig:
    seed: int = 43
    positive_anchors_per_run: int = 3
    event_free_negative_records_per_patient: int = 3
    event_negative_records_per_patient: int = 1
    negative_anchors_per_record: int = 4
    short_event_weight: float = 2.0
    medium_event_weight: float = 1.5

    def __post_init__(self) -> None:
        integers = (
            self.seed,
            self.positive_anchors_per_run,
            self.event_free_negative_records_per_patient,
            self.event_negative_records_per_patient,
            self.negative_anchors_per_record,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in integers
        ):
            raise ValueError("event-MIL sampling counts must be non-negative integers")
        if self.positive_anchors_per_run <= 0 or self.negative_anchors_per_record <= 0:
            raise ValueError("event-MIL endpoint counts must be positive")
        if (
            not math.isfinite(float(self.short_event_weight))
            or not math.isfinite(float(self.medium_event_weight))
            or self.short_event_weight < 1.0
            or self.medium_event_weight < 1.0
        ):
            raise ValueError("event-MIL event weights must be finite and at least one")


@dataclass(frozen=True)
class EventMILBagPlan:
    row_indices: np.ndarray
    bag_offsets: np.ndarray
    bag_labels: np.ndarray
    bag_weights: np.ndarray
    bag_patient_codes: np.ndarray
    bag_record_codes: np.ndarray
    bag_kinds: np.ndarray
    provenance: tuple[str, ...]

    @property
    def positive_bags(self) -> int:
        return int(np.count_nonzero(self.bag_labels == 1))

    @property
    def negative_bags(self) -> int:
        return int(np.count_nonzero(self.bag_labels == 0))


class EventMILRecordSource(Protocol):
    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]: ...


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _runs(labels: np.ndarray, value: int) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    cursor = 0
    while cursor < labels.size:
        if int(labels[cursor]) != value:
            cursor += 1
            continue
        stop = cursor + 1
        while stop < labels.size and int(labels[stop]) == value:
            stop += 1
        result.append((cursor, stop))
        cursor = stop
    return result


def _anchors(positions: np.ndarray, count: int) -> np.ndarray:
    if positions.ndim != 1 or positions.size == 0:
        raise ValueError("anchor source positions must be a nonempty vector")
    selected = min(int(count), int(positions.size))
    if selected == 1:
        return np.asarray([positions[positions.size // 2]], dtype=np.int64)
    local = np.rint(
        np.linspace(0, positions.size - 1, selected, dtype=np.float64)
    ).astype(np.int64)
    result = np.asarray(positions[local], dtype=np.int64)
    if result.size != selected or np.unique(result).size != result.size:
        raise RuntimeError("event-MIL anchors are not unique")
    return result


def _choose_records(
    candidates: list[int], count: int, rng: np.random.Generator
) -> set[int]:
    if count <= 0 or not candidates:
        return set()
    ordered = np.asarray(sorted(candidates), dtype=np.int64)
    if ordered.size <= count:
        return set(int(value) for value in ordered.tolist())
    chosen = rng.choice(ordered, size=count, replace=False)
    return set(int(value) for value in chosen.tolist())


def build_event_mil_bag_plan(
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    *,
    train_patient_codes: set[int],
    held_patient_codes: set[int],
    config: EventMILSamplingConfig = EventMILSamplingConfig(),
) -> EventMILBagPlan:
    """Create deterministic event bags and patient-balanced negative bags."""

    labels_i = np.asarray(labels)
    patients_i = np.asarray(patient_codes)
    records_i = np.asarray(record_codes)
    if (
        labels_i.ndim != 1
        or patients_i.ndim != 1
        or records_i.ndim != 1
        or len({labels_i.size, patients_i.size, records_i.size}) != 1
        or labels_i.size == 0
    ):
        raise ValueError("event-MIL timeline columns must be aligned nonempty vectors")
    if not np.isin(labels_i, (0, 1)).all():
        raise ValueError("event-MIL labels must be binary")
    train = {int(value) for value in train_patient_codes}
    held = {int(value) for value in held_patient_codes}
    if not train or train & held:
        raise ValueError("event-MIL train/held patient sets overlap or are empty")
    if np.any(patients_i < 0) or np.any(records_i < 0):
        raise ValueError("event-MIL identity codes must be non-negative")

    boundaries = np.flatnonzero(np.diff(records_i.astype(np.int64, copy=False)) != 0) + 1
    groups = [group for group in np.split(np.arange(labels_i.size), boundaries) if group.size]
    seen_records: set[int] = set()
    record_groups: list[tuple[int, int, np.ndarray]] = []
    for group in groups:
        record = int(records_i[group[0]])
        patient = int(patients_i[group[0]])
        if (
            record in seen_records
            or np.any(np.diff(group) != 1)
            or np.unique(records_i[group]).size != 1
            or np.unique(patients_i[group]).size != 1
        ):
            raise ValueError("event-MIL record rows must be contiguous and identity-pure")
        seen_records.add(record)
        record_groups.append((record, patient, group))

    eligible = [row for row in record_groups if row[1] in train]
    if not eligible:
        raise ValueError("event-MIL training patients contain no records")
    if any(patient in held for _record, patient, _group in eligible):
        raise RuntimeError("event-MIL held patient leaked into eligible records")

    event_free_by_patient: dict[int, list[int]] = {}
    event_by_patient: dict[int, list[int]] = {}
    for record, patient, group in eligible:
        target = (
            event_free_by_patient
            if not bool(np.any(labels_i[group] == 1))
            else event_by_patient
        )
        target.setdefault(patient, []).append(record)
    rng = np.random.default_rng(config.seed)
    selected_negative_records: set[int] = set()
    for patient in sorted(train):
        selected_negative_records.update(
            _choose_records(
                event_free_by_patient.get(patient, []),
                config.event_free_negative_records_per_patient,
                rng,
            )
        )
        selected_negative_records.update(
            _choose_records(
                event_by_patient.get(patient, []),
                config.event_negative_records_per_patient,
                rng,
            )
        )

    flat_rows: list[int] = []
    offsets = [0]
    bag_labels: list[int] = []
    bag_weights: list[float] = []
    bag_patients: list[int] = []
    bag_records: list[int] = []
    bag_kinds: list[int] = []
    expected_positive_runs = 0
    for record, patient, group in eligible:
        local_labels = labels_i[group].astype(np.int8, copy=False)
        positive_runs = _runs(local_labels, 1)
        expected_positive_runs += len(positive_runs)
        for run_start, run_stop in positive_runs:
            local = np.arange(run_start, run_stop, dtype=np.int64)
            anchors = _anchors(local, config.positive_anchors_per_run)
            rows = group[anchors]
            length = run_stop - run_start
            weight = (
                config.short_event_weight
                if length <= 10
                else config.medium_event_weight if length <= 30 else 1.0
            )
            flat_rows.extend(int(value) for value in rows.tolist())
            offsets.append(len(flat_rows))
            bag_labels.append(1)
            bag_weights.append(float(weight))
            bag_patients.append(patient)
            bag_records.append(record)
            bag_kinds.append(1)
        if record in selected_negative_records:
            negative_local = np.flatnonzero(local_labels == 0)
            if negative_local.size:
                anchors = _anchors(
                    negative_local, config.negative_anchors_per_record
                )
                rows = group[anchors]
                flat_rows.extend(int(value) for value in rows.tolist())
                offsets.append(len(flat_rows))
                bag_labels.append(0)
                bag_weights.append(1.0)
                bag_patients.append(patient)
                bag_records.append(record)
                bag_kinds.append(-1 if not positive_runs else 0)

    arrays = {
        "row_indices": np.asarray(flat_rows, dtype=np.int64),
        "bag_offsets": np.asarray(offsets, dtype=np.int64),
        "bag_labels": np.asarray(bag_labels, dtype=np.int8),
        "bag_weights": np.asarray(bag_weights, dtype=np.float32),
        "bag_patient_codes": np.asarray(bag_patients, dtype=np.int64),
        "bag_record_codes": np.asarray(bag_records, dtype=np.int64),
        "bag_kinds": np.asarray(bag_kinds, dtype=np.int8),
    }
    bags = arrays["bag_labels"].size
    if (
        bags == 0
        or arrays["bag_offsets"].shape != (bags + 1,)
        or int(arrays["bag_offsets"][0]) != 0
        or int(arrays["bag_offsets"][-1]) != arrays["row_indices"].size
        or np.any(np.diff(arrays["bag_offsets"]) <= 0)
        or any(
            arrays[name].shape != (bags,)
            for name in (
                "bag_weights",
                "bag_patient_codes",
                "bag_record_codes",
                "bag_kinds",
            )
        )
        or not np.isfinite(arrays["bag_weights"]).all()
        or np.any(arrays["bag_weights"] <= 0)
        or int(np.count_nonzero(arrays["bag_labels"] == 1))
        != expected_positive_runs
        or not np.isin(arrays["bag_labels"], (0, 1)).all()
        or np.any(np.isin(patients_i[arrays["row_indices"]], list(held)))
    ):
        raise RuntimeError("event-MIL bag plan failed its isolation or coverage audit")
    return EventMILBagPlan(
        **{name: _readonly(value) for name, value in arrays.items()},
        provenance=(
            "complete_one_second_train_timeline_labels",
            "patient_isolated_train_only",
            "one_positive_bag_per_record_local_positive_run",
            "patient_balanced_event_free_and_event_record_negative_bags",
            "strictly_causal_endpoint_rows_only",
            f"deterministic_seed_{config.seed}",
        ),
    )


def event_mil_loss(
    logits: Tensor,
    bag_offsets: Tensor,
    bag_labels: Tensor,
    bag_weights: Tensor,
    row_labels: Tensor,
    *,
    positive_pool_temperature: float = 0.25,
    row_bce_weight: float = 0.10,
) -> tuple[Tensor, dict[str, float]]:
    """Compute positive soft-max pooling and negative max-pooling loss."""

    tensors = (logits, bag_offsets, bag_labels, bag_weights, row_labels)
    if any(value.ndim != 1 for value in tensors):
        raise ValueError("event-MIL loss inputs must be one-dimensional")
    bags = int(bag_labels.numel())
    if (
        bags == 0
        or bag_weights.shape != (bags,)
        or bag_offsets.shape != (bags + 1,)
        or row_labels.shape != logits.shape
        or int(bag_offsets[0]) != 0
        or int(bag_offsets[-1]) != int(logits.numel())
        or bool(torch.any(bag_offsets[1:] <= bag_offsets[:-1]))
    ):
        raise ValueError("event-MIL bag offsets or aligned tensors are invalid")
    if (
        not bool(torch.isfinite(logits).all())
        or not bool(torch.isfinite(bag_labels).all())
        or not bool(torch.isfinite(bag_weights).all())
        or not bool(torch.isfinite(row_labels).all())
    ):
        raise ValueError("event-MIL loss inputs must be finite")
    if (
        not bool(torch.all((bag_labels == 0) | (bag_labels == 1)))
        or not bool(torch.all((row_labels == 0) | (row_labels == 1)))
        or not bool(torch.all(bag_weights > 0))
    ):
        raise ValueError("event-MIL labels or weights are invalid")
    if (
        not math.isfinite(float(positive_pool_temperature))
        or positive_pool_temperature <= 0.0
        or not math.isfinite(float(row_bce_weight))
        or row_bce_weight < 0.0
    ):
        raise ValueError("event-MIL loss hyperparameters are invalid")

    pooled: list[Tensor] = []
    temperature = float(positive_pool_temperature)
    for bag in range(bags):
        start = int(bag_offsets[bag])
        stop = int(bag_offsets[bag + 1])
        values = logits[start:stop]
        if float(bag_labels[bag]) == 1.0:
            pooled.append(
                temperature
                * (
                    torch.logsumexp(values / temperature, dim=0)
                    - math.log(stop - start)
                )
            )
        else:
            pooled.append(torch.max(values))
    pooled_logits = torch.stack(pooled)
    per_bag = F.binary_cross_entropy_with_logits(
        pooled_logits, bag_labels.to(dtype=logits.dtype), reduction="none"
    )
    weights = bag_weights.to(dtype=logits.dtype)
    bag_loss = torch.sum(per_bag * weights) / torch.sum(weights)
    row_bce = F.binary_cross_entropy_with_logits(
        logits, row_labels.to(dtype=logits.dtype)
    )
    total = bag_loss + float(row_bce_weight) * row_bce
    if not bool(torch.isfinite(total)):
        raise RuntimeError("event-MIL loss became non-finite")
    audit = {
        "bag_loss": float(bag_loss.detach().to("cpu")),
        "row_bce": float(row_bce.detach().to("cpu")),
        "total_loss": float(total.detach().to("cpu")),
    }
    return total, audit


def _model_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def train_event_mil_model(
    model: CausalConvNeXt1DEndToEnd,
    store: object,
    plan: EventMILBagPlan,
    source: EventMILRecordSource,
    *,
    seed: int,
    epochs: int,
    bags_per_batch: int,
    maximum_endpoints_per_batch: int,
    learning_rate: float,
    weight_decay: float,
    positive_pool_temperature: float,
    row_bce_weight: float,
    progress_every_steps: int = 250,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Fine-tune a detector with complete bags and a bounded endpoint batch."""

    integer_values = (
        epochs,
        bags_per_batch,
        maximum_endpoints_per_batch,
        progress_every_steps,
    )
    if (
        any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in integer_values
        )
        or not math.isfinite(float(learning_rate))
        or learning_rate <= 0.0
        or not math.isfinite(float(weight_decay))
        or weight_decay < 0.0
    ):
        raise ValueError("event-MIL training configuration is invalid")
    if not isinstance(plan, EventMILBagPlan) or plan.bag_labels.size == 0:
        raise ValueError("event-MIL training requires a nonempty bag plan")
    bag_sizes = np.diff(plan.bag_offsets)
    largest_possible = int(
        np.sum(np.sort(bag_sizes)[-min(bags_per_batch, bag_sizes.size) :])
    )
    if largest_possible > maximum_endpoints_per_batch:
        raise ValueError("event-MIL batch can exceed the endpoint resource limit")

    records: dict[int, Mapping[str, object]] = {}
    for expected, record in enumerate(store.records):
        code = int(record["record_code"])
        if code != expected or code in records:
            raise ValueError("event-MIL store record code/order is invalid")
        records[code] = record
    row_labels_all = np.asarray(store.labels)
    row_records_all = np.asarray(store.record_codes)
    if (
        np.any((plan.row_indices < 0) | (plan.row_indices >= row_labels_all.size))
        or not np.isin(row_labels_all[plan.row_indices], (0, 1)).all()
    ):
        raise ValueError("event-MIL plan references invalid timeline rows")

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    device = _model_device(model)
    initial_sha = _model_sha256(model)
    source_digest = hashlib.sha256()
    order_digest = hashlib.sha256()
    total_losses: list[float] = []
    bag_losses: list[float] = []
    row_losses: list[float] = []
    optimizer_steps = 0
    endpoint_presentations = 0
    masked_lead_observations = 0
    max_endpoints_observed = 0

    model.train()
    for epoch in range(int(epochs)):
        bag_order = rng.permutation(plan.bag_labels.size)
        for batch_start in range(0, bag_order.size, int(bags_per_batch)):
            bag_ids = bag_order[batch_start : batch_start + int(bags_per_batch)]
            flat_rows: list[int] = []
            local_offsets = [0]
            local_bag_labels: list[float] = []
            local_bag_weights: list[float] = []
            for bag_id_raw in bag_ids.tolist():
                bag_id = int(bag_id_raw)
                start = int(plan.bag_offsets[bag_id])
                stop = int(plan.bag_offsets[bag_id + 1])
                rows = plan.row_indices[start:stop]
                flat_rows.extend(int(value) for value in rows.tolist())
                local_offsets.append(len(flat_rows))
                local_bag_labels.append(float(plan.bag_labels[bag_id]))
                local_bag_weights.append(float(plan.bag_weights[bag_id]))
            if len(flat_rows) > maximum_endpoints_per_batch:
                raise RuntimeError("event-MIL runtime endpoint resource limit exceeded")
            max_endpoints_observed = max(max_endpoints_observed, len(flat_rows))
            order_digest.update(
                np.asarray(flat_rows, dtype="<i8").tobytes(order="C")
            )

            endpoint_signals: list[np.ndarray] = []
            endpoint_valid_masks: list[np.ndarray] = []
            endpoint_lead_masks: list[np.ndarray] = []
            local_row_labels: list[float] = []
            for row in flat_rows:
                record_code = int(row_records_all[row])
                record = records.get(record_code)
                if record is None:
                    raise ValueError("event-MIL plan references an unknown record")
                end_float = (
                    float(store.starts[row]) + model.config.decision_seconds
                ) * model.config.sample_rate_hz
                if not math.isfinite(end_float) or end_float != round(end_float):
                    raise ValueError("event-MIL decision does not map to sample rate")
                endpoint = construct_endpoint_input(
                    model, record, int(round(end_float)), source
                )
                endpoint_signals.append(endpoint.signal)
                endpoint_valid_masks.append(endpoint.valid_mask)
                endpoint_lead_masks.append(endpoint.lead_mask)
                local_row_labels.append(float(row_labels_all[row]))
                source_digest.update(endpoint.edf_sha256.encode("ascii"))
                masked_lead_observations += int(
                    np.count_nonzero(endpoint.lead_mask == 0)
                )
                endpoint_presentations += 1

            signal_tensor = torch.from_numpy(np.stack(endpoint_signals)).to(device)
            valid_tensor = torch.from_numpy(np.stack(endpoint_valid_masks)).to(device)
            lead_tensor = torch.from_numpy(np.stack(endpoint_lead_masks)).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_logits_sequence(
                signal_tensor, lead_tensor, valid_tensor
            )[:, -1]
            loss, audit = event_mil_loss(
                logits,
                torch.as_tensor(local_offsets, dtype=torch.int64, device=device),
                torch.as_tensor(local_bag_labels, dtype=torch.float32, device=device),
                torch.as_tensor(local_bag_weights, dtype=torch.float32, device=device),
                torch.as_tensor(local_row_labels, dtype=torch.float32, device=device),
                positive_pool_temperature=positive_pool_temperature,
                row_bce_weight=row_bce_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_losses.append(float(audit["total_loss"]))
            bag_losses.append(float(audit["bag_loss"]))
            row_losses.append(float(audit["row_bce"]))
            optimizer_steps += 1
            if (
                progress_callback is not None
                and optimizer_steps % int(progress_every_steps) == 0
            ):
                progress_callback(
                    {
                        "epoch": epoch + 1,
                        "optimizer_steps": optimizer_steps,
                        "bags_completed_in_epoch": min(
                            batch_start + len(bag_ids), bag_order.size
                        ),
                        "bags_in_epoch": int(bag_order.size),
                        "mean_total_loss": float(np.mean(total_losses[-100:])),
                    }
                )

    final_sha = _model_sha256(model)
    if final_sha == initial_sha or not total_losses:
        raise RuntimeError("event-MIL training did not update the model")
    return {
        "schema_version": "convnext1d_event_mil_training_audit_v1",
        "seed": int(seed),
        "epochs": int(epochs),
        "bags": int(plan.bag_labels.size),
        "positive_bags": int(plan.positive_bags),
        "negative_bags": int(plan.negative_bags),
        "endpoint_rows": int(plan.row_indices.size),
        "endpoint_presentations": int(endpoint_presentations),
        "optimizer_steps": int(optimizer_steps),
        "bags_per_batch": int(bags_per_batch),
        "maximum_endpoints_per_batch": int(maximum_endpoints_per_batch),
        "max_endpoints_per_batch_observed": int(max_endpoints_observed),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "positive_pool_temperature": float(positive_pool_temperature),
        "row_bce_weight": float(row_bce_weight),
        "mean_total_loss": float(np.mean(total_losses)),
        "final_total_loss": float(total_losses[-1]),
        "mean_bag_loss": float(np.mean(bag_losses)),
        "mean_row_bce": float(np.mean(row_losses)),
        "initial_model_sha256": initial_sha,
        "final_model_sha256": final_sha,
        "bag_order_sha256": order_digest.hexdigest(),
        "sample_source_sha256": source_digest.hexdigest(),
        "masked_lead_observations": int(masked_lead_observations),
        "future_samples_read": 0,
        "endpoint_input_samples": int(model.required_left_context_samples + 1),
        "provenance": list(plan.provenance)
        + [
            "positive_normalized_logsumexp_pool",
            "negative_max_logit_pool",
            "complete_bags_per_optimizer_step",
            "bounded_endpoint_batch",
        ],
    }


__all__ = [
    "EventMILBagPlan",
    "EventMILSamplingConfig",
    "build_event_mil_bag_plan",
    "event_mil_loss",
    "train_event_mil_model",
]
