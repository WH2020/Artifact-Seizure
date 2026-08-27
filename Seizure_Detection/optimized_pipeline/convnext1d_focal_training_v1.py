"""Independent focal-loss trainers for causal ConvNeXt1D confirmation.

The data path, deterministic ordering, endpoint construction, and optimiser
configuration intentionally match the already validated BCE trainers.  Only
the per-row objective changes to weighted binary focal loss.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping, Protocol

import numpy as np
import torch
from torch.nn import functional as F

from .convnext1d_end_to_end import CausalConvNeXt1DEndToEnd, TrainingSamplePlan
from .convnext1d_end_to_end_single_fold_v2 import (
    _model_sha256,
    _record_by_code,
    construct_endpoint_input,
)
from .convnext1d_end_to_end_single_fold_v3 import _model_device


FOCAL_OBJECTIVE_NAME = "weighted_binary_focal_loss_with_logits_v1"
DEFAULT_FOCAL_GAMMA = 2.0


class StreamingRecordSource(Protocol):
    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]: ...


def _validated_gamma(gamma: float) -> float:
    if isinstance(gamma, bool):
        raise ValueError("focal gamma must be a finite nonnegative number")
    try:
        value = float(gamma)
    except (TypeError, ValueError) as error:
        raise ValueError("focal gamma must be a finite nonnegative number") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError("focal gamma must be a finite nonnegative number")
    return value


def weighted_binary_focal_loss_with_logits_v1(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    gamma: float = DEFAULT_FOCAL_GAMMA,
) -> torch.Tensor:
    """Return deterministic weighted binary focal loss from logits.

    ``gamma=0`` deliberately takes the exact weighted-BCE expression used by
    the baseline trainers.  This gives a bit-exact objective equivalence test,
    rather than relying on ``x ** 0`` behaviour inside the focal path.
    """

    if not all(
        isinstance(value, torch.Tensor)
        for value in (logits, targets, sample_weights)
    ):
        raise ValueError("focal loss inputs must be tensors")
    if (
        logits.shape != targets.shape
        or logits.shape != sample_weights.shape
        or logits.numel() == 0
    ):
        raise ValueError("focal logits, targets, and weights must have one nonempty shape")
    if logits.device != targets.device or logits.device != sample_weights.device:
        raise ValueError("focal logits, targets, and weights must share one device")
    gamma_value = _validated_gamma(gamma)
    if not bool(torch.isfinite(logits).all().item()):
        raise ValueError("focal logits must be finite")
    if not bool(torch.isfinite(targets).all().item()) or not bool(
        torch.all((targets == 0) | (targets == 1)).item()
    ):
        raise ValueError("focal targets must be finite binary values")
    if not bool(torch.isfinite(sample_weights).all().item()) or not bool(
        torch.all(sample_weights > 0).item()
    ):
        raise ValueError("focal sample weights must be finite and positive")

    per_row_bce = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    if gamma_value == 0.0:
        return torch.sum(per_row_bce * sample_weights) / torch.sum(sample_weights)
    hard_example_factor = (1.0 - torch.exp(-per_row_bce)).pow(gamma_value)
    return torch.sum(
        per_row_bce * hard_example_factor * sample_weights
    ) / torch.sum(sample_weights)


def train_model_from_sample_plan_focal_v1(
    model: CausalConvNeXt1DEndToEnd,
    store: object,
    plan: TrainingSamplePlan,
    source: StreamingRecordSource,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    gamma: float = DEFAULT_FOCAL_GAMMA,
) -> dict[str, object]:
    """Train the pure ConvNeXt parent with focal loss and endpoint-only reads."""

    gamma_value = _validated_gamma(gamma)
    if (
        isinstance(epochs, bool)
        or isinstance(batch_size, bool)
        or not isinstance(epochs, int)
        or not isinstance(batch_size, int)
        or epochs <= 0
        or batch_size <= 0
        or learning_rate <= 0
        or weight_decay < 0
    ):
        raise ValueError("focal single-fold training configuration is invalid")
    if not isinstance(plan, TrainingSamplePlan):
        raise TypeError("focal training requires a TrainingSamplePlan")
    torch.manual_seed(int(seed))
    records = _record_by_code(store)
    rows = np.asarray(plan.row_indices, dtype=np.int64)
    weights = np.asarray(plan.sample_weights, dtype=np.float32)
    if rows.ndim != 1 or weights.shape != rows.shape or rows.size == 0:
        raise ValueError("focal training sample plan is empty or misaligned")
    if (
        np.any((rows < 0) | (rows >= len(store.labels)))
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError("focal training plan contains invalid rows or weights")
    record_axis = np.asarray(store.record_codes[rows], dtype=np.int64)
    order = np.lexsort((rows, record_axis))
    rows = rows[order]
    weights = weights[order]

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    initial_sha = _model_sha256(model)
    device = _model_device(model)
    input_buffer: list[np.ndarray] = []
    valid_buffer: list[np.ndarray] = []
    lead_buffer: list[np.ndarray] = []
    label_buffer: list[float] = []
    weight_buffer: list[float] = []
    optimizer_steps = 0
    losses: list[float] = []
    fingerprints: list[str] = []
    masked_leads = 0

    def flush() -> None:
        nonlocal optimizer_steps
        if not input_buffer:
            return
        signal_tensor = torch.from_numpy(np.stack(input_buffer)).to(device)
        valid_tensor = torch.from_numpy(np.stack(valid_buffer)).to(device)
        lead_tensor = torch.from_numpy(np.stack(lead_buffer)).to(device)
        labels_tensor = torch.as_tensor(
            label_buffer, dtype=torch.float32, device=device
        )
        weights_tensor = torch.as_tensor(
            weight_buffer, dtype=torch.float32, device=device
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_logits_sequence(
            signal_tensor, lead_tensor, valid_tensor
        )[:, -1]
        loss = weighted_binary_focal_loss_with_logits_v1(
            logits, labels_tensor, weights_tensor, gamma=gamma_value
        )
        loss.backward()
        optimizer.step()
        value = float(loss.detach().to("cpu"))
        if not np.isfinite(value):
            raise RuntimeError("focal single-fold training produced a nonfinite loss")
        losses.append(value)
        optimizer_steps += 1
        input_buffer.clear()
        valid_buffer.clear()
        lead_buffer.clear()
        label_buffer.clear()
        weight_buffer.clear()

    model.train()
    for _epoch in range(epochs):
        for row, weight in zip(rows.tolist(), weights.tolist()):
            code = int(store.record_codes[row])
            if code not in records:
                raise ValueError("focal sample plan references an unknown record")
            end_float = (
                float(store.starts[row]) + model.config.decision_seconds
            ) * model.config.sample_rate_hz
            if not np.isfinite(end_float) or end_float != round(end_float):
                raise ValueError("timeline decision does not map exactly to the sample rate")
            endpoint = construct_endpoint_input(
                model, records[code], int(round(end_float)), source
            )
            input_buffer.append(endpoint.signal)
            valid_buffer.append(endpoint.valid_mask)
            lead_buffer.append(endpoint.lead_mask)
            label_buffer.append(float(store.labels[row]))
            weight_buffer.append(float(weight))
            fingerprints.append(endpoint.edf_sha256)
            masked_leads += int(np.count_nonzero(endpoint.lead_mask == 0))
            if len(input_buffer) >= batch_size:
                flush()
        flush()

    final_sha = _model_sha256(model)
    if initial_sha == final_sha or not losses:
        raise RuntimeError("focal single-fold training did not update the model")
    return {
        "schema_version": "convnext1d_focal_training_audit_v1",
        "training_objective": FOCAL_OBJECTIVE_NAME,
        "focal_gamma": gamma_value,
        "initial_model_sha256": initial_sha,
        "final_model_sha256": final_sha,
        "epochs": int(epochs),
        "sampled_rows": int(rows.size),
        "positive_rows": int(np.sum(np.asarray(store.labels[rows]) == 1)),
        "negative_rows": int(np.sum(np.asarray(store.labels[rows]) == 0)),
        "optimizer_steps": int(optimizer_steps),
        "mean_training_loss": float(np.mean(losses)),
        "final_training_loss": float(losses[-1]),
        "masked_lead_observations": int(masked_leads),
        "future_samples_read": 0,
        "endpoint_input_samples": int(model.required_left_context_samples + 1),
        "training_signal_coverage": "full_plan",
        "sample_source_sha256": hashlib.sha256(
            json.dumps(fingerprints, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "sampling_provenance": list(plan.provenance)
        + ["weighted_binary_focal_loss_gamma2_v1"],
    }


def train_model_from_sample_plan_buffered_focal_v1(
    model: CausalConvNeXt1DEndToEnd,
    store: object,
    plan: TrainingSamplePlan,
    source: StreamingRecordSource,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    shuffle_buffer_rows: int,
    learning_rate: float,
    weight_decay: float,
    gamma: float = DEFAULT_FOCAL_GAMMA,
) -> dict[str, object]:
    """Train the Transformer parent with focal loss and bounded shuffling."""

    gamma_value = _validated_gamma(gamma)
    integer_values = (epochs, batch_size, shuffle_buffer_rows)
    if (
        any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in integer_values
        )
        or shuffle_buffer_rows < batch_size
        or learning_rate <= 0
        or weight_decay < 0
    ):
        raise ValueError("buffered focal training configuration is invalid")
    if not isinstance(plan, TrainingSamplePlan):
        raise TypeError("buffered focal training requires a TrainingSamplePlan")
    records = _record_by_code(store)
    rows = np.asarray(plan.row_indices, dtype=np.int64)
    weights = np.asarray(plan.sample_weights, dtype=np.float32)
    if rows.ndim != 1 or rows.size == 0 or weights.shape != rows.shape:
        raise ValueError("buffered focal training plan is empty or misaligned")
    if (
        np.any((rows < 0) | (rows >= len(store.labels)))
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError("buffered focal training plan contains invalid rows or weights")
    record_axis = np.asarray(store.record_codes[rows], dtype=np.int64)
    order = np.lexsort((rows, record_axis))
    rows = rows[order]
    weights = weights[order]
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    initial_sha = _model_sha256(model)
    device = _model_device(model)
    losses: list[float] = []
    fingerprints: list[str] = []
    batch_order = hashlib.sha256()
    optimizer_steps = 0
    sample_presentations = 0
    masked_leads = 0
    max_buffer_observed = 0
    buffer: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float, float]] = []

    def optimize_buffer() -> None:
        nonlocal optimizer_steps, max_buffer_observed
        if not buffer:
            return
        max_buffer_observed = max(max_buffer_observed, len(buffer))
        shuffled = rng.permutation(len(buffer)).tolist()
        for offset in range(0, len(shuffled), batch_size):
            positions = shuffled[offset : offset + batch_size]
            batch = [buffer[position] for position in positions]
            batch_order.update(
                np.asarray([item[0] for item in batch], dtype="<i8").tobytes(order="C")
            )
            signal_tensor = torch.from_numpy(
                np.stack([item[1] for item in batch])
            ).to(device)
            valid_tensor = torch.from_numpy(
                np.stack([item[2] for item in batch])
            ).to(device)
            lead_tensor = torch.from_numpy(
                np.stack([item[3] for item in batch])
            ).to(device)
            labels_tensor = torch.as_tensor(
                [item[4] for item in batch], dtype=torch.float32, device=device
            )
            weights_tensor = torch.as_tensor(
                [item[5] for item in batch], dtype=torch.float32, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_logits_sequence(
                signal_tensor, lead_tensor, valid_tensor
            )[:, -1]
            loss = weighted_binary_focal_loss_with_logits_v1(
                logits, labels_tensor, weights_tensor, gamma=gamma_value
            )
            loss.backward()
            optimizer.step()
            value = float(loss.detach().to("cpu"))
            if not np.isfinite(value):
                raise RuntimeError("buffered focal training produced a nonfinite loss")
            losses.append(value)
            optimizer_steps += 1
        buffer.clear()

    model.train()
    for _epoch in range(epochs):
        for row, weight in zip(rows.tolist(), weights.tolist()):
            code = int(store.record_codes[row])
            if code not in records:
                raise ValueError("buffered focal plan references an unknown record")
            end_float = (
                float(store.starts[row]) + model.config.decision_seconds
            ) * model.config.sample_rate_hz
            if not np.isfinite(end_float) or end_float != round(end_float):
                raise ValueError("timeline decision does not map exactly to the sample rate")
            endpoint = construct_endpoint_input(
                model, records[code], int(round(end_float)), source
            )
            buffer.append(
                (
                    int(row),
                    endpoint.signal,
                    endpoint.valid_mask,
                    endpoint.lead_mask,
                    float(store.labels[row]),
                    float(weight),
                )
            )
            fingerprints.append(endpoint.edf_sha256)
            masked_leads += int(np.count_nonzero(endpoint.lead_mask == 0))
            sample_presentations += 1
            if len(buffer) >= shuffle_buffer_rows:
                optimize_buffer()
        optimize_buffer()

    final_sha = _model_sha256(model)
    if initial_sha == final_sha or not losses:
        raise RuntimeError("buffered focal training did not update the model")
    return {
        "schema_version": "convnext1d_buffered_focal_training_audit_v1",
        "training_objective": FOCAL_OBJECTIVE_NAME,
        "focal_gamma": gamma_value,
        "initial_model_sha256": initial_sha,
        "final_model_sha256": final_sha,
        "epochs": int(epochs),
        "sampled_rows": int(rows.size),
        "sample_presentations": int(sample_presentations),
        "positive_rows": int(np.sum(np.asarray(store.labels[rows]) == 1)),
        "negative_rows": int(np.sum(np.asarray(store.labels[rows]) == 0)),
        "optimizer_steps": int(optimizer_steps),
        "mean_training_loss": float(np.mean(losses)),
        "final_training_loss": float(losses[-1]),
        "masked_lead_observations": int(masked_leads),
        "future_samples_read": 0,
        "endpoint_input_samples": int(model.required_left_context_samples + 1),
        "training_signal_coverage": "full_plan",
        "batch_size": int(batch_size),
        "shuffle_buffer_rows": int(shuffle_buffer_rows),
        "max_shuffle_buffer_rows_observed": int(max_buffer_observed),
        "batch_order_sha256": batch_order.hexdigest(),
        "sample_source_sha256": hashlib.sha256(
            json.dumps(fingerprints, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "sampling_provenance": list(plan.provenance)
        + [
            "bounded_deterministic_record_order_shuffle_v3",
            "weighted_binary_focal_loss_gamma2_v1",
        ],
    }


__all__ = [
    "DEFAULT_FOCAL_GAMMA",
    "FOCAL_OBJECTIVE_NAME",
    "train_model_from_sample_plan_buffered_focal_v1",
    "train_model_from_sample_plan_focal_v1",
    "weighted_binary_focal_loss_with_logits_v1",
]
