"""Bounded-memory dense scoring for pure strictly-causal ConvNeXt1D v3."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping, Protocol

import numpy as np
import torch
from torch.nn import functional as F

from .convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    TrainingSamplePlan,
)
from .convnext1d_end_to_end_single_fold import DenseScoreResult
from .convnext1d_end_to_end_single_fold_v2 import construct_endpoint_input


class StreamingRecordSource(Protocol):
    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]: ...


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def _model_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _record_by_code(store: object) -> dict[int, Mapping[str, object]]:
    result: dict[int, Mapping[str, object]] = {}
    for expected, record in enumerate(store.records):
        code = int(record["record_code"])
        if code != expected or code in result:
            raise ValueError("record metadata code/order is invalid")
        result[code] = record
    return result


def train_model_from_sample_plan_buffered_v3(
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
) -> dict[str, object]:
    """Train with sequential source reads and bounded deterministic shuffling.

    Reading stays record-ordered so the packed backend does not thrash shard
    mappings.  Up to ``shuffle_buffer_rows`` endpoint tensors are then shuffled
    before optimisation, avoiding the label-homogeneous microbatches produced
    by v2's directly record-sorted batches.
    """

    integer_values = (epochs, batch_size, shuffle_buffer_rows)
    if (
        any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in integer_values)
        or shuffle_buffer_rows < batch_size
        or learning_rate <= 0
        or weight_decay < 0
    ):
        raise ValueError("buffered v3 training configuration is invalid")
    if not isinstance(plan, TrainingSamplePlan):
        raise TypeError("buffered v3 training requires a TrainingSamplePlan")
    records = _record_by_code(store)
    rows = np.asarray(plan.row_indices, dtype=np.int64)
    weights = np.asarray(plan.sample_weights, dtype=np.float32)
    if rows.ndim != 1 or rows.size == 0 or weights.shape != rows.shape:
        raise ValueError("buffered v3 training plan is empty or misaligned")
    if (
        np.any((rows < 0) | (rows >= len(store.labels)))
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError("buffered v3 training plan contains invalid rows or weights")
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
            per_row = F.binary_cross_entropy_with_logits(
                logits, labels_tensor, reduction="none"
            )
            loss = torch.sum(per_row * weights_tensor) / torch.sum(weights_tensor)
            loss.backward()
            optimizer.step()
            value = float(loss.detach().to("cpu"))
            if not np.isfinite(value):
                raise RuntimeError("buffered v3 training produced a nonfinite loss")
            losses.append(value)
            optimizer_steps += 1
        buffer.clear()

    model.train()
    for _epoch in range(epochs):
        for row, weight in zip(rows.tolist(), weights.tolist()):
            code = int(store.record_codes[row])
            if code not in records:
                raise ValueError("buffered v3 plan references an unknown record")
            end_float = (
                float(store.starts[row]) + model.config.decision_seconds
            ) * model.config.sample_rate_hz
            if not np.isfinite(end_float) or end_float != round(end_float):
                raise ValueError("timeline decision does not map exactly to sample rate")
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
        raise RuntimeError("buffered v3 training did not update the model")
    return {
        "schema_version": "convnext1d_buffered_training_audit_v3",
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
        + ["bounded_deterministic_record_order_shuffle_v3"],
    }


def _score_one_record_streaming(
    model: CausalConvNeXt1DEndToEnd,
    record: Mapping[str, object],
    source: StreamingRecordSource,
    *,
    chunk_seconds: int,
    device: torch.device,
) -> tuple[np.ndarray, str]:
    total_samples = int(record["windows"]) * model.config.sample_rate_hz
    if total_samples <= 0:
        raise ValueError("dense streaming record duration is invalid")
    body_samples = chunk_seconds * model.config.sample_rate_hz
    outputs: list[np.ndarray] = []
    observed_mask: np.ndarray | None = None
    observed_fingerprint: str | None = None
    for body_start in range(0, total_samples, body_samples):
        body_stop = min(total_samples, body_start + body_samples)
        context_start = max(0, body_start - model.required_left_context_samples)
        values_raw, mask_raw, edf_sha_raw = source.read_slice(
            record, context_start, body_stop
        )
        values = np.asarray(values_raw)
        mask = np.asarray(mask_raw, dtype=np.float32)
        expected_shape = (model.config.channels, body_stop - context_start)
        if values.shape != expected_shape:
            raise ValueError("streaming signal slice shape disagrees with request")
        if values.dtype != np.dtype("float32"):
            values = np.asarray(values, dtype=np.float32)
        if (
            mask.shape != (model.config.channels,)
            or not np.isfinite(mask).all()
            or not np.isin(mask, (0, 1)).all()
            or not bool(mask.any())
        ):
            raise ValueError("streaming signal lead mask is invalid")
        if not np.isfinite(values[mask.astype(bool)]).all():
            raise ValueError("streaming active signal contains nonfinite values")
        fingerprint = _full_sha256(edf_sha_raw, "streaming scoring EDF fingerprint")
        if observed_mask is None:
            observed_mask = mask.copy()
            observed_fingerprint = fingerprint
        elif not np.array_equal(mask, observed_mask) or fingerprint != observed_fingerprint:
            raise RuntimeError("streaming source identity changed between record chunks")

        # This is the sole bounded signal copy consumed by Torch.  The source
        # has already copied only [context_start, body_stop], never future data.
        chunk = np.ascontiguousarray(values, dtype=np.float32)
        chunk_tensor = torch.from_numpy(chunk[None]).to(device)
        mask_tensor = torch.from_numpy(mask[None]).to(device)
        logits = model.forward_logits_sequence(chunk_tensor, mask_tensor)
        ends = model.decision_end_samples(body_stop)
        ends = ends[(ends > body_start) & (ends <= body_stop)]
        if ends.size:
            local = torch.as_tensor(
                ends - context_start - 1, dtype=torch.long, device=device
            )
            probabilities = torch.sigmoid(logits.index_select(1, local))[0]
            outputs.append(
                probabilities.detach().to("cpu", torch.float32).numpy().copy()
            )
    result = (
        np.concatenate(outputs).astype(np.float32, copy=False)
        if outputs
        else np.empty(0, dtype=np.float32)
    )
    expected_decisions = total_samples // model.config.decision_samples
    if result.shape != (expected_decisions,) or not np.isfinite(result).all():
        raise RuntimeError("streaming dense decision coverage is incomplete or nonfinite")
    assert observed_fingerprint is not None
    return result, observed_fingerprint


def score_records_dense_streaming(
    model: CausalConvNeXt1DEndToEnd,
    store: object,
    patient_codes: set[int],
    source: StreamingRecordSource,
    *,
    chunk_seconds: int,
) -> DenseScoreResult:
    """Score complete record timelines using only bounded causal source slices."""

    if not patient_codes:
        raise ValueError("dense streaming scoring patient set must be nonempty")
    if (
        isinstance(chunk_seconds, bool)
        or not isinstance(chunk_seconds, int)
        or chunk_seconds <= 0
    ):
        raise ValueError("chunk_seconds must be a positive integer")
    records = [
        record
        for record in store.records
        if int(record["patient_code"]) in patient_codes
    ]
    if not records:
        raise ValueError("dense streaming patient set contains no records")
    rows: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    fingerprints: list[str] = []
    record_output: list[int] = []
    observed_patients: set[int] = set()
    device = _model_device(model)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for record in records:
                output, fingerprint = _score_one_record_streaming(
                    model,
                    record,
                    source,
                    chunk_seconds=chunk_seconds,
                    device=device,
                )
                start = int(record["row_start"])
                stop = int(record["row_stop"])
                if stop - start != output.size:
                    raise RuntimeError("streaming dense output/timeline coverage differs")
                rows.append(np.arange(start, stop, dtype=np.int64))
                probabilities.append(output)
                fingerprints.append(fingerprint)
                record_output.append(int(record["record_code"]))
                observed_patients.add(int(record["patient_code"]))
    finally:
        model.train(was_training)
    if observed_patients != set(patient_codes):
        raise RuntimeError("streaming dense scoring missed a requested patient")
    row_axis = np.concatenate(rows)
    score_axis = np.concatenate(probabilities)
    if np.any(np.diff(row_axis) <= 0) or not np.isfinite(score_axis).all():
        raise RuntimeError("streaming dense scoring axis is incomplete or nonfinite")
    return DenseScoreResult(
        row_indices=_readonly(row_axis),
        probabilities=_readonly(score_axis),
        record_codes=tuple(record_output),
        patient_codes=tuple(sorted(observed_patients)),
        source_sha256=hashlib.sha256(
            json.dumps(fingerprints, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        future_dependency_samples=0,
    )


__all__ = [
    "score_records_dense_streaming",
    "train_model_from_sample_plan_buffered_v3",
]
