"""Sparse train-only hard-negative fine-tuning for causal CNN+Transformer v2.

This module deliberately limits teacher scoring to the negative rows already
present in the frozen event-balanced inner-training plan.  It never accepts a
held score axis and never performs candidate gating at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Mapping, Protocol, Sequence

import numpy as np
import torch

from .convnext1d_end_to_end import TrainingSamplePlan
from .convnext1d_end_to_end_single_fold_v2 import construct_endpoint_input


class SampleSliceSource(Protocol):
    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]: ...


@dataclass(frozen=True)
class HardNegativeFineTuneConfigV2:
    seed: int = 43
    hard_negative_per_patient: int = 2
    background_negative_per_patient: int = 2
    max_hard_negative_per_record: int = 2
    min_hard_negative_spacing_seconds: int = 10
    pre_event_guard_seconds: int = 30
    post_event_guard_seconds: int = 60
    max_candidate_rows: int = 10_000
    max_finetune_rows: int = 7_000
    patient_balance_exponent: float = 0.5
    patient_factor_min: float = 0.5
    patient_factor_max: float = 2.0
    negative_class_multiplier: float = 1.5
    hard_negative_multiplier: float = 1.5
    max_sample_weight: float = 4.0

    def __post_init__(self) -> None:
        integer_values = (
            self.seed,
            self.hard_negative_per_patient,
            self.background_negative_per_patient,
            self.max_hard_negative_per_record,
            self.min_hard_negative_spacing_seconds,
            self.pre_event_guard_seconds,
            self.post_event_guard_seconds,
            self.max_candidate_rows,
            self.max_finetune_rows,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_values):
            raise ValueError("hard-negative integer settings must be integers")
        if any(value <= 0 for value in integer_values[1:4]):
            raise ValueError("hard/background patient and record caps must be positive")
        if any(value < 0 for value in integer_values[4:7]):
            raise ValueError("hard-negative spacing and event guards must be nonnegative")
        if self.max_candidate_rows <= 0 or self.max_finetune_rows <= 0:
            raise ValueError("hard-negative resource caps must be positive")
        finite_values = (
            self.patient_balance_exponent,
            self.patient_factor_min,
            self.patient_factor_max,
            self.negative_class_multiplier,
            self.hard_negative_multiplier,
            self.max_sample_weight,
        )
        if not all(np.isfinite(finite_values)):
            raise ValueError("hard-negative weighting settings must be finite")
        if not 0 < self.patient_balance_exponent <= 1:
            raise ValueError("patient balance exponent must be in (0, 1]")
        if (
            self.patient_factor_min <= 0
            or self.patient_factor_max < self.patient_factor_min
            or self.negative_class_multiplier <= 0
            or self.hard_negative_multiplier <= 0
            or self.max_sample_weight <= 0
        ):
            raise ValueError("hard-negative weighting bounds must be positive and ordered")


@dataclass(frozen=True)
class SparseTrainingScoreV2:
    row_indices: np.ndarray
    probabilities: np.ndarray
    audit: Mapping[str, object]


@dataclass(frozen=True)
class HardNegativeFineTunePlanV2:
    plan: TrainingSamplePlan
    candidate_negative_rows: np.ndarray
    hard_negative_rows: np.ndarray
    background_negative_rows: np.ndarray
    audit: Mapping[str, object]


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _sha256_axis(value: np.ndarray, dtype: str) -> str:
    canonical = np.asarray(value, dtype=np.dtype(dtype))
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def model_state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def parameter_partition_sha256_v2(model: torch.nn.Module) -> dict[str, object]:
    """Hash frozen local-encoder and trainable remainder tensors separately."""

    frozen_digest = hashlib.sha256()
    remainder_digest = hashlib.sha256()
    frozen_parameters = 0
    remainder_parameters = 0
    for name, value in sorted(model.named_parameters()):
        target = (
            frozen_digest
            if name.startswith("stem.") or name.startswith("conv_blocks.")
            else remainder_digest
        )
        target.update(name.encode("utf-8"))
        target.update(value.detach().to("cpu").contiguous().numpy().tobytes())
        if name.startswith("stem.") or name.startswith("conv_blocks."):
            frozen_parameters += value.numel()
        else:
            remainder_parameters += value.numel()
    return {
        "local_encoder_sha256": frozen_digest.hexdigest(),
        "remainder_sha256": remainder_digest.hexdigest(),
        "local_encoder_parameters": int(frozen_parameters),
        "remainder_parameters": int(remainder_parameters),
    }


def freeze_local_encoder_v2(model: torch.nn.Module) -> dict[str, object]:
    """Freeze only the convolutional stem/blocks for conservative warm-start."""

    matched = 0
    for name, parameter in model.named_parameters():
        frozen = name.startswith("stem.") or name.startswith("conv_blocks.")
        parameter.requires_grad_(not frozen)
        if frozen:
            matched += parameter.numel()
    if matched <= 0:
        raise ValueError("CNN+Transformer model has no local encoder to freeze")
    audit = parameter_partition_sha256_v2(model)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if trainable <= 0 or trainable != audit["remainder_parameters"]:
        raise RuntimeError("local-encoder freeze left an invalid trainable partition")
    return {
        "schema_version": "cnn_transformer_local_encoder_freeze_v2",
        "frozen_prefixes": ["stem.", "conv_blocks."],
        "frozen_parameters": int(matched),
        "trainable_parameters": int(trainable),
        "before": audit,
    }


def _record_map(store: object) -> dict[int, Mapping[str, object]]:
    records: dict[int, Mapping[str, object]] = {}
    for expected, record in enumerate(store.records):
        code = int(record["record_code"])
        if code != expected or code in records:
            raise ValueError("record metadata code/order is invalid")
        records[code] = record
    return records


def score_training_rows_causal_v2(
    model: torch.nn.Module,
    store: object,
    row_indices: Sequence[int] | np.ndarray,
    source: SampleSliceSource,
    *,
    allowed_patient_codes: set[int] | frozenset[int],
    forbidden_patient_codes: set[int] | frozenset[int],
    batch_size: int = 8,
    max_rows: int = 10_000,
) -> SparseTrainingScoreV2:
    """Score a sparse inner-training row axis with exact endpoint-only reads."""

    if (
        isinstance(batch_size, bool)
        or isinstance(max_rows, bool)
        or not isinstance(batch_size, int)
        or not isinstance(max_rows, int)
        or batch_size <= 0
        or max_rows <= 0
    ):
        raise ValueError("sparse teacher scoring resource settings are invalid")
    rows = np.asarray(row_indices)
    if (
        rows.ndim != 1
        or rows.size == 0
        or not np.issubdtype(rows.dtype, np.integer)
        or np.any((rows < 0) | (rows >= len(store.labels)))
    ):
        raise ValueError("sparse teacher row axis is invalid")
    rows = rows.astype(np.int64, copy=False)
    if np.unique(rows).size != rows.size:
        raise ValueError("sparse teacher row axis must be unique")
    if rows.size > max_rows:
        raise ValueError("sparse teacher row axis exceeds its resource cap")
    allowed = {int(value) for value in allowed_patient_codes}
    forbidden = {int(value) for value in forbidden_patient_codes}
    if not allowed or allowed & forbidden:
        raise ValueError("sparse teacher patient partitions are invalid")
    row_patients = np.asarray(store.patient_codes[rows], dtype=np.int64)
    if np.any(np.isin(row_patients, np.fromiter(sorted(forbidden), dtype=np.int64))):
        raise ValueError("sparse teacher row belongs to a forbidden patient")
    if not np.isin(row_patients, np.fromiter(sorted(allowed), dtype=np.int64)).all():
        raise ValueError("sparse teacher row is outside the allowed patient partition")
    if np.any(np.asarray(store.labels[rows], dtype=np.int8) != 0):
        raise ValueError("sparse teacher rows must all be negative")

    records = _record_map(store)
    record_axis = np.asarray(store.record_codes[rows], dtype=np.int64)
    order = np.lexsort((rows, record_axis))
    ordered_rows = rows[order]
    inverse = np.empty(rows.size, dtype=np.int64)
    inverse[order] = np.arange(rows.size, dtype=np.int64)
    ordered_probabilities = np.empty(rows.size, dtype=np.float32)
    device = next(model.parameters()).device
    fingerprints = hashlib.sha256()
    max_batch_observed = 0
    was_training = bool(model.training)
    model.eval()
    batch_rows: list[int] = []
    batch_signal: list[np.ndarray] = []
    batch_valid: list[np.ndarray] = []
    batch_lead: list[np.ndarray] = []

    def flush() -> None:
        nonlocal max_batch_observed
        if not batch_rows:
            return
        max_batch_observed = max(max_batch_observed, len(batch_rows))
        signal = torch.from_numpy(np.stack(batch_signal)).to(device)
        valid = torch.from_numpy(np.stack(batch_valid)).to(device)
        lead = torch.from_numpy(np.stack(batch_lead)).to(device)
        with torch.no_grad():
            logits = model(signal, lead, valid)
            probabilities = torch.sigmoid(logits).detach().to("cpu", torch.float32).numpy()
        if probabilities.shape != (len(batch_rows),) or not np.isfinite(probabilities).all():
            raise RuntimeError("sparse teacher produced invalid probabilities")
        start = flush.output_offset
        ordered_probabilities[start : start + len(batch_rows)] = probabilities
        flush.output_offset += len(batch_rows)
        batch_rows.clear()
        batch_signal.clear()
        batch_valid.clear()
        batch_lead.clear()

    flush.output_offset = 0  # type: ignore[attr-defined]
    try:
        for row in ordered_rows.tolist():
            code = int(store.record_codes[row])
            if code not in records:
                raise ValueError("sparse teacher row references an unknown record")
            end_float = (
                float(store.starts[row]) + float(model.config.decision_seconds)
            ) * int(model.config.sample_rate_hz)
            if not np.isfinite(end_float) or end_float != round(end_float):
                raise ValueError("sparse teacher endpoint does not map to an exact sample")
            endpoint = construct_endpoint_input(model, records[code], int(round(end_float)), source)
            if endpoint.end_sample != int(round(end_float)):
                raise RuntimeError("sparse teacher source read crossed its endpoint")
            fingerprints.update(endpoint.edf_sha256.encode("ascii"))
            batch_rows.append(row)
            batch_signal.append(endpoint.signal)
            batch_valid.append(endpoint.valid_mask)
            batch_lead.append(endpoint.lead_mask)
            if len(batch_rows) >= batch_size:
                flush()
        flush()
    finally:
        model.train(was_training)
    if flush.output_offset != rows.size:  # type: ignore[attr-defined]
        raise RuntimeError("sparse teacher did not score its complete row axis")
    probabilities = ordered_probabilities[inverse]
    if probabilities.shape != rows.shape or not np.isfinite(probabilities).all():
        raise RuntimeError("sparse teacher output restoration failed")
    row_copy = _readonly(rows.astype(np.int64, copy=True))
    probability_copy = _readonly(probabilities.astype(np.float32, copy=True))
    return SparseTrainingScoreV2(
        row_indices=row_copy,
        probabilities=probability_copy,
        audit={
            "schema_version": "cnn_transformer_sparse_teacher_score_v2",
            "partition": "inner_train_base_negative_plan_only",
            "row_count": int(rows.size),
            "row_sha256": _sha256_axis(row_copy, "<i8"),
            "probability_sha256": _sha256_axis(probability_copy, "<f4"),
            "source_sha256": fingerprints.hexdigest(),
            "source_reads": int(rows.size),
            "batch_size": int(batch_size),
            "max_batch_rows_observed": int(max_batch_observed),
            "future_dependency_samples": 0,
            "inner_held_scores_used_for_training": False,
            "outer_held_rows_used": False,
            "candidate_gate_used": False,
            "xgboost_scores_used": False,
            "tcn_accessed": False,
        },
    )


def _record_bounds(record_codes: np.ndarray) -> dict[int, tuple[int, int]]:
    if record_codes.ndim != 1 or record_codes.size == 0:
        raise ValueError("record timeline is empty")
    boundaries = np.flatnonzero(np.diff(record_codes) != 0) + 1
    groups = np.split(np.arange(record_codes.size, dtype=np.int64), boundaries)
    result: dict[int, tuple[int, int]] = {}
    for group in groups:
        code = int(record_codes[group[0]])
        if code in result or not np.all(record_codes[group] == code):
            raise ValueError("record timeline is not contiguous")
        result[code] = (int(group[0]), int(group[-1]) + 1)
    if sorted(result) != list(range(len(result))):
        raise ValueError("record timeline codes are not dense and ordered")
    return result


def _safe_candidate_mask(
    labels: np.ndarray,
    record_codes: np.ndarray,
    candidate_rows: np.ndarray,
    *,
    pre_seconds: int,
    post_seconds: int,
) -> np.ndarray:
    bounds = _record_bounds(record_codes)
    safe = np.ones(candidate_rows.size, dtype=bool)
    candidate_record = record_codes[candidate_rows]
    for code in np.unique(candidate_record).tolist():
        start, stop = bounds[int(code)]
        local_labels = labels[start:stop]
        changes = np.diff(np.pad(local_labels, (1, 1), constant_values=0))
        event_starts = np.flatnonzero(changes == 1)
        event_stops = np.flatnonzero(changes == -1)
        if event_starts.size != event_stops.size:
            raise RuntimeError("event guard run extraction failed")
        positions = np.flatnonzero(candidate_record == int(code))
        rows = candidate_rows[positions]
        for event_start, event_stop in zip(event_starts.tolist(), event_stops.tolist()):
            guard_start = max(start, start + int(event_start) - pre_seconds)
            guard_stop = min(stop, start + int(event_stop) + post_seconds)
            safe[positions[(rows >= guard_start) & (rows < guard_stop)]] = False
    return safe


def _stable_rank(seed: int, patient: int, row: int) -> bytes:
    return hashlib.sha256(f"{seed}:{patient}:{row}".encode("ascii")).digest()


def _select_hard_for_patient(
    rows: np.ndarray,
    probabilities: np.ndarray,
    record_codes: np.ndarray,
    *,
    quota: int,
    record_cap: int,
    spacing: int,
) -> list[int]:
    by_record: dict[int, list[tuple[int, float]]] = {}
    for row, probability in zip(rows.tolist(), probabilities.tolist()):
        by_record.setdefault(int(record_codes[row]), []).append((int(row), float(probability)))
    for values in by_record.values():
        values.sort(key=lambda item: (-item[1], item[0]))
    selected: list[int] = []
    selected_by_record: dict[int, list[int]] = {}

    # First pass takes at most one row per record, ordered by each record's
    # strongest candidate.  This prevents one noisy record dominating a patient.
    first = sorted(
        ((values[0][0], values[0][1], code) for code, values in by_record.items()),
        key=lambda item: (-item[1], item[0]),
    )
    for row, _probability, code in first:
        selected.append(int(row))
        selected_by_record[code] = [int(row)]
        if len(selected) >= quota:
            return selected

    remaining = sorted(
        (
            (row, probability, code)
            for code, values in by_record.items()
            for row, probability in values[1:]
        ),
        key=lambda item: (-item[1], item[0]),
    )
    for row, _probability, code in remaining:
        local = selected_by_record.setdefault(code, [])
        if len(local) >= record_cap:
            continue
        if spacing and any(abs(row - previous) < spacing for previous in local):
            continue
        local.append(int(row))
        selected.append(int(row))
        if len(selected) >= quota:
            break
    return selected


def _select_background_for_patient(
    rows: np.ndarray,
    record_codes: np.ndarray,
    *,
    patient: int,
    quota: int,
    seed: int,
) -> list[int]:
    ordered = sorted(
        (int(row) for row in rows.tolist()),
        key=lambda row: (_stable_rank(seed, patient, row), row),
    )
    first: list[int] = []
    remaining: list[int] = []
    seen_records: set[int] = set()
    for row in ordered:
        code = int(record_codes[row])
        if code not in seen_records:
            seen_records.add(code)
            first.append(row)
        else:
            remaining.append(row)
    return (first + remaining)[:quota]


def _imbalance(counts: np.ndarray) -> float:
    values = np.asarray(counts, dtype=np.float64)
    if values.size == 0 or np.any(values <= 0):
        raise ValueError("patient count imbalance requires positive counts")
    return float(np.max(values) / np.min(values))


def build_patient_balanced_hard_negative_plan_v2(
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    outer_folds: np.ndarray,
    *,
    base_plan: TrainingSamplePlan,
    candidate_negative_rows: np.ndarray,
    candidate_probabilities: np.ndarray,
    train_patient_codes: set[int] | frozenset[int],
    held_patient_codes: set[int] | frozenset[int],
    config: HardNegativeFineTuneConfigV2 = HardNegativeFineTuneConfigV2(),
) -> HardNegativeFineTunePlanV2:
    """Build a sparse, patient-capped warm-start fine-tuning plan."""

    columns = [
        np.asarray(labels),
        np.asarray(patient_codes),
        np.asarray(record_codes),
        np.asarray(outer_folds),
    ]
    if any(column.ndim != 1 for column in columns) or len({column.size for column in columns}) != 1:
        raise ValueError("hard-negative timeline columns must be aligned vectors")
    if columns[0].size == 0 or not np.isin(columns[0], (0, 1)).all():
        raise ValueError("hard-negative labels must be nonempty and binary")
    labels_i = columns[0].astype(np.int8, copy=False)
    patient_i = columns[1].astype(np.int64, copy=False)
    record_i = columns[2].astype(np.int64, copy=False)
    outer_i = columns[3].astype(np.int64, copy=False)
    if np.any(patient_i < 0) or np.any(record_i < 0) or np.any((outer_i < 0) | (outer_i > 4)):
        raise ValueError("hard-negative identity or fold timeline is invalid")
    _record_bounds(record_i)

    train = {int(value) for value in train_patient_codes}
    held = {int(value) for value in held_patient_codes}
    if not train or not held or train & held:
        raise ValueError("hard-negative train/held patient sets are invalid")
    if not isinstance(base_plan, TrainingSamplePlan):
        raise TypeError("hard-negative base plan must be a TrainingSamplePlan")
    base_rows = np.asarray(base_plan.row_indices)
    base_weights = np.asarray(base_plan.sample_weights)
    if (
        base_rows.ndim != 1
        or base_weights.shape != base_rows.shape
        or base_rows.size == 0
        or not np.issubdtype(base_rows.dtype, np.integer)
        or np.any((base_rows < 0) | (base_rows >= labels_i.size))
        or np.unique(base_rows).size != base_rows.size
        or not np.isfinite(base_weights).all()
        or np.any(base_weights <= 0)
    ):
        raise ValueError("hard-negative base plan is invalid")
    base_rows = base_rows.astype(np.int64, copy=False)
    base_patients = patient_i[base_rows]
    if np.any(np.isin(base_patients, np.fromiter(sorted(held), dtype=np.int64))):
        raise ValueError("hard-negative base plan contains a held patient")
    if not np.isin(base_patients, np.fromiter(sorted(train), dtype=np.int64)).all():
        raise ValueError("hard-negative base plan contains a non-training patient")
    positive_mask = labels_i[base_rows] == 1
    positive_rows = base_rows[positive_mask]
    positive_weights = base_weights[positive_mask].astype(np.float32, copy=False)
    base_negative_rows = base_rows[~positive_mask]
    if positive_rows.size == 0 or base_negative_rows.size == 0:
        raise ValueError("hard-negative base plan must contain both classes")

    candidate_rows = np.asarray(candidate_negative_rows)
    probabilities = np.asarray(candidate_probabilities)
    if (
        candidate_rows.ndim != 1
        or probabilities.ndim != 1
        or candidate_rows.shape != probabilities.shape
        or not np.issubdtype(candidate_rows.dtype, np.integer)
        or np.unique(candidate_rows).size != candidate_rows.size
    ):
        raise ValueError("hard-negative candidate rows/probabilities are invalid")
    candidate_rows = candidate_rows.astype(np.int64, copy=False)
    probabilities = probabilities.astype(np.float32, copy=False)
    if candidate_rows.size > config.max_candidate_rows:
        raise ValueError("hard-negative candidate resource cap exceeded")
    if np.any((candidate_rows < 0) | (candidate_rows >= labels_i.size)):
        raise ValueError("hard-negative candidate row is outside the timeline")
    if np.any(labels_i[candidate_rows] != 0):
        raise ValueError("hard-negative candidate axis must contain only negative rows")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("hard-negative candidate probabilities must be finite in [0, 1]")
    if not np.array_equal(np.sort(candidate_rows), np.sort(base_negative_rows)):
        raise ValueError("hard-negative candidates must equal the exact base negative axis")
    if np.any(np.isin(patient_i[candidate_rows], np.fromiter(sorted(held), dtype=np.int64))):
        raise ValueError("hard-negative candidate axis contains a held patient")

    safe = _safe_candidate_mask(
        labels_i,
        record_i,
        candidate_rows,
        pre_seconds=config.pre_event_guard_seconds,
        post_seconds=config.post_event_guard_seconds,
    )
    hard_rows: list[int] = []
    background_rows: list[int] = []
    no_safe_patients: list[int] = []
    for patient in sorted(train):
        positions = np.flatnonzero((patient_i[candidate_rows] == patient) & safe)
        if positions.size == 0:
            if np.any(patient_i[candidate_rows] == patient):
                no_safe_patients.append(patient)
            continue
        local_rows = candidate_rows[positions]
        local_probabilities = probabilities[positions]
        selected_hard = _select_hard_for_patient(
            local_rows,
            local_probabilities,
            record_i,
            quota=config.hard_negative_per_patient,
            record_cap=config.max_hard_negative_per_record,
            spacing=config.min_hard_negative_spacing_seconds,
        )
        hard_rows.extend(selected_hard)
        remaining = local_rows[~np.isin(local_rows, np.asarray(selected_hard, dtype=np.int64))]
        background_rows.extend(
            _select_background_for_patient(
                remaining,
                record_i,
                patient=patient,
                quota=config.background_negative_per_patient,
                seed=config.seed,
            )
        )
    hard = np.asarray(hard_rows, dtype=np.int64)
    background = np.asarray(background_rows, dtype=np.int64)
    if hard.size == 0 or background.size == 0:
        raise RuntimeError("hard-negative selection produced an empty negative stratum")
    if (
        np.unique(hard).size != hard.size
        or np.unique(background).size != background.size
        or np.intersect1d(hard, background).size
        or np.any(labels_i[hard] != 0)
        or np.any(labels_i[background] != 0)
    ):
        raise RuntimeError("hard-negative selection produced invalid or duplicate rows")
    hard_counts = np.unique(patient_i[hard], return_counts=True)[1]
    background_counts = np.unique(patient_i[background], return_counts=True)[1]
    if (
        np.max(hard_counts) > config.hard_negative_per_patient
        or np.max(background_counts) > config.background_negative_per_patient
    ):
        raise RuntimeError("hard-negative patient quota was exceeded")
    for code in np.unique(record_i[hard]).tolist():
        rows = hard[record_i[hard] == int(code)]
        if rows.size > config.max_hard_negative_per_record:
            raise RuntimeError("hard-negative record quota was exceeded")
        if config.min_hard_negative_spacing_seconds and rows.size > 1:
            ordered = np.sort(rows)
            if np.any(np.diff(ordered) < config.min_hard_negative_spacing_seconds):
                raise RuntimeError("hard-negative record spacing was violated")

    output_rows = np.concatenate((positive_rows, background, hard)).astype(np.int64, copy=False)
    if output_rows.size > config.max_finetune_rows:
        raise ValueError("hard-negative fine-tune plan exceeds its resource cap")
    if np.unique(output_rows).size != output_rows.size:
        raise RuntimeError("hard-negative fine-tune plan contains duplicate rows")
    raw_weights = np.concatenate(
        (
            positive_weights,
            np.full(background.size, config.negative_class_multiplier, dtype=np.float32),
            np.full(
                hard.size,
                config.negative_class_multiplier * config.hard_negative_multiplier,
                dtype=np.float32,
            ),
        )
    ).astype(np.float64, copy=False)
    output_labels = labels_i[output_rows]
    output_patients = patient_i[output_rows]
    factors = np.ones(output_rows.size, dtype=np.float64)
    class_audits: dict[int, dict[str, float | int]] = {}
    all_patient_factors: list[float] = []
    for label in (0, 1):
        class_mask = output_labels == label
        codes, counts = np.unique(output_patients[class_mask], return_counts=True)
        if counts.size == 0:
            raise RuntimeError("patient-balanced plan lost a class")
        median = float(np.median(counts))
        effective_counts: list[float] = []
        for patient, count in zip(codes.tolist(), counts.tolist()):
            factor = float(
                np.clip(
                    (median / float(count)) ** config.patient_balance_exponent,
                    config.patient_factor_min,
                    config.patient_factor_max,
                )
            )
            positions = class_mask & (output_patients == int(patient))
            factors[positions] = factor
            all_patient_factors.append(factor)
            effective_counts.append(float(count) * factor)
        class_audits[label] = {
            "patients": int(codes.size),
            "rows": int(np.sum(counts)),
            "median_rows_per_patient": median,
            "count_imbalance_before": _imbalance(counts),
            "count_imbalance_after": _imbalance(np.asarray(effective_counts)),
        }
    weights = np.clip(raw_weights * factors, 0.5, config.max_sample_weight).astype(np.float32)
    if not np.isfinite(weights).all() or np.any(weights <= 0) or np.max(weights) > config.max_sample_weight:
        raise RuntimeError("patient-balanced weights are invalid")
    plan = TrainingSamplePlan(
        row_indices=_readonly(output_rows.copy()),
        sample_weights=_readonly(weights.copy()),
        provenance=tuple(base_plan.provenance)
        + (
            "sparse_teacher_inner_train_base_negative_plan_v2",
            "per_patient_hard_and_background_caps_v2",
            "sqrt_patient_balance_with_clipping_v2",
            "warm_start_frozen_local_encoder_only_v2",
            "no_inner_held_score_training_input_v2",
            "no_xgboost_candidate_gate_v2",
        ),
    )
    audit: dict[str, object] = {
        "schema_version": "cnn_transformer_patient_balanced_hard_negative_plan_v2",
        "candidate_scope": "inner_train_base_negative_plan_only",
        "candidate_rows": int(candidate_rows.size),
        "candidate_row_sha256": _sha256_axis(candidate_rows, "<i8"),
        "candidate_probability_sha256": _sha256_axis(probabilities, "<f4"),
        "guard_excluded_negative_rows": int(np.count_nonzero(~safe)),
        "patients_with_no_safe_negative": int(len(no_safe_patients)),
        "patients_with_no_safe_negative_sha256": hashlib.sha256(
            np.asarray(no_safe_patients, dtype="<i8").tobytes(order="C")
        ).hexdigest(),
        "base_positive_rows": int(positive_rows.size),
        "base_negative_rows": int(base_negative_rows.size),
        "hard_negative_rows": int(hard.size),
        "background_negative_rows": int(background.size),
        "fine_tune_rows": int(output_rows.size),
        "positive_rows_preserved": bool(
            np.array_equal(np.sort(output_rows[output_labels == 1]), np.sort(positive_rows))
        ),
        "patient_balance_exponent": float(config.patient_balance_exponent),
        "patient_factor_range": {
            "minimum": float(min(all_patient_factors)),
            "maximum": float(max(all_patient_factors)),
        },
        "positive_patient_count_imbalance_before": class_audits[1]["count_imbalance_before"],
        "positive_patient_count_imbalance_after": class_audits[1]["count_imbalance_after"],
        "negative_patient_count_imbalance_before": class_audits[0]["count_imbalance_before"],
        "negative_patient_count_imbalance_after": class_audits[0]["count_imbalance_after"],
        "sample_weight": {
            "minimum": float(np.min(weights)),
            "maximum": float(np.max(weights)),
            "mean": float(np.mean(weights)),
        },
        "config": {
            field: getattr(config, field)
            for field in config.__dataclass_fields__
        },
        "inner_held_scores_used_for_training": False,
        "outer_held_rows_used": False,
        "candidate_gate_used": False,
        "xgboost_scores_used": False,
        "tcn_accessed": False,
    }
    return HardNegativeFineTunePlanV2(
        plan=plan,
        candidate_negative_rows=_readonly(candidate_rows.copy()),
        hard_negative_rows=_readonly(hard.copy()),
        background_negative_rows=_readonly(background.copy()),
        audit=audit,
    )


__all__ = [
    "HardNegativeFineTuneConfigV2",
    "HardNegativeFineTunePlanV2",
    "SparseTrainingScoreV2",
    "build_patient_balanced_hard_negative_plan_v2",
    "freeze_local_encoder_v2",
    "model_state_sha256",
    "parameter_partition_sha256_v2",
    "score_training_rows_causal_v2",
]
