"""Single-outer diagnostic helpers for pure ConvNeXt1D dense detection.

The helpers are independent of candidate scores.  Sampled training reads end at
the current decision time, while evaluation scores every complete second of
each selected record and uses the shared causal alarm implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from typing import Mapping, Protocol, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    FrozenEndToEndThreshold,
    TrainingSamplePlan,
    freeze_inner_oof_threshold,
    scan_record_dense,
)
from .metrics import event_metrics, probability_metrics, window_metrics
from .postprocessing import AlarmConfig, Interval, build_alarm_intervals
from .postprocessing import _merge_intervals, _positive_runs, causal_vote


class SampleSliceSource(Protocol):
    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]: ...


class DenseRecordSource(Protocol):
    def read_record(
        self, record: Mapping[str, object]
    ) -> tuple[np.ndarray, np.ndarray, str]: ...


class HybridSignalSource:
    """Authenticated local packed records plus a one-record EDF fallback cache."""

    def __init__(
        self,
        base_source: object,
        *,
        base_record_codes: set[int],
        base_edf_sha256: Mapping[int, str],
        fallback_reader,
    ) -> None:
        if not base_record_codes or set(base_edf_sha256) != set(base_record_codes):
            raise ValueError("hybrid base record/fingerprint universe is invalid")
        self.base_source = base_source
        self.base_record_codes = set(int(value) for value in base_record_codes)
        self.base_edf_sha256 = {
            int(code): _full_sha256(digest, "base EDF fingerprint")
            for code, digest in base_edf_sha256.items()
        }
        if not callable(fallback_reader):
            raise ValueError("hybrid fallback reader must be callable")
        self.fallback_reader = fallback_reader
        self._cached_code: int | None = None
        self._cached_signal: np.ndarray | None = None
        self._cached_mask: np.ndarray | None = None
        self._cached_sha: str | None = None
        self.base_slice_reads = 0
        self.base_record_reads = 0
        self.fallback_record_reads = 0
        self._closed = False

    @staticmethod
    def _identity(record: Mapping[str, object]) -> tuple[str, str]:
        return str(record["patient_id"]), str(record["record_id"])

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("hybrid signal source is closed")

    def _fallback(
        self, record: Mapping[str, object]
    ) -> tuple[np.ndarray, np.ndarray, str]:
        self._ensure_open()
        code = int(record["record_code"])
        if self._cached_code != code:
            signal, metadata = self.fallback_reader(record)
            values = np.asarray(signal, dtype=np.float32)
            mask = np.asarray(metadata.get("lead_mask"), dtype=np.float32)
            if values.ndim != 2 or values.shape[0] != 8 or values.shape[1] <= 0:
                raise ValueError("hybrid fallback signal shape is invalid")
            if mask.shape != (8,) or not np.isin(mask, (0, 1)).all() or not mask.any():
                raise ValueError("hybrid fallback lead mask is invalid")
            sha = _full_sha256(metadata.get("edf_sha256", ""), "fallback EDF fingerprint")
            self._cached_code = code
            self._cached_signal = np.ascontiguousarray(values)
            self._cached_mask = mask.copy()
            self._cached_sha = sha
            self.fallback_record_reads += 1
        assert self._cached_signal is not None
        assert self._cached_mask is not None
        assert self._cached_sha is not None
        return self._cached_signal, self._cached_mask, self._cached_sha

    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]:
        self._ensure_open()
        code = int(record["record_code"])
        if not 0 <= int(start) < int(stop):
            raise ValueError("hybrid signal slice bounds are invalid")
        if code in self.base_record_codes:
            key = self._identity(record)
            values = self.base_source.read_slice(key, int(start), int(stop))
            mask = np.asarray(self.base_source.lead_masks[key], dtype=np.float32)
            self.base_slice_reads += 1
            return values, mask.copy(), self.base_edf_sha256[code]
        values, mask, digest = self._fallback(record)
        if int(stop) > values.shape[1]:
            raise ValueError("hybrid fallback slice exceeds its record")
        return (
            np.array(values[:, int(start) : int(stop)], dtype=np.float32, copy=True),
            mask.copy(),
            digest,
        )

    def read_record(
        self, record: Mapping[str, object]
    ) -> tuple[np.ndarray, np.ndarray, str]:
        self._ensure_open()
        code = int(record["record_code"])
        if code in self.base_record_codes:
            key = self._identity(record)
            values = self.base_source[key]
            mask = np.asarray(self.base_source.lead_masks[key], dtype=np.float32)
            self.base_record_reads += 1
            return values, mask.copy(), self.base_edf_sha256[code]
        values, mask, digest = self._fallback(record)
        return np.array(values, dtype=np.float32, copy=True), mask.copy(), digest

    def close(self) -> None:
        if not self._closed:
            close = getattr(self.base_source, "close", None)
            if callable(close):
                close()
            self._cached_code = None
            self._cached_signal = None
            self._cached_mask = None
            self._cached_sha = None
            self._closed = True

    def __enter__(self) -> "HybridSignalSource":
        self._ensure_open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _model_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def filter_sample_plan_to_record_codes(
    plan: TrainingSamplePlan,
    record_codes: np.ndarray,
    allowed_record_codes: set[int],
) -> TrainingSamplePlan:
    records = np.asarray(record_codes)
    if records.ndim != 1 or not allowed_record_codes:
        raise ValueError("record axis and allowed record universe must be nonempty")
    rows = np.asarray(plan.row_indices, dtype=np.int64)
    weights = np.asarray(plan.sample_weights, dtype=np.float32)
    if rows.ndim != 1 or weights.shape != rows.shape or np.any((rows < 0) | (rows >= records.size)):
        raise ValueError("sample plan is outside the record axis")
    keep = np.isin(records[rows], np.fromiter(sorted(allowed_record_codes), dtype=np.int64))
    if not keep.any():
        raise ValueError("allowed record universe removes every sampled row")
    return TrainingSamplePlan(
        row_indices=_readonly(np.asarray(rows[keep], dtype=np.int64)),
        sample_weights=_readonly(np.asarray(weights[keep], dtype=np.float32)),
        provenance=tuple(plan.provenance)
        + ("nonpromotable_authenticated_packed_training_record_subset",),
    )


def _record_by_code(store: object) -> dict[int, Mapping[str, object]]:
    result: dict[int, Mapping[str, object]] = {}
    for expected, record in enumerate(store.records):
        code = int(record["record_code"])
        if code != expected or code in result:
            raise ValueError("record metadata code/order is invalid")
        result[code] = record
    return result


def train_model_from_sample_plan(
    model: CausalConvNeXt1DEndToEnd,
    store: object,
    plan: TrainingSamplePlan,
    source: SampleSliceSource,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
) -> dict[str, object]:
    if (
        isinstance(epochs, bool)
        or isinstance(batch_size, bool)
        or epochs <= 0
        or batch_size <= 0
        or learning_rate <= 0
        or weight_decay < 0
    ):
        raise ValueError("single-fold training configuration is invalid")
    torch.manual_seed(int(seed))
    records = _record_by_code(store)
    rows = np.asarray(plan.row_indices, dtype=np.int64)
    weights = np.asarray(plan.sample_weights, dtype=np.float32)
    if rows.ndim != 1 or weights.shape != rows.shape or rows.size == 0:
        raise ValueError("single-fold training sample plan is empty or misaligned")
    if np.any((rows < 0) | (rows >= len(store.labels))):
        raise ValueError("single-fold training row is outside the timeline")
    record_axis = np.asarray(store.record_codes[rows], dtype=np.int64)
    order = np.lexsort((rows, record_axis))
    rows = rows[order]
    weights = weights[order]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    initial_sha = _model_sha256(model)
    history = model.config.history_seconds * model.config.sample_rate_hz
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
        signal_tensor = torch.from_numpy(np.stack(input_buffer))
        valid_tensor = torch.from_numpy(np.stack(valid_buffer))
        lead_tensor = torch.from_numpy(np.stack(lead_buffer))
        labels_tensor = torch.as_tensor(label_buffer, dtype=torch.float32)
        weights_tensor = torch.as_tensor(weight_buffer, dtype=torch.float32)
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
        losses.append(float(loss.detach()))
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
            record = records[code]
            end_float = (float(store.starts[row]) + 1.0) * model.config.sample_rate_hz
            if not np.isfinite(end_float) or end_float != round(end_float):
                raise ValueError("timeline decision does not map exactly to the sample rate")
            end = int(round(end_float))
            if not 0 < end <= int(record["windows"]) * model.config.sample_rate_hz:
                raise ValueError("timeline decision is outside its record")
            start = max(0, end - history)
            values, lead_mask, edf_sha = source.read_slice(record, start, end)
            values = np.asarray(values, dtype=np.float32)
            lead_mask = np.asarray(lead_mask, dtype=np.float32)
            if values.shape != (model.config.channels, end - start):
                raise ValueError("signal slice shape disagrees with requested causal history")
            if lead_mask.shape != (model.config.channels,) or not np.isin(lead_mask, (0, 1)).all():
                raise ValueError("signal slice lead mask is invalid")
            fingerprint = _full_sha256(edf_sha, "training EDF fingerprint")
            padded = np.zeros((model.config.channels, history), dtype=np.float32)
            valid = np.zeros(history, dtype=np.float32)
            padded[:, -(end - start) :] = values
            valid[-(end - start) :] = 1.0
            input_buffer.append(padded)
            valid_buffer.append(valid)
            lead_buffer.append(lead_mask.copy())
            label_buffer.append(float(store.labels[row]))
            weight_buffer.append(float(weight))
            fingerprints.append(fingerprint)
            masked_leads += int(np.count_nonzero(lead_mask == 0))
            if len(input_buffer) >= batch_size:
                flush()
        flush()
    final_sha = _model_sha256(model)
    if initial_sha == final_sha or not losses or not np.isfinite(losses).all():
        raise RuntimeError("single-fold training did not produce a valid model update")
    return {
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
        "sample_source_sha256": hashlib.sha256(
            json.dumps(fingerprints, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "sampling_provenance": list(plan.provenance),
    }


@dataclass(frozen=True)
class DenseScoreResult:
    row_indices: np.ndarray
    probabilities: np.ndarray
    record_codes: tuple[int, ...]
    patient_codes: tuple[int, ...]
    source_sha256: str
    future_dependency_samples: int


def score_records_dense(
    model: CausalConvNeXt1DEndToEnd,
    store: object,
    patient_codes: set[int],
    source: DenseRecordSource,
    *,
    chunk_seconds: int,
) -> DenseScoreResult:
    if not patient_codes:
        raise ValueError("dense scoring patient set must be nonempty")
    records = [
        record for record in store.records
        if int(record["patient_code"]) in patient_codes
    ]
    if not records:
        raise ValueError("dense scoring patient set contains no records")
    rows: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    fingerprints: list[str] = []
    record_output: list[int] = []
    observed_patients: set[int] = set()
    for record in records:
        values, lead_mask, edf_sha = source.read_record(record)
        values = np.asarray(values, dtype=np.float32)
        expected_samples = int(record["windows"]) * model.config.sample_rate_hz
        if values.shape != (model.config.channels, expected_samples):
            raise ValueError("dense signal record shape disagrees with timeline")
        output = scan_record_dense(
            model,
            values,
            np.asarray(lead_mask, dtype=np.float32),
            chunk_seconds=chunk_seconds,
        )
        if output.shape != (int(record["windows"]),):
            raise RuntimeError("dense scoring did not cover every record second")
        start = int(record["row_start"])
        stop = int(record["row_stop"])
        if stop - start != output.size:
            raise RuntimeError("dense output/timeline row coverage differs")
        rows.append(np.arange(start, stop, dtype=np.int64))
        probabilities.append(np.asarray(output, dtype=np.float32))
        fingerprints.append(_full_sha256(edf_sha, "scoring EDF fingerprint"))
        record_output.append(int(record["record_code"]))
        observed_patients.add(int(record["patient_code"]))
    if observed_patients != set(patient_codes):
        raise RuntimeError("dense scoring did not cover the requested patient universe")
    row_axis = np.concatenate(rows)
    score_axis = np.concatenate(probabilities)
    if np.any(np.diff(row_axis) <= 0) or not np.isfinite(score_axis).all():
        raise RuntimeError("dense scoring axis is not complete, ordered, and finite")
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


def _finite_metric_dict(metrics: object) -> dict[str, object]:
    result = metrics.to_dict()
    latency = result.get("median_detection_latency_seconds")
    if latency is not None and not np.isfinite(float(latency)):
        result["median_detection_latency_seconds"] = None
    return result


def _duration_stratified_metrics(
    truth: Sequence[Interval],
    alarms: Sequence[Interval],
    durations: Mapping[str, float],
    early_detection_tolerance_seconds: float,
) -> dict[str, dict[str, object]]:
    def stratum(event: Interval) -> str:
        duration = event.end_seconds - event.start_seconds
        if duration <= 10:
            return "le_10"
        if duration <= 30:
            return "10_30"
        if duration <= 60:
            return "30_60"
        return "gt_60"

    result: dict[str, dict[str, object]] = {}
    for key in ("le_10", "10_30", "30_60", "gt_60"):
        selected = [event for event in truth if stratum(event) == key]
        ignored = [event for event in truth if stratum(event) != key]
        metrics = event_metrics(
            selected,
            alarms,
            durations,
            early_detection_tolerance_seconds,
            ignored_events=ignored,
        )
        result[key] = _finite_metric_dict(metrics)
    return result


def evaluate_timeline_partition(
    store: object,
    row_indices: np.ndarray,
    probabilities: np.ndarray,
    *,
    true_events: Sequence[Interval],
    alarm_config: AlarmConfig,
    early_detection_tolerance_seconds: float,
) -> dict[str, object]:
    rows = np.asarray(row_indices, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    if rows.ndim != 1 or scores.shape != rows.shape or rows.size == 0:
        raise ValueError("partition rows/probabilities must be aligned and nonempty")
    if np.any(np.diff(rows) <= 0) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("partition rows/probabilities are unordered or invalid")
    selected_codes = set(int(value) for value in np.unique(store.record_codes[rows]))
    selected_records = [
        record for record in store.records
        if int(record["record_code"]) in selected_codes
    ]
    expected_rows = np.concatenate([
        np.arange(int(record["row_start"]), int(record["row_stop"]), dtype=np.int64)
        for record in selected_records
    ])
    if not np.array_equal(rows, expected_rows):
        raise ValueError("partition must cover complete independently reset records")
    record_tokens = np.asarray(store.record_codes[rows])
    starts = np.asarray(store.starts[rows], dtype=np.float64)
    labels = np.asarray(store.labels[rows], dtype=np.int8)
    durations = {
        str(int(record["record_code"])): float(record["duration_seconds"])
        for record in selected_records
    }
    truth = sorted(
        [event for event in true_events if event.record_id in durations]
    )
    alarms = build_alarm_intervals(
        scores,
        np.zeros(scores.shape, dtype=np.float32),
        record_tokens,
        starts,
        1.0,
        config=alarm_config,
    )
    overall = event_metrics(
        truth,
        alarms,
        durations,
        early_detection_tolerance_seconds,
    )
    patient_rows: list[dict[str, object]] = []
    for patient_code in sorted(
        int(value) for value in np.unique(store.patient_codes[rows])
    ):
        patient_records = [
            record for record in selected_records
            if int(record["patient_code"]) == patient_code
        ]
        patient_tokens = {str(int(record["record_code"])) for record in patient_records}
        patient_duration = {token: durations[token] for token in patient_tokens}
        patient_event = [event for event in truth if event.record_id in patient_tokens]
        patient_alarm = [alarm for alarm in alarms if alarm.record_id in patient_tokens]
        patient_metrics = event_metrics(
            patient_event,
            patient_alarm,
            patient_duration,
            early_detection_tolerance_seconds,
        )
        patient_rows.append({
            "patient_id": str(patient_records[0]["patient_id"]),
            "records": len(patient_records),
            **_finite_metric_dict(patient_metrics),
        })
    return {
        "event": _finite_metric_dict(overall),
        "window": window_metrics(labels, scores >= alarm_config.seizure_threshold).to_dict(),
        "probability": probability_metrics(
            labels, scores, threshold=alarm_config.seizure_threshold
        ).to_dict(),
        "duration_strata": _duration_stratified_metrics(
            truth,
            alarms,
            durations,
            early_detection_tolerance_seconds,
        ),
        "per_patient": patient_rows,
        "alarms": [asdict(alarm) for alarm in alarms],
        "records": len(selected_records),
        "timeline_rows": int(rows.size),
        "candidate_rows": None,
        "candidate_policy": "none_full_timeline_dense_scan",
        "decision_time_semantics": "one_second_window_end_strictly_causal",
    }


def _alarms_from_complete_records(
    store: object,
    rows: np.ndarray,
    scores: np.ndarray,
    config: AlarmConfig,
) -> tuple[list[Interval], dict[str, float], list[Mapping[str, object]]]:
    rows = np.asarray(rows, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if (
        rows.ndim != 1
        or scores.shape != rows.shape
        or rows.size == 0
        or np.any(np.diff(rows) <= 0)
        or np.any((rows < 0) | (rows >= len(store.record_codes)))
    ):
        raise ValueError("threshold axis must be ordered, aligned, and in bounds")
    selected_codes = set(int(value) for value in np.unique(store.record_codes[rows]))
    selected_records = [
        record for record in store.records
        if int(record["record_code"]) in selected_codes
    ]
    expected_rows = np.concatenate([
        np.arange(int(record["row_start"]), int(record["row_stop"]), dtype=np.int64)
        for record in selected_records
    ])
    if not np.array_equal(rows, expected_rows):
        raise ValueError("threshold axis must cover complete independently reset records")
    durations = {
        str(int(record["record_code"])): float(record["duration_seconds"])
        for record in selected_records
    }
    alarms: list[Interval] = []
    cursor = 0
    for record in selected_records:
        count = int(record["windows"])
        local_scores = scores[cursor : cursor + count]
        local_starts = np.asarray(
            store.starts[int(record["row_start"]) : int(record["row_stop"])],
            dtype=np.float64,
        )
        adjusted = local_scores  # artifact suppression is fixed to zero.
        raw = adjusted >= config.seizure_threshold
        voted = causal_vote(raw, config.vote_window, config.votes_required)
        intervals = _positive_runs(
            str(int(record["record_code"])), local_starts, voted, 1.0
        )
        intervals = _merge_intervals(intervals, config.merge_gap_seconds)
        intervals = [
            interval for interval in intervals
            if interval.end_seconds - interval.start_seconds >= config.min_alarm_seconds
        ]
        accepted: list[Interval] = []
        for interval in intervals:
            if accepted:
                eligible = accepted[-1].end_seconds + config.refractory_seconds
                interval = (
                    Interval(
                        interval.record_id,
                        max(interval.start_seconds, eligible),
                        interval.end_seconds,
                    )
                    if interval.end_seconds > eligible
                    else None
                )
            if (
                interval is not None
                and interval.end_seconds - interval.start_seconds
                >= config.min_alarm_seconds
            ):
                accepted.append(interval)
        alarms.extend(accepted)
        cursor += count
    if cursor != scores.size:
        raise RuntimeError("complete-record alarm scan did not consume every score")
    return sorted(alarms), durations, selected_records


def freeze_threshold_from_inner_oof(
    store: object,
    row_indices: np.ndarray,
    probabilities: np.ndarray,
    *,
    true_events: Sequence[Interval],
    thresholds: Sequence[float],
    outer_fold: int,
    provenance_sha256: str,
    minimum_event_sensitivity: float,
    base_alarm_config: AlarmConfig,
    early_detection_tolerance_seconds: float,
) -> tuple[FrozenEndToEndThreshold, AlarmConfig, list[dict[str, float]]]:
    rows = np.asarray(row_indices, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    if rows.ndim != 1 or scores.shape != rows.shape or rows.size == 0:
        raise ValueError("inner OOF rows/probabilities must be aligned and nonempty")
    if base_alarm_config.artifact_suppression != 0.0:
        raise ValueError("pure end-to-end threshold selection cannot use artifact scores")
    candidates = sorted({float(value) for value in thresholds})
    if not candidates or not np.isfinite(candidates).all() or candidates[0] < 0 or candidates[-1] > 1:
        raise ValueError("inner OOF threshold grid is invalid")
    selected_codes = set(int(value) for value in np.unique(store.record_codes[rows]))
    truth = [event for event in true_events if int(event.record_id) in selected_codes]
    metric_rows: list[dict[str, float]] = []
    for threshold in candidates:
        config = replace(base_alarm_config, seizure_threshold=threshold)
        alarms, durations, _records = _alarms_from_complete_records(
            store, rows, scores, config
        )
        metrics = event_metrics(
            truth,
            alarms,
            durations,
            early_detection_tolerance_seconds,
        )
        metric_rows.append({
            "threshold": threshold,
            "event_sensitivity": float(metrics.event_sensitivity),
            "false_alarms_per_hour": float(metrics.false_alarms_per_hour),
            "duty_cycle": float(metrics.alarm_duty_cycle),
        })
    frozen = freeze_inner_oof_threshold(
        metric_rows,
        outer_fold=outer_fold,
        inner_folds=(0, 1, 2, 3),
        source_split="train",
        outer_held_accessed=False,
        provenance_sha256=provenance_sha256,
        minimum_event_sensitivity=minimum_event_sensitivity,
    )
    return frozen, replace(base_alarm_config, seizure_threshold=frozen.value), metric_rows


__all__ = [
    "DenseScoreResult",
    "HybridSignalSource",
    "evaluate_timeline_partition",
    "filter_sample_plan_to_record_codes",
    "freeze_threshold_from_inner_oof",
    "score_records_dense",
    "train_model_from_sample_plan",
]
