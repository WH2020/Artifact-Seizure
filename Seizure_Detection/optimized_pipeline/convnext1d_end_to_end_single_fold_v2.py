"""Corrected single-fold helpers for pure dense ConvNeXt1D detection.

Version 2 keeps the full-record scoring contracts from v1, but fixes two
causal alignment details:

* sampled endpoint training includes the complete analytical left context and
  the endpoint sample itself; and
* an output for the one-second window starting at ``t`` can only create an
  alarm from ``t + 1`` onward, when that decision is actually available.

There is deliberately no record-subset sample-plan filter in this module.
Training consumes the supplied full plan and the signal source must serve every
referenced record.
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
)
from .convnext1d_end_to_end_single_fold import (
    DenseScoreResult,
    HybridSignalSource,
    score_records_dense,
)
from .metrics import event_metrics, probability_metrics, window_metrics
from .postprocessing import AlarmConfig, Interval, _merge_intervals, causal_vote


class SampleSliceSource(Protocol):
    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]: ...


@dataclass(frozen=True)
class EndpointInput:
    """Fixed-size, record-bounded input ending at one exclusive sample index."""

    signal: np.ndarray
    valid_mask: np.ndarray
    lead_mask: np.ndarray
    edf_sha256: str
    start_sample: int
    end_sample: int


def _readonly(value: np.ndarray) -> np.ndarray:
    value.flags.writeable = False
    return value


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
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


def construct_endpoint_input(
    model: CausalConvNeXt1DEndToEnd,
    record: Mapping[str, object],
    end_sample: int,
    source: SampleSliceSource,
) -> EndpointInput:
    """Build the exact causal tensor used for one endpoint training loss.

    ``end_sample`` is exclusive.  Therefore the last included sample is
    ``end_sample - 1`` and the source is never asked for a future sample.
    """

    if isinstance(end_sample, bool) or int(end_sample) != end_sample:
        raise ValueError("endpoint sample must be an integer")
    end = int(end_sample)
    total = int(record["windows"]) * model.config.sample_rate_hz
    if not 0 < end <= total:
        raise ValueError("timeline decision is outside its record")
    input_samples = model.required_left_context_samples + 1
    if input_samples <= 0:
        raise RuntimeError("model analytical context is invalid")
    start = max(0, end - input_samples)
    values, lead_mask, edf_sha = source.read_slice(record, start, end)
    values = np.asarray(values, dtype=np.float32)
    lead_mask = np.asarray(lead_mask, dtype=np.float32)
    count = end - start
    if values.shape != (model.config.channels, count):
        raise ValueError("signal slice shape disagrees with requested causal context")
    if (
        lead_mask.shape != (model.config.channels,)
        or not np.isfinite(lead_mask).all()
        or not np.isin(lead_mask, (0, 1)).all()
        or not bool(lead_mask.any())
    ):
        raise ValueError("signal slice lead mask is invalid")
    active = lead_mask.astype(bool)
    if not np.isfinite(values[active]).all():
        raise ValueError("active signal slice samples must be finite")

    signal = np.zeros((model.config.channels, input_samples), dtype=np.float32)
    valid = np.zeros(input_samples, dtype=np.float32)
    signal[:, -count:] = values
    valid[-count:] = 1.0
    return EndpointInput(
        signal=_readonly(signal),
        valid_mask=_readonly(valid),
        lead_mask=_readonly(lead_mask.copy()),
        edf_sha256=_full_sha256(edf_sha, "training EDF fingerprint"),
        start_sample=start,
        end_sample=end,
    )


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
    """Train directly from a full timeline plan with endpoint-only reads."""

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
    if (
        np.any((rows < 0) | (rows >= len(store.labels)))
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError("single-fold training plan contains invalid rows or weights")
    record_axis = np.asarray(store.record_codes[rows], dtype=np.int64)
    order = np.lexsort((rows, record_axis))
    rows = rows[order]
    weights = weights[order]

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    initial_sha = _model_sha256(model)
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
    for _epoch in range(int(epochs)):
        for row, weight in zip(rows.tolist(), weights.tolist()):
            code = int(store.record_codes[row])
            if code not in records:
                raise ValueError("sample plan references an unknown record")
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
        "endpoint_input_samples": int(model.required_left_context_samples + 1),
        "training_signal_coverage": "full_plan",
        "sample_source_sha256": hashlib.sha256(
            json.dumps(fingerprints, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "sampling_provenance": list(plan.provenance),
    }


def _complete_record_axis(
    store: object, rows: np.ndarray
) -> tuple[list[Mapping[str, object]], dict[str, float]]:
    if (
        rows.ndim != 1
        or rows.size == 0
        or np.any(np.diff(rows) <= 0)
        or np.any((rows < 0) | (rows >= len(store.record_codes)))
    ):
        raise ValueError("partition axis must be ordered, nonempty, and in bounds")
    selected_codes = set(int(value) for value in np.unique(store.record_codes[rows]))
    selected_records = [
        record
        for record in store.records
        if int(record["record_code"]) in selected_codes
    ]
    expected_rows = np.concatenate(
        [
            np.arange(
                int(record["row_start"]), int(record["row_stop"]), dtype=np.int64
            )
            for record in selected_records
        ]
    )
    if not np.array_equal(rows, expected_rows):
        raise ValueError("partition must cover complete independently reset records")
    durations = {
        str(int(record["record_code"])): float(record["duration_seconds"])
        for record in selected_records
    }
    if any(not np.isfinite(value) or value <= 0 for value in durations.values()):
        raise ValueError("record duration is invalid")
    return selected_records, durations


def _decision_runs(
    record_id: str,
    decision_times: np.ndarray,
    decisions: np.ndarray,
    record_end_seconds: float,
) -> list[Interval]:
    positive = np.flatnonzero(np.asarray(decisions, dtype=bool))
    if positive.size == 0:
        return []
    boundaries = np.flatnonzero(np.diff(positive) != 1)
    run_starts = np.concatenate(([positive[0]], positive[boundaries + 1]))
    run_ends = np.concatenate((positive[boundaries], [positive[-1]]))
    result: list[Interval] = []
    for first, last in zip(run_starts.tolist(), run_ends.tolist()):
        start = float(decision_times[first])
        end = min(float(decision_times[last]) + 1.0, float(record_end_seconds))
        # The final decision can be available exactly at record end.  It has no
        # record-local duration and must not manufacture a post-record alarm.
        if end > start:
            result.append(Interval(record_id, start, end))
    return result


def alarms_from_complete_records(
    store: object,
    row_indices: np.ndarray,
    probabilities: np.ndarray,
    config: AlarmConfig,
) -> tuple[list[Interval], dict[str, float], list[Mapping[str, object]]]:
    """Convert complete-record scores to record-clipped availability-time alarms."""

    rows = np.asarray(row_indices, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.shape != rows.shape or not np.isfinite(scores).all() or np.any(
        (scores < 0) | (scores > 1)
    ):
        raise ValueError("partition probabilities must be aligned and in [0, 1]")
    if config.artifact_suppression != 0.0:
        raise ValueError("pure end-to-end alarms cannot use artifact suppression")
    selected_records, durations = _complete_record_axis(store, rows)

    alarms: list[Interval] = []
    cursor = 0
    for record in selected_records:
        count = int(record["windows"])
        local_scores = scores[cursor : cursor + count]
        local_starts = np.asarray(
            store.starts[int(record["row_start"]) : int(record["row_stop"])],
            dtype=np.float64,
        )
        if (
            local_scores.shape != (count,)
            or local_starts.shape != (count,)
            or not np.isfinite(local_starts).all()
            or np.any(np.diff(local_starts) <= 0)
        ):
            raise ValueError("record timeline is incomplete or nonmonotonic")
        decision_times = local_starts + 1.0
        raw = local_scores >= config.seizure_threshold
        voted = causal_vote(raw, config.vote_window, config.votes_required)
        record_id = str(int(record["record_code"]))
        intervals = _decision_runs(
            record_id, decision_times, voted, durations[record_id]
        )
        intervals = _merge_intervals(intervals, config.merge_gap_seconds)
        intervals = [
            interval
            for interval in intervals
            if interval.end_seconds - interval.start_seconds
            >= config.min_alarm_seconds
        ]
        accepted: list[Interval] = []
        for interval in intervals:
            if accepted:
                eligible = accepted[-1].end_seconds + config.refractory_seconds
                start = max(interval.start_seconds, eligible)
                interval = (
                    Interval(interval.record_id, start, interval.end_seconds)
                    if interval.end_seconds > start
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
    if any(
        alarm.start_seconds < 0
        or alarm.end_seconds > durations[alarm.record_id]
        or alarm.end_seconds <= alarm.start_seconds
        for alarm in alarms
    ):
        raise RuntimeError("alarm escaped its record boundary")
    return sorted(alarms), durations, selected_records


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
        result[key] = _finite_metric_dict(
            event_metrics(
                selected,
                alarms,
                durations,
                early_detection_tolerance_seconds,
                ignored_events=ignored,
            )
        )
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
    alarms, durations, selected_records = alarms_from_complete_records(
        store, rows, scores, alarm_config
    )
    truth = sorted(event for event in true_events if event.record_id in durations)
    labels = np.asarray(store.labels[rows], dtype=np.int8)
    overall = event_metrics(
        truth, alarms, durations, early_detection_tolerance_seconds
    )
    patient_rows: list[dict[str, object]] = []
    for patient_code in sorted(
        int(value) for value in np.unique(store.patient_codes[rows])
    ):
        patient_records = [
            record
            for record in selected_records
            if int(record["patient_code"]) == patient_code
        ]
        patient_tokens = {
            str(int(record["record_code"])) for record in patient_records
        }
        patient_metrics = event_metrics(
            [event for event in truth if event.record_id in patient_tokens],
            [alarm for alarm in alarms if alarm.record_id in patient_tokens],
            {token: durations[token] for token in patient_tokens},
            early_detection_tolerance_seconds,
        )
        patient_rows.append(
            {
                "patient_id": str(patient_records[0]["patient_id"]),
                "records": len(patient_records),
                **_finite_metric_dict(patient_metrics),
            }
        )
    return {
        "event": _finite_metric_dict(overall),
        "window": window_metrics(
            labels, scores >= alarm_config.seizure_threshold
        ).to_dict(),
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
        "decision_time_semantics": "window_end_available_time_no_backfill",
    }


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
    allow_diagnostic_fallback: bool = False,
) -> tuple[FrozenEndToEndThreshold, AlarmConfig, list[dict[str, float]]]:
    rows = np.asarray(row_indices, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    if rows.ndim != 1 or scores.shape != rows.shape or rows.size == 0:
        raise ValueError("inner OOF rows/probabilities must be aligned and nonempty")
    if base_alarm_config.artifact_suppression != 0.0:
        raise ValueError("pure end-to-end threshold selection cannot use artifact scores")
    candidates = sorted({float(value) for value in thresholds})
    if (
        not candidates
        or not np.isfinite(candidates).all()
        or candidates[0] < 0
        or candidates[-1] > 1
    ):
        raise ValueError("inner OOF threshold grid is invalid")
    selected_codes = set(int(value) for value in np.unique(store.record_codes[rows]))
    truth = [event for event in true_events if int(event.record_id) in selected_codes]
    metric_rows: list[dict[str, float]] = []
    for threshold in candidates:
        config = replace(base_alarm_config, seizure_threshold=threshold)
        alarms, durations, _records = alarms_from_complete_records(
            store, rows, scores, config
        )
        metrics = event_metrics(
            truth, alarms, durations, early_detection_tolerance_seconds
        )
        metric_rows.append(
            {
                "threshold": threshold,
                "event_sensitivity": float(metrics.event_sensitivity),
                "false_alarms_per_hour": float(metrics.false_alarms_per_hour),
                "duty_cycle": float(metrics.alarm_duty_cycle),
            }
        )
    try:
        frozen = freeze_inner_oof_threshold(
            metric_rows,
            outer_fold=outer_fold,
            inner_folds=(0, 1, 2, 3),
            source_split="train",
            outer_held_accessed=False,
            provenance_sha256=provenance_sha256,
            minimum_event_sensitivity=minimum_event_sensitivity,
        )
    except ValueError as error:
        if (
            not allow_diagnostic_fallback
            or str(error)
            != "inner-OOF threshold gate has no sensitivity-feasible setting"
        ):
            raise
        selected = max(
            metric_rows,
            key=lambda row: (
                row["event_sensitivity"],
                -row["false_alarms_per_hour"],
                -row["duty_cycle"],
                row["threshold"],
            ),
        )
        frozen = FrozenEndToEndThreshold(
            value=float(selected["threshold"]),
            outer_fold=int(outer_fold),
            inner_folds=(0, 1, 2, 3),
            source_split="train",
            provenance_sha256=str(provenance_sha256).lower(),
            minimum_event_sensitivity=float(minimum_event_sensitivity),
            selection_policy=(
                "diagnostic_max_sensitivity_then_min_fa_h_duty_then_max_threshold_v2"
            ),
            selected_metrics=dict(selected),
        )
    return frozen, replace(
        base_alarm_config, seizure_threshold=frozen.value
    ), metric_rows


__all__ = [
    "DenseScoreResult",
    "EndpointInput",
    "HybridSignalSource",
    "alarms_from_complete_records",
    "construct_endpoint_input",
    "evaluate_timeline_partition",
    "freeze_threshold_from_inner_oof",
    "score_records_dense",
    "train_model_from_sample_plan",
]
