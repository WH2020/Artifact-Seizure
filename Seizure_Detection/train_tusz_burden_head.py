"""Train a patient-balanced 460-D soft seizure-occupancy burden head.

The existing v7 branch remains the event detector. This experiment reuses its
causal 460-D feature schema but trains a separate model for per-second seizure
occupancy. A development-frozen occupancy threshold converts calibrated scores
to full-timeline evidence for the trailing five-minute burden window. The v7
event evidence and gate80 candidate runs are not inputs to this burden head.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

try:
    from .optimized_pipeline.burden import (
        BurdenConfig,
        Notification,
        build_burden_notifications,
        build_burden_trace,
        build_soft_burden_trace,
        notification_reference_metrics,
    )
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.enhanced_features import _spatial_features
    from .optimized_pipeline.modeling import (
        _positive_probability,
        create_xgboost_classifier,
    )
    from .train_tusz_official_baseline import (
        _batch_identity,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
    from .train_tusz_sequential_confirmation import (
        FEATURE_DIM,
        FEATURE_SCHEMA_ID,
        SOURCE_FEATURE_SCHEMA_ID,
        _long_events,
        _short_events,
        _subset_rows,
        assert_disjoint_split_patients,
        merge_event_rows,
    )
except ImportError:
    from optimized_pipeline.burden import (
        BurdenConfig,
        Notification,
        build_burden_notifications,
        build_burden_trace,
        build_soft_burden_trace,
        notification_reference_metrics,
    )
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.enhanced_features import _spatial_features
    from optimized_pipeline.modeling import (
        _positive_probability,
        create_xgboost_classifier,
    )
    from train_tusz_official_baseline import (
        _batch_identity,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
    from train_tusz_sequential_confirmation import (
        FEATURE_DIM,
        FEATURE_SCHEMA_ID,
        SOURCE_FEATURE_SCHEMA_ID,
        _long_events,
        _short_events,
        _subset_rows,
        assert_disjoint_split_patients,
        merge_event_rows,
    )


BURDEN_HEAD_SCHEMA_ID = "full_timeline_occupancy460_v2"
BURDEN_LEVELS = (0.1, 0.3, 0.9)
CROSSING_TOLERANCES_SECONDS = (10.0, 60.0, 300.0)
SHORT_EVENT_MAX_SECONDS = 10.0
SOURCE_DEPENDENCIES = (
    "optimized_pipeline/burden.py",
    "optimized_pipeline/calibration.py",
    "optimized_pipeline/contracts.py",
    "optimized_pipeline/enhanced_features.py",
    "optimized_pipeline/modeling.py",
    "train_tusz_official_baseline.py",
    "train_tusz_sequential_confirmation.py",
)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v7-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-dev-events-csv")
    parser.add_argument("--eval-events-csv")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--maximum-rows-per-patient", type=int, default=500)
    parser.add_argument("--minimum-positive-rows-per-patient", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--inference-chunk-rows", type=int, default=25000)
    parser.add_argument(
        "--positive-weight-multipliers",
        type=float,
        nargs="+",
        default=(1.0, 3.0, 10.0),
    )
    parser.add_argument(
        "--occupancy-thresholds",
        type=float,
        nargs="+",
        default=(0.05, 0.075, 0.085, 0.1, 0.12, 0.15, 0.2, 0.3),
    )
    return parser.parse_args()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _source_dependency_fingerprints():
    root = Path(__file__).resolve().parent
    return {
        relative: _fingerprint(root / relative)
        for relative in SOURCE_DEPENDENCIES
    }


def _resolved_manifest_input(manifest, name):
    item = manifest["inputs"][name]
    path = Path(item["path"])
    if not path.exists():
        raise FileNotFoundError(f"upstream input is unavailable: {path}")
    if _fingerprint(path)["sha256"] != item["sha256"]:
        raise ValueError(f"upstream input fingerprint changed: {name}")
    return path


def _validated_event_file(path, allowed_splits):
    path = Path(path).resolve()
    allowed_splits = set(allowed_splits)
    if not path.exists():
        raise FileNotFoundError(f"event file is unavailable: {path}")
    observed = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "split" not in reader.fieldnames:
            raise ValueError("event CSV does not contain a split column")
        for row in reader:
            observed.add(str(row["split"]).strip())
    unexpected = observed - allowed_splits
    if unexpected:
        raise ValueError(f"event file contains disallowed splits: {sorted(unexpected)}")
    if not observed:
        raise ValueError("event file contains no rows")
    return path


def _choice(indices, count, rng):
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size <= count:
        return indices
    return np.sort(rng.choice(indices, size=count, replace=False))


def sample_patient_occupancy_rows(
    labels,
    patient_ids,
    maximum_rows_per_patient=500,
    minimum_positive_rows_per_patient=100,
    random_state=42,
):
    """Sample patients equally while preserving their occupancy prevalence.

    Positive rows may be oversampled to retain morphology diversity. Inverse
    sampling weights restore each patient's original positive/negative ratio,
    and every patient contributes the same total optimization weight.
    """

    labels = np.asarray(labels)
    patient_ids = np.asarray(patient_ids).astype(str)
    if labels.ndim != 1 or patient_ids.shape != labels.shape:
        raise ValueError("labels and patient_ids must be aligned vectors")
    if not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("occupancy labels must be -1, 0, or 1")
    if maximum_rows_per_patient < 2:
        raise ValueError("maximum_rows_per_patient must be at least 2")
    if minimum_positive_rows_per_patient < 1:
        raise ValueError("minimum_positive_rows_per_patient must be positive")

    rng = np.random.default_rng(random_state)
    valid_indices = np.flatnonzero(labels >= 0)
    if valid_indices.size == 0:
        raise ValueError("no labeled train rows remain after ignoring events")
    grouped_order = valid_indices[
        np.argsort(patient_ids[valid_indices], kind="stable")
    ]
    boundaries = np.flatnonzero(
        patient_ids[grouped_order][1:] != patient_ids[grouped_order][:-1]
    ) + 1
    patient_groups = np.split(grouped_order, boundaries)
    selected_parts = []
    row_weights = {}
    patient_summaries = []
    for patient in patient_groups:
        patient_id = str(patient_ids[patient[0]])
        positive = patient[labels[patient] == 1]
        negative = patient[labels[patient] == 0]
        total = patient.size
        target = min(total, maximum_rows_per_patient)
        if positive.size and negative.size:
            proportional = int(round(target * positive.size / total))
            positive_count = min(
                positive.size,
                target - 1,
                max(1, minimum_positive_rows_per_patient, proportional),
            )
            negative_count = min(negative.size, target - positive_count)
            if positive_count + negative_count < target:
                remaining = target - positive_count - negative_count
                extra_positive = min(positive.size - positive_count, remaining)
                positive_count += extra_positive
                remaining -= extra_positive
                negative_count += min(negative.size - negative_count, remaining)
        elif positive.size:
            positive_count, negative_count = target, 0
        else:
            positive_count, negative_count = 0, target

        selected_positive = _choice(positive, positive_count, rng)
        selected_negative = _choice(negative, negative_count, rng)
        selected = np.concatenate((selected_positive, selected_negative))
        if selected.size == 0:
            continue
        selected_parts.append(selected)
        if selected_positive.size:
            value = positive.size / (selected_positive.size * total)
            row_weights.update({int(index): value for index in selected_positive})
        if selected_negative.size:
            value = negative.size / (selected_negative.size * total)
            row_weights.update({int(index): value for index in selected_negative})
        patient_summaries.append({
            "patient_id": patient_id,
            "full_rows": int(total),
            "full_positive_rows": int(positive.size),
            "sampled_rows": int(selected.size),
            "sampled_positive_rows": int(selected_positive.size),
        })

    if not selected_parts:
        raise ValueError("no train rows remain after patient sampling")
    selected = np.sort(np.concatenate(selected_parts))
    weights = np.asarray([row_weights[int(index)] for index in selected], dtype=float)
    weights *= selected.size / weights.sum()
    sampled_labels = labels[selected]
    if np.unique(sampled_labels).size != 2:
        raise ValueError("sampled train rows must contain both classes")
    summary = {
        "patients": len(patient_summaries),
        "full_rows": int(np.sum(labels >= 0)),
        "full_positive_rows": int(np.sum(labels == 1)),
        "ignored_rows": int(np.sum(labels == -1)),
        "sampled_rows": int(selected.size),
        "sampled_positive_rows": int(np.sum(sampled_labels == 1)),
        "maximum_rows_per_patient": int(maximum_rows_per_patient),
        "minimum_positive_rows_per_patient": int(minimum_positive_rows_per_patient),
        "effective_positive_weight": float(weights[sampled_labels == 1].sum()),
        "effective_negative_weight": float(weights[sampled_labels == 0].sum()),
        "per_patient": patient_summaries,
    }
    return selected, weights, summary


def patient_equal_weights(labels, patient_ids):
    """Return natural-prevalence row weights with equal patient totals."""

    labels = np.asarray(labels)
    patient_ids = np.asarray(patient_ids).astype(str)
    if labels.ndim != 1 or patient_ids.shape != labels.shape:
        raise ValueError("labels and patient_ids must be aligned vectors")
    valid = labels >= 0
    indices = np.flatnonzero(valid)
    if indices.size == 0 or np.unique(labels[indices]).size != 2:
        raise ValueError("weighted calibration requires both classes")
    weights = np.zeros(labels.size, dtype=float)
    grouped_order = indices[np.argsort(patient_ids[indices], kind="stable")]
    boundaries = np.flatnonzero(
        patient_ids[grouped_order][1:] != patient_ids[grouped_order][:-1]
    ) + 1
    for patient in np.split(grouped_order, boundaries):
        weights[patient] = 1.0 / patient.size
    weights *= indices.size / weights[indices].sum()
    return weights


def load_full_timeline(path, expected_split, frozen_protocol=None):
    if expected_split == "eval" and frozen_protocol is None:
        raise RuntimeError("eval timeline may only be loaded after protocol freeze")
    batch = WindowBatch.from_npz(path)
    if batch.feature_schema_id != SOURCE_FEATURE_SCHEMA_ID:
        raise ValueError(f"{expected_split} source feature schema is incompatible")
    if not np.isclose(batch.window_seconds, 1.0, atol=1e-9, rtol=0.0):
        raise ValueError("occupancy head requires one-second source windows")
    return batch


def full_timeline_labels(batch, merged_events):
    """Keep official occupancy labels and ignore rows from short episodes."""

    labels = np.asarray(batch.labels, dtype=np.int8).copy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("official source labels must be binary")
    short_by_record = {}
    for interval in _short_events(merged_events, SHORT_EVENT_MAX_SECONDS):
        short_by_record.setdefault(interval.record_id, []).append(interval)
    for record_id, intervals in short_by_record.items():
        indices = np.flatnonzero(batch.record_ids == record_id)
        for interval in intervals:
            starts = batch.starts_seconds[indices]
            overlap = np.minimum(
                starts + batch.window_seconds, interval.end_seconds
            ) - np.maximum(starts, interval.start_seconds)
            labels[indices[overlap + 1e-9 >= 0.5 * batch.window_seconds]] = -1
    return labels


def prepare_causal_history(batch):
    """Precompute record- and gap-local lower bounds for 2/5-second history."""

    if batch.size == 0:
        raise ValueError("source batch must not be empty")
    indices = np.arange(batch.size, dtype=np.int64)
    same_stream = (
        (batch.patient_ids[1:] == batch.patient_ids[:-1])
        & (batch.record_ids[1:] == batch.record_ids[:-1])
    )
    if np.any(np.diff(batch.starts_seconds)[same_stream] <= 0):
        raise ValueError("source window starts must increase within each record")
    boundary = np.ones(batch.size, dtype=bool)
    boundary[1:] = (
        (batch.patient_ids[1:] != batch.patient_ids[:-1])
        | (batch.record_ids[1:] != batch.record_ids[:-1])
        | (np.diff(batch.starts_seconds) > 1.000001)
        | (np.diff(batch.starts_seconds) <= 0)
    )
    segment_start = np.maximum.accumulate(np.where(boundary, indices, 0))
    return {
        2: np.maximum(segment_start, indices - 1),
        5: np.maximum(segment_start, indices - 4),
    }


def extract_timeline_features(batch, source_indices, history_lower=None):
    """Vectorized equivalent of the established causal 460-D extractor."""

    source_indices = np.asarray(source_indices, dtype=np.int64)
    if (
        source_indices.ndim != 1
        or np.any(source_indices < 0)
        or np.any(source_indices >= batch.size)
    ):
        raise ValueError("source_indices are invalid")
    history_lower = history_lower or prepare_causal_history(batch)
    current = batch.features[source_indices].astype(np.float32, copy=False)
    output = np.empty((source_indices.size, FEATURE_DIM), dtype=np.float32)
    output[:, :80] = current
    cursor = 80
    for history_seconds in (2, 5):
        lower = history_lower[history_seconds][source_indices]
        total = np.zeros((source_indices.size, 80), dtype=np.float64)
        squared = np.zeros_like(total)
        count = np.zeros(source_indices.size, dtype=np.float64)
        for offset in range(history_seconds):
            previous = source_indices - offset
            valid = previous >= lower
            values = batch.features[previous[valid]].astype(np.float64, copy=False)
            total[valid] += values
            squared[valid] += values * values
            count[valid] += 1.0
        mean = total / count[:, None]
        variance = np.maximum(squared / count[:, None] - mean * mean, 0.0)
        output[:, cursor : cursor + 80] = mean
        output[:, cursor + 80 : cursor + 160] = np.sqrt(variance)
        cursor += 160
    output[:, cursor:] = _spatial_features(current)
    if not np.isfinite(output).all():
        raise ValueError("timeline features are non-finite")
    return output


def score_full_timeline(model, batch, chunk_rows=25000):
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    history = prepare_causal_history(batch)
    probability = np.empty(batch.size, dtype=np.float32)
    for first in range(0, batch.size, chunk_rows):
        last = min(first + chunk_rows, batch.size)
        features = extract_timeline_features(
            batch, np.arange(first, last, dtype=np.int64), history
        )
        probability[first:last] = _positive_probability(model, features)
    return probability


def _duration_identity(path):
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    durations = {}
    record_patients = {}
    for source_id, duration in source.items():
        parts = str(source_id).split("::")
        if len(parts) < 3:
            raise ValueError(f"cannot parse duration identity: {source_id}")
        patient_id = "::".join(parts[:2])
        record_id = "::".join(parts[2:])
        if record_id in durations:
            raise ValueError(f"record is not globally unique: {record_id}")
        durations[record_id] = float(duration)
        record_patients[record_id] = patient_id
    return durations, record_patients


def _accuracy(predicted, truth):
    if len(predicted) != len(truth):
        raise ValueError("predicted and truth burden grids differ")
    errors = np.empty(len(predicted), dtype=float)
    for index, (left, right) in enumerate(zip(predicted, truth)):
        if (
            left.record_id != right.record_id
            or left.available_at_seconds != right.available_at_seconds
        ):
            raise ValueError("predicted and truth burden points are not aligned")
        errors[index] = left.burden_fraction - right.burden_fraction
    return {
        "points": int(errors.size),
        "absolute_error_sum": float(np.abs(errors).sum()),
        "squared_error_sum": float(np.square(errors).sum()),
        "error_sum": float(errors.sum()),
        "mae": float(np.mean(np.abs(errors))) if errors.size else None,
        "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors.size else None,
        "bias": float(np.mean(errors)) if errors.size else None,
    }


def _crossing_metrics(reference, predicted, recording_hours):
    primary = notification_reference_metrics(reference, predicted, 10.0)
    return {
        **primary,
        "error_escalations_per_hour": (
            primary["false_predicted_notifications"] / recording_hours
            if recording_hours > 0
            else None
        ),
        "matching_tolerance_seconds": 10.0,
        "tolerance_sensitivity_analysis": {
            f"{value:g}s": notification_reference_metrics(
                reference, predicted, value
            )
            for value in CROSSING_TOLERANCES_SECONDS
        },
    }


def _probability_diagnostics(labels, probabilities):
    labels = np.asarray(labels)
    valid = labels >= 0
    probability = np.asarray(probabilities, dtype=float)[valid]
    target = labels[valid].astype(float)
    clipped = np.clip(probability, 1e-8, 1.0 - 1e-8)
    return {
        "rows": int(target.size),
        "positive_rows": int(target.sum()),
        "mean_probability": float(probability.mean()),
        "mean_positive_probability": float(probability[target == 1].mean()),
        "mean_negative_probability": float(probability[target == 0].mean()),
        "brier_score": float(np.mean(np.square(probability - target))),
        "log_loss": float(
            -np.mean(target * np.log(clipped) + (1.0 - target) * np.log(1.0 - clipped))
        ),
    }


def evaluate_burden_head(
    batch,
    target_labels,
    probabilities,
    durations,
    record_patients,
    merged_events,
    config,
    diagnostic_probabilities=None,
):
    long_events = _long_events(merged_events, SHORT_EVENT_MAX_SECONDS)
    probability = np.asarray(probabilities, dtype=float)
    if probability.shape != (batch.size,):
        raise ValueError("occupancy probabilities must align with the full timeline")
    events_by_record = {}
    for interval in long_events:
        events_by_record.setdefault(interval.record_id, []).append(interval)

    predicted_notifications = {
        f"burden_{int(level * 100)}pct": [] for level in BURDEN_LEVELS
    }
    truth_notifications = {
        f"burden_{int(level * 100)}pct": [] for level in BURDEN_LEVELS
    }
    patient_sums = {
        patient_id: {
            "points": 0,
            "absolute_error_sum": 0.0,
            "squared_error_sum": 0.0,
            "error_sum": 0.0,
        }
        for patient_id in set(record_patients.values())
    }

    boundaries = np.flatnonzero(batch.record_ids[1:] != batch.record_ids[:-1]) + 1
    record_groups = np.split(np.arange(batch.size), boundaries)
    seen_records = set()
    for indices in record_groups:
        record_id = str(batch.record_ids[indices[0]])
        patient_id = str(batch.patient_ids[indices[0]])
        if record_id in seen_records:
            raise ValueError(f"record is not contiguous: {record_id}")
        seen_records.add(record_id)
        if record_id not in durations or record_patients[record_id] != patient_id:
            raise ValueError(f"timeline identity is absent from durations: {record_id}")
        step_count = int(np.floor((durations[record_id] + 1e-9) / config.step_seconds))
        expected_starts = np.arange(step_count, dtype=float) * config.step_seconds
        if indices.size != step_count or not np.allclose(
            batch.starts_seconds[indices], expected_starts, atol=1e-6, rtol=0.0
        ):
            raise ValueError(f"full one-second support is incomplete for {record_id}")

        predicted_occupancy = probability[indices] * config.step_seconds
        truth_occupancy = np.zeros(step_count, dtype=float)
        for interval in events_by_record.get(record_id, ()):
            first = max(int(np.floor(interval.start_seconds)), 0)
            last = min(int(np.ceil(interval.end_seconds)), step_count)
            steps = np.arange(first, last, dtype=float)
            truth_occupancy[first:last] = np.maximum(
                truth_occupancy[first:last],
                np.maximum(
                    0.0,
                    np.minimum(steps + 1.0, interval.end_seconds)
                    - np.maximum(steps, interval.start_seconds),
                ),
            )

        def rolling(values):
            cumulative = np.concatenate(([0.0], np.cumsum(values)))
            positions = np.arange(1, values.size + 1)
            lower = np.maximum(0, positions - int(config.burden_window_seconds))
            return (
                cumulative[positions] - cumulative[lower]
            ) / config.burden_window_seconds

        predicted_burden = rolling(predicted_occupancy)
        truth_burden = rolling(truth_occupancy)
        errors = predicted_burden - truth_burden
        sums = patient_sums[patient_id]
        sums["points"] += int(errors.size)
        sums["absolute_error_sum"] += float(np.abs(errors).sum())
        sums["squared_error_sum"] += float(np.square(errors).sum())
        sums["error_sum"] += float(errors.sum())

        def crossings(values, level, name):
            output = []
            armed = True
            last_notification = -np.inf
            reset = level * 0.8
            for step_index, burden in enumerate(values):
                available = (step_index + 1) * config.step_seconds
                if available + 1e-9 < config.minimum_history_seconds:
                    continue
                if burden < reset:
                    armed = True
                    continue
                if burden < level:
                    continue
                if (
                    armed
                    and available - last_notification
                    >= config.notification_cooldown_seconds
                ):
                    output.append(
                        Notification(record_id, float(available), name, float(burden))
                    )
                    armed = False
                    last_notification = available
            return output

        for level in BURDEN_LEVELS:
            tier = f"burden_{int(level * 100)}pct"
            predicted_notifications[tier].extend(
                crossings(predicted_burden, level, tier)
            )
            truth_notifications[tier].extend(
                crossings(truth_burden, level, f"truth_{tier}")
            )

    missing_records = set(durations) - seen_records
    if missing_records:
        raise ValueError(f"full timeline is missing duration records: {len(missing_records)}")

    points = sum(item["points"] for item in patient_sums.values())
    absolute_sum = sum(item["absolute_error_sum"] for item in patient_sums.values())
    squared_sum = sum(item["squared_error_sum"] for item in patient_sums.values())
    error_sum = sum(item["error_sum"] for item in patient_sums.values())
    accuracy = {
        "points": points,
        "absolute_error_sum": absolute_sum,
        "squared_error_sum": squared_sum,
        "error_sum": error_sum,
        "mae": absolute_sum / points,
        "rmse": float(np.sqrt(squared_sum / points)),
        "bias": error_sum / points,
    }
    recording_hours = sum(durations.values()) / 3600.0
    tiers = {}
    for name in predicted_notifications:
        predicted = predicted_notifications[name]
        reference = truth_notifications[name]
        tiers[name] = {
            "truth_crossings": len(reference),
            "predicted_crossings": len(predicted),
            "crossing_metrics": _crossing_metrics(
                reference, predicted, recording_hours
            ),
        }

    per_patient = {}
    for patient_id in sorted(set(record_patients.values())):
        records = {
            record for record, patient in record_patients.items()
            if patient == patient_id
        }
        patient_hours = sum(durations[record] for record in records) / 3600.0
        sums = patient_sums[patient_id]
        patient_points = sums["points"]
        item = {
            "records": len(records),
            "recording_hours": patient_hours,
            "burden_accuracy": {
                **sums,
                "mae": sums["absolute_error_sum"] / patient_points,
                "rmse": float(
                    np.sqrt(sums["squared_error_sum"] / patient_points)
                ),
                "bias": sums["error_sum"] / patient_points,
            },
            "tiers": {},
        }
        for tier in predicted_notifications:
            reference = truth_notifications[tier]
            predicted = predicted_notifications[tier]
            patient_reference = [item for item in reference if item.record_id in records]
            patient_prediction = [item for item in predicted if item.record_id in records]
            item["tiers"][tier] = _crossing_metrics(
                patient_reference, patient_prediction, patient_hours
            )
        per_patient[patient_id] = item

    return {
        "recording_hours": recording_hours,
        "burden_accuracy": accuracy,
        "tiers": tiers,
        "per_patient": per_patient,
        "probability_diagnostics": _probability_diagnostics(
            target_labels,
            probabilities
            if diagnostic_probabilities is None
            else diagnostic_probabilities,
        ),
    }


def patient_bootstrap(per_patient, samples=1000, random_state=42):
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    patients = sorted(per_patient)
    if not patients:
        raise ValueError("patient metrics are empty")
    rng = np.random.default_rng(random_state)
    collected = {
        "burden_mae": [],
        "burden_bias": [],
        "burden_10pct_sensitivity": [],
        "burden_10pct_error_escalations_per_hour": [],
    }
    for _ in range(samples):
        draw = rng.choice(patients, size=len(patients), replace=True)
        point_count = sum(per_patient[p]["burden_accuracy"]["points"] for p in draw)
        hours = sum(per_patient[p]["recording_hours"] for p in draw)
        collected["burden_mae"].append(
            sum(
                per_patient[p]["burden_accuracy"]["absolute_error_sum"]
                for p in draw
            ) / point_count
        )
        collected["burden_bias"].append(
            sum(per_patient[p]["burden_accuracy"]["error_sum"] for p in draw)
            / point_count
        )
        tier = [per_patient[p]["tiers"]["burden_10pct"] for p in draw]
        references = sum(item["reference_notifications"] for item in tier)
        detected = sum(item["detected_reference_notifications"] for item in tier)
        false = sum(item["false_predicted_notifications"] for item in tier)
        collected["burden_10pct_sensitivity"].append(
            detected / references if references else np.nan
        )
        collected["burden_10pct_error_escalations_per_hour"].append(
            false / hours if hours else np.nan
        )
    return {
        name: {
            "lower_95": float(np.nanquantile(values, 0.025)),
            "median": float(np.nanquantile(values, 0.5)),
            "upper_95": float(np.nanquantile(values, 0.975)),
        }
        for name, values in collected.items()
    }


def _compact_predictions(
    batch,
    target_labels,
    probabilities,
    occupancy_decisions,
    split,
    protocol_token,
):
    return {
        "patient_ids": batch.patient_ids,
        "record_ids": batch.record_ids,
        "starts_seconds": batch.starts_seconds,
        "ends_seconds": batch.starts_seconds + batch.window_seconds,
        "target_labels": target_labels,
        "occupancy_probability": np.asarray(probabilities, dtype=np.float32),
        "occupancy_decision": np.asarray(occupancy_decisions, dtype=np.int8),
        "feature_schema_id": np.asarray(BURDEN_HEAD_SCHEMA_ID),
        "source_feature_schema_id": np.asarray(FEATURE_SCHEMA_ID),
        "split": np.asarray(split),
        "freeze_token": np.asarray(protocol_token),
    }


def _save_npz(path, values):
    np.savez_compressed(path, **values)


def _log(message, started_at):
    print(f"[{time.monotonic() - started_at:8.1f}s] {message}", flush=True)


def burden_acceptance_checks(metrics):
    accuracy = metrics["burden_accuracy"]
    tier10 = metrics["tiers"]["burden_10pct"]["crossing_metrics"]
    tier30 = metrics["tiers"]["burden_30pct"]["crossing_metrics"]
    return {
        "burden_mae_at_most_0_060": accuracy["mae"] <= 0.060,
        "absolute_burden_bias_at_most_0_015": abs(accuracy["bias"]) <= 0.015,
        "burden_10pct_sensitivity_at_least_0_25": (
            tier10["reference_sensitivity"] >= 0.25
        ),
        "burden_10pct_error_rate_at_most_1_5_per_hour": (
            tier10["error_escalations_per_hour"] <= 1.5
        ),
        "burden_30pct_sensitivity_at_least_0_061": (
            tier30["reference_sensitivity"] + 1e-12 >= 0.061
        ),
        "burden_30pct_error_rate_at_most_0_65_per_hour": (
            tier30["error_escalations_per_hour"] <= 0.65
        ),
    }


def compact_selection_metrics(metrics):
    accuracy = metrics["burden_accuracy"]
    tiers = {}
    for tier, values in metrics["tiers"].items():
        crossing = values["crossing_metrics"]
        tiers[tier] = {
            "truth_crossings": values["truth_crossings"],
            "predicted_crossings": values["predicted_crossings"],
            "reference_sensitivity": crossing["reference_sensitivity"],
            "error_escalations_per_hour": crossing[
                "error_escalations_per_hour"
            ],
            "median_crossing_latency_seconds": crossing[
                "median_crossing_latency_seconds"
            ],
        }
    return {
        "burden_accuracy": {
            key: accuracy[key] for key in ("points", "mae", "rmse", "bias")
        },
        "tiers": tiers,
        "probability_diagnostics": metrics["probability_diagnostics"],
    }


def main():
    args = _parse_args()
    if args.maximum_rows_per_patient < 2:
        raise ValueError("maximum-rows-per-patient must be at least 2")
    if args.minimum_positive_rows_per_patient < 1:
        raise ValueError("minimum-positive-rows-per-patient must be positive")
    if args.inference_chunk_rows < 1:
        raise ValueError("inference-chunk-rows must be positive")
    if any(
        not np.isfinite(value) or value <= 0
        for value in args.positive_weight_multipliers
    ):
        raise ValueError("positive-weight-multipliers must be positive and finite")
    if any(
        not np.isfinite(value) or not 0 < value < 1
        for value in args.occupancy_thresholds
    ):
        raise ValueError("occupancy-thresholds must be finite and in (0, 1)")
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()
    v7_root = Path(args.v7_dir).resolve()
    upstream_metrics_path = v7_root / "metrics.json"
    upstream_manifest_path = v7_root / "run_manifest.json"
    upstream_manifest = json.loads(upstream_manifest_path.read_text(encoding="utf-8"))

    paths = {
        name: _resolved_manifest_input(upstream_manifest, name)
        for name in (
            "train_data",
            "train_durations",
            "dev_data",
            "dev_durations",
        )
    }
    if bool(args.train_dev_events_csv) != bool(args.eval_events_csv):
        raise ValueError(
            "train-dev-events-csv and eval-events-csv must be provided together"
        )
    if args.train_dev_events_csv:
        paths["train_dev_events_csv"] = _validated_event_file(
            args.train_dev_events_csv, {"train", "dev"}
        )
        pending_eval_events_path = Path(args.eval_events_csv).resolve()
        strict_event_file_isolation = True
    else:
        paths["train_dev_events_csv"] = _resolved_manifest_input(
            upstream_manifest, "events_csv"
        )
        pending_eval_events_path = paths["train_dev_events_csv"]
        strict_event_file_isolation = False

    _log("loading full train timeline and sampling patient-balanced seconds", started_at)
    train = load_full_timeline(paths["train_data"], "train")
    source_durations = _load_durations(paths["train_durations"])
    train_patients, train_records, train_durations = _batch_identity(
        train, source_durations
    )
    train_exact_events = _load_event_table(
        paths["train_dev_events_csv"], "train"
    )
    train_events = merge_event_rows(train_exact_events)
    _validate_event_rows(
        train_events, train_patients, train_records, train_durations, "train"
    )
    labels = full_timeline_labels(train, train_events)
    sampled_indices, train_weights, sampling = sample_patient_occupancy_rows(
        labels,
        train.patient_ids,
        args.maximum_rows_per_patient,
        args.minimum_positive_rows_per_patient,
        args.random_state,
    )
    train_rows = {
        "source_indices": sampled_indices,
        "patient_ids": train.patient_ids[sampled_indices],
        "record_ids": train.record_ids[sampled_indices],
        "starts_seconds": train.starts_seconds[sampled_indices],
        "target_labels": labels[sampled_indices],
        "features": extract_timeline_features(
            train, sampled_indices, prepare_causal_history(train)
        ),
        "sample_weight": train_weights,
        "feature_schema_id": np.asarray(BURDEN_HEAD_SCHEMA_ID),
        "source_feature_schema_id": np.asarray(FEATURE_SCHEMA_ID),
        "split": np.asarray("train"),
    }
    _save_npz(output / "train_samples.npz", train_rows)

    del train, labels
    _log("loading dev for model and occupancy-threshold selection", started_at)
    dev = load_full_timeline(paths["dev_data"], "dev")
    dev_durations, dev_record_patients = _duration_identity(paths["dev_durations"])
    dev_patients, dev_records, verified_dev_durations = _batch_identity(
        dev, _load_durations(paths["dev_durations"])
    )
    if verified_dev_durations != dev_durations:
        raise ValueError("dev duration identities are inconsistent")
    assert_disjoint_split_patients({"train": train_patients, "dev": dev_patients})
    dev_exact_events = _load_event_table(
        paths["train_dev_events_csv"], "dev"
    )
    dev_events = merge_event_rows(dev_exact_events)
    _validate_event_rows(
        dev_events, dev_patients, dev_records, dev_durations, "dev"
    )
    dev_labels = full_timeline_labels(dev, dev_events)
    dev_weight = patient_equal_weights(
        dev_labels, dev.patient_ids
    )
    valid = dev_labels >= 0
    config = BurdenConfig(
        epoch_seconds=1.0,
        minimum_evidence_seconds=1.0,
        burden_window_seconds=300.0,
        minimum_history_seconds=60.0,
        notification_threshold=0.1,
        reset_threshold=0.08,
        notification_cooldown_seconds=300.0,
        step_seconds=1.0,
    )
    selection_grid = []
    candidate_objects = []
    for multiplier in args.positive_weight_multipliers:
        if multiplier <= 0 or not np.isfinite(multiplier):
            raise ValueError("positive weight multipliers must be positive and finite")
        fit_weight = train_weights.copy()
        fit_weight[train_rows["target_labels"] == 1] *= multiplier
        fit_weight *= fit_weight.size / fit_weight.sum()
        _log(f"fitting occupancy model with positive weight x{multiplier:g}", started_at)
        candidate_model = create_xgboost_classifier(
            train_rows["target_labels"],
            random_state=args.random_state,
            scale_pos_weight=1.0,
        )
        candidate_model.fit(
            train_rows["features"],
            train_rows["target_labels"],
            sample_weight=fit_weight,
        )
        raw_dev = score_full_timeline(
            candidate_model, dev, args.inference_chunk_rows
        )
        candidate_calibrator = PlattCalibrator().fit(
            raw_dev[valid],
            dev_labels[valid],
            sample_weight=dev_weight[valid],
        )
        candidate_probability = candidate_calibrator.transform(raw_dev)
        for threshold in args.occupancy_thresholds:
            if not 0 < threshold < 1 or not np.isfinite(threshold):
                raise ValueError("occupancy thresholds must be finite and in (0, 1)")
            decisions = candidate_probability >= threshold
            candidate_metrics = evaluate_burden_head(
                dev,
                dev_labels,
                decisions.astype(float),
                dev_durations,
                dev_record_patients,
                dev_events,
                config,
                diagnostic_probabilities=candidate_probability,
            )
            checks = burden_acceptance_checks(candidate_metrics)
            item = {
                "positive_weight_multiplier": float(multiplier),
                "occupancy_threshold": float(threshold),
                "eligible": all(checks.values()),
                "acceptance_checks": checks,
                "metrics": compact_selection_metrics(candidate_metrics),
            }
            selection_grid.append(item)
            candidate_objects.append((
                item,
                candidate_model,
                candidate_calibrator,
                candidate_probability,
                candidate_metrics,
            ))
        del raw_dev

    eligible = [candidate for candidate in candidate_objects if candidate[0]["eligible"]]
    if not eligible:
        best = min(
            candidate_objects,
            key=lambda candidate: (
                -candidate[0]["metrics"]["tiers"]["burden_10pct"]["reference_sensitivity"],
                candidate[0]["metrics"]["tiers"]["burden_10pct"]["error_escalations_per_hour"],
                candidate[0]["metrics"]["burden_accuracy"]["mae"],
            ),
        )
        rejection = {
            "format_version": 2,
            "status": "rejected_on_dev; eval not loaded",
            "selection_grid": selection_grid,
            "highest_sensitivity_ineligible_candidate": best[0],
            "sampling": sampling,
            "eval_accessed": False,
            "strict_event_file_isolation": strict_event_file_isolation,
        }
        (output / "metrics.json").write_text(
            json.dumps(_json_safe(rejection), indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        import xgboost

        rejection_artifacts = [
            output / "train_samples.npz",
            output / "metrics.json",
        ]
        rejection_manifest = {
            "format_version": 2,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.monotonic() - started_at,
            "command": [sys.executable, *sys.argv],
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "xgboost": xgboost.__version__,
            },
            "inputs": {
                **{name: _fingerprint(path) for name, path in paths.items()},
                "upstream_manifest": _fingerprint(upstream_manifest_path),
            },
            "source": _fingerprint(Path(__file__)),
            "source_dependencies": _source_dependency_fingerprints(),
            "artifacts": {
                path.name: _fingerprint(path) for path in rejection_artifacts
            },
            "eval_input_fingerprinted": False,
            "eval_loaded": False,
            "upstream_eval_metrics_read": False,
        }
        (output / "run_manifest.json").write_text(
            json.dumps(
                rejection_manifest,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        raise RuntimeError("no occupancy model/threshold met the frozen dev acceptance gates")

    selected_object = min(
        eligible,
        key=lambda candidate: (
            -candidate[0]["metrics"]["tiers"]["burden_10pct"]["reference_sensitivity"],
            -candidate[0]["metrics"]["tiers"]["burden_30pct"]["reference_sensitivity"],
            candidate[0]["metrics"]["burden_accuracy"]["mae"],
            candidate[0]["metrics"]["tiers"]["burden_10pct"]["error_escalations_per_hour"],
        ),
    )
    selected_grid_item, model, calibrator, dev_probability, dev_metrics = selected_object
    occupancy_threshold = selected_grid_item["occupancy_threshold"]
    dev_decisions = dev_probability >= occupancy_threshold
    model_path = output / "burden_model.ubj"
    model.save_model(model_path)
    del train_rows, train_weights, candidate_objects, eligible

    model_fingerprint = _fingerprint(model_path)
    frozen_at = datetime.now(timezone.utc).isoformat()
    frozen_values = {
        "frozen_at_utc": frozen_at,
        "frozen_from_split": "dev",
        "feature_schema_id": BURDEN_HEAD_SCHEMA_ID,
        "source_feature_schema_id": FEATURE_SCHEMA_ID,
        "model_sha256": model_fingerprint["sha256"],
        "calibrator": calibrator.__dict__.copy(),
        "positive_weight_multiplier": selected_grid_item[
            "positive_weight_multiplier"
        ],
        "occupancy_threshold": occupancy_threshold,
        "burden_config": config.__dict__.copy(),
        "burden_levels": BURDEN_LEVELS,
        "short_event_policy": "merged events <=10 seconds excluded from truth occupancy",
        "selection": "positive training weight and occupancy threshold selected on dev under fixed burden gates",
    }
    freeze_token = hashlib.sha256(
        json.dumps(frozen_values, sort_keys=True).encode("ascii")
    ).hexdigest()
    frozen_protocol = {**frozen_values, "freeze_token": freeze_token}
    _save_npz(
        output / "dev_occupancy_predictions.npz",
        _compact_predictions(
            dev,
            dev_labels,
            dev_probability,
            dev_decisions,
            "dev",
            freeze_token,
        ),
    )
    del dev, dev_labels, dev_weight, dev_probability, dev_decisions

    _log("protocol frozen; loading eval for one-shot post-hoc benchmark", started_at)
    upstream_metrics = json.loads(
        upstream_metrics_path.read_text(encoding="utf-8")
    )
    if upstream_metrics.get("feature_schema_id") != FEATURE_SCHEMA_ID:
        raise ValueError("upstream v7 feature schema is incompatible")
    paths["eval_data"] = _resolved_manifest_input(
        upstream_manifest, "eval_data"
    )
    paths["eval_durations"] = _resolved_manifest_input(
        upstream_manifest, "eval_durations"
    )
    if strict_event_file_isolation:
        paths["eval_events_csv"] = _validated_event_file(
            pending_eval_events_path, {"eval"}
        )
    else:
        paths["eval_events_csv"] = pending_eval_events_path
    evaluation = load_full_timeline(
        paths["eval_data"], "eval", frozen_protocol
    )
    eval_durations, eval_record_patients = _duration_identity(paths["eval_durations"])
    eval_patients, eval_records, verified_eval_durations = _batch_identity(
        evaluation, _load_durations(paths["eval_durations"])
    )
    if verified_eval_durations != eval_durations:
        raise ValueError("eval duration identities are inconsistent")
    assert_disjoint_split_patients({
        "train": train_patients,
        "dev": dev_patients,
        "eval": eval_patients,
    })
    eval_exact_events = _load_event_table(paths["eval_events_csv"], "eval")
    eval_events = merge_event_rows(eval_exact_events)
    _validate_event_rows(
        eval_events, eval_patients, eval_records, eval_durations, "eval"
    )
    eval_labels = full_timeline_labels(evaluation, eval_events)
    eval_probability = calibrator.transform(
        score_full_timeline(model, evaluation, args.inference_chunk_rows)
    )
    eval_decisions = eval_probability >= occupancy_threshold
    eval_metrics = evaluate_burden_head(
        evaluation,
        eval_labels,
        eval_decisions.astype(float),
        eval_durations,
        eval_record_patients,
        eval_events,
        config,
        diagnostic_probabilities=eval_probability,
    )
    eval_metrics["patient_bootstrap_95"] = patient_bootstrap(
        eval_metrics["per_patient"],
        args.bootstrap_samples,
        args.random_state,
    )
    _save_npz(
        output / "eval_occupancy_predictions.npz",
        _compact_predictions(
            evaluation,
            eval_labels,
            eval_probability,
            eval_decisions,
            "eval",
            freeze_token,
        ),
    )

    v7_event = upstream_metrics["eval"]["confirmed_metrics"]
    tier10 = eval_metrics["tiers"]["burden_10pct"]["crossing_metrics"]
    tier30 = eval_metrics["tiers"]["burden_30pct"]["crossing_metrics"]
    accuracy = eval_metrics["burden_accuracy"]
    acceptance = {
        "v7_event_sensitivity_at_least_0_90": (
            v7_event["event_sensitivity"] >= 0.90
        ),
        **burden_acceptance_checks(eval_metrics),
    }
    metrics = {
        "format_version": 2,
        "status": "post-hoc comparative benchmark; official eval was historically reused",
        "detector_type": "independent patient-balanced 460-D soft occupancy burden head",
        "architecture": {
            "event_output": "unchanged frozen v7 sequential confirmation460",
            "burden_output": "calibrated full-timeline occupancy460 thresholded per second and accumulated over trailing 300 seconds",
            "fusion": False,
            "gate80_runtime_dependency": False,
        },
        "patient_isolation": {
            "train_patients": len(train_patients),
            "dev_patients": len(dev_patients),
            "eval_patients": len(eval_patients),
            "overlap": 0,
        },
        "sampling": sampling,
        "strict_event_file_isolation": strict_event_file_isolation,
        "dev_selection": {
            "selected": selected_grid_item,
            "grid": selection_grid,
            "decision_source": "dev only",
        },
        "frozen_protocol": frozen_protocol,
        "data_access_audit": [
            {"split": "train", "operation": "fit occupancy model"},
            {"split": "dev", "operation": "fit patient-balanced calibrator and freeze protocol"},
            {
                "split": "eval",
                "operation": "loaded after freeze",
                "freeze_token": freeze_token,
            },
        ],
        "dev": dev_metrics,
        "eval": eval_metrics,
        "v7_event_output_reference": v7_event,
        "acceptance_checks": acceptance,
        "accepted": all(acceptance.values()),
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(_json_safe(metrics), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    summary = {
        "accepted": metrics["accepted"],
        "event_sensitivity": v7_event["event_sensitivity"],
        "burden_mae": accuracy["mae"],
        "burden_rmse": accuracy["rmse"],
        "burden_bias": accuracy["bias"],
        "burden_10pct_sensitivity": tier10["reference_sensitivity"],
        "burden_10pct_error_escalations_per_hour": tier10[
            "error_escalations_per_hour"
        ],
        "burden_30pct_sensitivity": tier30["reference_sensitivity"],
        "burden_30pct_error_escalations_per_hour": tier30[
            "error_escalations_per_hour"
        ],
        "failed_acceptance_checks": [
            name for name, passed in acceptance.items() if not passed
        ],
    }
    summary_path = output / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    artifact_paths = [
        model_path,
        output / "train_samples.npz",
        output / "dev_occupancy_predictions.npz",
        output / "eval_occupancy_predictions.npz",
        metrics_path,
        summary_path,
    ]
    import xgboost

    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started_at,
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgboost.__version__,
        },
        "inputs": {
            **{name: _fingerprint(path) for name, path in paths.items()},
            "upstream_metrics": _fingerprint(upstream_metrics_path),
            "upstream_manifest": _fingerprint(upstream_manifest_path),
        },
        "source": _fingerprint(Path(__file__)),
        "source_dependencies": _source_dependency_fingerprints(),
        "artifacts": {
            path.name: _fingerprint(path) for path in artifact_paths
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    _log(
        f"completed: accepted={metrics['accepted']} MAE={accuracy['mae']:.6f} "
        f"bias={accuracy['bias']:+.6f} 10% sensitivity={tier10['reference_sensitivity']:.4f}",
        started_at,
    )


if __name__ == "__main__":
    main()
