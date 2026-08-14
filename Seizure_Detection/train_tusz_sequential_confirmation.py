"""Train an experimental per-second causal 460-D TUSZ confirmation branch.

The source candidate NPZ files contain one row per raw candidate run.  This
branch expands each run to all source 80-D windows whose scores became
available during that run.  Training features are generated only after the
rows have been sampled; dev and eval retain every candidate second so their
NPZ artifacts can be consumed by a later evaluator.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

try:
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.enhanced_features import _spatial_features
    from .optimized_pipeline.metrics import event_metrics
    from .optimized_pipeline.modeling import _positive_probability, create_xgboost_classifier
    from .optimized_pipeline.postprocessing import Interval, causal_vote
    from .train_tusz_official_baseline import (
        _batch_identity,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
except ImportError:
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.enhanced_features import _spatial_features
    from optimized_pipeline.metrics import event_metrics
    from optimized_pipeline.modeling import _positive_probability, create_xgboost_classifier
    from optimized_pipeline.postprocessing import Interval, causal_vote
    from train_tusz_official_baseline import (
        _batch_identity,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )


FEATURE_SCHEMA_ID = "candidate_sequential_causal_temporal_spatial460_v1"
SOURCE_FEATURE_SCHEMA_ID = "ceribell8_robust80_v1"
FEATURE_DIM = 460
BASE_FEATURE_DIM = 80
DEFAULT_THRESHOLDS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
DEFAULT_VOTE_CONFIGS = ((1, 1), (3, 2), (5, 3), (2, 2))
DEFAULT_OVERRIDE_THRESHOLDS = (0.03, 0.03475, 0.035, 0.04, 0.05)
SOURCE_DEPENDENCIES = (
    "optimized_pipeline/calibration.py",
    "optimized_pipeline/contracts.py",
    "optimized_pipeline/enhanced_features.py",
    "optimized_pipeline/metrics.py",
    "optimized_pipeline/modeling.py",
    "optimized_pipeline/postprocessing.py",
    "train_tusz_official_baseline.py",
)


@dataclass(frozen=True)
class CandidateRuns:
    patient_ids: np.ndarray
    record_ids: np.ndarray
    starts_seconds: np.ndarray
    ends_seconds: np.ndarray

    def __post_init__(self):
        patient_ids = np.asarray(self.patient_ids).astype(str)
        record_ids = np.asarray(self.record_ids).astype(str)
        starts = np.asarray(self.starts_seconds, dtype=float)
        ends = np.asarray(self.ends_seconds, dtype=float)
        size = starts.size
        if any(value.ndim != 1 or value.size != size for value in (patient_ids, record_ids, ends)):
            raise ValueError("candidate run arrays must be aligned and one-dimensional")
        if not np.isfinite(starts).all() or not np.isfinite(ends).all() or np.any(ends <= starts):
            raise ValueError("candidate run intervals must be finite and non-empty")
        object.__setattr__(self, "patient_ids", patient_ids)
        object.__setattr__(self, "record_ids", record_ids)
        object.__setattr__(self, "starts_seconds", starts)
        object.__setattr__(self, "ends_seconds", ends)

    @property
    def size(self):
        return self.starts_seconds.size


def _parse_args():
    parser = argparse.ArgumentParser()
    for split in ("train", "dev", "eval"):
        parser.add_argument(f"--{split}-data", required=True)
        parser.add_argument(f"--{split}-durations", required=True)
        parser.add_argument(f"--{split}-runs", required=True)
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--minimum-positive-event-seconds", type=float, default=10.0)
    parser.add_argument("--positive-rows-per-event", type=int, default=20)
    parser.add_argument("--negative-rows-per-episode", type=int, default=5)
    parser.add_argument("--negative-rows-per-patient", type=int, default=50)
    parser.add_argument("--maximum-dev-sensitivity-loss", type=float, default=0.02)
    parser.add_argument("--minimum-dev-false-alarm-reduction", type=float, default=0.30)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    parser.add_argument("--confirmation-thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    parser.add_argument(
        "--confirmation-override-thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_OVERRIDE_THRESHOLDS,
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
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}


def _source_dependency_fingerprints():
    source_root = Path(__file__).resolve().parent
    return {
        relative_path: _fingerprint(source_root / relative_path)
        for relative_path in SOURCE_DEPENDENCIES
    }


def load_candidate_runs(path):
    """Load only run identity/timing arrays, not the legacy 460-D features."""

    with np.load(path, allow_pickle=False) as archive:
        required = {"patient_ids", "record_ids", "starts_seconds", "ends_seconds"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"candidate run NPZ is missing keys: {sorted(missing)}")
        return CandidateRuns(**{name: archive[name] for name in required})


def merge_event_rows(event_rows, merge_gap_seconds=1.0):
    """Merge annotations separated by less than one feature window."""

    if merge_gap_seconds < 0:
        raise ValueError("merge_gap_seconds must be non-negative")
    grouped = {}
    for row in event_rows:
        key = (str(row["patient_id"]), str(row["record_id"]))
        interval = row["interval"]
        if interval.record_id != key[1]:
            raise ValueError("event row record identity is inconsistent")
        grouped.setdefault(key, []).append(interval)
    merged = []
    for (patient_id, record_id), intervals in sorted(grouped.items()):
        current = None
        for interval in sorted(intervals):
            if (
                current is not None
                and interval.start_seconds <= current.end_seconds + merge_gap_seconds + 1e-9
            ):
                current = Interval(
                    record_id,
                    current.start_seconds,
                    max(current.end_seconds, interval.end_seconds),
                )
            else:
                if current is not None:
                    merged.append(
                        {
                            "patient_id": patient_id,
                            "record_id": record_id,
                            "interval": current,
                        }
                    )
                current = interval
        if current is not None:
            merged.append(
                {
                    "patient_id": patient_id,
                    "record_id": record_id,
                    "interval": current,
                }
            )
    return merged


def _record_slices(batch):
    """Validate the official contiguous-record contract and return record slices."""

    if batch.size == 0:
        raise ValueError("source batch must not be empty")
    boundaries = np.flatnonzero(
        (batch.patient_ids[1:] != batch.patient_ids[:-1])
        | (batch.record_ids[1:] != batch.record_ids[:-1])
    ) + 1
    output = {}
    for indices in np.split(np.arange(batch.size), boundaries):
        patient_id = str(batch.patient_ids[indices[0]])
        record_id = str(batch.record_ids[indices[0]])
        if record_id in output:
            raise ValueError(f"record is not globally unique and contiguous: {record_id}")
        starts = batch.starts_seconds[indices]
        if np.any(np.diff(starts) <= 0):
            raise ValueError(f"window starts are not strictly increasing for {record_id}")
        output[record_id] = (patient_id, indices)
    return output


def enumerate_candidate_seconds(batch, runs):
    """Map raw issued runs to every source row available causally inside them."""

    if batch.feature_schema_id != SOURCE_FEATURE_SCHEMA_ID or batch.features.shape[1] != BASE_FEATURE_DIM:
        raise ValueError("sequential confirmation requires the official 80-D source schema")
    if not np.isclose(batch.window_seconds, 1.0, rtol=0.0, atol=1e-9):
        raise ValueError("sequential confirmation requires one-second source windows")
    record_slices = _record_slices(batch)
    source_indices = []
    run_ids = []
    row_patient_ids = []
    row_record_ids = []
    issued_starts = []
    issued_ends = []
    feature_starts = []
    last_end_by_record = {}
    tolerance = max(1e-6, batch.window_seconds * 1e-6)

    order = np.lexsort((runs.starts_seconds, runs.record_ids))
    for run_index in order:
        patient_id = str(runs.patient_ids[run_index])
        record_id = str(runs.record_ids[run_index])
        if record_id not in record_slices:
            raise ValueError(f"candidate run record is absent from source batch: {record_id}")
        source_patient, indices = record_slices[record_id]
        if patient_id != source_patient:
            raise ValueError(f"candidate/source patient mismatch for {record_id}")
        run_start = float(runs.starts_seconds[run_index])
        run_end = float(runs.ends_seconds[run_index])
        prior_end = last_end_by_record.get(record_id)
        if prior_end is not None and run_start < prior_end - tolerance:
            raise ValueError(f"overlapping candidate runs for {record_id}")
        last_end_by_record[record_id] = run_end

        available = batch.starts_seconds[indices] + batch.window_seconds
        left = int(np.searchsorted(available, run_start - tolerance, side="left"))
        right = int(np.searchsorted(available, run_end - tolerance, side="left"))
        selected = indices[left:right]
        if selected.size == 0:
            raise ValueError(f"candidate run has no aligned source windows: {record_id}@{run_start}")
        selected_available = batch.starts_seconds[selected] + batch.window_seconds
        source_indices.extend(selected.tolist())
        run_ids.extend([int(run_index)] * selected.size)
        row_patient_ids.extend([patient_id] * selected.size)
        row_record_ids.extend([record_id] * selected.size)
        issued_starts.extend(selected_available.tolist())
        issued_ends.extend(np.minimum(selected_available + batch.window_seconds, run_end).tolist())
        feature_starts.extend(batch.starts_seconds[selected].tolist())

    return {
        "source_indices": np.asarray(source_indices, dtype=np.int64),
        "run_ids": np.asarray(run_ids, dtype=np.int64),
        "patient_ids": np.asarray(row_patient_ids),
        "record_ids": np.asarray(row_record_ids),
        "feature_window_starts_seconds": np.asarray(feature_starts, dtype=float),
        "starts_seconds": np.asarray(issued_starts, dtype=float),
        "ends_seconds": np.asarray(issued_ends, dtype=float),
        "window_seconds": np.asarray(batch.window_seconds),
        "feature_schema_id": np.asarray(FEATURE_SCHEMA_ID),
    }


def label_candidate_seconds(rows, event_rows, minimum_positive_event_seconds=10.0):
    """Label exact long-event overlap positive and short-event overlap ignored."""

    if minimum_positive_event_seconds < 0:
        raise ValueError("minimum_positive_event_seconds must be non-negative")
    by_record = {}
    for event_index, row in enumerate(event_rows):
        interval = row["interval"]
        by_record.setdefault(interval.record_id, []).append(
            (event_index, interval, interval.end_seconds - interval.start_seconds > minimum_positive_event_seconds)
        )
    labels = np.zeros(rows["starts_seconds"].size, dtype=np.int8)
    event_indices = np.full(labels.size, -1, dtype=np.int32)
    for row_index, (record_id, start, end) in enumerate(
        zip(rows["record_ids"], rows["starts_seconds"], rows["ends_seconds"])
    ):
        overlaps = [
            (event_index, is_long)
            for event_index, interval, is_long in by_record.get(str(record_id), ())
            if start < interval.end_seconds and end > interval.start_seconds
        ]
        if len(overlaps) > 1:
            raise ValueError(f"candidate second overlaps multiple exact events: {record_id}@{start}")
        if overlaps:
            event_index, is_long = overlaps[0]
            labels[row_index] = 1 if is_long else -1
            event_indices[row_index] = event_index
    return labels, event_indices


def _sample_group(indices, limit, rng):
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size <= limit:
        return indices
    return np.sort(rng.choice(indices, size=limit, replace=False))


def sample_training_rows(
    labels,
    event_indices,
    patient_ids,
    run_ids,
    positive_rows_per_event=20,
    negative_rows_per_episode=5,
    negative_rows_per_patient=50,
    random_state=42,
):
    """Balance long events, then cap negative episodes and equalize patients."""

    for name, value in (
        ("positive_rows_per_event", positive_rows_per_event),
        ("negative_rows_per_episode", negative_rows_per_episode),
        ("negative_rows_per_patient", negative_rows_per_patient),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    labels = np.asarray(labels)
    event_indices = np.asarray(event_indices)
    patient_ids = np.asarray(patient_ids).astype(str)
    run_ids = np.asarray(run_ids)
    if any(values.shape != labels.shape for values in (event_indices, patient_ids, run_ids)):
        raise ValueError("sampling arrays must align")
    rng = np.random.default_rng(random_state)

    positive_groups = {
        int(event_index): np.flatnonzero((labels == 1) & (event_indices == event_index))
        for event_index in np.unique(event_indices[labels == 1])
    }
    if not positive_groups:
        raise ValueError("training candidates contain no long-event positive rows")
    positive_parts = [
        _sample_group(group, min(positive_rows_per_event, group.size), rng)
        for group in positive_groups.values()
    ]
    positive = np.concatenate(positive_parts)

    episode_limited = []
    for run_id in np.unique(run_ids[labels == 0]):
        group = np.flatnonzero((labels == 0) & (run_ids == run_id))
        episode_limited.append(_sample_group(group, negative_rows_per_episode, rng))
    if not episode_limited:
        raise ValueError("training candidates contain no negative rows")
    episode_limited = np.concatenate(episode_limited)
    negative_groups = {
        patient_id: episode_limited[patient_ids[episode_limited] == patient_id]
        for patient_id in np.unique(patient_ids[episode_limited])
    }
    negative_parts = [
        _sample_group(group, min(negative_rows_per_patient, group.size), rng)
        for group in negative_groups.values()
    ]
    negative = np.concatenate(negative_parts)
    selected = np.sort(np.concatenate((positive, negative)))
    return selected, {
        "positive_events": len(positive_groups),
        "positive_rows_per_event_cap": int(positive_rows_per_event),
        "positive_rows_per_event_min": int(min(part.size for part in positive_parts)),
        "positive_rows_per_event_max": int(max(part.size for part in positive_parts)),
        "positive_rows": int(positive.size),
        "negative_patients": len(negative_groups),
        "negative_rows_per_patient_cap": int(negative_rows_per_patient),
        "negative_rows_per_patient_min": int(min(part.size for part in negative_parts)),
        "negative_rows_per_patient_max": int(max(part.size for part in negative_parts)),
        "negative_rows": int(negative.size),
        "ignored_rows": int(np.sum(labels == -1)),
    }


def balanced_training_weights(labels, event_indices, patient_ids):
    """Give each positive event and negative patient equal total influence."""

    labels = np.asarray(labels)
    event_indices = np.asarray(event_indices)
    patient_ids = np.asarray(patient_ids).astype(str)
    if any(values.shape != labels.shape for values in (event_indices, patient_ids)):
        raise ValueError("training weight arrays must align")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("training weights require binary labels")
    positive_events = np.unique(event_indices[labels == 1])
    negative_patients = np.unique(patient_ids[labels == 0])
    if positive_events.size == 0 or negative_patients.size == 0:
        raise ValueError("training weights require both classes")
    weights = np.zeros(labels.size, dtype=np.float64)
    for event_index in positive_events:
        mask = (labels == 1) & (event_indices == event_index)
        weights[mask] = 0.5 / (positive_events.size * np.sum(mask))
    for patient_id in negative_patients:
        mask = (labels == 0) & (patient_ids == patient_id)
        weights[mask] = 0.5 / (negative_patients.size * np.sum(mask))
    weights *= labels.size
    return weights


def extract_causal_features(batch, source_indices):
    """Build the established 460-D schema for selected source rows only."""

    source_indices = np.asarray(source_indices, dtype=np.int64)
    if source_indices.ndim != 1 or np.any(source_indices < 0) or np.any(source_indices >= batch.size):
        raise ValueError("source_indices are invalid")
    if batch.features.shape[1] != BASE_FEATURE_DIM:
        raise ValueError("source features must be 80-D")
    if not np.isclose(batch.window_seconds, 1.0, rtol=0.0, atol=1e-9):
        raise ValueError("causal 2/5-second summaries require one-second source windows")
    slices = _record_slices(batch)
    group_start = np.empty(batch.size, dtype=np.int64)
    for _, indices in slices.values():
        group_start[indices] = indices[0]

    output = np.empty((source_indices.size, FEATURE_DIM), dtype=np.float32)
    current = batch.features[source_indices].astype(np.float32, copy=False)
    output[:, :BASE_FEATURE_DIM] = current
    cursor = BASE_FEATURE_DIM
    for history_seconds in (2, 5):
        for output_index, source_index in enumerate(source_indices):
            lower = max(int(group_start[source_index]), int(source_index) - history_seconds + 1)
            starts = batch.starts_seconds[lower : source_index + 1]
            gaps = np.flatnonzero(np.diff(starts) > 1.000001)
            if gaps.size:
                lower += int(gaps[-1]) + 1
            values = batch.features[lower : source_index + 1].astype(np.float64, copy=False)
            output[output_index, cursor : cursor + BASE_FEATURE_DIM] = values.mean(axis=0)
            output[output_index, cursor + BASE_FEATURE_DIM : cursor + 2 * BASE_FEATURE_DIM] = values.std(axis=0)
        cursor += 2 * BASE_FEATURE_DIM
    output[:, cursor:] = _spatial_features(current)
    if not np.isfinite(output).all():
        raise ValueError("sequential features are non-finite")
    return output


def _subset_rows(rows, indices):
    indices = np.asarray(indices, dtype=np.int64)
    size = rows["source_indices"].size
    return {key: (value[indices] if np.asarray(value).ndim == 1 and np.asarray(value).size == size else value) for key, value in rows.items()}


def build_sequential_batch(batch, runs, event_rows, minimum_event_seconds, selected_indices=None):
    rows = enumerate_candidate_seconds(batch, runs)
    labels, event_indices = label_candidate_seconds(rows, event_rows, minimum_event_seconds)
    rows["target_labels"] = labels
    rows["matched_event_indices"] = event_indices
    if selected_indices is not None:
        rows = _subset_rows(rows, selected_indices)
    rows["features"] = extract_causal_features(batch, rows["source_indices"])
    return rows


def _source_intervals(runs):
    return [
        Interval(str(record_id), float(start), float(end))
        for record_id, start, end in zip(runs.record_ids, runs.starts_seconds, runs.ends_seconds)
    ]


def sequential_alarms(
    rows,
    probability,
    threshold,
    vote_window=1,
    votes_required=1,
    override_threshold=None,
):
    probability = np.asarray(probability, dtype=float)
    size = rows["starts_seconds"].size
    if probability.ndim != 1 or probability.size != size:
        raise ValueError("confirmation probabilities must align with sequential rows")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("confirmation probabilities must be finite and in [0, 1]")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if vote_window < 1 or not 1 <= votes_required <= vote_window:
        raise ValueError("invalid causal vote configuration")
    if override_threshold is not None:
        if not 0 <= override_threshold <= 1:
            raise ValueError("override_threshold must be in [0, 1]")
        if override_threshold <= threshold:
            raise ValueError("override_threshold must be greater than threshold")
    accepted_parts = []
    grouped_order = np.lexsort((rows["starts_seconds"], rows["run_ids"]))
    boundaries = np.flatnonzero(
        rows["run_ids"][grouped_order][1:]
        != rows["run_ids"][grouped_order][:-1]
    ) + 1
    for order in np.split(grouped_order, boundaries):
        raw = probability[order] >= threshold
        voted = causal_vote(raw, vote_window, votes_required).astype(bool)
        if override_threshold is not None:
            voted |= probability[order] >= override_threshold
        accepted_parts.append(order[voted])
    accepted = (
        np.concatenate(accepted_parts)
        if accepted_parts
        else np.empty(0, dtype=np.int64)
    )
    if accepted.size == 0:
        return []
    order = accepted[np.lexsort((rows["starts_seconds"][accepted], rows["run_ids"][accepted], rows["record_ids"][accepted]))]
    output = []
    current = None
    current_run = None
    for index in order:
        interval = Interval(str(rows["record_ids"][index]), float(rows["starts_seconds"][index]), float(rows["ends_seconds"][index]))
        run_id = int(rows["run_ids"][index])
        if current is not None and run_id == current_run and interval.record_id == current.record_id and interval.start_seconds <= current.end_seconds + 1e-6:
            current = Interval(current.record_id, current.start_seconds, max(current.end_seconds, interval.end_seconds))
        else:
            if current is not None:
                output.append(current)
            current = interval
            current_run = run_id
    output.append(current)
    return sorted(output)


def select_hard_constrained_threshold(
    rows,
    probability,
    events,
    record_durations,
    source_intervals,
    thresholds=DEFAULT_THRESHOLDS,
    vote_configs=DEFAULT_VOTE_CONFIGS,
    override_thresholds=DEFAULT_OVERRIDE_THRESHOLDS,
    ignored_events=(),
    maximum_sensitivity_loss=0.02,
    minimum_false_alarm_reduction=0.30,
    tolerance_seconds=30.0,
):
    """Freeze a dev threshold under sensitivity and false-alarm constraints."""

    if not 0 <= maximum_sensitivity_loss <= 1:
        raise ValueError("maximum_sensitivity_loss must be in [0, 1]")
    if not 0 <= minimum_false_alarm_reduction <= 1:
        raise ValueError("minimum_false_alarm_reduction must be in [0, 1]")
    source_metrics = event_metrics(
        events,
        source_intervals,
        record_durations,
        tolerance_seconds,
        ignored_events=ignored_events,
    )
    sensitivity_floor = max(0.0, source_metrics.event_sensitivity - maximum_sensitivity_loss)
    false_alarm_ceiling = (
        source_metrics.false_alarms_per_hour * (1.0 - minimum_false_alarm_reduction)
    )
    grid = []
    for vote_window, votes_required in vote_configs:
        if vote_window < 1 or not 1 <= votes_required <= vote_window:
            raise ValueError("invalid vote_configs entry")
        for threshold in thresholds:
            candidate_overrides = (None,)
            if (vote_window, votes_required) != (1, 1):
                candidate_overrides += tuple(
                    float(value)
                    for value in override_thresholds
                    if float(value) > float(threshold)
                )
            for override_threshold in candidate_overrides:
                alarms = sequential_alarms(
                    rows,
                    probability,
                    float(threshold),
                    int(vote_window),
                    int(votes_required),
                    override_threshold=override_threshold,
                )
                metrics = event_metrics(
                    events,
                    alarms,
                    record_durations,
                    tolerance_seconds,
                    ignored_events=ignored_events,
                )
                grid.append({
                    "threshold": float(threshold),
                    "vote_window": int(vote_window),
                    "votes_required": int(votes_required),
                    "override_threshold": override_threshold,
                    "metrics": metrics,
                    "eligible": (
                        metrics.event_sensitivity + 1e-12 >= sensitivity_floor
                        and metrics.false_alarms_per_hour <= false_alarm_ceiling + 1e-12
                    ),
                })
    eligible = [candidate for candidate in grid if candidate["eligible"]]
    if not eligible:
        return None, grid, source_metrics
    selected = min(
        eligible,
        key=lambda candidate: (
            candidate["metrics"].false_alarms_per_hour,
            candidate["metrics"].alarm_duty_cycle,
            -candidate["threshold"],
            candidate["vote_window"],
            candidate["override_threshold"] is not None,
        ),
    )
    return selected, grid, source_metrics


def assert_disjoint_split_patients(split_patients):
    names = list(split_patients)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlap = set(split_patients[left]) & set(split_patients[right])
            if overlap:
                raise ValueError(f"{left}/{right} patient overlap: {sorted(overlap)[:5]}")


def load_evaluation_after_freeze(path, frozen_settings):
    required = {
        "frozen_at_utc",
        "confirmation_threshold",
        "vote_window",
        "votes_required",
        "override_threshold",
        "early_detection_tolerance_seconds",
        "short_event_policy",
        "calibrator",
    }
    if not isinstance(frozen_settings, dict) or not required.issubset(frozen_settings):
        raise RuntimeError("eval may only be loaded after dev calibration and threshold freeze")
    return WindowBatch.from_npz(path)


def _long_events(event_rows, minimum_seconds):
    return [
        row["interval"]
        for row in event_rows
        if row["interval"].end_seconds - row["interval"].start_seconds > minimum_seconds
    ]


def _short_events(event_rows, maximum_seconds):
    return [
        row["interval"]
        for row in event_rows
        if row["interval"].end_seconds - row["interval"].start_seconds
        <= maximum_seconds
    ]


def _save_npz(path, rows):
    np.savez_compressed(path, **rows)


def _batch_summary(rows):
    labels = rows["target_labels"]
    return {
        "rows": int(labels.size),
        "positive_rows": int(np.sum(labels == 1)),
        "negative_rows": int(np.sum(labels == 0)),
        "ignored_short_event_rows": int(np.sum(labels == -1)),
        "candidate_runs": int(np.unique(rows["run_ids"]).size),
        "patients": int(np.unique(rows["patient_ids"]).size),
    }


def _validate_common_args(args):
    if args.minimum_positive_event_seconds < 0:
        raise ValueError("minimum-positive-event-seconds must be non-negative")
    if not 0 <= args.maximum_dev_sensitivity_loss <= 1:
        raise ValueError("maximum-dev-sensitivity-loss must be in [0, 1]")
    if not 0 <= args.minimum_dev_false_alarm_reduction <= 1:
        raise ValueError("minimum-dev-false-alarm-reduction must be in [0, 1]")
    if any(not 0 <= threshold <= 1 for threshold in args.confirmation_thresholds):
        raise ValueError("confirmation thresholds must be in [0, 1]")
    if any(not 0 <= threshold <= 1 for threshold in args.confirmation_override_thresholds):
        raise ValueError("confirmation override thresholds must be in [0, 1]")


def _log(message, started_at):
    print(f"[{time.monotonic() - started_at:8.1f}s] {message}", flush=True)


def main():
    args = _parse_args()
    _validate_common_args(args)
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()

    _log("loading train only and indexing candidate-run seconds", started_at)
    train = WindowBatch.from_npz(args.train_data)
    train_source_durations = _load_durations(args.train_durations)
    train_patients, train_records, train_durations = _batch_identity(train, train_source_durations)
    train_exact_event_rows = _load_event_table(args.events_csv, "train")
    train_event_rows = merge_event_rows(train_exact_event_rows)
    _validate_event_rows(train_event_rows, train_patients, train_records, train_durations, "train")
    train_runs = load_candidate_runs(args.train_runs)
    train_index = enumerate_candidate_seconds(train, train_runs)
    train_labels, train_event_indices = label_candidate_seconds(
        train_index, train_event_rows, args.minimum_positive_event_seconds
    )
    sampled_indices, sampling_summary = sample_training_rows(
        train_labels,
        train_event_indices,
        train_index["patient_ids"],
        train_index["run_ids"],
        args.positive_rows_per_event,
        args.negative_rows_per_episode,
        args.negative_rows_per_patient,
        args.random_state,
    )
    train_index["target_labels"] = train_labels
    train_index["matched_event_indices"] = train_event_indices
    train_rows = _subset_rows(train_index, sampled_indices)
    train_rows["features"] = extract_causal_features(train, train_rows["source_indices"])
    train_rows["split"] = np.asarray("train")
    del train, train_index
    _save_npz(output / "train_samples.npz", train_rows)

    _log("fitting the 460-D model from sampled train rows", started_at)
    if np.unique(train_rows["target_labels"]).size != 2:
        raise ValueError("sampled training rows must contain both target classes")
    train_weight = balanced_training_weights(
        train_rows["target_labels"],
        train_rows["matched_event_indices"],
        train_rows["patient_ids"],
    )
    model = create_xgboost_classifier(
        train_rows["target_labels"],
        random_state=args.random_state,
        scale_pos_weight=1.0,
    )
    model.fit(
        train_rows["features"],
        train_rows["target_labels"],
        sample_weight=train_weight,
    )

    _log("loading dev for calibration and hard-constrained threshold selection", started_at)
    dev = WindowBatch.from_npz(args.dev_data)
    dev_source_durations = _load_durations(args.dev_durations)
    dev_patients, dev_records, dev_durations = _batch_identity(dev, dev_source_durations)
    assert_disjoint_split_patients({"train": train_patients, "dev": dev_patients})
    if dev.feature_schema_id != SOURCE_FEATURE_SCHEMA_ID or dev.window_seconds != float(train_rows["window_seconds"]):
        raise ValueError("train/dev source schemas or window durations differ")
    dev_exact_event_rows = _load_event_table(args.events_csv, "dev")
    dev_event_rows = merge_event_rows(dev_exact_event_rows)
    _validate_event_rows(dev_event_rows, dev_patients, dev_records, dev_durations, "dev")
    dev_runs = load_candidate_runs(args.dev_runs)
    dev_rows = build_sequential_batch(
        dev, dev_runs, dev_event_rows, args.minimum_positive_event_seconds
    )
    dev_mask = dev_rows["target_labels"] >= 0
    dev_raw_probability = _positive_probability(model, dev_rows["features"])
    calibrator = PlattCalibrator().fit(dev_raw_probability[dev_mask], dev_rows["target_labels"][dev_mask])
    dev_probability = calibrator.transform(dev_raw_probability)
    dev_long_events = _long_events(dev_event_rows, args.minimum_positive_event_seconds)
    dev_short_events = _short_events(dev_event_rows, args.minimum_positive_event_seconds)
    selected, threshold_grid, source_dev_metrics = select_hard_constrained_threshold(
        dev_rows,
        dev_probability,
        dev_long_events,
        dev_durations,
        _source_intervals(dev_runs),
        thresholds=tuple(args.confirmation_thresholds),
        vote_configs=DEFAULT_VOTE_CONFIGS,
        override_thresholds=tuple(args.confirmation_override_thresholds),
        ignored_events=dev_short_events,
        maximum_sensitivity_loss=args.maximum_dev_sensitivity_loss,
        minimum_false_alarm_reduction=args.minimum_dev_false_alarm_reduction,
        tolerance_seconds=args.early_detection_tolerance_seconds,
    )
    dev_rows["confirmation_probability"] = dev_probability.astype(np.float32)
    if selected is None:
        dev_rows["confirmation_threshold"] = np.asarray(np.nan)
        dev_rows["vote_window"] = np.asarray(-1)
        dev_rows["votes_required"] = np.asarray(-1)
        dev_rows["override_threshold"] = np.asarray(np.nan)
        dev_rows["early_detection_tolerance_seconds"] = np.asarray(
            args.early_detection_tolerance_seconds
        )
        dev_rows["split"] = np.asarray("dev")
        _save_npz(output / "dev_sequential_candidates.npz", dev_rows)
        model.save_model(output / "confirmation_model.ubj")
        sensitivity_floor = max(
            0.0,
            source_dev_metrics.event_sensitivity - args.maximum_dev_sensitivity_loss,
        )
        false_alarm_ceiling = source_dev_metrics.false_alarms_per_hour * (
            1.0 - args.minimum_dev_false_alarm_reduction
        )
        rejection = {
            "format_version": 1,
            "status": "rejected_on_dev",
            "reason": "no threshold met both event sensitivity retention and false-alarm reduction constraints",
            "feature_schema_id": FEATURE_SCHEMA_ID,
            "feature_dim": FEATURE_DIM,
            "target_policy": {
                "positive": f"exact merged event duration > {args.minimum_positive_event_seconds:g}s",
                "ignored": f"exact merged event duration <= {args.minimum_positive_event_seconds:g}s",
                "episode_normalization": "annotations separated by <=1 second merged per record before duration classification",
            },
            "scoring_policy": {
                "primary_view": "short_event_ignore",
                "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
                "false_alarm_denominator": "recording time excluding target and ignored event durations",
            },
            "sampling": sampling_summary,
            "training_weight_sums": {
                "positive": float(
                    train_weight[train_rows["target_labels"] == 1].sum()
                ),
                "negative": float(
                    train_weight[train_rows["target_labels"] == 0].sum()
                ),
            },
            "dev_event_marker_constraint": {
                "maximum_sensitivity_loss": args.maximum_dev_sensitivity_loss,
                "minimum_false_alarm_reduction": args.minimum_dev_false_alarm_reduction,
                "scoring_view": "short_event_ignore",
                "source_candidate_metrics": source_dev_metrics.to_dict(),
                "sensitivity_floor": sensitivity_floor,
                "false_alarms_per_hour_ceiling": false_alarm_ceiling,
                "grid": [
                    {
                        "threshold": item["threshold"],
                        "vote_window": item["vote_window"],
                        "votes_required": item["votes_required"],
                        "override_threshold": item["override_threshold"],
                        "eligible": item["eligible"],
                        "metrics": item["metrics"].to_dict(),
                    }
                    for item in threshold_grid
                ],
            },
            "candidate_rows": {
                "train_sampled": _batch_summary(train_rows),
                "dev_all": _batch_summary(dev_rows),
            },
            "eval_accessed": False,
        }
        metrics_path = output / "metrics.json"
        metrics_path.write_text(
            json.dumps(
                _json_safe(rejection),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        input_paths = {
            **{
                f"{split}_data": Path(getattr(args, f"{split}_data"))
                for split in ("train", "dev")
            },
            **{
                f"{split}_durations": Path(getattr(args, f"{split}_durations"))
                for split in ("train", "dev")
            },
            **{
                f"{split}_runs": Path(getattr(args, f"{split}_runs"))
                for split in ("train", "dev")
            },
            "events_csv": Path(args.events_csv),
        }
        artifact_paths = [
            output / "confirmation_model.ubj",
            output / "train_samples.npz",
            output / "dev_sequential_candidates.npz",
            metrics_path,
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
                name: _fingerprint(path) for name, path in input_paths.items()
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
        raise RuntimeError(
            "sequential confirmation rejected on dev; eval was not loaded: "
            f"sensitivity>={sensitivity_floor:.6f}, "
            f"false_alarms_per_hour<={false_alarm_ceiling:.6f}"
        )
    dev_source_intervals = _source_intervals(dev_runs)
    dev_selected_alarms = sequential_alarms(
        dev_rows,
        dev_probability,
        selected["threshold"],
        selected["vote_window"],
        selected["votes_required"],
        override_threshold=selected["override_threshold"],
    )
    dev_strict_source_metrics = event_metrics(
        dev_long_events,
        dev_source_intervals,
        dev_durations,
        args.early_detection_tolerance_seconds,
    )
    dev_strict_selected_metrics = event_metrics(
        dev_long_events,
        dev_selected_alarms,
        dev_durations,
        args.early_detection_tolerance_seconds,
    )
    dev_exact_long_events = _long_events(
        dev_exact_event_rows,
        args.minimum_positive_event_seconds,
    )
    dev_exact_short_events = _short_events(
        dev_exact_event_rows,
        args.minimum_positive_event_seconds,
    )
    dev_exact_source_metrics = event_metrics(
        dev_exact_long_events,
        dev_source_intervals,
        dev_durations,
        args.early_detection_tolerance_seconds,
        ignored_events=dev_exact_short_events,
    )
    dev_exact_selected_metrics = event_metrics(
        dev_exact_long_events,
        dev_selected_alarms,
        dev_durations,
        args.early_detection_tolerance_seconds,
        ignored_events=dev_exact_short_events,
    )
    dev_rows["confirmation_threshold"] = np.asarray(selected["threshold"])
    dev_rows["vote_window"] = np.asarray(selected["vote_window"])
    dev_rows["votes_required"] = np.asarray(selected["votes_required"])
    dev_rows["override_threshold"] = np.asarray(selected["override_threshold"])
    dev_rows["early_detection_tolerance_seconds"] = np.asarray(
        args.early_detection_tolerance_seconds
    )
    dev_rows["split"] = np.asarray("dev")
    _save_npz(output / "dev_sequential_candidates.npz", dev_rows)
    dev_summary = _batch_summary(dev_rows)
    model.save_model(output / "confirmation_model.ubj")
    frozen_settings = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "confirmation_threshold": selected["threshold"],
        "vote_window": selected["vote_window"],
        "votes_required": selected["votes_required"],
        "override_threshold": selected["override_threshold"],
        "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
        "short_event_policy": "ignore merged events with duration <= threshold",
        "calibrator": calibrator.__dict__.copy(),
    }
    del dev, dev_rows, dev_probability, dev_raw_probability

    _log("dev settings frozen; loading eval for one-shot application", started_at)
    evaluation = load_evaluation_after_freeze(args.eval_data, frozen_settings)
    eval_source_durations = _load_durations(args.eval_durations)
    eval_patients, eval_records, eval_durations = _batch_identity(evaluation, eval_source_durations)
    assert_disjoint_split_patients({"train": train_patients, "dev": dev_patients, "eval": eval_patients})
    if evaluation.feature_schema_id != SOURCE_FEATURE_SCHEMA_ID or evaluation.window_seconds != float(train_rows["window_seconds"]):
        raise ValueError("train/eval source schemas or window durations differ")
    eval_exact_event_rows = _load_event_table(args.events_csv, "eval")
    eval_event_rows = merge_event_rows(eval_exact_event_rows)
    _validate_event_rows(eval_event_rows, eval_patients, eval_records, eval_durations, "eval")
    eval_runs = load_candidate_runs(args.eval_runs)
    eval_rows = build_sequential_batch(
        evaluation, eval_runs, eval_event_rows, args.minimum_positive_event_seconds
    )
    eval_probability = calibrator.transform(_positive_probability(model, eval_rows["features"]))
    eval_rows["confirmation_probability"] = eval_probability.astype(np.float32)
    eval_rows["confirmation_threshold"] = np.asarray(selected["threshold"])
    eval_rows["vote_window"] = np.asarray(selected["vote_window"])
    eval_rows["votes_required"] = np.asarray(selected["votes_required"])
    eval_rows["override_threshold"] = np.asarray(selected["override_threshold"])
    eval_rows["early_detection_tolerance_seconds"] = np.asarray(
        args.early_detection_tolerance_seconds
    )
    eval_rows["split"] = np.asarray("eval")
    _save_npz(output / "eval_sequential_candidates.npz", eval_rows)
    eval_long_events = _long_events(eval_event_rows, args.minimum_positive_event_seconds)
    eval_short_events = _short_events(eval_event_rows, args.minimum_positive_event_seconds)
    eval_source_intervals = _source_intervals(eval_runs)
    eval_confirmed_intervals = sequential_alarms(
        eval_rows,
        eval_probability,
        selected["threshold"],
        selected["vote_window"],
        selected["votes_required"],
        override_threshold=selected["override_threshold"],
    )
    eval_source_metrics = event_metrics(
        eval_long_events,
        eval_source_intervals,
        eval_durations,
        args.early_detection_tolerance_seconds,
        ignored_events=eval_short_events,
    )
    eval_metrics = event_metrics(
        eval_long_events,
        eval_confirmed_intervals,
        eval_durations,
        args.early_detection_tolerance_seconds,
        ignored_events=eval_short_events,
    )
    eval_strict_source_metrics = event_metrics(
        eval_long_events,
        eval_source_intervals,
        eval_durations,
        args.early_detection_tolerance_seconds,
    )
    eval_strict_metrics = event_metrics(
        eval_long_events,
        eval_confirmed_intervals,
        eval_durations,
        args.early_detection_tolerance_seconds,
    )
    eval_zero_tolerance_source_metrics = event_metrics(
        eval_long_events,
        eval_source_intervals,
        eval_durations,
        0.0,
        ignored_events=eval_short_events,
    )
    eval_zero_tolerance_metrics = event_metrics(
        eval_long_events,
        eval_confirmed_intervals,
        eval_durations,
        0.0,
        ignored_events=eval_short_events,
    )
    eval_exact_long_events = _long_events(
        eval_exact_event_rows,
        args.minimum_positive_event_seconds,
    )
    eval_exact_short_events = _short_events(
        eval_exact_event_rows,
        args.minimum_positive_event_seconds,
    )
    eval_exact_source_metrics = event_metrics(
        eval_exact_long_events,
        eval_source_intervals,
        eval_durations,
        args.early_detection_tolerance_seconds,
        ignored_events=eval_exact_short_events,
    )
    eval_exact_metrics = event_metrics(
        eval_exact_long_events,
        eval_confirmed_intervals,
        eval_durations,
        args.early_detection_tolerance_seconds,
        ignored_events=eval_exact_short_events,
    )

    metrics = {
        "format_version": 1,
        "detector_type": "experimental TUSZ per-second sequential 460-D confirmation",
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_dim": FEATURE_DIM,
        "target_policy": {
            "positive": f"merged event duration > {args.minimum_positive_event_seconds:g}s",
            "ignored": f"merged event duration <= {args.minimum_positive_event_seconds:g}s",
            "episode_normalization": "annotations separated by <=1 second merged per record before duration classification",
        },
        "scoring_policy": {
            "primary_view": "short_event_ignore",
            "early_detection_tolerance_seconds": args.early_detection_tolerance_seconds,
            "zero_tolerance_view": "reported separately for eval",
            "strict_view": "short-event alarms count false",
            "exact_event_comparison_view": "unmerged official annotation rows",
            "false_alarm_denominator": "recording time excluding target and ignored event durations",
        },
        "sampling": sampling_summary,
        "training_weight_sums": {
            "positive": float(train_weight[train_rows["target_labels"] == 1].sum()),
            "negative": float(train_weight[train_rows["target_labels"] == 0].sum()),
        },
        "frozen_settings": frozen_settings,
        "dev_event_marker_constraint": {
            "maximum_sensitivity_loss": args.maximum_dev_sensitivity_loss,
            "minimum_false_alarm_reduction": args.minimum_dev_false_alarm_reduction,
            "scoring_view": "short_event_ignore",
            "source_candidate_metrics": source_dev_metrics.to_dict(),
            "sensitivity_floor": max(0.0, source_dev_metrics.event_sensitivity - args.maximum_dev_sensitivity_loss),
            "false_alarms_per_hour_ceiling": source_dev_metrics.false_alarms_per_hour
            * (1.0 - args.minimum_dev_false_alarm_reduction),
            "selected_metrics": selected["metrics"].to_dict(),
            "strict_view": {
                "source_candidate_metrics": dev_strict_source_metrics.to_dict(),
                "selected_metrics": dev_strict_selected_metrics.to_dict(),
            },
            "exact_event_comparison_view": {
                "source_candidate_metrics": dev_exact_source_metrics.to_dict(),
                "selected_metrics": dev_exact_selected_metrics.to_dict(),
            },
            "grid": [
                {
                    "threshold": item["threshold"],
                    "vote_window": item["vote_window"],
                    "votes_required": item["votes_required"],
                    "override_threshold": item["override_threshold"],
                    "eligible": item["eligible"],
                    "metrics": item["metrics"].to_dict(),
                }
                for item in threshold_grid
            ],
        },
        "candidate_rows": {
            "train_sampled": _batch_summary(train_rows),
            "dev_all": dev_summary,
            "eval_all": _batch_summary(eval_rows),
        },
        "eval": {
            "source_candidate_metrics": eval_source_metrics.to_dict(),
            "confirmed_metrics": eval_metrics.to_dict(),
            "strict_view": {
                "source_candidate_metrics": eval_strict_source_metrics.to_dict(),
                "confirmed_metrics": eval_strict_metrics.to_dict(),
            },
            "zero_tolerance_view": {
                "source_candidate_metrics": eval_zero_tolerance_source_metrics.to_dict(),
                "confirmed_metrics": eval_zero_tolerance_metrics.to_dict(),
            },
            "exact_event_comparison_view": {
                "source_candidate_metrics": eval_exact_source_metrics.to_dict(),
                "confirmed_metrics": eval_exact_metrics.to_dict(),
            },
        },
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(json.dumps(_json_safe(metrics), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

    input_paths = {
        **{f"{split}_data": Path(getattr(args, f"{split}_data")) for split in ("train", "dev", "eval")},
        **{f"{split}_durations": Path(getattr(args, f"{split}_durations")) for split in ("train", "dev", "eval")},
        **{f"{split}_runs": Path(getattr(args, f"{split}_runs")) for split in ("train", "dev", "eval")},
        "events_csv": Path(args.events_csv),
    }
    artifact_paths = [
        output / "confirmation_model.ubj",
        output / "train_samples.npz",
        output / "dev_sequential_candidates.npz",
        output / "eval_sequential_candidates.npz",
        metrics_path,
    ]
    import xgboost

    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started_at,
        "command": [sys.executable, *sys.argv],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "xgboost": xgboost.__version__},
        "inputs": {name: _fingerprint(path) for name, path in input_paths.items()},
        "source": _fingerprint(Path(__file__)),
        "source_dependencies": _source_dependency_fingerprints(),
        "artifacts": {path.name: _fingerprint(path) for path in artifact_paths},
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    _log("sequential confirmation experiment complete", started_at)
    print(json.dumps(_json_safe({
        "threshold": selected["threshold"],
        "dev_source_sensitivity": source_dev_metrics.event_sensitivity,
        "dev_confirmed_sensitivity": selected["metrics"].event_sensitivity,
        "eval_source_sensitivity": eval_source_metrics.event_sensitivity,
        "eval_confirmed_sensitivity": eval_metrics.event_sensitivity,
        "output_dir": str(output),
    }), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
