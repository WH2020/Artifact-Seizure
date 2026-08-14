"""Generate per-event diagnostics for a frozen seizure detector.

This is a read-only diagnostic pass. It never selects parameters and never
changes model or test-set results. The output is intentionally split into
event, alarm, and patient tables so window-level positives can be traced to
the exact stage that lost an event.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    from .optimized_pipeline.cascade import CascadeSeizureDetector
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.metrics import labels_to_intervals
    from .optimized_pipeline.postprocessing import (
        AlarmConfig,
        artifact_adjusted_probability,
        build_alarm_intervals,
        _prepare_alarm_segments,
    )
    from .optimized_pipeline.modeling import _positive_probability
except ImportError:
    from optimized_pipeline.cascade import CascadeSeizureDetector
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import labels_to_intervals
    from optimized_pipeline.postprocessing import (
        AlarmConfig,
        artifact_adjusted_probability,
        build_alarm_intervals,
        _prepare_alarm_segments,
    )
    from optimized_pipeline.modeling import _positive_probability


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_confirmation_lightweight(path):
    """Load the large 460-D matrix without WindowBatch's peak finite-check allocation."""
    with np.load(path, allow_pickle=False) as data:
        features = np.asarray(data["features"])
        return SimpleNamespace(
            features=features,
            labels=np.asarray(data["labels"]),
            patient_ids=np.asarray(data["patient_ids"]).astype(str),
            record_ids=np.asarray(data["record_ids"]).astype(str),
            starts_seconds=np.asarray(data["starts_seconds"], dtype=float),
            window_seconds=float(data["window_seconds"]),
            feature_schema_id=str(data["feature_schema_id"]),
            size=int(features.shape[0]),
        )


def _json_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _longest_run_seconds(starts, decisions, window_seconds):
    starts = np.asarray(starts, dtype=float)
    decisions = np.asarray(decisions, dtype=bool)
    best = 0.0
    current = 0.0
    for index, decision in enumerate(decisions):
        contiguous = index > 0 and np.isclose(
            starts[index] - starts[index - 1], window_seconds, rtol=0.0, atol=max(1e-6, window_seconds * 1e-6)
        )
        if decision and contiguous and decisions[index - 1]:
            current += window_seconds
        elif decision:
            current = window_seconds
        else:
            current = 0.0
        best = max(best, current)
    return float(best)


def _intersection_seconds(left, right):
    return max(0.0, min(left.end_seconds, right.end_seconds) - max(left.start_seconds, right.start_seconds))


def _score(detector, candidate, confirmation, indices, chunk_size=20000):
    indices = np.asarray(indices, dtype=int)
    candidate_raw = []
    confirmation_probability = []
    artifact_probability = []
    for start in range(0, indices.size, chunk_size):
        part = indices[start:start + chunk_size]
        candidate_part = candidate.features[part]
        confirmation_part = confirmation.features[part]
        candidate_raw.append(_positive_probability(detector.candidate_model, candidate_part))
        confirmation_raw = _positive_probability(detector.confirmation_model, confirmation_part)
        confirmation_probability.append(detector.confirmation_calibrator.transform(confirmation_raw))
        artifact_raw = _positive_probability(detector.artifact_model, candidate_part)
        artifact_probability.append(detector.artifact_calibrator.transform(artifact_raw))
    return (
        np.concatenate(candidate_raw),
        np.concatenate(confirmation_probability),
        np.concatenate(artifact_probability),
    )


def _diagnose_split(split_name, candidate, confirmation, indices, durations, detector, config):
    indices = np.asarray(indices, dtype=int)
    patient_ids = candidate.patient_ids[indices]
    record_ids = candidate.record_ids[indices]
    starts = candidate.starts_seconds[indices]
    labels = candidate.labels[indices]
    stream_ids = np.asarray([f"{p}::{r}" for p, r in zip(patient_ids, record_ids)], dtype="U64")
    stream_identity = {
        stream_id: (str(patient_id), str(record_id))
        for stream_id, patient_id, record_id in zip(stream_ids, patient_ids, record_ids)
    }
    candidate_raw, confirmation_probability, artifact_probability = _score(detector, candidate, confirmation, indices)
    candidate_pass = candidate_raw >= detector.candidate_threshold
    cascade_probability = np.where(candidate_pass, confirmation_probability, 0.0)
    adjusted_probability = artifact_adjusted_probability(
        cascade_probability,
        artifact_probability,
        config.artifact_suppression,
        config.seizure_override_threshold,
    )
    prepared = _prepare_alarm_segments(stream_ids, starts, candidate.window_seconds)
    alarms = build_alarm_intervals(
        cascade_probability,
        artifact_probability,
        stream_ids,
        starts,
        candidate.window_seconds,
        config,
        _prepared_segments=prepared,
    )
    events = labels_to_intervals(labels, stream_ids, starts, candidate.window_seconds)
    event_ids = [f"{split_name}-event-{index:03d}" for index in range(1, len(events) + 1)]
    event_keys = {
        (event.record_id, event.start_seconds, event.end_seconds): event_id
        for event, event_id in zip(events, event_ids)
    }
    unmatched_alarm_indices = set(range(len(alarms)))
    assigned_alarm_by_event = {}
    assigned_event_by_alarm = {}
    for event_index, event in enumerate(events):
        match = next((
            alarm_index
            for alarm_index in sorted(unmatched_alarm_indices)
            if alarms[alarm_index].record_id == event.record_id
            and event.start_seconds - 30.0 <= alarms[alarm_index].start_seconds < event.end_seconds
        ), None)
        if match is not None:
            assigned_alarm_by_event[event_index] = alarms[match]
            assigned_event_by_alarm[match] = event_ids[event_index]
            unmatched_alarm_indices.remove(match)
    event_rows = []
    for event_index, event in enumerate(events, start=1):
        event_id = event_ids[event_index - 1]
        mask = (
            (stream_ids == event.record_id)
            & (starts < event.end_seconds)
            & (starts + candidate.window_seconds > event.start_seconds)
        )
        event_order = np.flatnonzero(mask)
        event_order = event_order[np.argsort(starts[event_order], kind="stable")]
        event_starts = starts[event_order]
        event_labels = labels[event_order]
        event_candidate = candidate_raw[event_order]
        event_confirmation = confirmation_probability[event_order]
        event_artifact = artifact_probability[event_order]
        event_cascade = cascade_probability[event_order]
        event_adjusted = adjusted_probability[event_order]
        raw_positive = event_cascade >= config.seizure_threshold
        adjusted_positive = event_adjusted >= config.seizure_threshold
        suppressed = raw_positive & ~adjusted_positive
        true_window_count = int(np.sum(event_labels == 1))
        candidate_pass_count = int(np.sum(candidate_pass[event_order]))
        overlap_alarms = [alarm for alarm in alarms if alarm.record_id == event.record_id and _intersection_seconds(alarm, event) > 0]
        onset_alarms = [
            alarm for alarm in alarms
            if alarm.record_id == event.record_id
            and event.start_seconds - 30.0 <= alarm.start_seconds < event.end_seconds
        ]
        matched_alarm = assigned_alarm_by_event.get(event_index - 1)
        first_raw = event_starts[np.flatnonzero(raw_positive)[0]] if np.any(raw_positive) else None
        first_adjusted = event_starts[np.flatnonzero(adjusted_positive)[0]] if np.any(adjusted_positive) else None
        if matched_alarm is not None:
            reason = "detected"
        elif onset_alarms:
            reason = "alarm_already_matched_to_previous_event"
        elif overlap_alarms:
            reason = "overlap_without_onset_match"
        elif not np.any(raw_positive):
            reason = "confirmation_below_alarm_threshold"
        elif not np.any(adjusted_positive):
            reason = "artifact_gate_removed_all_alarm_candidates"
        else:
            reason = "temporal_vote_or_alarm_postprocessing"
        patient_id, record_id = stream_identity[event.record_id]
        event_rows.append({
            "split": split_name,
            "event_id": event_id,
            "patient_id": patient_id,
            "record_id": record_id,
            "stream_id": event.record_id,
            "event_start_seconds": float(event.start_seconds),
            "event_end_seconds": float(event.end_seconds),
            "event_duration_seconds": float(event.end_seconds - event.start_seconds),
            "true_window_count": true_window_count,
            "candidate_pass_count": candidate_pass_count,
            "candidate_pass_fraction": float(candidate_pass_count / true_window_count) if true_window_count else 0.0,
            "max_candidate_raw": float(np.max(event_candidate)) if event_order.size else 0.0,
            "max_confirmation_probability": float(np.max(event_confirmation)) if event_order.size else 0.0,
            "max_cascade_probability": float(np.max(event_cascade)) if event_order.size else 0.0,
            "max_adjusted_probability": float(np.max(event_adjusted)) if event_order.size else 0.0,
            "cascade_positive_window_count": int(np.sum(raw_positive)),
            "adjusted_positive_window_count": int(np.sum(adjusted_positive)),
            "event_window_sensitivity": float(np.sum((event_labels == 1) & adjusted_positive) / true_window_count) if true_window_count else 0.0,
            "artifact_positive_fraction": float(np.mean(event_artifact >= 0.5)) if event_order.size else 0.0,
            "gate_suppressed_positive_count": int(np.sum(suppressed)),
            "longest_cascade_positive_run_seconds": _longest_run_seconds(event_starts, raw_positive, candidate.window_seconds),
            "longest_adjusted_positive_run_seconds": _longest_run_seconds(event_starts, adjusted_positive, candidate.window_seconds),
            "first_cascade_positive_offset_seconds": float(first_raw - event.start_seconds) if first_raw is not None else None,
            "first_adjusted_positive_offset_seconds": float(first_adjusted - event.start_seconds) if first_adjusted is not None else None,
            "overlap_alarm_count": len(overlap_alarms),
            "onset_match": bool(matched_alarm is not None),
            "overlap_match": bool(overlap_alarms),
            "alarm_start_offset_seconds": float(matched_alarm.start_seconds - event.start_seconds) if matched_alarm is not None else None,
            "alarm_end_offset_seconds": float(matched_alarm.end_seconds - event.start_seconds) if matched_alarm is not None else None,
            "matched_alarm_start_seconds": float(matched_alarm.start_seconds) if matched_alarm is not None else None,
            "matched_alarm_end_seconds": float(matched_alarm.end_seconds) if matched_alarm is not None else None,
            "diagnosis": reason,
        })

    alarm_rows = []
    for alarm_index, alarm in enumerate(alarms, start=1):
        same_record_events = [event for event in events if event.record_id == alarm.record_id]
        overlap_events = [event for event in same_record_events if _intersection_seconds(alarm, event) > 0]
        onset_events = [event for event in same_record_events if event.start_seconds - 30.0 <= alarm.start_seconds < event.end_seconds]
        patient_id, record_id = stream_identity[alarm.record_id]
        alarm_rows.append({
            "split": split_name,
            "alarm_id": f"{split_name}-alarm-{alarm_index:04d}",
            "patient_id": patient_id,
            "record_id": record_id,
            "stream_id": alarm.record_id,
            "alarm_start_seconds": float(alarm.start_seconds),
            "alarm_end_seconds": float(alarm.end_seconds),
            "alarm_duration_seconds": float(alarm.end_seconds - alarm.start_seconds),
            "overlap_event_count": len(overlap_events),
            "onset_match_event_count": len(onset_events),
            "overlap_event_ids": ";".join(event_keys[(event.record_id, event.start_seconds, event.end_seconds)] for event in overlap_events),
            "onset_match_event_ids": ";".join(event_keys[(event.record_id, event.start_seconds, event.end_seconds)] for event in onset_events),
            "assigned_event_id": assigned_event_by_alarm.get(alarm_index - 1, ""),
            "is_false_alarm_by_onset_rule": (alarm_index - 1) in unmatched_alarm_indices and not bool(onset_events),
            "is_censored_duplicate_alarm": (alarm_index - 1) in unmatched_alarm_indices and bool(onset_events),
        })

    return event_rows, alarm_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-data", required=True)
    parser.add_argument("--confirmation-data", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--durations", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    candidate = WindowBatch.from_npz(args.candidate_data)
    confirmation = _load_confirmation_lightweight(args.confirmation_data)
    if candidate.size != confirmation.size:
        raise ValueError("candidate and confirmation rows are not aligned")
    if not (np.array_equal(candidate.patient_ids, confirmation.patient_ids)
            and np.array_equal(candidate.record_ids, confirmation.record_ids)
            and np.array_equal(candidate.starts_seconds, confirmation.starts_seconds)):
        raise ValueError("candidate and confirmation identity/timing mismatch")
    detector = CascadeSeizureDetector.load(args.model_dir)
    metadata = json.loads((Path(args.model_dir) / "replaced_cascade_metrics.json").read_text(encoding="utf-8"))
    config = AlarmConfig(**metadata["selected_alarm_config"])
    durations = json.loads(Path(args.durations).read_text(encoding="utf-8"))
    with np.load(args.split_indices, allow_pickle=False) as split:
        split_indices = {name: np.asarray(split[name], dtype=int) for name in ("validation", "test")}

    all_events = []
    all_alarms = []
    for split_name, indices in split_indices.items():
        event_rows, alarm_rows = _diagnose_split(split_name, candidate, confirmation, indices, durations, detector, config)
        all_events.extend(event_rows)
        all_alarms.extend(alarm_rows)

    patient_accumulator = defaultdict(list)
    for row in all_events:
        patient_accumulator[(row["split"], row["patient_id"])].append(row)
    for row in all_alarms:
        patient_accumulator.setdefault((row["split"], row["patient_id"]), [])
    patient_rows = []
    for (split_name, patient_id), rows in sorted(patient_accumulator.items()):
        patient_rows.append({
            "split": split_name,
            "patient_id": patient_id,
            "event_count": len(rows),
            "onset_detected_events": int(sum(row["onset_match"] for row in rows)),
            "overlap_detected_events": int(sum(row["overlap_match"] for row in rows)),
            "onset_event_sensitivity": float(np.mean([row["onset_match"] for row in rows])) if rows else 0.0,
            "overlap_event_sensitivity": float(np.mean([row["overlap_match"] for row in rows])) if rows else 0.0,
            "mean_event_window_sensitivity": float(np.mean([row["event_window_sensitivity"] for row in rows])) if rows else 0.0,
            "max_event_probability": float(max(row["max_adjusted_probability"] for row in rows)) if rows else 0.0,
            "false_alarm_count": int(sum(1 for alarm in all_alarms if alarm["split"] == split_name and alarm["patient_id"] == patient_id and alarm["is_false_alarm_by_onset_rule"])),
        })

    output = Path(args.output_dir)
    _write_csv(output / "event_diagnosis.csv", all_events)
    _write_csv(output / "alarm_diagnosis.csv", all_alarms)
    _write_csv(output / "patient_diagnosis.csv", patient_rows)
    summary = {
        "experiment": metadata["experiment"],
        "model_dir": str(Path(args.model_dir).resolve()),
        "selection_policy": metadata["selection_policy"],
        "alarm_config": config.__dict__,
        "event_counts": {
            split: {
                "events": int(sum(row["split"] == split for row in all_events)),
                "onset_detected": int(sum(row["split"] == split and row["onset_match"] for row in all_events)),
                "overlap_detected": int(sum(row["split"] == split and row["overlap_match"] for row in all_events)),
            }
            for split in ("validation", "test")
        },
        "diagnosis_counts": {
            split: dict(Counter(row["diagnosis"] for row in all_events if row["split"] == split))
            for split in ("validation", "test")
        },
        "files": {
            "event_diagnosis_csv": str((output / "event_diagnosis.csv").resolve()),
            "alarm_diagnosis_csv": str((output / "alarm_diagnosis.csv").resolve()),
            "patient_diagnosis_csv": str((output / "patient_diagnosis.csv").resolve()),
        },
    }
    (output / "event_diagnosis_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
