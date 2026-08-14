"""Train a causal candidate-level 460-D confirmation branch on TUSZ."""

import argparse
from bisect import bisect_left
from dataclasses import replace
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
    from .optimized_pipeline.enhanced_features import _history_summary, _spatial_features
    from .optimized_pipeline.metrics import event_metrics
    from .optimized_pipeline.modeling import (
        ArtifactAwareDetector,
        _positive_probability,
        create_xgboost_classifier,
    )
    from .optimized_pipeline.postprocessing import (
        Interval,
        artifact_adjusted_probability,
        build_alarm_intervals,
    )
    from .train_tusz_official_baseline import (
        _batch_identity,
        _duration_metrics,
        _event_diagnostics,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
except ImportError:
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.enhanced_features import _history_summary, _spatial_features
    from optimized_pipeline.metrics import event_metrics
    from optimized_pipeline.modeling import (
        ArtifactAwareDetector,
        _positive_probability,
        create_xgboost_classifier,
    )
    from optimized_pipeline.postprocessing import (
        Interval,
        artifact_adjusted_probability,
        build_alarm_intervals,
    )
    from train_tusz_official_baseline import (
        _batch_identity,
        _duration_metrics,
        _event_diagnostics,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )


FEATURE_SCHEMA_ID = "candidate_causal_temporal_spatial460_v1"
FEATURE_DIM = 460
DEFAULT_CANDIDATE_THRESHOLDS = (0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05)
DEFAULT_CONFIRMATION_THRESHOLDS = (
    0.0,
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.3,
    0.5,
    0.7,
    0.9,
)


def _parse_args():
    parser = argparse.ArgumentParser()
    for split in ("train", "dev", "eval"):
        parser.add_argument(f"--{split}-data", required=True)
        parser.add_argument(f"--{split}-durations", required=True)
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--gate-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--chunk-rows", type=int, default=100_000)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    parser.add_argument("--minimum-candidate-dev-sensitivity", type=float, default=0.95)
    parser.add_argument("--maximum-candidate-dev-duty-cycle", type=float, default=0.2)
    parser.add_argument("--minimum-confirmed-dev-sensitivity", type=float, default=0.8)
    parser.add_argument("--maximum-confirmed-dev-duty-cycle", type=float, default=0.1)
    parser.add_argument(
        "--candidate-thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_CANDIDATE_THRESHOLDS,
    )
    parser.add_argument(
        "--confirmation-thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_CONFIRMATION_THRESHOLDS,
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


def _score_detector(detector, batch, chunk_rows):
    seizure_parts = []
    artifact_parts = []
    for start in range(0, batch.size, chunk_rows):
        seizure, artifact = detector.predict_probabilities(
            batch.features[start : start + chunk_rows], batch.feature_schema_id
        )
        seizure_parts.append(seizure)
        artifact_parts.append(artifact)
    return np.concatenate(seizure_parts), np.concatenate(artifact_parts)


def _candidate_config(base_config, threshold):
    return replace(
        base_config,
        seizure_threshold=float(threshold),
        vote_window=1,
        votes_required=1,
        min_alarm_seconds=1.0,
        merge_gap_seconds=0.0,
        refractory_seconds=0.0,
    )


def issue_candidate_alarms(
    feature_alarms,
    record_durations,
    window_seconds,
):
    """Map feature-window intervals to the times when their scores are available."""

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    durations = {
        str(record_id): float(duration)
        for record_id, duration in record_durations.items()
    }
    aligned_feature_alarms = []
    issued_alarms = []
    for alarm in sorted(feature_alarms):
        if alarm.record_id not in durations:
            raise ValueError(f"missing duration for record {alarm.record_id}")
        issued_start = alarm.start_seconds + window_seconds
        issued_end = min(
            durations[alarm.record_id], alarm.end_seconds + window_seconds
        )
        if issued_end <= issued_start:
            continue
        aligned_feature_alarms.append(alarm)
        issued_alarms.append(
            Interval(alarm.record_id, float(issued_start), float(issued_end))
        )
    return aligned_feature_alarms, issued_alarms


def select_candidate_config(
    batch,
    record_durations,
    events,
    seizure_probability,
    artifact_probability,
    base_config,
    thresholds,
    tolerance_seconds,
    minimum_sensitivity,
    maximum_duty_cycle,
):
    candidates = []
    for threshold in thresholds:
        config = _candidate_config(base_config, threshold)
        feature_alarms = build_alarm_intervals(
            seizure_probability,
            artifact_probability,
            batch.record_ids,
            batch.starts_seconds,
            batch.window_seconds,
            config,
        )
        feature_alarms, alarms = issue_candidate_alarms(
            feature_alarms,
            record_durations,
            batch.window_seconds,
        )
        metrics = event_metrics(events, alarms, record_durations, tolerance_seconds)
        candidates.append(
            {
                "config": config,
                "feature_alarms": feature_alarms,
                "alarms": alarms,
                "metrics": metrics,
                "eligible": (
                    metrics.event_sensitivity >= minimum_sensitivity
                    and metrics.alarm_duty_cycle <= maximum_duty_cycle
                ),
            }
        )
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    if not eligible:
        best_sensitivity = max(
            candidate["metrics"].event_sensitivity for candidate in candidates
        )
        raise ValueError(
            "no candidate generator met the dev constraints; best sensitivity was "
            f"{best_sensitivity:.6f}"
        )
    selected = min(
        eligible,
        key=lambda candidate: (
            candidate["metrics"].false_alarms_per_hour,
            candidate["metrics"].alarm_duty_cycle,
            -candidate["metrics"].event_sensitivity,
            -candidate["config"].seizure_threshold,
        ),
    )
    return selected, candidates


def _alarm_onset_matches(event, alarm, tolerance_seconds):
    return (
        event.record_id == alarm.record_id
        and event.start_seconds - tolerance_seconds
        <= alarm.start_seconds
        < event.end_seconds
    )


def label_candidate_alarms(events, alarms, tolerance_seconds):
    events = sorted(events)
    alarms = sorted(alarms)
    indices_by_record = {}
    starts_by_record = {}
    for index, alarm in enumerate(alarms):
        indices_by_record.setdefault(alarm.record_id, []).append(index)
        starts_by_record.setdefault(alarm.record_id, []).append(alarm.start_seconds)
    unmatched = set(range(len(alarms)))
    labels = np.zeros(len(alarms), dtype=np.int8)
    matched_event_indices = np.full(len(alarms), -1, dtype=np.int32)
    for event_index, event in enumerate(events):
        record_indices = indices_by_record.get(event.record_id, ())
        record_starts = starts_by_record.get(event.record_id, ())
        position = bisect_left(
            record_starts, event.start_seconds - tolerance_seconds
        )
        match = None
        while position < len(record_indices):
            alarm_index = record_indices[position]
            if alarms[alarm_index].start_seconds >= event.end_seconds:
                break
            if alarm_index in unmatched:
                match = alarm_index
                break
            position += 1
        if match is not None:
            labels[match] = 1
            matched_event_indices[match] = event_index
            unmatched.remove(match)
    events_by_record = {}
    for event in events:
        events_by_record.setdefault(event.record_id, []).append(event)
    for index in unmatched:
        if any(
            _alarm_onset_matches(event, alarms[index], tolerance_seconds)
            for event in events_by_record.get(alarms[index].record_id, ())
        ):
            labels[index] = -1
    return labels, matched_event_indices


def extract_candidate_features(
    batch,
    feature_alarms,
    issued_alarms,
    target_labels,
    matched_event_indices,
    seizure_probability,
    artifact_probability,
    alarm_config,
):
    feature_alarms = sorted(feature_alarms)
    issued_alarms = sorted(issued_alarms)
    if len(feature_alarms) != len(issued_alarms):
        raise ValueError("feature and issued candidate alarms must align")
    if len(issued_alarms) != len(target_labels):
        raise ValueError("candidate labels must align with alarms")
    if any(
        feature.record_id != issued.record_id
        or not np.isclose(
            issued.start_seconds,
            feature.start_seconds + batch.window_seconds,
            rtol=0.0,
            atol=1e-6,
        )
        for feature, issued in zip(feature_alarms, issued_alarms)
    ):
        raise ValueError("candidate issuance must follow feature availability")
    features = np.empty((len(issued_alarms), FEATURE_DIM), dtype=np.float32)
    patient_ids = np.empty(len(issued_alarms), dtype=batch.patient_ids.dtype)
    record_ids = np.asarray([alarm.record_id for alarm in issued_alarms])
    feature_starts = np.asarray(
        [alarm.start_seconds for alarm in feature_alarms], dtype=float
    )
    starts = np.asarray([alarm.start_seconds for alarm in issued_alarms], dtype=float)
    ends = np.asarray([alarm.end_seconds for alarm in issued_alarms], dtype=float)
    onset_indices = np.empty(len(issued_alarms), dtype=np.int64)

    alarm_indices_by_record = {}
    for alarm_index, alarm in enumerate(feature_alarms):
        alarm_indices_by_record.setdefault(alarm.record_id, []).append(alarm_index)
    boundaries = np.flatnonzero(
        (batch.patient_ids[1:] != batch.patient_ids[:-1])
        | (batch.record_ids[1:] != batch.record_ids[:-1])
    ) + 1
    for group in np.split(np.arange(batch.size), boundaries):
        record_id = str(batch.record_ids[group[0]])
        candidate_indices = alarm_indices_by_record.get(record_id)
        if not candidate_indices:
            continue
        group_starts = batch.starts_seconds[group]
        candidate_starts = feature_starts[candidate_indices]
        positions = np.searchsorted(group_starts, candidate_starts)
        if np.any(positions >= group.size) or not np.allclose(
            group_starts[positions], candidate_starts, rtol=0.0, atol=1e-6
        ):
            raise ValueError(f"candidate onsets do not align to windows for {record_id}")
        current = batch.features[group[positions]]
        features[candidate_indices, :80] = current
        cursor = 80
        for history_seconds in (2, 5):
            means, stds = _history_summary(
                batch.features[group], group_starts, history_seconds
            )
            features[candidate_indices, cursor : cursor + 80] = means[positions]
            cursor += 80
            features[candidate_indices, cursor : cursor + 80] = stds[positions]
            cursor += 80
        features[candidate_indices, cursor:] = _spatial_features(current)
        patient_ids[candidate_indices] = batch.patient_ids[group[0]]
        onset_indices[candidate_indices] = group[positions]

    if not np.isfinite(features).all():
        raise ValueError("candidate features are non-finite")
    adjusted_probability = artifact_adjusted_probability(
        seizure_probability,
        artifact_probability,
        alarm_config.artifact_suppression,
        alarm_config.seizure_override_threshold,
    )
    return {
        "features": features,
        "target_labels": np.asarray(target_labels, dtype=np.int8),
        "matched_event_indices": np.asarray(matched_event_indices, dtype=np.int32),
        "patient_ids": patient_ids,
        "record_ids": record_ids,
        "feature_window_starts_seconds": feature_starts,
        "starts_seconds": starts,
        "ends_seconds": ends,
        "seizure_probability_at_onset": seizure_probability[onset_indices],
        "artifact_probability_at_onset": artifact_probability[onset_indices],
        "adjusted_probability_at_onset": adjusted_probability[onset_indices],
        "feature_schema_id": FEATURE_SCHEMA_ID,
    }


def _save_candidate_batch(path, candidate_batch):
    np.savez_compressed(path, **candidate_batch)


def _candidate_intervals(candidate_batch):
    return [
        Interval(str(record_id), float(start), float(end))
        for record_id, start, end in zip(
            candidate_batch["record_ids"],
            candidate_batch["starts_seconds"],
            candidate_batch["ends_seconds"],
        )
    ]


def finalize_confirmed_alarms(
    candidate_batch,
    confirmation_probability,
    threshold,
    refractory_seconds,
):
    intervals = _candidate_intervals(candidate_batch)
    accepted_mask = np.asarray(confirmation_probability) >= threshold
    selected = [
        interval for interval, accepted in zip(intervals, accepted_mask) if accepted
    ]
    output = []
    by_record = {}
    for interval in selected:
        by_record.setdefault(interval.record_id, []).append(interval)
    for record_intervals in by_record.values():
        accepted = []
        for interval in sorted(record_intervals):
            if accepted:
                eligible_start = accepted[-1].end_seconds + refractory_seconds
                interval = (
                    Interval(
                        interval.record_id,
                        max(interval.start_seconds, eligible_start),
                        interval.end_seconds,
                    )
                    if interval.end_seconds > eligible_start
                    else None
                )
            if interval is not None:
                accepted.append(interval)
        output.extend(accepted)
    return sorted(output)


def select_confirmation_threshold(
    candidate_batch,
    confirmation_probability,
    events,
    record_durations,
    thresholds,
    refractory_seconds,
    tolerance_seconds,
    minimum_sensitivity,
    maximum_duty_cycle,
):
    candidates = []
    for threshold in thresholds:
        alarms = finalize_confirmed_alarms(
            candidate_batch,
            confirmation_probability,
            threshold,
            refractory_seconds,
        )
        metrics = event_metrics(events, alarms, record_durations, tolerance_seconds)
        candidates.append(
            {
                "threshold": float(threshold),
                "alarms": alarms,
                "metrics": metrics,
                "eligible": (
                    metrics.event_sensitivity >= minimum_sensitivity
                    and metrics.alarm_duty_cycle <= maximum_duty_cycle
                ),
            }
        )
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    if not eligible:
        raise ValueError("no confirmation threshold satisfies the dev constraints")
    selected = min(
        eligible,
        key=lambda candidate: (
            candidate["metrics"].false_alarms_per_hour,
            candidate["metrics"].alarm_duty_cycle,
            -candidate["metrics"].event_sensitivity,
            -candidate["threshold"],
        ),
    )
    return selected, candidates


def _candidate_summary(candidate_batch):
    labels = candidate_batch["target_labels"]
    return {
        "candidates": int(labels.size),
        "matched_event_candidates": int(np.sum(labels == 1)),
        "false_alarm_candidates": int(np.sum(labels == 0)),
        "censored_candidates": int(np.sum(labels == -1)),
    }


def _log(message, started_at):
    print(f"[{time.monotonic() - started_at:8.1f}s] {message}", flush=True)


def main():
    args = _parse_args()
    if args.chunk_rows <= 0:
        raise ValueError("chunk-rows must be positive")
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()
    detector = ArtifactAwareDetector.load(args.gate_dir)
    if detector.artifact_model is None or detector.alarm_config.artifact_suppression <= 0:
        raise ValueError("gate detector must contain an active artifact model")

    _log("loading and scoring TUSZ dev for candidate-generator selection", started_at)
    dev = WindowBatch.from_npz(args.dev_data)
    feature_schema_id = dev.feature_schema_id
    window_seconds = dev.window_seconds
    dev_patients, dev_records, dev_durations = _batch_identity(
        dev, _load_durations(args.dev_durations)
    )
    dev_event_rows = _load_event_table(args.events_csv, "dev")
    _validate_event_rows(
        dev_event_rows, dev_patients, dev_records, dev_durations, "dev"
    )
    dev_events = [row["interval"] for row in dev_event_rows]
    dev_seizure, dev_artifact = _score_detector(detector, dev, args.chunk_rows)
    selected_generator, generator_grid = select_candidate_config(
        dev,
        dev_durations,
        dev_events,
        dev_seizure,
        dev_artifact,
        detector.alarm_config,
        tuple(args.candidate_thresholds),
        args.early_detection_tolerance_seconds,
        args.minimum_candidate_dev_sensitivity,
        args.maximum_candidate_dev_duty_cycle,
    )
    candidate_config = selected_generator["config"]
    dev_labels, dev_event_indices = label_candidate_alarms(
        dev_events,
        selected_generator["alarms"],
        args.early_detection_tolerance_seconds,
    )
    dev_candidates = extract_candidate_features(
        dev,
        selected_generator["feature_alarms"],
        selected_generator["alarms"],
        dev_labels,
        dev_event_indices,
        dev_seizure,
        dev_artifact,
        candidate_config,
    )
    _save_candidate_batch(output / "dev_candidates.npz", dev_candidates)
    del dev, dev_seizure, dev_artifact

    _log("loading TUSZ train and building causal 460-D candidate rows", started_at)
    train = WindowBatch.from_npz(args.train_data)
    train_patients, train_records, train_durations = _batch_identity(
        train, _load_durations(args.train_durations)
    )
    if train.feature_schema_id != feature_schema_id or train.window_seconds != window_seconds:
        raise ValueError("train/dev feature schemas or window durations differ")
    overlap = train_patients & dev_patients
    if overlap:
        raise ValueError(f"train/dev patients overlap: {sorted(overlap)[:5]}")
    train_event_rows = _load_event_table(args.events_csv, "train")
    _validate_event_rows(
        train_event_rows, train_patients, train_records, train_durations, "train"
    )
    train_events = [row["interval"] for row in train_event_rows]
    train_seizure, train_artifact = _score_detector(detector, train, args.chunk_rows)
    train_feature_alarms = build_alarm_intervals(
        train_seizure,
        train_artifact,
        train.record_ids,
        train.starts_seconds,
        train.window_seconds,
        candidate_config,
    )
    train_feature_alarms, train_alarms = issue_candidate_alarms(
        train_feature_alarms,
        train_durations,
        train.window_seconds,
    )
    train_labels, train_event_indices = label_candidate_alarms(
        train_events, train_alarms, args.early_detection_tolerance_seconds
    )
    train_candidates = extract_candidate_features(
        train,
        train_feature_alarms,
        train_alarms,
        train_labels,
        train_event_indices,
        train_seizure,
        train_artifact,
        candidate_config,
    )
    _save_candidate_batch(output / "train_candidates.npz", train_candidates)
    del train, train_seizure, train_artifact

    train_mask = train_candidates["target_labels"] >= 0
    if np.unique(train_candidates["target_labels"][train_mask]).size != 2:
        raise ValueError("train candidates must contain matched and false candidates")
    _log("fitting candidate-level 460-D confirmation XGBoost", started_at)
    model = create_xgboost_classifier(
        train_candidates["target_labels"][train_mask],
        random_state=args.random_state,
    )
    model.fit(
        train_candidates["features"][train_mask],
        train_candidates["target_labels"][train_mask],
    )
    dev_calibration_mask = dev_candidates["target_labels"] >= 0
    dev_raw_probability = _positive_probability(model, dev_candidates["features"])
    calibrator = PlattCalibrator().fit(
        dev_raw_probability[dev_calibration_mask],
        dev_candidates["target_labels"][dev_calibration_mask],
    )
    dev_probability = calibrator.transform(dev_raw_probability)
    selected_confirmation, confirmation_grid = select_confirmation_threshold(
        dev_candidates,
        dev_probability,
        dev_events,
        dev_durations,
        tuple(args.confirmation_thresholds),
        detector.alarm_config.refractory_seconds,
        args.early_detection_tolerance_seconds,
        args.minimum_confirmed_dev_sensitivity,
        args.maximum_confirmed_dev_duty_cycle,
    )
    confirmation_threshold = selected_confirmation["threshold"]
    model.save_model(output / "confirmation_model.ubj")
    frozen_at_utc = datetime.now(timezone.utc).isoformat()

    _log("loading TUSZ eval after candidate and confirmation settings freeze", started_at)
    evaluation = WindowBatch.from_npz(args.eval_data)
    eval_patients, eval_records, eval_durations = _batch_identity(
        evaluation, _load_durations(args.eval_durations)
    )
    if (
        evaluation.feature_schema_id != feature_schema_id
        or evaluation.window_seconds != window_seconds
    ):
        raise ValueError("train/eval feature schemas or window durations differ")
    if train_patients & eval_patients or dev_patients & eval_patients:
        raise ValueError("official TUSZ split patients overlap")
    eval_event_rows = _load_event_table(args.events_csv, "eval")
    _validate_event_rows(
        eval_event_rows, eval_patients, eval_records, eval_durations, "eval"
    )
    eval_events = [row["interval"] for row in eval_event_rows]
    eval_seizure, eval_artifact = _score_detector(detector, evaluation, args.chunk_rows)
    eval_feature_alarms = build_alarm_intervals(
        eval_seizure,
        eval_artifact,
        evaluation.record_ids,
        evaluation.starts_seconds,
        evaluation.window_seconds,
        candidate_config,
    )
    eval_feature_alarms, eval_alarms = issue_candidate_alarms(
        eval_feature_alarms,
        eval_durations,
        evaluation.window_seconds,
    )
    eval_labels, eval_event_indices = label_candidate_alarms(
        eval_events, eval_alarms, args.early_detection_tolerance_seconds
    )
    eval_candidates = extract_candidate_features(
        evaluation,
        eval_feature_alarms,
        eval_alarms,
        eval_labels,
        eval_event_indices,
        eval_seizure,
        eval_artifact,
        candidate_config,
    )
    eval_probability = calibrator.transform(
        _positive_probability(model, eval_candidates["features"])
    )
    confirmed_alarms = finalize_confirmed_alarms(
        eval_candidates,
        eval_probability,
        confirmation_threshold,
        detector.alarm_config.refractory_seconds,
    )
    eval_metrics = event_metrics(
        eval_events,
        confirmed_alarms,
        eval_durations,
        args.early_detection_tolerance_seconds,
    )
    raw_candidate_metrics = event_metrics(
        eval_events,
        eval_alarms,
        eval_durations,
        args.early_detection_tolerance_seconds,
    )
    eval_event_rows = _event_diagnostics(
        eval_events,
        confirmed_alarms,
        args.early_detection_tolerance_seconds,
        {
            str(record_id): str(patient_id)
            for patient_id, record_id in zip(
                evaluation.patient_ids, evaluation.record_ids
            )
        },
    )
    eval_candidates["confirmation_probability"] = eval_probability.astype(np.float32)
    _save_candidate_batch(output / "eval_candidates.npz", eval_candidates)
    (output / "eval_event_diagnostics.json").write_text(
        json.dumps(_json_safe(eval_event_rows), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    metadata = {
        "format_version": 1,
        "detector_type": "TUSZ causal candidate-level 460-D confirmation experiment",
        "status": "post-baseline comparative benchmark; not untouched confirmation",
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_dim": FEATURE_DIM,
        "frozen_at_utc": frozen_at_utc,
        "random_state": args.random_state,
        "candidate_config": candidate_config.__dict__,
        "candidate_selection": {
            "minimum_dev_sensitivity": args.minimum_candidate_dev_sensitivity,
            "maximum_dev_duty_cycle": args.maximum_candidate_dev_duty_cycle,
            "selected_dev_metrics": selected_generator["metrics"].to_dict(),
            "grid": [
                {
                    "config": candidate["config"].__dict__,
                    "eligible": candidate["eligible"],
                    "metrics": candidate["metrics"].to_dict(),
                }
                for candidate in generator_grid
            ],
        },
        "confirmation": {
            "calibrator": calibrator.__dict__,
            "threshold": confirmation_threshold,
            "refractory_seconds": detector.alarm_config.refractory_seconds,
            "minimum_dev_sensitivity": args.minimum_confirmed_dev_sensitivity,
            "maximum_dev_duty_cycle": args.maximum_confirmed_dev_duty_cycle,
            "selected_dev_metrics": selected_confirmation["metrics"].to_dict(),
            "grid": [
                {
                    "threshold": candidate["threshold"],
                    "eligible": candidate["eligible"],
                    "metrics": candidate["metrics"].to_dict(),
                }
                for candidate in confirmation_grid
            ],
        },
        "candidate_counts": {
            "train": _candidate_summary(train_candidates),
            "dev": _candidate_summary(dev_candidates),
            "eval": _candidate_summary(eval_candidates),
        },
        "eval": {
            "raw_candidate_event": raw_candidate_metrics.to_dict(),
            "confirmed_event": eval_metrics.to_dict(),
            "confirmed_duration_strata": _duration_metrics(eval_event_rows),
        },
    }
    metadata_path = output / "metrics.json"
    metadata_path.write_text(
        json.dumps(_json_safe(metadata), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    source_root = Path(__file__).resolve().parent
    input_paths = {
        f"{split}_{kind}": Path(getattr(args, f"{split}_{kind}"))
        for split in ("train", "dev", "eval")
        for kind in ("data", "durations")
    }
    input_paths.update(
        {
            "events_csv": Path(args.events_csv),
            "gate_detector": Path(args.gate_dir) / "detector.json",
            "gate_seizure_model": Path(args.gate_dir) / "seizure_model.ubj",
            "gate_artifact_model": Path(args.gate_dir) / "artifact_model.ubj",
        }
    )
    artifact_paths = [
        output / "confirmation_model.ubj",
        output / "train_candidates.npz",
        output / "dev_candidates.npz",
        output / "eval_candidates.npz",
        output / "eval_event_diagnostics.json",
        metadata_path,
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
        "inputs": {name: _fingerprint(path) for name, path in input_paths.items()},
        "source": _fingerprint(source_root / Path(__file__).name),
        "artifacts": {path.name: _fingerprint(path) for path in artifact_paths},
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    _log("candidate confirmation experiment complete", started_at)
    print(
        json.dumps(
            _json_safe(
                {
                    "candidate_config": candidate_config.__dict__,
                    "confirmation_threshold": confirmation_threshold,
                    "candidate_counts": metadata["candidate_counts"],
                    "dev_confirmed_event": metadata["confirmation"][
                        "selected_dev_metrics"
                    ],
                    "eval_raw_candidate_event": raw_candidate_metrics.to_dict(),
                    "eval_confirmed_event": eval_metrics.to_dict(),
                    "eval_duration_strata": metadata["eval"][
                        "confirmed_duration_strata"
                    ],
                    "output_dir": str(output),
                }
            ),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
