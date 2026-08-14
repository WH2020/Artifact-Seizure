"""Train a two-stage Ceribell candidate/confirmation detector."""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .optimized_pipeline.cascade import fit_cascade
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.splitting import grouped_train_validation_test_split
except ImportError:
    from optimized_pipeline.cascade import fit_cascade
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.splitting import grouped_train_validation_test_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-data", required=True)
    parser.add_argument("--confirmation-data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--candidate-threshold", type=float, default=0.01)
    args = parser.parse_args()

    candidate = WindowBatch.from_npz(args.candidate_data)
    confirmation = WindowBatch.from_npz(args.confirmation_data)
    if candidate.labels.shape != confirmation.labels.shape:
        raise ValueError("candidate and confirmation batches must be row-aligned")
    if not np.array_equal(candidate.patient_ids, confirmation.patient_ids) or not np.array_equal(
        candidate.record_ids, confirmation.record_ids
    ) or not np.array_equal(candidate.starts_seconds, confirmation.starts_seconds):
        raise ValueError("candidate and confirmation batches must have identical identity/timing")
    split = grouped_train_validation_test_split(
        candidate.patient_ids, labels=candidate.labels, random_state=args.random_state
    )
    detector = fit_cascade(
        candidate.features,
        confirmation.features,
        candidate.labels,
        split.train,
        split.validation,
        confirmation.feature_schema_id,
        random_state=args.random_state,
        candidate_threshold=args.candidate_threshold,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    detector.save(output)
    np.savez_compressed(output / "cascade_split_indices.npz", train=split.train, validation=split.validation, test=split.test)
    payload = {
        "candidate_schema_id": candidate.feature_schema_id,
        "confirmation_schema_id": confirmation.feature_schema_id,
        "candidate_feature_dim": int(candidate.features.shape[1]),
        "confirmation_feature_dim": int(confirmation.features.shape[1]),
        "candidate_threshold": args.candidate_threshold,
        "confirmation_training_policy": "all positive candidate rows plus deterministic sampled negatives, max 300000 rows",
        "random_state": args.random_state,
        "split_rows": {name: int(getattr(split, name).size) for name in ("train", "validation", "test")},
        "patient_counts": {name: int(np.unique(candidate.patient_ids[getattr(split, name)]).size) for name in ("train", "validation", "test")},
    }
    # Evaluate only after the cascade is frozen; this is a diagnostic artifact,
    # not a second opportunity to tune on the test split.
    from optimized_pipeline.metrics import labels_to_intervals, event_metrics
    from optimized_pipeline.postprocessing import AlarmConfig, build_alarm_intervals
    from optimized_pipeline.enhanced_features import ENHANCED_FEATURE_SCHEMA_ID
    if confirmation.feature_schema_id != ENHANCED_FEATURE_SCHEMA_ID:
        raise ValueError("confirmation batch must use the enhanced feature schema")
    validation = candidate.subset(split.validation)
    validation_confirmation = confirmation.subset(split.validation)
    validation_candidate_raw = detector.candidate_model.predict_proba(validation.features)[:, 1]
    validation_confirmation_raw = detector.confirmation_model.predict_proba(validation_confirmation.features)[:, 1]
    validation_confirmation_probability = detector.confirmation_calibrator.transform(validation_confirmation_raw)
    validation_probability = np.where(
        validation_candidate_raw >= args.candidate_threshold,
        validation_confirmation_probability,
        0.0,
    )
    validation_stream_ids = [f"{p}::{r}" for p, r in zip(validation.patient_ids, validation.record_ids)]
    durations_path = Path(args.candidate_data).with_name("tuep_v3_1_0_ceribell8_durations.json")
    if not durations_path.is_file():
        raise FileNotFoundError(f"expected durations beside candidate data: {durations_path}")
    all_durations = json.loads(durations_path.read_text(encoding="utf-8"))
    validation_durations = {stream: float(all_durations[stream]) for stream in set(validation_stream_ids)}
    validation_events = labels_to_intervals(validation.labels, validation_stream_ids, validation.starts_seconds, validation.window_seconds)
    best = None
    for threshold in (
        0.00001, 0.00002, 0.00005, 0.0001, 0.0002, 0.0005,
        0.001, 0.002, 0.003, 0.005, 0.008, 0.01, 0.015, 0.02,
    ):
        for vote_window, votes_required in ((1, 1), (3, 2), (5, 3)):
            for minimum_alarm_seconds in (1.0, 2.0):
                config = AlarmConfig(
                    seizure_threshold=threshold,
                    artifact_suppression=0.0,
                    vote_window=vote_window,
                    votes_required=votes_required,
                    min_alarm_seconds=minimum_alarm_seconds,
                    merge_gap_seconds=5.0,
                    refractory_seconds=60.0,
                )
                alarms = build_alarm_intervals(validation_probability, np.zeros(validation.size), validation_stream_ids, validation.starts_seconds, validation.window_seconds, config)
                metrics = event_metrics(validation_events, alarms, validation_durations, 30.0)
                if metrics.event_sensitivity >= 0.8:
                    score = (metrics.false_alarms_per_hour, metrics.alarm_duty_cycle, -metrics.event_sensitivity)
                    if best is None or score < best[0]:
                        best = (score, threshold, config, metrics)
    if best is None:
        best = ((float("inf"), float("inf"), 0.0), 0.5, AlarmConfig(seizure_threshold=0.5, artifact_suppression=0.0, vote_window=3, votes_required=2, min_alarm_seconds=2.0, merge_gap_seconds=5.0, refractory_seconds=60.0), event_metrics(validation_events, [], validation_durations, 30.0))
    _, selected_threshold, selected_config, selected_validation_metrics = best
    detector.decision_threshold = float(selected_threshold)
    detector.save(output)
    payload["validation_operating_point"] = {"threshold": selected_threshold, "alarm_config": selected_config.__dict__, "event_metrics": selected_validation_metrics.to_dict()}
    test = candidate.subset(split.test)
    confirmation_test = confirmation.subset(split.test)
    candidate_raw = detector.candidate_model.predict_proba(test.features)[:, 1]
    confirmation_raw = detector.confirmation_model.predict_proba(confirmation_test.features)[:, 1]
    confirmation_probability = detector.confirmation_calibrator.transform(confirmation_raw)
    probability = np.where(candidate_raw >= args.candidate_threshold, confirmation_probability, 0.0)
    config = selected_config
    stream_ids = [f"{p}::{r}" for p, r in zip(test.patient_ids, test.record_ids)]
    alarms = build_alarm_intervals(probability, np.zeros(test.size), stream_ids, test.starts_seconds, test.window_seconds, config)
    durations = {stream: float(all_durations[stream]) for stream in set(stream_ids)}
    events = labels_to_intervals(test.labels, stream_ids, test.starts_seconds, test.window_seconds)
    payload["test_event_diagnostic"] = event_metrics(events, alarms, durations, 30.0).to_dict()
    payload["test_candidate_fraction"] = float(np.mean(candidate_raw >= args.candidate_threshold))
    payload["test_confirmed_fraction"] = float(np.mean(probability > 0.0))
    (output / "cascade_training.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
