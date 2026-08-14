"""Select and evaluate event-level operating point for an enhanced 460-D model."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from .optimized_pipeline.modeling import _positive_probability
    from .optimized_pipeline.postprocessing import AlarmConfig, build_alarm_intervals, artifact_adjusted_probability, _prepare_alarm_segments
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from optimized_pipeline.modeling import _positive_probability
    from optimized_pipeline.postprocessing import AlarmConfig, build_alarm_intervals, artifact_adjusted_probability, _prepare_alarm_segments


def _streams(batch):
    originals = [f"{p}::{r}" for p, r in zip(batch.patient_ids, batch.record_ids)]
    mapping = {key: f"s{index}" for index, key in enumerate(dict.fromkeys(originals))}
    return np.asarray([mapping[key] for key in originals], dtype="U12"), mapping


def _durations(batch, durations):
    _, mapping = _streams(batch)
    return {compact: float(durations[original]) for original, compact in mapping.items()}


def _evaluate(batch, probabilities, durations, config, prepared_segments=None, events=None, stream_ids=None, duration_map=None):
    if stream_ids is None:
        stream_ids, _ = _streams(batch)
    if prepared_segments is None:
        prepared_segments = _prepare_alarm_segments(stream_ids, batch.starts_seconds, batch.window_seconds)
    if events is None:
        events = labels_to_intervals(batch.labels, stream_ids, batch.starts_seconds, batch.window_seconds)
    if duration_map is None:
        duration_map = _durations(batch, durations)
    alarms = build_alarm_intervals(probabilities, np.zeros(batch.size), stream_ids, batch.starts_seconds, batch.window_seconds, config, _prepared_segments=prepared_segments)
    event = event_metrics(events, alarms, duration_map, 30.0)
    adjusted = artifact_adjusted_probability(probabilities, np.zeros(batch.size), config.artifact_suppression, config.seizure_override_threshold)
    window = window_metrics(batch.labels, (adjusted >= config.seizure_threshold).astype(np.int8))
    return {"event": event.to_dict(), "window": window.to_dict(), "alarms": len(alarms)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--durations", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from xgboost import XGBClassifier
    batch = WindowBatch.from_npz(args.data)
    metadata = json.loads((Path(args.model_dir) / "enhanced_single_training.json").read_text(encoding="utf-8"))
    calibrator = PlattCalibrator(**metadata["calibrator"])
    model = XGBClassifier(); model.load_model(Path(args.model_dir) / "confirmation_model.ubj")
    durations = json.loads(Path(args.durations).read_text(encoding="utf-8"))
    with np.load(args.split_indices, allow_pickle=False) as split:
        vi, ti = np.asarray(split["validation"], dtype=int), np.asarray(split["test"], dtype=int)
    validation = batch.subset(vi); test = batch.subset(ti)
    validation_streams, _ = _streams(validation)
    test_streams, _ = _streams(test)
    validation_prepared = _prepare_alarm_segments(validation_streams, validation.starts_seconds, validation.window_seconds)
    test_prepared = _prepare_alarm_segments(test_streams, test.starts_seconds, test.window_seconds)
    validation_events = labels_to_intervals(validation.labels, validation_streams, validation.starts_seconds, validation.window_seconds)
    test_events = labels_to_intervals(test.labels, test_streams, test.starts_seconds, test.window_seconds)
    validation_duration_map = _durations(validation, durations)
    test_duration_map = _durations(test, durations)
    validation_probability = calibrator.transform(_positive_probability(model, validation.features))
    test_probability = calibrator.transform(_positive_probability(model, test.features))

    # Keep the diagnostic search bounded.  The validation split has nearly
    # 500k windows; the alarm builder sorts and processes every stream for
    # each operating point.  These values cover the useful probability,
    # voting, and temporal regimes without making test data part of tuning.
    candidates = []
    for threshold in (0.001, 0.003, 0.005, 0.01, 0.02, 0.05):
        for vote_window, votes_required in ((1, 1), (3, 2), (5, 3)):
            for minimum_alarm_seconds in (1.0, 2.0):
                for merge_gap_seconds in (0.0, 5.0):
                    config = AlarmConfig(seizure_threshold=threshold, artifact_suppression=0.0, vote_window=vote_window, votes_required=votes_required, min_alarm_seconds=minimum_alarm_seconds, merge_gap_seconds=merge_gap_seconds, refractory_seconds=30.0)
                    result = _evaluate(validation, validation_probability, durations, config, validation_prepared, validation_events, validation_streams, validation_duration_map)
                    event = result["event"]
                    feasible = event["event_sensitivity"] >= 0.8 and event["alarm_duty_cycle"] <= 0.1
                    score = (0 if feasible else 1, event["false_alarms_per_hour"], event["alarm_duty_cycle"], -event["event_sensitivity"], threshold)
                    candidates.append((score, config, result))
    _, selected_config, validation_result = min(candidates, key=lambda item: item[0])
    test_result = _evaluate(test, test_probability, durations, selected_config, test_prepared, test_events, test_streams, test_duration_map)
    payload = {
        "experiment": "independent 460-D seizure model",
        "selection_policy": "operating point selected on TUEP validation only; test evaluated once",
        "selected_alarm_config": asdict(selected_config),
        "validation": validation_result,
        "test": test_result,
        "test_probability_quantiles": np.quantile(test_probability, [0.5, 0.9, 0.99, 0.999]).tolist(),
    }
    Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
