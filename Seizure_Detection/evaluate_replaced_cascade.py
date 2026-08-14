"""Evaluate the 460-D model as the confirmation stage of the 80-D cascade."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.cascade import CascadeSeizureDetector
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from .optimized_pipeline.postprocessing import (
        AlarmConfig,
        _prepare_alarm_segments,
        artifact_adjusted_probability,
        build_alarm_intervals,
    )
    from .optimized_pipeline.modeling import _positive_probability
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.cascade import CascadeSeizureDetector
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from optimized_pipeline.postprocessing import (
        AlarmConfig,
        _prepare_alarm_segments,
        artifact_adjusted_probability,
        build_alarm_intervals,
    )
    from optimized_pipeline.modeling import _positive_probability


def stream_ids(batch):
    keys = [f"{p}::{r}" for p, r in zip(batch.patient_ids, batch.record_ids)]
    mapping = {key: f"s{i}" for i, key in enumerate(dict.fromkeys(keys))}
    return np.asarray([mapping[key] for key in keys], dtype="U16"), mapping


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(Path(path).resolve()), "size_bytes": Path(path).stat().st_size, "sha256": digest.hexdigest()}


def evaluate(batch, durations, seizure, artifact, config, prepared, events, ids, duration_map):
    alarms = build_alarm_intervals(
        seizure, artifact, ids, batch.starts_seconds, batch.window_seconds, config,
        _prepared_segments=prepared,
    )
    adjusted = artifact_adjusted_probability(
        seizure, artifact, config.artifact_suppression, config.seizure_override_threshold
    )
    result = {
        "event": event_metrics(events, alarms, duration_map, 30.0).to_dict(),
        "window": window_metrics(batch.labels, (adjusted >= config.seizure_threshold).astype(np.int8)).to_dict(),
        "alarms": len(alarms),
        "artifact_positive_fraction": float(np.mean(artifact >= 0.5)),
        "gate_suppression_fraction": float(np.mean((seizure >= config.seizure_threshold) & (adjusted < config.seizure_threshold))),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-data", required=True)
    parser.add_argument("--confirmation-data", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--durations", required=True)
    parser.add_argument("--cascade-dir", required=True)
    parser.add_argument("--enhanced-model-dir", required=True)
    parser.add_argument("--artifact-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    candidate = WindowBatch.from_npz(args.candidate_data)
    confirmation = WindowBatch.from_npz(args.confirmation_data)
    if candidate.size != confirmation.size:
        raise ValueError("candidate and confirmation rows are not aligned")
    if not (np.array_equal(candidate.patient_ids, confirmation.patient_ids)
            and np.array_equal(candidate.record_ids, confirmation.record_ids)
            and np.array_equal(candidate.starts_seconds, confirmation.starts_seconds)):
        raise ValueError("candidate and confirmation identity/timing mismatch")

    with np.load(args.split_indices, allow_pickle=False) as split:
        train_indices = np.asarray(split["train"], dtype=int)
        validation_indices = np.asarray(split["validation"], dtype=int)
        test_indices = np.asarray(split["test"], dtype=int)
    durations = json.loads(Path(args.durations).read_text(encoding="utf-8"))

    detector = CascadeSeizureDetector.load(args.cascade_dir)
    from xgboost import XGBClassifier
    enhanced_dir = Path(args.enhanced_model_dir)
    enhanced_meta = json.loads((enhanced_dir / "enhanced_single_training.json").read_text(encoding="utf-8"))
    enhanced_model = XGBClassifier(); enhanced_model.load_model(enhanced_dir / "confirmation_model.ubj")
    detector.confirmation_model = enhanced_model
    detector.confirmation_calibrator = PlattCalibrator(**enhanced_meta["calibrator"])

    artifact_dir = Path(args.artifact_model_dir)
    artifact_meta = json.loads((artifact_dir / "artifact_training.json").read_text(encoding="utf-8"))
    artifact_model = XGBClassifier(); artifact_model.load_model(artifact_dir / "artifact_model.ubj")
    detector.artifact_model = artifact_model
    detector.artifact_calibrator = PlattCalibrator(**artifact_meta["calibrator"])
    detector.artifact_feature_schema_id = candidate.feature_schema_id

    def score(indices):
        indices = np.asarray(indices, dtype=int)
        seizure_parts, artifact_parts = [], []
        for start in range(0, indices.size, 20000):
            part = indices[start:start + 20000]
            p_seizure, p_artifact = detector.predict_probabilities(
                candidate.features[part], confirmation.features[part], confirmation.feature_schema_id,
                candidate.features[part], candidate.feature_schema_id,
            )
            seizure_parts.append(p_seizure)
            artifact_parts.append(p_artifact)
        return np.concatenate(seizure_parts), np.concatenate(artifact_parts)

    validation = candidate.subset(validation_indices)
    test = candidate.subset(test_indices)
    val_ids, _ = stream_ids(validation); test_ids, _ = stream_ids(test)
    val_prepared = _prepare_alarm_segments(val_ids, validation.starts_seconds, validation.window_seconds)
    test_prepared = _prepare_alarm_segments(test_ids, test.starts_seconds, test.window_seconds)
    val_events = labels_to_intervals(validation.labels, val_ids, validation.starts_seconds, validation.window_seconds)
    test_events = labels_to_intervals(test.labels, test_ids, test.starts_seconds, test.window_seconds)
    val_duration_map = {sid: float(durations[key]) for key, sid in stream_ids(validation)[1].items()}
    test_duration_map = {sid: float(durations[key]) for key, sid in stream_ids(test)[1].items()}
    val_seizure, val_artifact = score(validation_indices)
    test_seizure, test_artifact = score(test_indices)

    candidates = []
    # Candidate threshold is deliberately included: the historical 0.01 gate
    # was never tuned after replacing the confirmation model.
    for candidate_threshold in (0.0, 0.001, 0.003, 0.005, 0.01, 0.02):
        detector.candidate_threshold = candidate_threshold
        val_seizure, val_artifact = score(validation_indices)
        for threshold in (0.001, 0.003, 0.005, 0.01, 0.02, 0.05):
            for suppression in (0.0, 0.25, 0.5, 0.75):
                for vote_window, votes_required in ((1, 1), (3, 2), (5, 3)):
                    config = AlarmConfig(
                        seizure_threshold=threshold, artifact_suppression=suppression,
                        vote_window=vote_window, votes_required=votes_required,
                        min_alarm_seconds=1.0, merge_gap_seconds=5.0, refractory_seconds=60.0,
                    )
                    metrics = evaluate(validation, durations, val_seizure, val_artifact, config,
                                        val_prepared, val_events, val_ids, val_duration_map)
                    event = metrics["event"]
                    feasible = event["event_sensitivity"] >= 0.8 and event["alarm_duty_cycle"] <= 0.1
                    score_key = (0 if feasible else 1, event["false_alarms_per_hour"],
                                 event["alarm_duty_cycle"], -event["event_sensitivity"],
                                 candidate_threshold, threshold, suppression)
                    candidates.append((score_key, candidate_threshold, config, metrics))
    _, selected_candidate_threshold, selected_config, validation_result = min(candidates, key=lambda item: item[0])
    detector.candidate_threshold = selected_candidate_threshold
    # Re-score test only after the validation configuration is frozen.
    test_seizure, test_artifact = score(test_indices)
    test_result = evaluate(test, durations, test_seizure, test_artifact, selected_config,
                           test_prepared, test_events, test_ids, test_duration_map)
    ungated = evaluate(test, durations, test_seizure, np.zeros(test.size),
                        replace(selected_config, artifact_suppression=0.0),
                        test_prepared, test_events, test_ids, test_duration_map)

    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    detector.artifact_suppression = selected_config.artifact_suppression
    detector.seizure_override_threshold = selected_config.seizure_override_threshold
    detector.save(output)
    shutil.copy2(args.split_indices, output / "cascade_split_indices.npz")
    payload = {
        "experiment": "80-D candidate + independently trained 460-D confirmation + filtered TUAR artifact gate",
        "selection_policy": "candidate threshold, alarm threshold, voting and artifact suppression selected on TUEP validation only; test evaluated once",
        "selected_candidate_threshold": selected_candidate_threshold,
        "selected_alarm_config": selected_config.__dict__,
        "validation": validation_result,
        "test": test_result,
        "test_ungated": ungated,
        "dataset_counts": {"tuep_windows": candidate.size, "tuep_train_windows": int(train_indices.size),
                           "tuep_validation_windows": int(validation_indices.size), "tuep_test_windows": int(test_indices.size)},
        "data_fingerprints": {
            "candidate_data": fingerprint(args.candidate_data),
            "confirmation_data": fingerprint(args.confirmation_data),
            "split_indices": fingerprint(args.split_indices),
            "enhanced_training": fingerprint(enhanced_dir / "enhanced_single_training.json"),
            "artifact_training": fingerprint(artifact_dir / "artifact_training.json"),
        },
    }
    (output / "replaced_cascade_metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    (output / "replaced_cascade_training.json").write_text(json.dumps({
        "format_version": 1,
        "experiment": payload["experiment"],
        "selected_candidate_threshold": selected_candidate_threshold,
        "selected_alarm_config": selected_config.__dict__,
        "selection_policy": payload["selection_policy"],
        "data_fingerprints": payload["data_fingerprints"],
    }, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
