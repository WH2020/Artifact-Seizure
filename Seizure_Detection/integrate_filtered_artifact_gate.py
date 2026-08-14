"""Attach a filtered TUAR artifact model to an existing 460-D cascade branch."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.cascade import CascadeSeizureDetector
    from .optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from .optimized_pipeline.postprocessing import AlarmConfig, artifact_adjusted_probability, build_alarm_intervals
    from .optimized_pipeline.selection import select_alarm_config
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.cascade import CascadeSeizureDetector
    from optimized_pipeline.metrics import event_metrics, labels_to_intervals, window_metrics
    from optimized_pipeline.postprocessing import AlarmConfig, artifact_adjusted_probability, build_alarm_intervals
    from optimized_pipeline.selection import select_alarm_config


def streams(batch):
    originals = [f"{p}::{r}" for p, r in zip(batch.patient_ids, batch.record_ids)]
    mapping = {key: f"s{index}" for index, key in enumerate(dict.fromkeys(originals))}
    return np.asarray([mapping[key] for key in originals], dtype="U12")


def durations_for(batch, durations):
    originals = [f"{p}::{r}" for p, r in zip(batch.patient_ids, batch.record_ids)]
    mapping = {key: f"s{index}" for index, key in enumerate(dict.fromkeys(originals))}
    return {mapping[key]: float(durations[key]) for key in mapping}


def evaluate(batch, durations, seizure, artifact, config):
    ids = streams(batch)
    alarms = build_alarm_intervals(seizure, artifact, ids, batch.starts_seconds, batch.window_seconds, config)
    events = labels_to_intervals(batch.labels, ids, batch.starts_seconds, batch.window_seconds)
    adjusted = artifact_adjusted_probability(seizure, artifact, config.artifact_suppression, config.seizure_override_threshold)
    return {
        "event": event_metrics(events, alarms, durations_for(batch, durations), 30.0).to_dict(),
        "window": window_metrics(batch.labels, (adjusted >= config.seizure_threshold).astype(np.int8)).to_dict(),
        "alarms": len(alarms),
        "artifact_positive_fraction": float(np.mean(artifact >= 0.5)),
        "gate_suppression_fraction": float(np.mean((seizure >= config.seizure_threshold) & (adjusted < config.seizure_threshold))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-data", required=True)
    parser.add_argument("--confirmation-data", required=True)
    parser.add_argument("--artifact-data", required=True)
    parser.add_argument("--durations", required=True)
    parser.add_argument("--cascade-dir", required=True)
    parser.add_argument("--artifact-model-dir", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    candidate = WindowBatch.from_npz(args.candidate_data)
    confirmation = WindowBatch.from_npz(args.confirmation_data)
    with np.load(args.artifact_data, allow_pickle=False) as artifact_npz:
        artifact_schema_id = str(artifact_npz["feature_schema_id"])
        artifact_window_count = int(artifact_npz["features"].shape[0])
    if candidate.size != confirmation.size:
        raise ValueError("candidate and confirmation data must be row-aligned")
    if not np.array_equal(candidate.patient_ids, confirmation.patient_ids) or not np.array_equal(candidate.record_ids, confirmation.record_ids) or not np.array_equal(candidate.starts_seconds, confirmation.starts_seconds):
        raise ValueError("candidate and confirmation identity/timing mismatch")
    if candidate.feature_schema_id != artifact_schema_id:
        raise ValueError("artifact model schema must match candidate schema")

    with np.load(args.split_indices, allow_pickle=False) as split:
        validation_indices, test_indices = split["validation"], split["test"]
    durations = json.loads(Path(args.durations).read_text(encoding="utf-8"))
    detector = CascadeSeizureDetector.load(args.cascade_dir)
    from xgboost import XGBClassifier
    from optimized_pipeline.calibration import PlattCalibrator
    artifact_metadata = json.loads((Path(args.artifact_model_dir) / "artifact_training.json").read_text(encoding="utf-8"))
    artifact_model = XGBClassifier()
    artifact_model.load_model(Path(args.artifact_model_dir) / "artifact_model.ubj")
    detector.artifact_model = artifact_model
    detector.artifact_calibrator = PlattCalibrator(**artifact_metadata["calibrator"])
    detector.artifact_feature_schema_id = artifact_schema_id

    validation = candidate.subset(validation_indices)
    validation_confirmation = None
    test = candidate.subset(test_indices)
    test_confirmation = None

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

    val_seizure, val_artifact = score(validation_indices)
    test_seizure, test_artifact_probability = score(test_indices)

    # Bounded validation-only grid. The full historical grid is prohibitively slow
    # for 491k windows because alarm construction is intentionally causal and per-stream.
    best = None
    for threshold in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        for suppression in (0.0, 0.25, 0.5, 0.75, 1.0):
            for vote_window, votes_required in ((1, 1), (3, 2)):
                c = AlarmConfig(seizure_threshold=threshold, artifact_suppression=suppression,
                                vote_window=vote_window, votes_required=votes_required,
                                min_alarm_seconds=1.0, merge_gap_seconds=5.0,
                                refractory_seconds=60.0)
                m = evaluate(validation, durations, val_seizure, val_artifact, c)
                eligible = m["event"]["event_sensitivity"] >= 0.8 and m["event"]["alarm_duty_cycle"] <= 0.1
                score = (0 if eligible else 1, m["event"]["false_alarms_per_hour"],
                         m["event"]["alarm_duty_cycle"], -m["event"]["event_sensitivity"], threshold, suppression)
                if best is None or score < best[0]:
                    best = (score, c, m["event"])
    _, config, val_metrics = best

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("candidate_model.ubj", "confirmation_model.ubj", "cascade_split_indices.npz"):
        shutil.copy2(Path(args.cascade_dir) / name, output / name)
    shutil.copy2(Path(args.artifact_model_dir) / "artifact_model.ubj", output / "artifact_model.ubj")
    detector.alarm_config = config
    detector.artifact_suppression = config.artifact_suppression
    detector.seizure_override_threshold = config.seizure_override_threshold
    detector.save(output)

    # Test is evaluated only after the validation operating point is frozen.
    val_result = evaluate(validation, durations, val_seizure, val_artifact, config)
    test_result = evaluate(test, durations, test_seizure, test_artifact_probability, config)
    ungated = evaluate(test, durations, test_seizure, np.zeros(test.size), replace(config, artifact_suppression=0.0))
    payload = {
        "experiment": "460-D cascade with filtered TUAR artifact gate",
        "selection_policy": "operating point selected on TUEP validation only; test evaluated once",
        "excluded_overlap_patients": json.loads((Path(args.artifact_data).with_name(Path(args.artifact_data).stem.replace('_windows','_audit') + '.json')).read_text(encoding='utf-8'))["excluded_overlap_patients"] if Path(args.artifact_data).with_name(Path(args.artifact_data).stem.replace('_windows','_audit') + '.json').exists() else [],
        "validation": val_result,
        "test": test_result,
        "test_ungated": ungated,
        "alarm_config": config.__dict__,
        "dataset_counts": {"tuep_windows": candidate.size, "tuep_test_windows": test.size, "filtered_tuar_windows": artifact_window_count},
    }
    (output / "cascade_artifact_gate.json").write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
