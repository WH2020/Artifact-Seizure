"""Recompute the frozen TUSZ artifact-gate eval result from saved models."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

try:
    from .integrate_tusz_artifact_gate import _evaluate
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.modeling import ArtifactAwareDetector
    from .train_tusz_official_baseline import (
        _batch_identity,
        _load_durations,
        _load_event_table,
    )
except ImportError:
    from integrate_tusz_artifact_gate import _evaluate
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.modeling import ArtifactAwareDetector
    from train_tusz_official_baseline import (
        _batch_identity,
        _load_durations,
        _load_event_table,
    )


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-dir", required=True)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--eval-durations", required=True)
    parser.add_argument("--events-csv", required=True)
    return parser.parse_args()


def _metrics_match(left, right):
    return all(
        np.isclose(float(left[key]), float(right[key]), rtol=1e-9, atol=1e-9)
        if left[key] is not None and isinstance(left[key], (int, float))
        else left[key] == right[key]
        for key in left
    )


def main():
    args = _parse_args()
    gate_dir = Path(args.gate_dir).resolve()
    metrics = json.loads((gate_dir / "metrics.json").read_text(encoding="utf-8"))
    detector = ArtifactAwareDetector.load(gate_dir)
    batch = WindowBatch.from_npz(args.eval_data)
    _, _, record_durations = _batch_identity(
        batch, _load_durations(args.eval_durations)
    )
    events = [row["interval"] for row in _load_event_table(args.events_csv, "eval")]
    seizure_probability, artifact_probability = detector.predict_probabilities(
        batch.features, batch.feature_schema_id
    )
    with np.load(gate_dir / "eval_probabilities.npz", allow_pickle=False) as saved:
        saved_seizure = saved["seizure_probability"].astype(float)
        saved_artifact = saved["artifact_probability"].astype(float)
    probability_match = bool(
        np.allclose(saved_seizure, seizure_probability, rtol=2e-6, atol=2e-6)
        and np.allclose(saved_artifact, artifact_probability, rtol=2e-6, atol=2e-6)
    )
    gated, _ = _evaluate(
        batch,
        record_durations,
        events,
        seizure_probability,
        artifact_probability,
        detector.alarm_config,
        metrics["experiment"]["early_detection_tolerance_seconds"],
    )
    ungated_config = replace(detector.alarm_config, artifact_suppression=0.0)
    ungated, _ = _evaluate(
        batch,
        record_durations,
        events,
        seizure_probability,
        np.zeros(batch.size),
        ungated_config,
        metrics["experiment"]["early_detection_tolerance_seconds"],
    )
    gated_match = _metrics_match(gated["event"], metrics["eval"]["selected"]["event"])
    ungated_match = _metrics_match(
        ungated["event"], metrics["eval"]["ungated"]["event"]
    )
    report = {
        "passed": probability_match and gated_match and ungated_match,
        "probability_match": probability_match,
        "gated_event_match": gated_match,
        "ungated_event_match": ungated_match,
        "gated_event": gated["event"],
        "ungated_event": ungated["event"],
    }
    (gate_dir / "verification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
