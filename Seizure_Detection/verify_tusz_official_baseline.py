"""Recompute a saved TUSZ baseline without changing its frozen settings."""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.metrics import event_metrics
    from .optimized_pipeline.modeling import ArtifactAwareDetector
    from .optimized_pipeline.postprocessing import build_alarm_intervals
    from .train_tusz_official_baseline import (
        _batch_identity,
        _evaluate,
        _load_durations,
        _load_event_table,
    )
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import event_metrics
    from optimized_pipeline.modeling import ArtifactAwareDetector
    from optimized_pipeline.postprocessing import build_alarm_intervals
    from train_tusz_official_baseline import (
        _batch_identity,
        _evaluate,
        _load_durations,
        _load_event_table,
    )


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--eval-durations", required=True)
    parser.add_argument("--events-csv", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    baseline_dir = Path(args.baseline_dir).resolve()
    metrics = json.loads((baseline_dir / "metrics.json").read_text(encoding="utf-8"))
    detector = ArtifactAwareDetector.load(baseline_dir)
    batch = WindowBatch.from_npz(args.eval_data)
    durations = _load_durations(args.eval_durations)
    _, records, record_durations = _batch_identity(batch, durations)
    event_rows = _load_event_table(args.events_csv, "eval")
    events = [row["interval"] for row in event_rows]
    if not {event.record_id for event in events}.issubset(records):
        raise ValueError("event table contains records absent from eval NPZ")

    probability, artifact_probability = detector.predict_probabilities(
        batch.features, batch.feature_schema_id
    )
    with np.load(baseline_dir / "eval_predictions.npz", allow_pickle=False) as saved:
        saved_probability = saved["seizure_probability"].astype(float)
    probability_match = bool(
        saved_probability.shape == probability.shape
        and np.allclose(saved_probability, probability, rtol=2e-6, atol=2e-6)
    )
    alarms = build_alarm_intervals(
        probability,
        artifact_probability,
        batch.record_ids,
        batch.starts_seconds,
        batch.window_seconds,
        detector.alarm_config,
    )
    recomputed = event_metrics(
        events,
        alarms,
        record_durations,
        metrics["experiment"]["early_detection_tolerance_seconds"],
    ).to_dict()
    recorded = metrics["eval"]["event"]
    metric_match = all(
        (
            np.isclose(float(recomputed[key]), float(recorded[key]), rtol=1e-9, atol=1e-9)
            if isinstance(recomputed[key], (float, int))
            and recorded[key] is not None
            else recomputed[key] == recorded[key]
        )
        for key in recomputed
    )
    diagnostics = json.loads(
        (baseline_dir / "eval_event_diagnostics.json").read_text(encoding="utf-8")
    )
    report = {
        "passed": probability_match and metric_match and len(diagnostics) == len(events),
        "probability_match": probability_match,
        "metric_match": metric_match,
        "saved_event_count": len(diagnostics),
        "event_table_count": len(events),
        "recomputed_event": recomputed,
    }
    (baseline_dir / "verification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
