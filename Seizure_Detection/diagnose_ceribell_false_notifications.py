"""Export patient-level false-notification diagnostics from a frozen TUSZ replay.

The tool deliberately writes only derived tabular/JSON metadata.  It never copies
EEG windows or candidate feature matrices into its output directory.
"""

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

try:
    from .evaluate_ceribell_inspired_output import (
        _decisions_to_intervals,
        _load_candidate_batch,
        _load_confirmation_runtime,
        _load_split,
        _score_detector,
        _validate_window_times,
        candidate_confirmation_evidence_decisions,
        causal_gate_evidence_decisions,
    )
    from .optimized_pipeline.burden import (
        BurdenConfig,
        build_burden_notifications,
        build_burden_trace,
        build_event_marker_notifications,
    )
    from .optimized_pipeline.modeling import ArtifactAwareDetector
except ImportError:
    from evaluate_ceribell_inspired_output import (
        _decisions_to_intervals,
        _load_candidate_batch,
        _load_confirmation_runtime,
        _load_split,
        _score_detector,
        _validate_window_times,
        candidate_confirmation_evidence_decisions,
        causal_gate_evidence_decisions,
    )
    from optimized_pipeline.burden import (
        BurdenConfig,
        build_burden_notifications,
        build_burden_trace,
        build_event_marker_notifications,
    )
    from optimized_pipeline.modeling import ArtifactAwareDetector


VIEWS = ("strict", "short_event_ignore")


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--eval-durations", required=True)
    parser.add_argument("--dev-data", required=True, help="Used only for split leakage validation")
    parser.add_argument("--dev-durations", required=True, help="Used only for split leakage validation")
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--gate-dir", required=True)
    parser.add_argument("--confirmation-dir", required=True)
    parser.add_argument("--ceribell-metrics", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--chunk-rows", type=int, default=100_000)
    parser.add_argument("--episode-gap-seconds", type=float, default=30.0)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    parser.add_argument("--marker-post-event-tolerance-seconds", type=float, default=10.0)
    parser.add_argument("--burden-post-event-tolerance-seconds", type=float, default=30.0)
    return parser.parse_args()


def _record_patient_map(batch):
    mapping = {}
    for patient_id, record_id in zip(batch.patient_ids, batch.record_ids):
        record_id, patient_id = str(record_id), str(patient_id)
        known = mapping.setdefault(record_id, patient_id)
        if known != patient_id:
            raise ValueError(f"record belongs to multiple patients: {record_id}")
    return mapping


def validate_split_identities(dev, evaluation, candidate_batch):
    """Reject patient overlap and stale/misaligned candidate artifacts."""
    if dev["patients"] & evaluation["patients"]:
        raise ValueError("TUSZ dev/eval patients overlap")
    _validate_window_times(evaluation["batch"], evaluation["durations"])
    record_patients = _record_patient_map(evaluation["batch"])
    candidate_records = {str(value) for value in candidate_batch["record_ids"]}
    unknown = candidate_records - set(record_patients)
    if unknown:
        raise ValueError(f"candidate records are absent from eval data: {sorted(unknown)[:3]}")
    for record_id, patient_id, feature_start, start, end in zip(
        candidate_batch["record_ids"],
        candidate_batch["patient_ids"],
        candidate_batch["feature_window_starts_seconds"],
        candidate_batch["starts_seconds"],
        candidate_batch["ends_seconds"],
    ):
        record_id = str(record_id)
        if record_patients[record_id] != str(patient_id):
            raise ValueError(f"candidate patient mismatch for {record_id}")
        if not (0 <= feature_start < start < end <= evaluation["durations"][record_id]):
            raise ValueError(f"non-causal or out-of-range candidate timing for {record_id}")
        if not np.isclose(start - feature_start, evaluation["batch"].window_seconds):
            raise ValueError(f"candidate issuance is not aligned to window availability for {record_id}")
    if "confirmation_probability" in candidate_batch and not np.all(
        np.isfinite(candidate_batch["confirmation_probability"])
    ):
        raise ValueError("candidate confirmation probabilities are non-finite")


def _matches(event, notification, early_seconds, post_seconds):
    return (
        event.record_id == notification.record_id
        and event.start_seconds - early_seconds <= notification.time_seconds
        < event.end_seconds + post_seconds
    )


def classify_notifications(target_events, short_events, notifications, early_seconds, post_seconds):
    """Classify notifications with the same one-to-one target matching as burden.py."""
    notifications = sorted(notifications)
    unmatched = set(range(len(notifications)))
    state = ["false"] * len(notifications)
    for event in sorted(target_events):
        candidates = [
            index for index in unmatched
            if _matches(event, notifications[index], early_seconds, post_seconds)
        ]
        if candidates:
            index = min(candidates, key=lambda value: notifications[value].time_seconds)
            state[index] = "target_match"
            unmatched.remove(index)
    for index in unmatched:
        notification = notifications[index]
        if any(_matches(event, notification, early_seconds, post_seconds) for event in target_events):
            state[index] = "censored_target"
        elif any(_matches(event, notification, early_seconds, post_seconds) for event in short_events):
            state[index] = "short_event_match"
    return state


def _candidate_evidence(candidate_batch, notification, lookback_seconds):
    """Use only candidate rows whose onset-time features were available by notification."""
    if candidate_batch is None:
        return {}
    if lookback_seconds <= 0:
        raise ValueError("candidate evidence lookback must be positive")
    window_start = notification.time_seconds - lookback_seconds
    mask = (
        candidate_batch["record_ids"].astype(str) == notification.record_id
    ) & (
        candidate_batch["starts_seconds"].astype(float) <= notification.time_seconds + 1e-6
    ) & (
        candidate_batch["ends_seconds"].astype(float) > window_start
    ) & (
        candidate_batch["starts_seconds"].astype(float) < notification.time_seconds + 1e-6
    )
    if not np.any(mask):
        return {}
    indices = np.flatnonzero(mask)
    probabilities = candidate_batch["confirmation_probability"].astype(float)[mask]
    adjusted = candidate_batch["adjusted_probability_at_onset"].astype(float)[mask]
    seizure = candidate_batch["seizure_probability_at_onset"].astype(float)[mask]
    artifact = candidate_batch["artifact_probability_at_onset"].astype(float)[mask]
    best = int(np.argmax(probabilities))
    source_index = int(indices[best])
    return {
        "candidate_count_available": int(mask.sum()),
        "candidate_npz_row_at_max_confirmation": source_index,
        "candidate_feature_start_seconds_at_max_confirmation": float(
            candidate_batch["feature_window_starts_seconds"][source_index]
        ),
        "confirmation_probability_max": float(np.max(probabilities)),
        "adjusted_probability_max": float(np.max(adjusted)),
        "seizure_probability_max": float(np.max(seizure)),
        "artifact_probability_max": float(np.max(artifact)),
    }


def _episodes(rows, gap_seconds):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["scheme"], row["tier"], row["view"], row["record_id"]), []).append(row)
    output = []
    for (_, _, _, _), group in grouped.items():
        current = None
        for row in sorted(group, key=lambda value: value["notification_time_seconds"]):
            if current is None or row["notification_time_seconds"] - current["end_seconds"] > gap_seconds:
                if current is not None:
                    output.append(current)
                current = {
                    "scheme": row["scheme"], "tier": row["tier"], "view": row["view"],
                    "record_id": row["record_id"], "patient_id": row["patient_id"],
                    "start_seconds": row["notification_time_seconds"], "end_seconds": row["notification_time_seconds"],
                    "notification_count": 0, "burden_fraction_max": None,
                    "confirmation_probability_max": None, "adjusted_probability_max": None,
                    "candidate_npz_row_at_max_confirmation": None,
                    "candidate_feature_start_seconds_at_max_confirmation": None,
                }
            current["end_seconds"] = row["notification_time_seconds"]
            current["notification_count"] += 1
            for key in ("burden_fraction", "confirmation_probability_max", "adjusted_probability_max"):
                value = row.get(key)
                if value is not None and np.isfinite(value):
                    current[key if key != "burden_fraction" else "burden_fraction_max"] = max(
                        current[key if key != "burden_fraction" else "burden_fraction_max"] or value, value
                    )
            probability = row.get("confirmation_probability_max")
            if probability is not None and (
                current["candidate_npz_row_at_max_confirmation"] is None
                or probability >= current["confirmation_probability_max"]
            ):
                current["candidate_npz_row_at_max_confirmation"] = row.get("candidate_npz_row_at_max_confirmation")
                current["candidate_feature_start_seconds_at_max_confirmation"] = row.get("candidate_feature_start_seconds_at_max_confirmation")
        if current is not None:
            output.append(current)
    for row in output:
        row["duration_seconds"] = row["end_seconds"] - row["start_seconds"]
    return sorted(output, key=lambda value: (value["scheme"], value["tier"], value["view"], value["record_id"], value["start_seconds"]))


def build_diagnostics(notifications_by_scheme_tier, target_events, short_events, record_patients, candidate_batch, *, early_seconds, post_seconds_by_tier, lookback_seconds_by_tier, episode_gap_seconds):
    """Return patient Pareto rows and false-notification/episode manifests."""
    false_rows = []
    for (scheme, tier), notifications in sorted(notifications_by_scheme_tier.items()):
        post_seconds = post_seconds_by_tier[tier]
        states = classify_notifications(target_events, short_events, notifications, early_seconds, post_seconds)
        for notification, state in zip(sorted(notifications), states):
            for view in VIEWS:
                is_false = (
                    state not in {"target_match", "censored_target"}
                    if view == "strict"
                    else state not in {"target_match", "censored_target", "short_event_match"}
                )
                if not is_false:
                    continue
                evidence = _candidate_evidence(
                    candidate_batch if scheme == "confirmation460" else None,
                    notification,
                    lookback_seconds_by_tier[tier],
                )
                false_rows.append({
                    "scheme": scheme, "tier": tier, "view": view,
                    "record_id": notification.record_id, "patient_id": record_patients[notification.record_id],
                    "notification_time_seconds": float(notification.time_seconds),
                    "burden_fraction": None if not np.isfinite(notification.burden_fraction) else float(notification.burden_fraction),
                    "classification": state, **evidence,
                })
    false_rows.sort(key=lambda value: (value["scheme"], value["tier"], value["view"], value["patient_id"], value["record_id"], value["notification_time_seconds"]))
    totals = {}
    for row in false_rows:
        totals[(row["scheme"], row["tier"], row["view"])] = totals.get((row["scheme"], row["tier"], row["view"]), 0) + 1
    patient_rows = []
    grouped = {}
    for row in false_rows:
        grouped[(row["scheme"], row["tier"], row["view"], row["patient_id"])] = grouped.get((row["scheme"], row["tier"], row["view"], row["patient_id"]), 0) + 1
    for (scheme, tier, view, patient_id), count in sorted(grouped.items()):
        patient_rows.append({"scheme": scheme, "tier": tier, "view": view, "patient_id": patient_id, "false_notifications": count, "false_fraction": count / totals[(scheme, tier, view)]})
    ranked = []
    for key in sorted(totals):
        rows = sorted((row for row in patient_rows if (row["scheme"], row["tier"], row["view"]) == key), key=lambda value: (-value["false_notifications"], value["patient_id"]))
        cumulative = 0
        for rank, row in enumerate(rows, 1):
            cumulative += row["false_notifications"]
            ranked.append({**row, "patient_rank": rank, "cumulative_false_fraction": cumulative / totals[key], "top_patient_concentration": rows[0]["false_fraction"]})
    return ranked, false_rows, _episodes(false_rows, episode_gap_seconds)


def build_summary(patient_rows, false_rows):
    """Summarize false-notification concentration for each exported view."""
    output = {}
    keys = sorted({(row["scheme"], row["tier"], row["view"]) for row in false_rows})
    for scheme, tier, view in keys:
        patients = [
            row for row in patient_rows
            if (row["scheme"], row["tier"], row["view"]) == (scheme, tier, view)
        ]
        total = sum(row["false_notifications"] for row in patients)
        ranked = sorted(patients, key=lambda row: (-row["false_notifications"], row["patient_id"]))
        output[f"{scheme}/{tier}/{view}"] = {
            "scheme": scheme,
            "tier": tier,
            "view": view,
            "false_notifications": total,
            "patients_with_false_notifications": len(patients),
            "top1_cumulative_fraction": sum(row["false_notifications"] for row in ranked[:1]) / total,
            "top5_cumulative_fraction": sum(row["false_notifications"] for row in ranked[:5]) / total,
            "top10_cumulative_fraction": sum(row["false_notifications"] for row in ranked[:10]) / total,
        }
    return output


def _write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(path):
    path = Path(path).resolve()
    if path.is_file():
        return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
    if not path.is_dir():
        raise ValueError(f"input path does not exist: {path}")
    files = [_fingerprint(child) for child in sorted(path.rglob("*")) if child.is_file()]
    return {"path": str(path), "kind": "directory", "files": files}


def main():
    args = _parse_args()
    if args.chunk_rows <= 0 or args.episode_gap_seconds < 0:
        raise ValueError("chunk-rows must be positive and episode-gap-seconds non-negative")
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    metrics = json.loads(Path(args.ceribell_metrics).read_text(encoding="utf-8"))
    dev = _load_split(args.dev_data, args.dev_durations, args.events_csv, "dev")
    evaluation = _load_split(args.eval_data, args.eval_durations, args.events_csv, "eval")
    detector = ArtifactAwareDetector.load(args.gate_dir)
    confirmation_root, confirmation_metrics, confirmation_model, calibrator = _load_confirmation_runtime(args.confirmation_dir)
    candidates, confirmation_probability = _load_candidate_batch(confirmation_root, "eval", confirmation_model, calibrator)
    candidates["confirmation_probability"] = confirmation_probability
    validate_split_identities(dev, evaluation, candidates)
    seizure, artifact = _score_detector(detector, evaluation["batch"], args.chunk_rows)
    gate = _decisions_to_intervals(evaluation["batch"], causal_gate_evidence_decisions(evaluation["batch"], seizure, artifact, detector.alarm_config))
    candidate_config = replace(detector.alarm_config, **confirmation_metrics["candidate_config"])
    confirmed, _ = candidate_confirmation_evidence_decisions(evaluation["batch"], seizure, artifact, candidate_config, candidates, confirmation_probability, confirmation_metrics["confirmation"]["threshold"])
    evidence = {"gate80": gate, "confirmation460": _decisions_to_intervals(evaluation["batch"], confirmed)}
    notifications = {}
    for scheme, intervals in evidence.items():
        config = BurdenConfig(**metrics["frozen_configs"][scheme])
        trace = build_burden_trace(intervals, evaluation["durations"], config)
        notifications[(scheme, "event_marker")] = build_event_marker_notifications(trace)
        for level in metrics["burden_levels"]:
            name = f"burden_{int(round(level * 100))}pct"
            notifications[(scheme, name)] = build_burden_notifications(trace, config.with_notification_threshold(level), level=name)
    post_seconds = {"event_marker": args.marker_post_event_tolerance_seconds}
    post_seconds.update({tier: args.burden_post_event_tolerance_seconds for _, tier in notifications if tier != "event_marker"})
    lookback_seconds = {"event_marker": 10.0}
    lookback_seconds.update({tier: 300.0 for _, tier in notifications if tier != "event_marker"})
    patient_rows, false_rows, episodes = build_diagnostics(notifications, evaluation["target_events"], evaluation["short_events"], _record_patient_map(evaluation["batch"]), candidates, early_seconds=args.early_detection_tolerance_seconds, post_seconds_by_tier=post_seconds, lookback_seconds_by_tier=lookback_seconds, episode_gap_seconds=args.episode_gap_seconds)
    summary = build_summary(patient_rows, false_rows)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "patient_false_notification_pareto.csv", patient_rows)
    _write_csv(output / "false_notification_manifest.csv", false_rows)
    _write_csv(output / "hard_negative_episodes.csv", episodes)
    (output / "hard_negative_episodes.json").write_text(json.dumps(episodes, indent=2, allow_nan=False), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    inputs = {
        "eval_data": args.eval_data, "eval_durations": args.eval_durations,
        "dev_data": args.dev_data, "dev_durations": args.dev_durations,
        "events_csv": args.events_csv, "gate_dir": args.gate_dir,
        "confirmation_dir": args.confirmation_dir, "ceribell_metrics": args.ceribell_metrics,
    }
    source_root = Path(__file__).resolve().parent
    source = {
        name: _fingerprint(source_root / name)
        for name in ("diagnose_ceribell_false_notifications.py", "evaluate_ceribell_inspired_output.py")
    }
    source["burden.py"] = _fingerprint(source_root / "optimized_pipeline" / "burden.py")
    written = sorted(path for path in output.iterdir() if path.name != "run_manifest.json")
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs": {name: _fingerprint(path) for name, path in inputs.items()},
        "source": source,
        "outputs": {path.name: _fingerprint(path) for path in written},
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(json.dumps({"patients": len(patient_rows), "false_notifications": len(false_rows), "hard_negative_episodes": len(episodes), "summary": summary, "output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
