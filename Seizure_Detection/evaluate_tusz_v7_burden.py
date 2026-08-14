"""Evaluate frozen v7 sequential confirmations as causal rolling burden.

The v7 candidate files contain calibrated per-second probabilities, not a
precomputed accepted mask.  This evaluator replays the frozen v7 3-of-5 vote
inside each candidate run, then feeds accepted one-second occupancy directly
to the shared 300-second burden implementation.  No second confirmation stage
is applied at the burden boundary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from .optimized_pipeline.burden import (
        BurdenConfig,
        build_burden_notifications,
        build_burden_trace,
        build_event_marker_notifications,
        notification_metrics,
        notification_reference_metrics,
    )
    from .optimized_pipeline.postprocessing import Interval, causal_vote
except ImportError:
    from optimized_pipeline.burden import (
        BurdenConfig,
        build_burden_notifications,
        build_burden_trace,
        build_event_marker_notifications,
        notification_metrics,
        notification_reference_metrics,
    )
    from optimized_pipeline.postprocessing import Interval, causal_vote


FORMAT_VERSION = 1
EXPECTED_SCHEMA = "candidate_sequential_causal_temporal_spatial460_v1"
V7_CONFIRMATION_THRESHOLD = 0.01
V7_VOTE_WINDOW = 5
V7_VOTES_REQUIRED = 3
V7_OVERRIDE_THRESHOLD = 0.03475
BURDEN_LEVELS = (0.10, 0.30, 0.90)
BURDEN_WINDOW_SECONDS = 300.0
COOLDOWN_SECONDS = 300.0
RESET_RATIO = 0.8
SHORT_EVENT_MAX_SECONDS = 10.0
EVENT_MERGE_GAP_SECONDS = 1.0
CROSSING_MATCH_TOLERANCE_SECONDS = 10.0
CROSSING_SENSITIVITY_TOLERANCES_SECONDS = (10.0, 60.0, 300.0)
EVENT_EARLY_TOLERANCE_SECONDS = 30.0
EVENT_MARK_POST_TOLERANCE_SECONDS = 1.0
BURDEN_EVENT_POST_TOLERANCE_SECONDS = 300.0
EXPECTED_ACCEPTED = {
    "dev": {"intervals": 57507, "seconds": 188891.0},
    "eval": {"intervals": 19468, "seconds": 66060.0},
}


@dataclass(frozen=True)
class FrozenOutputProtocol:
    frozen_at_utc: str
    frozen_from_split: str
    freeze_token: str
    confirmation_threshold: float = V7_CONFIRMATION_THRESHOLD
    vote_window: int = V7_VOTE_WINDOW
    votes_required: int = V7_VOTES_REQUIRED
    override_threshold: float = V7_OVERRIDE_THRESHOLD
    event_merge_gap_seconds: float = EVENT_MERGE_GAP_SECONDS
    short_event_max_seconds: float = SHORT_EVENT_MAX_SECONDS
    evidence_epoch_seconds: float = 1.0
    minimum_evidence_seconds: float = 1.0
    step_seconds: float = 1.0
    burden_window_seconds: float = BURDEN_WINDOW_SECONDS
    minimum_history_seconds: float = 60.0
    burden_levels: tuple[float, ...] = BURDEN_LEVELS
    reset_ratio: float = RESET_RATIO
    cooldown_seconds: float = COOLDOWN_SECONDS
    crossing_match_tolerance_seconds: float = CROSSING_MATCH_TOLERANCE_SECONDS
    crossing_sensitivity_tolerances_seconds: tuple[float, ...] = (
        CROSSING_SENSITIVITY_TOLERANCES_SECONDS
    )

    def burden_config(self) -> BurdenConfig:
        return BurdenConfig(
            epoch_seconds=self.evidence_epoch_seconds,
            minimum_evidence_seconds=self.minimum_evidence_seconds,
            step_seconds=self.step_seconds,
            burden_window_seconds=self.burden_window_seconds,
            minimum_history_seconds=self.minimum_history_seconds,
            notification_cooldown_seconds=self.cooldown_seconds,
        )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate frozen TUSZ sequential-confirmation v7 burden output"
    )
    parser.add_argument(
        "--confirmation-dir",
        default="results/optimized/tusz_v2_0_6_sequential_confirmation460_v7_seed42",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _verify_fingerprint(path, expected):
    actual = _fingerprint(path)
    if (
        actual["size_bytes"] != int(expected["size_bytes"])
        or actual["sha256"] != str(expected["sha256"])
    ):
        raise ValueError(f"input fingerprint mismatch: {Path(path).resolve()}")
    return actual


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _candidate_scalar(rows, key):
    value = np.asarray(rows[key])
    if value.ndim != 0:
        raise ValueError(f"candidate field must be scalar: {key}")
    return value.item()


def _assert_v7_settings(rows, upstream_metrics, expected_split):
    expected = {
        "confirmation_threshold": V7_CONFIRMATION_THRESHOLD,
        "vote_window": V7_VOTE_WINDOW,
        "votes_required": V7_VOTES_REQUIRED,
        "override_threshold": V7_OVERRIDE_THRESHOLD,
    }
    upstream = upstream_metrics.get("frozen_settings", {})
    for key, expected_value in expected.items():
        embedded = _candidate_scalar(rows, key)
        if isinstance(expected_value, float):
            matches = np.isclose(float(embedded), expected_value, atol=1e-12, rtol=0.0)
            upstream_matches = np.isclose(
                float(upstream.get(key, np.nan)), expected_value, atol=1e-12, rtol=0.0
            )
        else:
            matches = int(embedded) == expected_value
            upstream_matches = int(upstream.get(key, -1)) == expected_value
        if not matches or not upstream_matches:
            raise ValueError(f"v7 frozen setting mismatch for {key}")
    if str(_candidate_scalar(rows, "split")) != expected_split:
        raise ValueError(f"candidate split is not {expected_split}")
    if str(_candidate_scalar(rows, "feature_schema_id")) != EXPECTED_SCHEMA:
        raise ValueError("unexpected v7 feature schema")
    if not np.isclose(float(_candidate_scalar(rows, "window_seconds")), 1.0):
        raise ValueError("v7 candidates must represent one-second windows")
    if int(upstream_metrics.get("feature_dim", -1)) != 460:
        raise ValueError("upstream metrics do not describe 460-D confirmation")
    policy = upstream_metrics.get("target_policy", {})
    if "<=1 second merged" not in str(policy.get("episode_normalization", "")):
        raise ValueError("upstream event normalization is not the v7 <=1 second merge policy")


def load_candidate_split(path, expected_split, upstream_metrics, frozen=None, loader=np.load):
    """Load only replay fields; eval access is rejected before opening the file."""

    if expected_split == "eval" and not isinstance(frozen, FrozenOutputProtocol):
        raise RuntimeError("eval may only be loaded after burden output parameters freeze")
    required = (
        "run_ids",
        "patient_ids",
        "record_ids",
        "starts_seconds",
        "ends_seconds",
        "confirmation_probability",
        "confirmation_threshold",
        "vote_window",
        "votes_required",
        "override_threshold",
        "window_seconds",
        "feature_schema_id",
        "split",
    )
    with loader(path, allow_pickle=False) as archive:
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError(f"candidate NPZ is missing fields: {sorted(missing)}")
        rows = {key: np.asarray(archive[key]).copy() for key in required}
    _assert_v7_settings(rows, upstream_metrics, expected_split)
    return rows


def freeze_output_protocol(dev_rows, upstream_metrics, dev_fingerprint):
    """Gate and seal fixed output parameters using dev metadata only."""

    _assert_v7_settings(dev_rows, upstream_metrics, "dev")
    constraint = upstream_metrics.get("dev_event_marker_constraint", {})
    selected = constraint.get("selected_metrics")
    if not isinstance(selected, dict):
        raise RuntimeError("upstream v7 dev hard-constraint selection is absent")
    if (
        float(selected.get("event_sensitivity", -1.0)) + 1e-12
        < float(constraint.get("sensitivity_floor", np.inf))
        or float(selected.get("false_alarms_per_hour", np.inf))
        > float(constraint.get("false_alarms_per_hour_ceiling", -np.inf)) + 1e-12
    ):
        raise RuntimeError("upstream v7 dev hard constraints were not met")
    if not np.asarray(dev_rows["patient_ids"]).size:
        raise ValueError("dev candidates are empty")
    fixed = {
        "confirmation_threshold": V7_CONFIRMATION_THRESHOLD,
        "vote_window": V7_VOTE_WINDOW,
        "votes_required": V7_VOTES_REQUIRED,
        "override_threshold": V7_OVERRIDE_THRESHOLD,
        "event_merge_gap_seconds": EVENT_MERGE_GAP_SECONDS,
        "short_event_max_seconds": SHORT_EVENT_MAX_SECONDS,
        "evidence_epoch_seconds": 1.0,
        "minimum_evidence_seconds": 1.0,
        "step_seconds": 1.0,
        "burden_window_seconds": BURDEN_WINDOW_SECONDS,
        "minimum_history_seconds": 60.0,
        "burden_levels": BURDEN_LEVELS,
        "reset_ratio": RESET_RATIO,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "crossing_match_tolerance_seconds": CROSSING_MATCH_TOLERANCE_SECONDS,
        "crossing_sensitivity_tolerances_seconds": (
            CROSSING_SENSITIVITY_TOLERANCES_SECONDS
        ),
        "dev_sha256": dev_fingerprint["sha256"],
    }
    token = hashlib.sha256(
        json.dumps(fixed, sort_keys=True).encode("ascii")
    ).hexdigest()
    return FrozenOutputProtocol(
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        frozen_from_split="dev",
        freeze_token=token,
    )


def accepted_second_decisions(rows, protocol):
    probability = np.asarray(rows["confirmation_probability"], dtype=float)
    run_ids = np.asarray(rows["run_ids"])
    record_ids = np.asarray(rows["record_ids"])
    patient_ids = np.asarray(rows["patient_ids"])
    starts = np.asarray(rows["starts_seconds"], dtype=float)
    ends = np.asarray(rows["ends_seconds"], dtype=float)
    size = probability.size
    if any(array.ndim != 1 or array.size != size for array in (
        run_ids, record_ids, patient_ids, starts, ends
    )):
        raise ValueError("candidate replay arrays must be aligned one-dimensional arrays")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("confirmation probabilities must be finite and in [0, 1]")
    if not np.isfinite(starts).all() or not np.isfinite(ends).all() or np.any(ends <= starts):
        raise ValueError("candidate intervals are invalid")

    accepted = np.zeros(size, dtype=bool)
    grouped = np.lexsort((starts, run_ids))
    boundaries = np.flatnonzero(run_ids[grouped][1:] != run_ids[grouped][:-1]) + 1
    for order in np.split(grouped, boundaries):
        if order.size == 0:
            continue
        if np.unique(record_ids[order]).size != 1 or np.unique(patient_ids[order]).size != 1:
            raise ValueError("a v7 run crosses a patient or record boundary")
        raw = probability[order] >= protocol.confirmation_threshold
        voted = causal_vote(raw, protocol.vote_window, protocol.votes_required).astype(bool)
        voted |= probability[order] >= protocol.override_threshold
        accepted[order] = voted
    return accepted


def accepted_intervals(rows, protocol):
    decisions = accepted_second_decisions(rows, protocol)
    indices = np.flatnonzero(decisions)
    if indices.size == 0:
        return []
    record_ids = np.asarray(rows["record_ids"])
    run_ids = np.asarray(rows["run_ids"])
    starts = np.asarray(rows["starts_seconds"], dtype=float)
    ends = np.asarray(rows["ends_seconds"], dtype=float)
    order = indices[np.lexsort((starts[indices], run_ids[indices], record_ids[indices]))]
    output = []
    current = None
    current_run = None
    for index in order:
        interval = Interval(str(record_ids[index]), float(starts[index]), float(ends[index]))
        run_id = int(run_ids[index])
        if (
            current is not None
            and run_id == current_run
            and interval.record_id == current.record_id
            and interval.start_seconds <= current.end_seconds + 1e-6
        ):
            current = Interval(
                current.record_id,
                current.start_seconds,
                max(current.end_seconds, interval.end_seconds),
            )
        else:
            if current is not None:
                output.append(current)
            current = interval
            current_run = run_id
    output.append(current)
    return sorted(output)


def assert_authoritative_acceptance(intervals, split):
    expected = EXPECTED_ACCEPTED[split]
    seconds = float(sum(item.end_seconds - item.start_seconds for item in intervals))
    if len(intervals) != expected["intervals"] or not np.isclose(
        seconds, expected["seconds"], atol=1e-6, rtol=0.0
    ):
        raise ValueError(
            f"{split} v7 replay mismatch: got {len(intervals)} intervals/{seconds:g}s, "
            f"expected {expected['intervals']} intervals/{expected['seconds']:g}s"
        )
    return {"intervals": len(intervals), "seconds": seconds}


def _split_duration_map(path):
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    durations = {}
    record_patients = {}
    for source_id, duration in source.items():
        parts = str(source_id).split("::")
        if len(parts) < 3:
            raise ValueError(f"cannot parse duration identity: {source_id}")
        patient_id = "::".join(parts[:2])
        record_id = "::".join(parts[2:])
        if record_id in durations:
            raise ValueError(f"record ID is not globally unique: {record_id}")
        value = float(duration)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"invalid duration for {source_id}")
        durations[record_id] = value
        record_patients[record_id] = patient_id
    return durations, record_patients


def load_event_rows(path, split):
    rows = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"split", "patient_id", "record_id", "start_seconds", "stop_seconds"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("event CSV schema is incomplete")
        for row in reader:
            if str(row["split"]).strip() != split:
                continue
            start = float(row["start_seconds"])
            stop = float(row["stop_seconds"])
            if not np.isfinite([start, stop]).all() or stop <= start:
                raise ValueError(f"invalid {split} event interval")
            rows.append({
                "patient_id": str(row["patient_id"]),
                "record_id": str(row["record_id"]),
                "interval": Interval(str(row["record_id"]), start, stop),
            })
    return rows


def merge_event_rows(rows, merge_gap_seconds=EVENT_MERGE_GAP_SECONDS):
    """Apply the v7 record-local <=1 second annotation merge policy."""

    if merge_gap_seconds < 0:
        raise ValueError("merge gap must be non-negative")
    output = []
    for row in sorted(rows, key=lambda item: item["interval"]):
        if row["record_id"] != row["interval"].record_id:
            raise ValueError("event record identity is inconsistent")
        if output:
            previous = output[-1]
            if (
                previous["record_id"] == row["record_id"]
                and row["interval"].start_seconds
                <= previous["interval"].end_seconds + merge_gap_seconds + 1e-9
            ):
                if previous["patient_id"] != row["patient_id"]:
                    raise ValueError("merged events cross patient identity")
                output[-1] = {
                    **previous,
                    "interval": Interval(
                        previous["record_id"],
                        previous["interval"].start_seconds,
                        max(previous["interval"].end_seconds, row["interval"].end_seconds),
                    ),
                }
                continue
        output.append(dict(row))
    return output


def _event_views(rows):
    intervals = [row["interval"] for row in rows]
    long_events = [
        interval for interval in intervals
        if interval.end_seconds - interval.start_seconds > SHORT_EVENT_MAX_SECONDS
    ]
    short_events = [
        interval for interval in intervals
        if interval.end_seconds - interval.start_seconds <= SHORT_EVENT_MAX_SECONDS
    ]
    return long_events, short_events


def _validate_split(rows, durations, record_patients, candidate_rows, split):
    for row in rows:
        interval = row["interval"]
        if interval.record_id not in durations:
            raise ValueError(f"{split} event record is absent from durations")
        if record_patients[interval.record_id] != row["patient_id"]:
            raise ValueError(f"{split} event patient identity mismatch")
        if interval.start_seconds < 0 or interval.end_seconds > durations[interval.record_id]:
            raise ValueError(f"{split} event exceeds record duration")
    for patient, record, start, end in zip(
        candidate_rows["patient_ids"], candidate_rows["record_ids"],
        candidate_rows["starts_seconds"], candidate_rows["ends_seconds"]
    ):
        record = str(record)
        if record not in durations or record_patients[record] != str(patient):
            raise ValueError(f"{split} candidate identity is absent from durations")
        if float(start) < 0 or float(end) > durations[record] + 1e-9:
            raise ValueError(f"{split} candidate exceeds record duration")


def _burden_accuracy(predicted_trace, truth_trace):
    if len(predicted_trace) != len(truth_trace):
        raise ValueError("predicted and truth burden grids differ")
    errors = np.empty(len(predicted_trace), dtype=float)
    for index, (predicted, truth) in enumerate(zip(predicted_trace, truth_trace)):
        if (
            predicted.record_id != truth.record_id
            or predicted.available_at_seconds != truth.available_at_seconds
        ):
            raise ValueError("predicted and truth burden points are not aligned")
        errors[index] = predicted.burden_fraction - truth.burden_fraction
    return {
        "points": int(errors.size),
        "mae": float(np.mean(np.abs(errors))) if errors.size else None,
        "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors.size else None,
        "bias": float(np.mean(errors)) if errors.size else None,
    }


def _tier_crossing_metrics(
    reference,
    predicted,
    recording_hours,
    tolerance_seconds,
    sensitivity_tolerances_seconds=(),
):
    values = notification_reference_metrics(reference, predicted, tolerance_seconds)
    false_count = int(values["false_predicted_notifications"])
    values["error_escalations_per_hour"] = (
        false_count / recording_hours if recording_hours > 0 else None
    )
    values["matching_tolerance_seconds"] = tolerance_seconds
    values["tolerance_sensitivity_analysis"] = {
        f"{float(value):g}s": notification_reference_metrics(
            reference,
            predicted,
            float(value),
        )
        for value in sensitivity_tolerances_seconds
    }
    return values


def evaluate_split(candidate_rows, durations, merged_events, exact_events, protocol):
    predicted_evidence = accepted_intervals(candidate_rows, protocol)
    merged_long, merged_short = _event_views(merged_events)
    exact_long, exact_short = _event_views(exact_events)
    config = protocol.burden_config()
    predicted_trace = build_burden_trace(predicted_evidence, durations, config)
    truth_trace = build_burden_trace(merged_long, durations, config)
    event_markers = build_event_marker_notifications(predicted_trace)
    recording_hours = sum(durations.values()) / 3600.0

    def auxiliary(notifications, targets, ignored, post_tolerance):
        strict = notification_metrics(
            targets,
            notifications,
            durations,
            early_tolerance_seconds=EVENT_EARLY_TOLERANCE_SECONDS,
            post_event_tolerance_seconds=post_tolerance,
        ).to_dict()
        short_ignore = notification_metrics(
            targets,
            notifications,
            durations,
            early_tolerance_seconds=EVENT_EARLY_TOLERANCE_SECONDS,
            post_event_tolerance_seconds=post_tolerance,
            ignored_events=ignored,
        ).to_dict()
        return {"strict": strict, "short_event_ignore": short_ignore}

    result = {
        "recording_hours": recording_hours,
        "accepted": {
            "intervals": len(predicted_evidence),
            "seconds": float(sum(item.end_seconds - item.start_seconds for item in predicted_evidence)),
        },
        "record_boundary_resets": {
            "records": len(durations),
            "transitions": max(len(durations) - 1, 0),
            "state_scope": "all vote, burden, hysteresis, and cooldown state is record-local",
        },
        "burden_accuracy": {
            **_burden_accuracy(predicted_trace, truth_trace),
            "support_definition": (
                "all record-local one-second burden points; unlike sliding_v4, "
                "no initial nine seconds are removed by a secondary 10-second confirmation"
            ),
        },
        "event_mark_auxiliary": {
            "notifications": len(event_markers),
            "merged_episode_view": auxiliary(
                event_markers,
                merged_long,
                merged_short,
                EVENT_MARK_POST_TOLERANCE_SECONDS,
            ),
            "exact_annotation_comparison_view": auxiliary(
                event_markers,
                exact_long,
                exact_short,
                EVENT_MARK_POST_TOLERANCE_SECONDS,
            ),
        },
        "tiers": {},
    }
    for level in protocol.burden_levels:
        tier_config = config.with_notification_threshold(level)
        predicted = build_burden_notifications(predicted_trace, tier_config)
        reference = build_burden_notifications(
            truth_trace, tier_config, level=f"truth_burden_{int(level * 100)}pct"
        )
        result["tiers"][f"burden_{int(level * 100)}pct"] = {
            "threshold": level,
            "reset_threshold": level * protocol.reset_ratio,
            "cooldown_seconds": protocol.cooldown_seconds,
            "predicted_crossings": len(predicted),
            "truth_crossings": len(reference),
            "crossing_metrics": _tier_crossing_metrics(
                reference,
                predicted,
                recording_hours,
                protocol.crossing_match_tolerance_seconds,
                protocol.crossing_sensitivity_tolerances_seconds,
            ),
            "event_coverage_auxiliary": {
                "merged_episode_view": auxiliary(
                    predicted,
                    merged_long,
                    merged_short,
                    BURDEN_EVENT_POST_TOLERANCE_SECONDS,
                ),
                "exact_annotation_comparison_view": auxiliary(
                    predicted,
                    exact_long,
                    exact_short,
                    BURDEN_EVENT_POST_TOLERANCE_SECONDS,
                ),
            },
        }
    return result


def _summary(metrics):
    rows = []
    accuracy = metrics["eval"]["burden_accuracy"]
    for tier, values in metrics["eval"]["tiers"].items():
        crossing = values["crossing_metrics"]
        auxiliary = values["event_coverage_auxiliary"]["merged_episode_view"]
        rows.append({
            "tier": tier,
            "truth_crossings": values["truth_crossings"],
            "predicted_crossings": values["predicted_crossings"],
            "crossing_sensitivity": crossing["reference_sensitivity"],
            "error_escalations_per_hour": crossing["error_escalations_per_hour"],
            "median_crossing_latency_seconds": crossing["median_crossing_latency_seconds"],
            "burden_mae": accuracy["mae"],
            "burden_rmse": accuracy["rmse"],
            "burden_bias": accuracy["bias"],
            "strict_event_coverage_auxiliary": auxiliary["strict"]["event_sensitivity"],
            "short_ignore_event_coverage_auxiliary": auxiliary["short_event_ignore"]["event_sensitivity"],
        })
    return rows


def _resolved_input(manifest, name):
    item = manifest["inputs"][name]
    path = Path(item["path"])
    if not path.exists():
        raise FileNotFoundError(f"manifest input is unavailable: {path}")
    return path, item


def main():
    args = _parse_args()
    started = time.monotonic()
    root = Path(args.confirmation_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    metrics_path = root / "metrics.json"
    upstream_manifest_path = root / "run_manifest.json"
    dev_path = root / "dev_sequential_candidates.npz"
    eval_path = root / "eval_sequential_candidates.npz"
    upstream_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    upstream_manifest = json.loads(upstream_manifest_path.read_text(encoding="utf-8"))

    access_audit = []
    input_fingerprints = {
        "upstream_metrics": _verify_fingerprint(
            metrics_path, upstream_manifest["artifacts"]["metrics.json"]
        ),
        "upstream_manifest": _fingerprint(upstream_manifest_path),
        "dev_candidates": _verify_fingerprint(
            dev_path, upstream_manifest["artifacts"][dev_path.name]
        ),
    }
    access_audit.append({"split": "dev", "operation": "fingerprint_and_load"})
    dev_rows = load_candidate_split(dev_path, "dev", upstream_metrics)
    dev_intervals = accepted_intervals(
        dev_rows,
        FrozenOutputProtocol("provisional", "dev", "provisional"),
    )
    if not dev_intervals:
        raise RuntimeError("dev gate failed: frozen v7 replay has no accepted evidence")
    dev_acceptance = assert_authoritative_acceptance(dev_intervals, "dev")

    dev_duration_path, dev_duration_expected = _resolved_input(
        upstream_manifest, "dev_durations"
    )
    events_path, events_expected = _resolved_input(upstream_manifest, "events_csv")
    input_fingerprints["dev_durations"] = _verify_fingerprint(
        dev_duration_path, dev_duration_expected
    )
    input_fingerprints["events_csv"] = _verify_fingerprint(events_path, events_expected)
    dev_durations, dev_record_patients = _split_duration_map(dev_duration_path)
    dev_exact = load_event_rows(events_path, "dev")
    _validate_split(dev_exact, dev_durations, dev_record_patients, dev_rows, "dev")
    dev_merged = merge_event_rows(dev_exact)
    dev_long, dev_short = _event_views(dev_merged)
    if not dev_long:
        raise RuntimeError("dev gate failed: no merged >10 second truth episodes")
    access_audit.append({
        "split": "dev",
        "operation": "duration_identity_and_split_filtered_event_gate",
        "records": len(dev_durations),
        "merged_long_events": len(dev_long),
        "merged_short_events": len(dev_short),
    })
    frozen = freeze_output_protocol(dev_rows, upstream_metrics, input_fingerprints["dev_candidates"])
    access_audit.append({
        "split": "dev",
        "operation": "output_parameters_frozen",
        "at_utc": frozen.frozen_at_utc,
        "freeze_token": frozen.freeze_token,
    })

    # Eval data and even its full-file hash are intentionally accessed only here.
    input_fingerprints["eval_candidates"] = _verify_fingerprint(
        eval_path, upstream_manifest["artifacts"][eval_path.name]
    )
    eval_rows = load_candidate_split(
        eval_path, "eval", upstream_metrics, frozen=frozen
    )
    eval_acceptance = assert_authoritative_acceptance(
        accepted_intervals(eval_rows, frozen), "eval"
    )
    access_audit.append({
        "split": "eval",
        "operation": "fingerprint_and_load_after_freeze",
        "freeze_token": frozen.freeze_token,
    })

    eval_duration_path, eval_duration_expected = _resolved_input(
        upstream_manifest, "eval_durations"
    )
    input_fingerprints["eval_durations"] = _verify_fingerprint(
        eval_duration_path, eval_duration_expected
    )
    eval_durations, eval_record_patients = _split_duration_map(eval_duration_path)
    eval_exact = load_event_rows(events_path, "eval")
    _validate_split(eval_exact, eval_durations, eval_record_patients, eval_rows, "eval")
    dev_patients = set(dev_record_patients.values())
    eval_patients = set(eval_record_patients.values())
    overlap = dev_patients & eval_patients
    if overlap:
        raise ValueError(f"dev/eval patient overlap: {sorted(overlap)[:5]}")

    eval_result = evaluate_split(
        eval_rows,
        eval_durations,
        merge_event_rows(eval_exact, frozen.event_merge_gap_seconds),
        eval_exact,
        frozen,
    )
    metrics = {
        "format_version": FORMAT_VERSION,
        "status": "evaluated with dev-frozen v7 confirmation and burden protocol",
        "frozen_protocol": asdict(frozen),
        "data_access_audit": access_audit,
        "patient_isolation": {
            "asserted": True,
            "dev_patients": len(dev_patients),
            "eval_patients": len(eval_patients),
            "overlap": 0,
        },
        "timing_definition": {
            "v7_confirmation": "threshold 0.01 plus causal 3-of-5 vote within each candidate run; probability >=0.03475 overrides vote",
            "accepted_evidence": "one-second accepted occupancy; no secondary 10-second confirmation",
            "event_mark": "first accepted second of each record-local positive occupancy run; auxiliary only",
            "burden": "accepted seconds in trailing 300 seconds divided by 300, record-local and causal",
            "hysteresis": "each tier rearms below 80% of its crossing threshold",
            "cooldown": "300 seconds per record and tier",
            "crossing_matching": "10-second primary match; 60- and 300-second sensitivity analyses are reported separately",
        },
        "truth_definition": {
            "primary": "official annotations merged within record when gap <=1 second; merged duration >10 seconds contributes truth occupancy",
            "short_event_ignore": "merged episodes <=10 seconds are ignored for the ignore-view notification metric",
            "strict": "notifications associated only with merged episodes <=10 seconds count false",
            "exact_annotation_comparison": "unmerged official rows are reported only as an auxiliary event-coverage comparison",
        },
        "primary_endpoints": [
            "truth burden crossing sensitivity",
            "burden MAE/RMSE/bias",
            "error escalation false alarms per recording hour",
            "median truth crossing latency",
        ],
        "auxiliary_endpoints": ["EVENT_MARK event coverage", "tier event coverage"],
        "dev_gate": {
            "authoritative_acceptance": dev_acceptance,
            "records": len(dev_durations),
            "merged_long_events": len(dev_long),
            "merged_short_events": len(dev_short),
            "parameters_tuned_on_eval": False,
            "eval_loaded_after_freeze": True,
        },
        "eval_input_gate": {"authoritative_acceptance": eval_acceptance},
        "eval": eval_result,
    }
    metrics_file = output / "metrics.json"
    metrics_file.write_text(
        json.dumps(_json_safe(metrics), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    summary_file = output / "summary.json"
    summary_file.write_text(
        json.dumps(_json_safe(_summary(metrics)), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    source_paths = (
        Path(__file__),
        Path(__file__).parent / "optimized_pipeline" / "burden.py",
        Path(__file__).parent / "optimized_pipeline" / "postprocessing.py",
        Path(__file__).parent / "train_tusz_sequential_confirmation.py",
    )
    manifest = {
        "format_version": FORMAT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "command": [sys.executable, *sys.argv],
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs": input_fingerprints,
        "sources": {path.name: _fingerprint(path) for path in source_paths},
        "artifacts": {
            metrics_file.name: _fingerprint(metrics_file),
            summary_file.name: _fingerprint(summary_file),
        },
    }
    manifest_file = output / "run_manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(_json_safe(_summary(metrics)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
