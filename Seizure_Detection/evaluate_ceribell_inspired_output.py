"""Evaluate a Ceribell-inspired epoch, burden, and notification output layer."""

import argparse
import csv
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
    from .optimized_pipeline.burden import (
        BurdenConfig,
        Notification,
        build_burden_notifications,
        build_burden_trace,
        build_event_marker_notifications,
        notification_metrics,
        notification_reference_metrics,
    )
    from .optimized_pipeline.calibration import PlattCalibrator
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.metrics import labels_to_intervals
    from .optimized_pipeline.modeling import ArtifactAwareDetector, _positive_probability
    from .optimized_pipeline.postprocessing import (
        _prepare_alarm_segments,
        artifact_adjusted_probability,
        causal_vote,
    )
    from .train_tusz_official_baseline import (
        _batch_identity,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )
except ImportError:
    from optimized_pipeline.burden import (
        BurdenConfig,
        Notification,
        build_burden_notifications,
        build_burden_trace,
        build_event_marker_notifications,
        notification_metrics,
        notification_reference_metrics,
    )
    from optimized_pipeline.calibration import PlattCalibrator
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.metrics import labels_to_intervals
    from optimized_pipeline.modeling import ArtifactAwareDetector, _positive_probability
    from optimized_pipeline.postprocessing import (
        _prepare_alarm_segments,
        artifact_adjusted_probability,
        causal_vote,
    )
    from train_tusz_official_baseline import (
        _batch_identity,
        _json_safe,
        _load_durations,
        _load_event_table,
        _validate_event_rows,
    )


FORMAT_VERSION = 3
BURDEN_LEVELS = (0.10, 0.30, 0.90)
TRUTH_MINIMUM_EVIDENCE_SECONDS = 1.0


def _parse_args():
    parser = argparse.ArgumentParser()
    for split in ("dev", "eval"):
        parser.add_argument(f"--{split}-data", required=True)
        parser.add_argument(f"--{split}-durations", required=True)
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--gate-dir", required=True)
    parser.add_argument("--confirmation-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--chunk-rows", type=int, default=100_000)
    parser.add_argument("--epoch-seconds", type=float, default=10.0)
    parser.add_argument(
        "--epoch-evidence-seconds-grid",
        type=float,
        nargs="+",
        default=(1.0, 2.0, 3.0, 5.0),
    )
    parser.add_argument("--burden-window-seconds", type=float, default=300.0)
    parser.add_argument("--minimum-history-seconds", type=float, default=60.0)
    parser.add_argument(
        "--truth-minimum-evidence-seconds",
        type=float,
        default=TRUTH_MINIMUM_EVIDENCE_SECONDS,
        help="Fixed model-independent target occupancy used for truth confirmation windows.",
    )
    parser.add_argument("--burden-levels", type=float, nargs="+", default=BURDEN_LEVELS)
    parser.add_argument("--burden-persistence-epochs", type=int, default=1)
    parser.add_argument("--notification-cooldown-seconds", type=float, default=300.0)
    parser.add_argument("--maximum-marker-sensitivity-loss", type=float, default=0.02)
    parser.add_argument("--early-detection-tolerance-seconds", type=float, default=30.0)
    parser.add_argument("--marker-post-event-tolerance-seconds", type=float, default=10.0)
    parser.add_argument("--burden-post-event-tolerance-seconds", type=float, default=30.0)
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


def _log(message, started_at):
    print(f"[{time.monotonic() - started_at:8.1f}s] {message}", flush=True)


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


def _load_split(data_path, duration_path, events_csv, split):
    batch = WindowBatch.from_npz(data_path)
    patients, records, durations = _batch_identity(
        batch, _load_durations(duration_path)
    )
    rows = _load_event_table(events_csv, split)
    _validate_event_rows(rows, patients, records, durations, split)
    _validate_window_times(batch, durations)
    events = [row["interval"] for row in rows]
    target = [
        event
        for event in events
        if event.end_seconds - event.start_seconds > 10.0
    ]
    short = [
        event
        for event in events
        if event.end_seconds - event.start_seconds <= 10.0
    ]
    return {
        "batch": batch,
        "patients": patients,
        "records": records,
        "durations": durations,
        "events": events,
        "target_events": target,
        "short_events": short,
    }


def _validate_window_times(batch, durations):
    tolerance = max(1e-6, batch.window_seconds * 1e-6)
    boundaries = np.flatnonzero(
        (batch.patient_ids[1:] != batch.patient_ids[:-1])
        | (batch.record_ids[1:] != batch.record_ids[:-1])
    ) + 1
    for indices in np.split(np.arange(batch.size), boundaries):
        record_id = str(batch.record_ids[indices[0]])
        starts = batch.starts_seconds[indices]
        if (
            starts[0] < -tolerance
            or np.any(np.diff(starts) <= 0)
            or starts[-1] + batch.window_seconds > durations[record_id] + tolerance
        ):
            raise ValueError(f"non-causal or out-of-range window order for {record_id}")


def _positive_run_bounds(binary):
    positive = np.flatnonzero(binary)
    if positive.size == 0:
        return ()
    boundaries = np.flatnonzero(np.diff(positive) != 1)
    starts = np.concatenate(([positive[0]], positive[boundaries + 1]))
    ends = np.concatenate((positive[boundaries], [positive[-1]]))
    return tuple(zip(starts, ends))


def causal_gate_evidence_decisions(
    batch,
    seizure_probability,
    artifact_probability,
    alarm_config,
):
    """Replay the gate per window and expose evidence only after duration confirmation."""

    if alarm_config.merge_gap_seconds != 0:
        raise ValueError("streaming evidence currently requires merge_gap_seconds=0")
    adjusted = artifact_adjusted_probability(
        seizure_probability,
        artifact_probability,
        alarm_config.artifact_suppression,
        alarm_config.seizure_override_threshold,
    )
    decisions = np.zeros(batch.size, dtype=np.int8)
    minimum_windows = max(
        1,
        int(np.ceil(alarm_config.min_alarm_seconds / batch.window_seconds - 1e-9)),
    )
    for _, order in _prepare_alarm_segments(
        batch.record_ids, batch.starts_seconds, batch.window_seconds
    ):
        raw = adjusted[order] >= alarm_config.seizure_threshold
        voted = causal_vote(
            raw,
            alarm_config.vote_window,
            alarm_config.votes_required,
        ).astype(bool)
        for start, end in _positive_run_bounds(voted):
            confirmed_start = start + minimum_windows - 1
            if confirmed_start <= end:
                decisions[order[confirmed_start : end + 1]] = 1
    return decisions


def candidate_confirmation_evidence_decisions(
    batch,
    seizure_probability,
    artifact_probability,
    candidate_config,
    candidate_batch,
    confirmation_probability,
    confirmation_threshold,
):
    """Replay each candidate run and retain causal seconds after onset confirmation."""

    adjusted = artifact_adjusted_probability(
        seizure_probability,
        artifact_probability,
        candidate_config.artifact_suppression,
        candidate_config.seizure_override_threshold,
    )
    candidate_keys = {
        (str(record_id), round(float(start), 6)): float(probability)
        for record_id, start, probability in zip(
            candidate_batch["record_ids"],
            candidate_batch["feature_window_starts_seconds"],
            confirmation_probability,
        )
    }
    decisions = np.zeros(batch.size, dtype=np.int8)
    missing_terminal_runs = 0
    used_keys = set()
    for record_id, order in _prepare_alarm_segments(
        batch.record_ids, batch.starts_seconds, batch.window_seconds
    ):
        raw = adjusted[order] >= candidate_config.seizure_threshold
        for start, end in _positive_run_bounds(raw):
            key = (str(record_id), round(float(batch.starts_seconds[order[start]]), 6))
            probability = candidate_keys.get(key)
            if probability is None:
                is_terminal_singleton = (
                    start == end
                    and np.isclose(
                        batch.starts_seconds[order[end]] + batch.window_seconds,
                        batch.starts_seconds[order[-1]] + batch.window_seconds,
                    )
                )
                if is_terminal_singleton:
                    missing_terminal_runs += 1
                    continue
                raise ValueError(f"missing candidate confirmation probability for {key}")
            used_keys.add(key)
            if probability >= confirmation_threshold:
                decisions[order[start : end + 1]] = 1
    unused = set(candidate_keys) - used_keys
    if unused:
        raise ValueError(f"unused candidate confirmation rows: {sorted(unused)[:3]}")
    return decisions, missing_terminal_runs


def _decisions_to_intervals(batch, decisions):
    return labels_to_intervals(
        decisions,
        batch.record_ids,
        batch.starts_seconds,
        batch.window_seconds,
    )


def _notifications_from_evidence(intervals, window_seconds):
    return [
        Notification(
            interval.record_id,
            interval.start_seconds + window_seconds,
            "source_evidence",
            float("nan"),
        )
        for interval in intervals
    ]


def _load_confirmation_runtime(confirmation_dir):
    from xgboost import XGBClassifier

    root = Path(confirmation_dir)
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    model = XGBClassifier()
    model.load_model(root / "confirmation_model.ubj")
    calibrator = PlattCalibrator(**metrics["confirmation"]["calibrator"])
    return root, metrics, model, calibrator


def _load_candidate_batch(root, split, model, calibrator):
    with np.load(root / f"{split}_candidates.npz") as archive:
        candidate_batch = {name: archive[name] for name in archive.files}
    probability = calibrator.transform(
        _positive_probability(model, candidate_batch["features"])
    )
    if "confirmation_probability" in candidate_batch:
        maximum_error = float(
            np.max(
                np.abs(
                    probability
                    - candidate_batch["confirmation_probability"].astype(float)
                )
            )
        )
        if maximum_error > 1e-6:
            raise ValueError("stored confirmation probabilities do not reload")
    return candidate_batch, probability


def _burden_accuracy(predicted, truth):
    predicted_by_key = {
        (point.record_id, point.available_at_seconds): point.burden_fraction
        for point in predicted
    }
    truth_by_key = {
        (point.record_id, point.available_at_seconds): point.burden_fraction
        for point in truth
    }
    if predicted_by_key.keys() != truth_by_key.keys():
        raise ValueError("predicted and truth burden timelines differ")
    errors = np.asarray(
        [
            predicted_by_key[key] - truth_by_key[key]
            for key in sorted(predicted_by_key)
        ],
        dtype=float,
    )
    return {
        "epochs": int(errors.size),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "bias": float(np.mean(errors)),
        "p95_absolute_error": float(np.quantile(np.abs(errors), 0.95)),
    }


def _select_epoch_threshold(
    evidence,
    split_data,
    base_config,
    evidence_seconds_grid,
    maximum_sensitivity_loss,
    early_tolerance,
    post_tolerance,
    source_window_seconds,
):
    source_metrics = notification_metrics(
        split_data["target_events"],
        _notifications_from_evidence(evidence, source_window_seconds),
        split_data["durations"],
        early_tolerance,
        source_window_seconds,
    )
    sensitivity_floor = max(
        0.0, source_metrics.event_sensitivity - maximum_sensitivity_loss
    )
    grid = []
    for minimum_evidence in evidence_seconds_grid:
        config = replace(
            base_config,
            minimum_evidence_seconds=float(minimum_evidence),
        )
        trace = build_burden_trace(evidence, split_data["durations"], config)
        markers = build_event_marker_notifications(trace)
        strict = notification_metrics(
            split_data["target_events"],
            markers,
            split_data["durations"],
            early_tolerance,
            post_tolerance,
        )
        ignored = notification_metrics(
            split_data["target_events"],
            markers,
            split_data["durations"],
            early_tolerance,
            post_tolerance,
            ignored_events=split_data["short_events"],
        )
        grid.append(
            {
                "config": config,
                "strict": strict,
                "short_event_ignore": ignored,
                "eligible": strict.event_sensitivity + 1e-12 >= sensitivity_floor,
            }
        )
    eligible = [item for item in grid if item["eligible"]]
    selected = (
        min(
            eligible,
            key=lambda item: (
                item["strict"].false_notifications_per_hour,
                -item["strict"].event_sensitivity,
                item["strict"].median_detection_latency_seconds,
                -item["config"].minimum_evidence_seconds,
            ),
        )
        if eligible
        else None
    )
    return selected, grid, source_metrics, sensitivity_floor, bool(eligible)


def _evaluate_output(
    evidence,
    split_data,
    config,
    truth_config,
    burden_levels,
    early_tolerance,
    marker_post_tolerance,
    burden_post_tolerance,
):
    trace = build_burden_trace(evidence, split_data["durations"], config)
    truth_trace = build_burden_trace(
        split_data["target_events"], split_data["durations"], truth_config
    )
    result = {
        "burden_accuracy": _burden_accuracy(trace, truth_trace),
        "tiers": {},
    }
    marker_notifications = build_event_marker_notifications(trace)
    result["tiers"]["event_marker"] = {
        "notifications": len(marker_notifications),
        "strict": notification_metrics(
            split_data["target_events"],
            marker_notifications,
            split_data["durations"],
            early_tolerance,
            marker_post_tolerance,
        ).to_dict(),
        "short_event_ignore": notification_metrics(
            split_data["target_events"],
            marker_notifications,
            split_data["durations"],
            early_tolerance,
            marker_post_tolerance,
            ignored_events=split_data["short_events"],
        ).to_dict(),
    }
    for threshold in burden_levels:
        level_config = config.with_notification_threshold(threshold)
        level_name = f"burden_{int(round(threshold * 100))}pct"
        notifications = build_burden_notifications(
            trace, level_config, level=level_name
        )
        truth_notifications = build_burden_notifications(
            truth_trace,
            truth_config.with_notification_threshold(threshold),
            level=f"truth_{level_name}",
        )
        result["tiers"][level_name] = {
            "notifications": len(notifications),
            "strict": notification_metrics(
                split_data["target_events"],
                notifications,
                split_data["durations"],
                early_tolerance,
                burden_post_tolerance,
            ).to_dict(),
            "short_event_ignore": notification_metrics(
                split_data["target_events"],
                notifications,
                split_data["durations"],
                early_tolerance,
                burden_post_tolerance,
                ignored_events=split_data["short_events"],
            ).to_dict(),
            "truth_burden_crossings": len(truth_notifications),
            "crossing_metrics": notification_reference_metrics(
                truth_notifications,
                notifications,
                tolerance_seconds=config.epoch_seconds,
            ),
        }
    result["trace"] = {
        "epochs": len(trace),
        "positive_epochs": int(sum(point.epoch_positive for point in trace)),
        "maximum_burden": float(
            max((point.burden_fraction for point in trace), default=0.0)
        ),
    }
    return result


def _grid_to_json(grid):
    return [
        {
            "minimum_evidence_seconds": item["config"].minimum_evidence_seconds,
            "eligible": item["eligible"],
            "strict": item["strict"].to_dict(),
            "short_event_ignore": item["short_event_ignore"].to_dict(),
        }
        for item in grid
    ]


def _summary_rows(metrics):
    rows = []
    for scheme, values in metrics["eval"].items():
        for tier, tier_values in values["tiers"].items():
            strict = tier_values["strict"]
            row = {
                "scheme": scheme,
                "tier": tier,
                "dev_sensitivity_constraint_met": metrics["dev_selection"][scheme][
                    "sensitivity_constraint_met"
                ],
                "minimum_evidence_seconds": metrics["frozen_configs"][scheme][
                    "minimum_evidence_seconds"
                ],
                "notifications": tier_values["notifications"],
                "target_events_gt_10_seconds": strict["events"],
                "detected_target_events": strict["detected_events"],
                "target_event_sensitivity": strict["event_sensitivity"],
                "false_notifications": strict["false_notifications"],
                "false_notifications_per_hour": strict[
                    "false_notifications_per_hour"
                ],
                "median_detection_latency_seconds": strict[
                    "median_detection_latency_seconds"
                ],
                "truth_burden_crossings": tier_values.get(
                    "truth_burden_crossings"
                ),
                "truth_burden_crossing_sensitivity": tier_values.get(
                    "crossing_metrics", {}
                ).get("reference_sensitivity"),
            }
            rows.append(row)
    return rows


def _plot(rows, path):
    import matplotlib.pyplot as plt

    schemes = sorted({row["scheme"] for row in rows})
    constraint_by_scheme = {
        scheme: next(
            row["dev_sensitivity_constraint_met"]
            for row in rows
            if row["scheme"] == scheme
        )
        for scheme in schemes
    }
    tiers = ["event_marker", "burden_10pct", "burden_30pct", "burden_90pct"]
    colors = {
        "event_marker": "#4C78A8",
        "burden_10pct": "#59A14F",
        "burden_30pct": "#F28E2B",
        "burden_90pct": "#E15759",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=180)
    width = 0.18
    x = np.arange(len(schemes))
    for index, tier in enumerate(tiers):
        selected = [
            next(row for row in rows if row["scheme"] == scheme and row["tier"] == tier)
            for scheme in schemes
        ]
        offset = (index - 1.5) * width
        axes[0].bar(
            x + offset,
            [row["target_event_sensitivity"] * 100 for row in selected],
            width,
            label=tier,
            color=colors[tier],
        )
        axes[1].bar(
            x + offset,
            [row["false_notifications_per_hour"] for row in selected],
            width,
            label=tier,
            color=colors[tier],
        )
    axes[0].set_ylabel(">10 s event coverage (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("False notifications per scored hour")
    for axis in axes:
        axis.set_xticks(
            x,
            [
                scheme if constraint_by_scheme[scheme] else f"{scheme}*"
                for scheme in schemes
            ],
        )
        axis.tick_params(axis="x", rotation=12)
        axis.legend(fontsize=8)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("TUSZ eval: Ceribell-inspired causal output simulation")
    if not all(constraint_by_scheme.values()):
        fig.text(
            0.5,
            0.01,
            "* Dev event-sensitivity retention constraint was not met; fallback setting shown.",
            ha="center",
            fontsize=8,
            color="#9C2F2F",
        )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    args = _parse_args()
    if args.chunk_rows <= 0:
        raise ValueError("chunk-rows must be positive")
    if any(not 0 < value <= 1 for value in args.burden_levels):
        raise ValueError("burden levels must be in (0, 1]")
    if not args.epoch_evidence_seconds_grid or any(
        not 0 < value <= args.epoch_seconds
        for value in args.epoch_evidence_seconds_grid
    ):
        raise ValueError("epoch evidence thresholds must be in (0, epoch-seconds]")
    if not 0 < args.truth_minimum_evidence_seconds <= args.epoch_seconds:
        raise ValueError("truth minimum evidence must be in (0, epoch-seconds]")
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()

    detector = ArtifactAwareDetector.load(args.gate_dir)
    confirmation_root, confirmation_metrics, confirmation_model, confirmation_calibrator = (
        _load_confirmation_runtime(args.confirmation_dir)
    )
    candidate_config = replace(
        detector.alarm_config,
        **confirmation_metrics["candidate_config"],
    )
    confirmation_threshold = confirmation_metrics["confirmation"]["threshold"]
    base_burden_config = BurdenConfig(
        epoch_seconds=args.epoch_seconds,
        minimum_evidence_seconds=float(args.epoch_evidence_seconds_grid[0]),
        burden_window_seconds=args.burden_window_seconds,
        minimum_history_seconds=args.minimum_history_seconds,
        notification_persistence_epochs=args.burden_persistence_epochs,
        notification_cooldown_seconds=args.notification_cooldown_seconds,
    )
    truth_burden_config = replace(
        base_burden_config,
        minimum_evidence_seconds=args.truth_minimum_evidence_seconds,
    )

    _log("loading dev and replaying causal window evidence", started_at)
    dev = _load_split(args.dev_data, args.dev_durations, args.events_csv, "dev")
    dev_schema = dev["batch"].feature_schema_id
    dev_window_seconds = dev["batch"].window_seconds
    dev_seizure, dev_artifact = _score_detector(
        detector, dev["batch"], args.chunk_rows
    )
    dev_gate_decisions = causal_gate_evidence_decisions(
        dev["batch"],
        dev_seizure,
        dev_artifact,
        detector.alarm_config,
    )
    dev_candidates, dev_confirmation_probability = _load_candidate_batch(
        confirmation_root,
        "dev",
        confirmation_model,
        confirmation_calibrator,
    )
    dev_confirmation_decisions, dev_missing = candidate_confirmation_evidence_decisions(
        dev["batch"],
        dev_seizure,
        dev_artifact,
        candidate_config,
        dev_candidates,
        dev_confirmation_probability,
        confirmation_threshold,
    )
    dev_evidence = {
        "gate80": _decisions_to_intervals(dev["batch"], dev_gate_decisions),
        "confirmation460": _decisions_to_intervals(
            dev["batch"], dev_confirmation_decisions
        ),
    }

    frozen_configs = {}
    dev_selection = {}
    for scheme, evidence in dev_evidence.items():
        selected, grid, source_metrics, floor, constraint_met = _select_epoch_threshold(
            evidence,
            dev,
            base_burden_config,
            tuple(args.epoch_evidence_seconds_grid),
            args.maximum_marker_sensitivity_loss,
            args.early_detection_tolerance_seconds,
            args.marker_post_event_tolerance_seconds,
            dev_window_seconds,
        )
        if selected is None:
            raise RuntimeError(
                f"no eligible dev output configuration for {scheme}: "
                f"event sensitivity must be >= {floor:.6f} "
                f"(source sensitivity minus "
                f"{args.maximum_marker_sensitivity_loss:.6f})"
            )
        frozen_configs[scheme] = selected["config"]
        dev_selection[scheme] = {
            "source_evidence_metrics": source_metrics.to_dict(),
            "sensitivity_floor": floor,
            "sensitivity_constraint_met": constraint_met,
            "selected_minimum_evidence_seconds": selected[
                "config"
            ].minimum_evidence_seconds,
            "selected_strict_metrics": selected["strict"].to_dict(),
            "grid": _grid_to_json(grid),
        }
    frozen_at_utc = datetime.now(timezone.utc).isoformat()
    all_sensitivity_constraints_met = all(
        item["sensitivity_constraint_met"] for item in dev_selection.values()
    )

    _log("loading eval after all output parameters are frozen", started_at)
    evaluation = _load_split(
        args.eval_data, args.eval_durations, args.events_csv, "eval"
    )
    if (
        evaluation["batch"].feature_schema_id != dev_schema
        or evaluation["batch"].window_seconds != dev_window_seconds
    ):
        raise ValueError("dev/eval feature schemas or window durations differ")
    if dev["patients"] & evaluation["patients"]:
        raise ValueError("TUSZ dev/eval patients overlap")
    eval_seizure, eval_artifact = _score_detector(
        detector, evaluation["batch"], args.chunk_rows
    )
    eval_gate_decisions = causal_gate_evidence_decisions(
        evaluation["batch"],
        eval_seizure,
        eval_artifact,
        detector.alarm_config,
    )
    eval_candidates, eval_confirmation_probability = _load_candidate_batch(
        confirmation_root,
        "eval",
        confirmation_model,
        confirmation_calibrator,
    )
    eval_confirmation_decisions, eval_missing = candidate_confirmation_evidence_decisions(
        evaluation["batch"],
        eval_seizure,
        eval_artifact,
        candidate_config,
        eval_candidates,
        eval_confirmation_probability,
        confirmation_threshold,
    )
    eval_evidence = {
        "gate80": _decisions_to_intervals(
            evaluation["batch"], eval_gate_decisions
        ),
        "confirmation460": _decisions_to_intervals(
            evaluation["batch"], eval_confirmation_decisions
        ),
    }

    eval_metrics = {}
    for scheme, evidence in eval_evidence.items():
        eval_metrics[scheme] = _evaluate_output(
            evidence,
            evaluation,
            frozen_configs[scheme],
            truth_burden_config,
            tuple(args.burden_levels),
            args.early_detection_tolerance_seconds,
            args.marker_post_event_tolerance_seconds,
            args.burden_post_event_tolerance_seconds,
        )

    metrics = {
        "format_version": FORMAT_VERSION,
        "output_algorithm": "sliding_v4",
        "status": (
            "dev sensitivity constraints met"
            if all_sensitivity_constraints_met
            else "best-effort fallback; dev sensitivity retention constraints not met"
        ),
        "scope": "post-baseline Ceribell-inspired simulation; not a reproduction of proprietary Ceribell software",
        "frozen_at_utc": frozen_at_utc,
        "target_definition": "exact TUSZ events with duration > 10.0 seconds",
        "timing_definition": {
            "evidence": "pre-notification-refractory physiologic one-second evidence",
            "window_available": "at window end",
            "event_confirmation": {
                "step_seconds": base_burden_config.step_seconds,
                "window_seconds": base_burden_config.epoch_seconds,
                "causality": "uses only the complete trailing evidence window",
            },
            "burden": {
                "window_seconds": base_burden_config.burden_window_seconds,
                "denominator_seconds": base_burden_config.burden_window_seconds,
                "numerator": "accepted positive seconds in the trailing window",
                "scope": "record-local and causal",
            },
        },
        "refractory_strategy": {
            "primary_burden_evidence": "does not apply the legacy 30-second alarm refractory",
            "reason": "refractory suppresses repeated notifications, not continuing physiologic seizure evidence",
            "output_replacement": "burden hysteresis plus notification cooldown",
            "interpretation": "not a replay of legacy final alarm intervals",
        },
        "short_event_views": {
            "strict": "events <= 10 seconds are non-target and their notifications count false",
            "short_event_ignore": "notifications matching events <= 10 seconds are ignored",
        },
        "dev_selection_policy": {
            "maximum_absolute_event_sensitivity_loss": args.maximum_marker_sensitivity_loss,
            "eligibility": "hard constraint relative to source evidence sensitivity",
            "no_eligible_configuration": "fail before loading eval data",
        },
        "truth_burden_definition": {
            "source": "fixed exact target events with duration > 10 seconds",
            "minimum_evidence_seconds": truth_burden_config.minimum_evidence_seconds,
            "model_independent": True,
            "tuned_on_predictions": False,
        },
        "false_notification_rate_definition": {
            "numerator": "unmatched notifications outside target and ignored-event matching support",
            "denominator": "recording time excluding the same clipped early/post-event matching support",
        },
        "data": {
            "dev": {
                "patients": len(dev["patients"]),
                "records": len(dev["records"]),
                "target_events": len(dev["target_events"]),
                "short_events": len(dev["short_events"]),
            },
            "eval": {
                "patients": len(evaluation["patients"]),
                "records": len(evaluation["records"]),
                "target_events": len(evaluation["target_events"]),
                "short_events": len(evaluation["short_events"]),
            },
        },
        "base_output_config": base_burden_config.__dict__,
        "truth_output_config": truth_burden_config.__dict__,
        "burden_levels": list(args.burden_levels),
        "candidate_confirmation_threshold": confirmation_threshold,
        "missing_terminal_candidate_runs": {
            "dev": dev_missing,
            "eval": eval_missing,
        },
        "dev_selection": dev_selection,
        "frozen_configs": {
            scheme: config.__dict__ for scheme, config in frozen_configs.items()
        },
        "eval": eval_metrics,
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(_json_safe(metrics), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    rows = _summary_rows(metrics)
    with (output / "eval_tier_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot(rows, output / "comparison.png")

    input_paths = {
        "dev_data": Path(args.dev_data),
        "dev_durations": Path(args.dev_durations),
        "eval_data": Path(args.eval_data),
        "eval_durations": Path(args.eval_durations),
        "events_csv": Path(args.events_csv),
        "gate_detector": Path(args.gate_dir) / "detector.json",
        "gate_seizure_model": Path(args.gate_dir) / "seizure_model.ubj",
        "gate_artifact_model": Path(args.gate_dir) / "artifact_model.ubj",
        "confirmation_metrics": Path(args.confirmation_dir) / "metrics.json",
        "confirmation_model": Path(args.confirmation_dir) / "confirmation_model.ubj",
        "dev_candidates": Path(args.confirmation_dir) / "dev_candidates.npz",
        "eval_candidates": Path(args.confirmation_dir) / "eval_candidates.npz",
    }
    artifacts = [metrics_path, output / "eval_tier_metrics.csv", output / "comparison.png"]
    manifest = {
        "format_version": FORMAT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started_at,
        "command": [sys.executable, *sys.argv],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "inputs": {name: _fingerprint(path) for name, path in input_paths.items()},
        "sources": {
            path.stem: _fingerprint(path)
            for path in (
                Path(__file__),
                Path(__file__).parent / "optimized_pipeline" / "burden.py",
                Path(__file__).parent / "optimized_pipeline" / "calibration.py",
                Path(__file__).parent / "optimized_pipeline" / "contracts.py",
                Path(__file__).parent / "optimized_pipeline" / "metrics.py",
                Path(__file__).parent / "optimized_pipeline" / "modeling.py",
                Path(__file__).parent / "optimized_pipeline" / "postprocessing.py",
                Path(__file__).parent / "train_tusz_official_baseline.py",
            )
        },
        "artifacts": {path.name: _fingerprint(path) for path in artifacts},
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    _log("Ceribell-inspired output simulation complete", started_at)
    print(json.dumps(_json_safe(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
