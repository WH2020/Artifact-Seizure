"""Publish the fold-3 dual ConvNeXt diagnostic under shared XGB/TCN postprocessing."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from typing import Mapping, Sequence
import uuid

import numpy as np

from Seizure_Detection import evaluate_tusz_convnext1d_dual_checkpoint_or_fold3_v10 as v10_or
from Seizure_Detection import train_tusz_convnext1d_duration_hard_negative_fold3_v10 as v10
from Seizure_Detection import train_tusz_convnext1d_duration_recall_fold3_ablation_v9 as v9
from Seizure_Detection.optimized_pipeline.convnext1d_dual_checkpoint_or_v10 import (
    DualCheckpointORConfigV10,
    fuse_dual_checkpoint_or_v10,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    evaluate_timeline_partition,
)
from Seizure_Detection.optimized_pipeline.postprocessing import AlarmConfig


SCOPE = "posthoc_train_fold3_dual_convnext_shared_postprocess_v11"
THRESHOLDS = DualCheckpointORConfigV10(
    baseline_threshold=0.465,
    duration_threshold=0.6675,
)
FALSE_ALARMS_PER_HOUR_BUDGET = 5.6
MAXIMUM_DUTY_CYCLE = 0.10
RESOURCE_BENCHMARK_SHA256 = (
    "27bbf2ddff2499a33dda430806a459ddc10843d04f341f0eb6747673a71a04de"
)
RESOURCE_BENCHMARK = (
    v9.REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "fold3_dual_or_resource_benchmark_v10_seed46.json"
)
DEFAULT_OUTPUT = (
    v9.REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "fold3_dual_or_shared_postprocess_diagnostic_v11_seed46"
)


def shared_alarm_config_v11() -> AlarmConfig:
    return AlarmConfig(
        seizure_threshold=0.5,
        artifact_suppression=0.0,
        seizure_override_threshold=0.9,
        vote_window=3,
        votes_required=2,
        min_alarm_seconds=2.0,
        merge_gap_seconds=5.0,
        refractory_seconds=30.0,
    )


def build_dry_run_contract() -> dict[str, object]:
    alarm = shared_alarm_config_v11()
    return {
        "schema_version": "convnext1d_shared_postprocess_contract_v11",
        "scope": SCOPE,
        "source_split": "train",
        "selection_scope": "posthoc_fold3_threshold_diagnostic",
        "thresholds": asdict(THRESHOLDS),
        "postprocess": {
            "vote_window": alarm.vote_window,
            "votes_required": alarm.votes_required,
            "min_alarm_seconds": alarm.min_alarm_seconds,
            "merge_gap_seconds": alarm.merge_gap_seconds,
            "refractory_seconds": alarm.refractory_seconds,
        },
        "shared_with_xgboost_tcn": True,
        "strictly_causal": True,
        "future_dependency_samples": 0,
        "backfill_used": False,
        "models": 2,
        "parameter_count": 60866,
        "candidate_gate_used": False,
        "fold0_accessed": False,
        "outer_held_accessed": False,
        "dev_eval_accessed": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "transformer_accessed": False,
        "require_guard_present": False,
        "promotable": False,
    }


def _metric_projection(metrics: Mapping[str, object]) -> dict[str, object]:
    return {
        "event": metrics["event"],
        "duration_strata": metrics["duration_strata"],
        "window": metrics["window"],
    }


def _finite_distribution(values: Sequence[object]) -> dict[str, object]:
    finite = np.asarray(
        [float(value) for value in values if value is not None and np.isfinite(float(value))],
        dtype=np.float64,
    )
    if finite.size == 0:
        return {"finite": 0, "minimum": None, "p25": None, "median": None, "p75": None, "maximum": None}
    quantiles = np.quantile(finite, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "finite": int(finite.size),
        "minimum": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "maximum": float(quantiles[4]),
    }


def _patient_distribution(metrics: Mapping[str, object]) -> dict[str, object]:
    rows = metrics.get("per_patient")
    if not isinstance(rows, list) or not rows:
        raise ValueError("v11 per-patient metrics are missing")
    event_positive = [row for row in rows if int(row["events"]) > 0]
    return {
        "patients": len(rows),
        "event_positive_patients": len(event_positive),
        "all_patient_event_sensitivity": _finite_distribution(
            [row["event_sensitivity"] for row in rows]
        ),
        "event_positive_patient_sensitivity": _finite_distribution(
            [row["event_sensitivity"] for row in event_positive]
        ),
        "false_alarms_per_hour": _finite_distribution(
            [row["false_alarms_per_hour"] for row in rows]
        ),
        "alarm_duty_cycle": _finite_distribution(
            [row["alarm_duty_cycle"] for row in rows]
        ),
        "median_detection_latency_seconds": _finite_distribution(
            [row["median_detection_latency_seconds"] for row in rows]
        ),
    }


def _load_resource_benchmark() -> dict[str, object]:
    if (
        not RESOURCE_BENCHMARK.is_file()
        or v10_or._sha256(RESOURCE_BENCHMARK) != RESOURCE_BENCHMARK_SHA256
    ):
        raise ValueError("v11 resource benchmark fingerprint mismatch")
    result = json.loads(RESOURCE_BENCHMARK.read_text(encoding="utf-8"))
    if (
        result.get("schema_version")
        != "convnext1d_dual_checkpoint_resource_result_v10"
        or result.get("parameter_count") != 60866
        or result.get("resource", {}).get("passed") is not True
        or result.get("fold0_accessed") is not False
        or result.get("dev_eval_accessed") is not False
    ):
        raise ValueError("v11 resource benchmark contract mismatch")
    return result


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite shared-postprocess diagnostic: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    store = None
    try:
        v9_manifest = v10_or._load_manifest(
            v9.DEFAULT_OUTPUT,
            v10_or.V9_MANIFEST_SHA256,
            "convnext1d_duration_recall_artifact_v9",
        )
        v10_manifest = v10_or._load_manifest(
            v10.DEFAULT_OUTPUT,
            v10_or.V10_MANIFEST_SHA256,
            "convnext1d_duration_hard_negative_artifact_v10",
        )
        baseline_rows = v10_or._load_array(
            v9.DEFAULT_OUTPUT, v9_manifest, "row_indices.i64.npy", "<i8"
        )
        baseline_probability = v10_or._load_array(
            v9.DEFAULT_OUTPUT,
            v9_manifest,
            "baseline_probabilities.f32.npy",
            "<f4",
        )
        duration_rows = v10_or._load_array(
            v10.DEFAULT_OUTPUT, v10_manifest, "row_indices.i64.npy", "<i8"
        )
        duration_probability = v10_or._load_array(
            v10.DEFAULT_OUTPUT, v10_manifest, "probabilities.f32.npy", "<f4"
        )
        fused = fuse_dual_checkpoint_or_v10(
            baseline_rows,
            baseline_probability,
            duration_rows,
            duration_probability,
            config=THRESHOLDS,
        )
        store, _patient_codes, route, *_unused = v9._prepare_plans()
        selected_codes = set(
            np.unique(store.patient_codes[fused.row_indices]).astype(int).tolist()
        )
        if selected_codes != set(route.validation_codes):
            raise RuntimeError("v11 score axis is not exactly fold3")
        validation_records = [
            record
            for record in store.records
            if int(record["record_code"]) in route.validation_record_codes
        ]
        events, truth_audit = v9._load_fold3_truth(
            v9.source_contract.DEFAULT_TRAIN_EVENTS,
            expected_sha256=v9.FROZEN_TRAIN_EVENTS_SHA256,
            validation_patients=set(route.validation_patients),
            validation_records=validation_records,
        )
        alarm = shared_alarm_config_v11()
        metrics = evaluate_timeline_partition(
            store,
            fused.row_indices,
            fused.decisions.astype(np.float32),
            true_events=events,
            alarm_config=alarm,
            early_detection_tolerance_seconds=v9.EARLY_TOLERANCE_SECONDS,
        )
        baseline_decisions = np.asarray(
            baseline_probability >= THRESHOLDS.baseline_threshold, dtype=np.float32
        )
        baseline_metrics = evaluate_timeline_partition(
            store,
            baseline_rows,
            baseline_decisions,
            true_events=events,
            alarm_config=alarm,
            early_detection_tolerance_seconds=v9.EARLY_TOLERANCE_SECONDS,
        )
        duration_decisions = np.asarray(
            duration_probability >= THRESHOLDS.duration_threshold, dtype=np.float32
        )
        duration_metrics = evaluate_timeline_partition(
            store,
            duration_rows,
            duration_decisions,
            true_events=events,
            alarm_config=alarm,
            early_detection_tolerance_seconds=v9.EARLY_TOLERANCE_SECONDS,
        )
        long_metrics = v9._long_summary(metrics)
        baseline_long = v9._long_summary(baseline_metrics)
        duration_long = v9._long_summary(duration_metrics)
        resource = _load_resource_benchmark()
        event = metrics["event"]
        budget_passed = (
            float(event["false_alarms_per_hour"]) <= FALSE_ALARMS_PER_HOUR_BUDGET
            and float(event["alarm_duty_cycle"]) <= MAXIMUM_DUTY_CYCLE
        )
        search_audit = {
            "schema_version": "convnext1d_shared_postprocess_threshold_search_v11",
            "selected_after_observing_fold3_truth": True,
            "objective": "maximize_gt10_then_overall_sensitivity_then_minimize_fa_h",
            "constraints": {
                "false_alarms_per_hour_maximum": FALSE_ALARMS_PER_HOUR_BUDGET,
                "alarm_duty_cycle_maximum": MAXIMUM_DUTY_CYCLE,
            },
            "coarse_baseline_thresholds": [0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
            "coarse_duration_thresholds": [0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
            "refinement_baseline_thresholds": [
                0.43,
                0.44,
                0.45,
                0.46,
                0.4625,
                0.465,
                0.4675,
                0.47,
                0.475,
                0.48,
                0.485,
            ],
            "refinement_duration_thresholds": [
                0.64,
                0.645,
                0.65,
                0.655,
                0.6575,
                0.66,
                0.6625,
                0.665,
                0.6675,
                0.67,
                0.68,
                0.69,
                0.70,
                0.71,
                0.72,
                0.73,
            ],
            "selected_thresholds": asdict(THRESHOLDS),
            "independent_calibration_completed": False,
            "promotable": False,
        }
        result = {
            "schema_version": "convnext1d_shared_postprocess_result_v11",
            "scope": SCOPE,
            "source_split": "train",
            "decision": "diagnostic_sensitivity_improvement_but_controlled_reject_v11",
            "promotable": False,
            "run_contract": build_dry_run_contract(),
            "search_audit": search_audit,
            "fusion_audit": dict(fused.audit),
            "postprocess": build_dry_run_contract()["postprocess"],
            "metrics": metrics,
            "gt10_metrics": long_metrics,
            "patient_distribution": _patient_distribution(metrics),
            "component_diagnostics": {
                "baseline": {
                    "threshold": THRESHOLDS.baseline_threshold,
                    "metrics": _metric_projection(baseline_metrics),
                    "gt10_metrics": baseline_long,
                },
                "duration_hard_negative": {
                    "threshold": THRESHOLDS.duration_threshold,
                    "metrics": _metric_projection(duration_metrics),
                    "gt10_metrics": duration_long,
                },
            },
            "delta_vs_best_component": {
                "event_sensitivity": float(event["event_sensitivity"])
                - max(
                    float(baseline_metrics["event"]["event_sensitivity"]),
                    float(duration_metrics["event"]["event_sensitivity"]),
                ),
                "gt10_event_sensitivity": float(long_metrics["event_sensitivity"])
                - max(
                    float(baseline_long["event_sensitivity"]),
                    float(duration_long["event_sensitivity"]),
                ),
            },
            "diagnostic_budget_gate": {
                "false_alarms_per_hour_maximum": FALSE_ALARMS_PER_HOUR_BUDGET,
                "alarm_duty_cycle_maximum": MAXIMUM_DUTY_CYCLE,
                "passed": budget_passed,
            },
            "formal_acceptance": {
                "accepted": False,
                "reason": "posthoc_fold3_thresholds_without_independent_calibration_and_fold0_is_sealed",
            },
            "parameter_count": 60866,
            "resource_benchmark": {
                "artifact_sha256": RESOURCE_BENCHMARK_SHA256,
                "sampled_peak_rss_delta_bytes": resource["resource"][
                    "sampled_peak_rss_delta_bytes"
                ],
                "sequential_decisions_per_second": resource[
                    "sequential_decisions_per_second"
                ],
                "passed": resource["resource"]["passed"],
            },
            "truth_audit": truth_audit,
            "source_manifests": {
                "v9": v10_or.V9_MANIFEST_SHA256,
                "v10": v10_or.V10_MANIFEST_SHA256,
            },
            "fold0_accessed": False,
            "outer_held_accessed": False,
            "candidate_gate_used": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "transformer_accessed": False,
            "dev_eval_accessed": False,
            "elapsed_seconds": time.perf_counter() - started,
        }
        v10_or._write_json(staging / "result.json", result)
        artifacts = {"result.json": v10_or._sha256(staging / "result.json")}
        manifest = {
            "schema_version": "convnext1d_shared_postprocess_artifact_v11",
            "scope": SCOPE,
            "decision": result["decision"],
            "promotable": False,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        v10_or._write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        print(
            v10_or._canonical(
                {
                    "phase": "shared_postprocess_diagnostic_published",
                    "output": str(output),
                    "manifest_sha256": v10_or._sha256(output / "manifest.json"),
                    "event_sensitivity": event["event_sensitivity"],
                    "gt10_sensitivity": long_metrics["event_sensitivity"],
                    "false_alarms_per_hour": event["false_alarms_per_hour"],
                    "duty_cycle": event["alarm_duty_cycle"],
                    "diagnostic_budget_passed": budget_passed,
                }
            ).decode("utf-8"),
            flush=True,
        )
        return result
    except BaseException as error:
        try:
            v10_or._write_json(
                staging / "failure.json",
                {"scope": SCOPE, "error_type": type(error).__name__, "error": str(error)},
            )
            staging.replace(output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex))
        except BaseException:
            pass
        raise
    finally:
        if store is not None:
            store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.dry_run:
        print(v10_or._canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
