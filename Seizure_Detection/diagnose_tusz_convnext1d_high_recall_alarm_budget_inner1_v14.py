"""Fast non-promotable alarm-budget scan on the consumed inner-1 ConvNeXt axis.

Only frozen TUSZ-train artifacts are read.  This diagnostic must never be used
to promote a model or tune against an outer-held partition; its sole purpose is
to decide whether causal notification budgeting deserves a fresh cross-fit.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid
from typing import Mapping, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_tusz_convnext1d_end_to_end_single_fold as v1_runner
import train_tusz_convnext1d_inner_ablation_v3 as source_runner
from optimized_pipeline.convnext1d_causal_alarm_budget_v14 import (
    CausalAlarmBudgetConfig,
    build_causal_alarm_budget_intervals_v14,
    causal_alarm_budget_decisions_v14,
    select_strict_diagnostic_result_v14,
)
from optimized_pipeline.convnext1d_end_to_end import load_train_timeline_store
from optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    _duration_stratified_metrics,
    _finite_metric_dict,
    alarms_from_complete_records,
)
from optimized_pipeline.metrics import event_metrics, window_metrics
from optimized_pipeline.postprocessing import AlarmConfig, Interval


SEED = 43
OUTER_FOLD = 2
INNER_FOLD = 1
EARLY_TOLERANCE_SECONDS = 30.0
SOURCE_SCOPE = "train_only_outer2_inner1_nonpromotable_ablation_v3"
DIAGNOSTIC_SCOPE = "consumed_inner1_posthoc_feasibility_diagnostic_v14"
SOURCE_MANIFEST_SHA256 = (
    "04bc76d1eb63ed9df646438ccf5f5496894130fe64ff00d21db54016e7738d13"
)
SOURCE_RESULT_SHA256 = (
    "eb15c5859e13a9c52276a15182d88cf1677081f3fdc94d8cd990b85ee32c05f0"
)
SOURCE_ROWS_SHA256 = (
    "9e677df0da7da1cea51318df6913b1304d743465a218f7aa3bf53b7e8ae2b4ad"
)
SOURCE_PROBABILITIES_SHA256 = (
    "e1eecb51d9e258d9bc9847b4e8797c53409dcade1a7d5fbb1b06ce61516fac54"
)
SOURCE_FOLD_MANIFEST_SHA256 = (
    "313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083"
)
DEFAULT_SOURCE = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "inner1_training_ablation_v3_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_high_recall_alarm_budget"
    / "inner1_posthoc_v14_seed43"
)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value))


def _rss_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return 0


def _parameter_grid_v14() -> tuple[CausalAlarmBudgetConfig, ...]:
    configurations: list[CausalAlarmBudgetConfig] = []
    bucket_shapes = ((1, 1), (1, 0), (2, 0), (2, 1))
    for threshold in (0.25, 0.30, 0.35, 0.40, 0.435):
        for override in (0.65, 0.80, 0.95, 1.00):
            for refill in (300.0, 600.0, 900.0):
                for capacity, initial_tokens in bucket_shapes:
                    for consecutive in (1, 2):
                        configurations.append(
                            CausalAlarmBudgetConfig(
                                seizure_threshold=threshold,
                                override_threshold=override,
                                refill_seconds=refill,
                                capacity=capacity,
                                initial_tokens=initial_tokens,
                                minimum_consecutive=consecutive,
                                refractory_seconds=30.0,
                            )
                        )
    if len(configurations) != 480 or len(set(configurations)) != 480:
        raise RuntimeError("predeclared v14 parameter grid is not unique and complete")
    return tuple(configurations)


def _config_id(config: CausalAlarmBudgetConfig) -> str:
    return (
        f"t{config.seizure_threshold:.3f}_o{config.override_threshold:.3f}_"
        f"r{config.refill_seconds:.0f}_c{config.capacity}_"
        f"i{config.initial_tokens}_k{config.minimum_consecutive}"
    )


def _load_authenticated_source(
    source_dir: Path,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    source = Path(source_dir).resolve()
    manifest_path = source / "manifest.json"
    result_path = source / "result.json"
    rows_path = source / "row_indices.i64.npy"
    probabilities_path = source / "probabilities.f32.npy"
    expected = {
        manifest_path: SOURCE_MANIFEST_SHA256,
        result_path: SOURCE_RESULT_SHA256,
        rows_path: SOURCE_ROWS_SHA256,
        probabilities_path: SOURCE_PROBABILITIES_SHA256,
    }
    for path, digest in expected.items():
        if not path.is_file() or _sha256(path) != digest:
            raise ValueError(f"frozen inner1 source fingerprint mismatch: {path.name}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version")
        != "convnext1d_inner_training_ablation_artifact_v3"
        or manifest.get("scope") != SOURCE_SCOPE
        or manifest.get("promotable") is not False
        or manifest.get("result_sha256") != SOURCE_RESULT_SHA256
        or result.get("scope") != SOURCE_SCOPE
        or result.get("outer_held_accessed") is not False
        or result.get("promotable") is not False
    ):
        raise ValueError("frozen inner1 source contract mismatch")
    provenance = result.get("provenance")
    if (
        not isinstance(provenance, dict)
        or provenance.get("drift_detected") is not False
        or provenance.get("source_sha256_at_end", {}).get("fold_manifest")
        != SOURCE_FOLD_MANIFEST_SHA256
    ):
        raise ValueError("frozen inner1 fold provenance mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, dict) or artifacts != {
        "model_state.pt": str(artifacts.get("model_state.pt", "")),
        "probabilities.f32.npy": SOURCE_PROBABILITIES_SHA256,
        "result.json": SOURCE_RESULT_SHA256,
        "row_indices.i64.npy": SOURCE_ROWS_SHA256,
    }:
        raise ValueError("frozen inner1 artifact descriptor mismatch")
    rows = np.load(rows_path, allow_pickle=False, mmap_mode="r")
    probabilities = np.load(probabilities_path, allow_pickle=False, mmap_mode="r")
    if (
        rows.dtype != np.dtype("int64")
        or probabilities.dtype != np.dtype("float32")
        or rows.ndim != 1
        or probabilities.shape != rows.shape
        or rows.size == 0
    ):
        raise ValueError("frozen inner1 arrays have an invalid axis or dtype")
    return result, rows, probabilities


def _gt_10_metrics(
    truth: Sequence[Interval],
    alarms: Sequence[Interval],
    durations: Mapping[str, float],
) -> dict[str, object]:
    longer = [
        event
        for event in truth
        if event.end_seconds - event.start_seconds > 10.0
    ]
    short = [
        event
        for event in truth
        if event.end_seconds - event.start_seconds <= 10.0
    ]
    return _finite_metric_dict(
        event_metrics(
            longer,
            alarms,
            durations,
            EARLY_TOLERANCE_SECONDS,
            ignored_events=short,
        )
    )


def _grid_metric_row(
    config: CausalAlarmBudgetConfig,
    *,
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    truth_all: Sequence[Interval],
) -> tuple[dict[str, object], list[Interval], dict[str, float], list[Mapping[str, object]]]:
    alarms, durations, records = build_causal_alarm_budget_intervals_v14(
        store, rows, probabilities, config
    )
    truth = [event for event in truth_all if event.record_id in durations]
    overall = _finite_metric_dict(
        event_metrics(
            truth,
            alarms,
            durations,
            EARLY_TOLERANCE_SECONDS,
        )
    )
    gt_10 = _gt_10_metrics(truth, alarms, durations)
    return (
        {
            "config_id": _config_id(config),
            "config": asdict(config),
            "alarms": len(alarms),
            "events": int(overall["events"]),
            "detected_events": int(overall["detected_events"]),
            "event_sensitivity": float(overall["event_sensitivity"]),
            "gt_10_events": int(gt_10["events"]),
            "gt_10_detected_events": int(gt_10["detected_events"]),
            "gt_10_event_sensitivity": float(gt_10["event_sensitivity"]),
            "false_alarms": int(overall["false_alarms"]),
            "false_alarms_per_hour": float(overall["false_alarms_per_hour"]),
            "duty_cycle": float(overall["alarm_duty_cycle"]),
            "median_detection_latency_seconds": overall[
                "median_detection_latency_seconds"
            ],
        },
        alarms,
        durations,
        records,
    )


def _decision_axis(
    store: object,
    records: Sequence[Mapping[str, object]],
    probabilities: np.ndarray,
    config: CausalAlarmBudgetConfig,
) -> np.ndarray:
    decisions = np.zeros(probabilities.shape, dtype=np.uint8)
    cursor = 0
    for record in records:
        count = int(record["windows"])
        start = int(record["row_start"])
        stop = int(record["row_stop"])
        local = causal_alarm_budget_decisions_v14(
            probabilities[cursor : cursor + count],
            np.asarray(store.starts[start:stop]) + 1.0,
            config,
        )
        decisions[cursor : cursor + count] = local
        cursor += count
    if cursor != decisions.size:
        raise RuntimeError("notification decision axis is incomplete")
    return decisions


def _full_selected_metrics(
    *,
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    truth_all: Sequence[Interval],
    config: CausalAlarmBudgetConfig,
) -> dict[str, object]:
    alarms, durations, records = build_causal_alarm_budget_intervals_v14(
        store, rows, probabilities, config
    )
    truth = sorted(event for event in truth_all if event.record_id in durations)
    overall = _finite_metric_dict(
        event_metrics(truth, alarms, durations, EARLY_TOLERANCE_SECONDS)
    )
    patient_rows: list[dict[str, object]] = []
    for patient in sorted({str(record["patient_id"]) for record in records}):
        patient_records = [
            record for record in records if str(record["patient_id"]) == patient
        ]
        tokens = {str(int(record["record_code"])) for record in patient_records}
        metric = event_metrics(
            [event for event in truth if event.record_id in tokens],
            [alarm for alarm in alarms if alarm.record_id in tokens],
            {token: durations[token] for token in tokens},
            EARLY_TOLERANCE_SECONDS,
        )
        patient_rows.append(
            {
                "patient_id": patient,
                "records": len(patient_records),
                **_finite_metric_dict(metric),
            }
        )
    decisions = _decision_axis(store, records, probabilities, config)
    labels = np.asarray(store.labels[rows], dtype=np.int8)
    return {
        "event": overall,
        "gt_10": _gt_10_metrics(truth, alarms, durations),
        "duration_strata": _duration_stratified_metrics(
            truth, alarms, durations, EARLY_TOLERANCE_SECONDS
        ),
        "window_notification": window_metrics(labels, decisions).to_dict(),
        "per_patient": patient_rows,
        "alarms": [asdict(alarm) for alarm in alarms],
        "patients": len(patient_rows),
        "records": len(records),
        "timeline_rows": int(rows.size),
        "decision_time_semantics": "window_end_available_time_no_backfill",
        "alarm_semantics": "one_second_record_local_notification",
    }


def _baseline_metrics(
    *,
    source_result: Mapping[str, object],
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    truth_all: Sequence[Interval],
) -> dict[str, object]:
    config = AlarmConfig(**dict(source_result["alarm_config"]))
    alarms, durations, records = alarms_from_complete_records(
        store, rows, probabilities, config
    )
    truth = sorted(event for event in truth_all if event.record_id in durations)
    overall = _finite_metric_dict(
        event_metrics(truth, alarms, durations, EARLY_TOLERANCE_SECONDS)
    )
    published = source_result["metrics"]["event"]
    for key in (
        "events",
        "detected_events",
        "false_alarms",
        "event_sensitivity",
        "false_alarms_per_hour",
        "alarm_duty_cycle",
    ):
        if not math.isclose(float(overall[key]), float(published[key]), abs_tol=1e-12):
            raise RuntimeError(f"authenticated baseline replay mismatch: {key}")
    return {
        "alarm_config": asdict(config),
        "event": overall,
        "gt_10": _gt_10_metrics(truth, alarms, durations),
        "duration_strata": _duration_stratified_metrics(
            truth, alarms, durations, EARLY_TOLERANCE_SECONDS
        ),
        "records": len(records),
        "timeline_rows": int(rows.size),
    }


def run(
    output_dir: Path = DEFAULT_OUTPUT,
    source_dir: Path = DEFAULT_SOURCE,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite v14 diagnostic: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    rss_start = _rss_bytes()
    try:
        source_result, rows, probabilities = _load_authenticated_source(source_dir)
        store = load_train_timeline_store(
            v1_runner.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=v1_runner.TIMELINE_SCHEMA_SHA256,
        )
        patient_codes = v1_runner._patient_code_map(store)
        observed_codes = {int(value) for value in np.unique(store.patient_codes[rows])}
        reverse_patient_codes = {code: patient for patient, code in patient_codes.items()}
        if (
            len(observed_codes) != 19
            or not observed_codes <= set(reverse_patient_codes)
            or np.any(store.outer_folds[rows] == OUTER_FOLD)
            or int(source_result["metrics"]["records"]) != 323
            or int(source_result["metrics"]["timeline_rows"]) != int(rows.size)
        ):
            raise RuntimeError("inner1 score axis includes an unexpected patient partition")
        _audit_rows, _edf_root, truth_all = v1_runner._load_bound_train_sources(
            store,
            v1_runner.DEFAULT_TRAIN_AUDIT,
            v1_runner.DEFAULT_TRAIN_DURATIONS,
            v1_runner.DEFAULT_TRAIN_EVENTS,
        )
        baseline = _baseline_metrics(
            source_result=source_result,
            store=store,
            rows=rows,
            probabilities=probabilities,
            truth_all=truth_all,
        )

        grid: list[dict[str, object]] = []
        configurations = _parameter_grid_v14()
        print(
            _canonical(
                {
                    "phase": "v14_grid_started",
                    "configurations": len(configurations),
                    "rows": int(rows.size),
                }
            ).decode("utf-8"),
            flush=True,
        )
        for index, config in enumerate(configurations, start=1):
            metric, _alarms, _durations, _records = _grid_metric_row(
                config,
                store=store,
                rows=rows,
                probabilities=probabilities,
                truth_all=truth_all,
            )
            grid.append(metric)
            if index % 40 == 0 or index == len(configurations):
                print(
                    _canonical(
                        {
                            "phase": "v14_grid_progress",
                            "completed": index,
                            "configurations": len(configurations),
                        }
                    ).decode("utf-8"),
                    flush=True,
                )
        selection = select_strict_diagnostic_result_v14(grid)
        selected_config = CausalAlarmBudgetConfig(
            **dict(selection["selected"]["config"])
        )
        selected_metrics = _full_selected_metrics(
            store=store,
            rows=rows,
            probabilities=probabilities,
            truth_all=truth_all,
            config=selected_config,
        )
        elapsed = time.perf_counter() - started
        rss_end = _rss_bytes()
        result = {
            "schema_version": "convnext1d_high_recall_alarm_budget_result_v14",
            "scope": DIAGNOSTIC_SCOPE,
            "promotable": False,
            "outer_held_accessed": False,
            "tusz_split": "train",
            "source": {
                "scope": SOURCE_SCOPE,
                "manifest_sha256": SOURCE_MANIFEST_SHA256,
                "result_sha256": SOURCE_RESULT_SHA256,
                "row_indices_sha256": SOURCE_ROWS_SHA256,
                "probabilities_sha256": SOURCE_PROBABILITIES_SHA256,
                "outer_fold": OUTER_FOLD,
                "inner_fold": INNER_FOLD,
                "consumed_partition_reused_for_diagnostic_only": True,
                "model_parameter_count": int(source_result["parameter_count"]),
            },
            "protocol": {
                "strictly_causal": True,
                "record_state_reset": True,
                "future_signal_accessed": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "transformer_accessed": False,
                "early_detection_tolerance_seconds": EARLY_TOLERANCE_SECONDS,
                "grid_predeclared_in_source": True,
                "new_held_axis_consumed": False,
            },
            "baseline": baseline,
            "selection": selection,
            "selected_metrics": selected_metrics,
            "grid": grid,
            "resource": {
                "elapsed_seconds": elapsed,
                "rss_start_bytes": rss_start,
                "rss_end_bytes": rss_end,
                "rss_end_delta_bytes": max(0, rss_end - rss_start),
                "input_array_bytes": int(rows.nbytes + probabilities.nbytes),
                "configurations_per_second": len(grid) / elapsed,
            },
        }
        result_path = staging / "result.json"
        _write_json(result_path, result)
        code_paths = (
            Path(__file__).resolve(),
            SCRIPT_DIR
            / "optimized_pipeline"
            / "convnext1d_causal_alarm_budget_v14.py",
        )
        manifest = {
            "schema_version": "convnext1d_high_recall_alarm_budget_artifact_v14",
            "scope": DIAGNOSTIC_SCOPE,
            "promotable": False,
            "decision": selection["decision"],
            "result_sha256": _sha256(result_path),
            "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "code_sha256": {
                path.name: _sha256(path) for path in code_paths
            },
        }
        _write_json(staging / "manifest.json", manifest)
        os.replace(staging, output)
        return manifest
    except Exception:
        failure = {
            "schema_version": "convnext1d_high_recall_alarm_budget_failure_v14",
            "scope": DIAGNOSTIC_SCOPE,
            "promotable": False,
            "outer_held_accessed": False,
            "elapsed_seconds": time.perf_counter() - started,
        }
        failure_path = output.with_name(output.name + ".FAILED.json")
        if not failure_path.exists():
            _write_json(failure_path, failure)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    print(_canonical(run(args.output_dir, args.source_dir)).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
