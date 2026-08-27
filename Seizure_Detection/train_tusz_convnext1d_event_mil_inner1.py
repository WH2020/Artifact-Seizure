"""Fine-tune the high-recall ConvNeXt with event-level MIL on TUSZ train.

The target is the already-consumed outer-2/inner-1 diagnostic partition.  No
new held axis, TUSZ dev/eval, XGBoost, TCN, or Transformer artifact is read.
The result is always non-promotable and exists only as a source feasibility
gate for a future patient-level cross-fit.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid
from typing import Mapping, Sequence

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import diagnose_tusz_convnext1d_high_recall_alarm_budget_inner1_v14 as source_audit
import run_tusz_convnext1d_end_to_end_single_fold as v1_runner
import run_tusz_convnext1d_end_to_end_single_fold_v2 as v2_runner
import train_tusz_convnext1d_inner_ablation_v3 as base_runner
from optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    load_train_timeline_store,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    _duration_stratified_metrics,
    _finite_metric_dict,
    alarms_from_complete_records,
    evaluate_timeline_partition,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    score_records_dense_streaming,
)
from optimized_pipeline.convnext1d_event_mil_training import (
    EventMILSamplingConfig,
    build_event_mil_bag_plan,
    train_event_mil_model,
)
from optimized_pipeline.convnext1d_event_mil_source import (
    load_event_mil_historical_hybrid_source,
)
from optimized_pipeline.metrics import event_metrics


SEED = 47
OUTER_FOLD = 2
INNER_FOLD = 1
EARLY_TOLERANCE_SECONDS = 30.0
SOURCE_MODEL_STATE_SHA256 = (
    "01346020599a6a3cfa409fbe32ebf33946e35fbc7355c8df339529d4a371064f"
)
SCOPE = "train_only_consumed_outer2_inner1_event_mil_finetune_v1"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_event_mil"
    / "inner1_finetune_v1_seed47"
)
RUN_CONTRACT = {
    "scope": SCOPE,
    "outer_fold": OUTER_FOLD,
    "inner_fold": INNER_FOLD,
    "seed": SEED,
    "epochs": 1,
    "bags_per_batch": 2,
    "maximum_endpoints_per_batch": 8,
    "learning_rate": 2e-4,
    "weight_decay": 1e-4,
    "positive_pool_temperature": 0.25,
    "row_bce_weight": 0.10,
    "positive_anchors_per_run": 3,
    "event_free_negative_records_per_patient": 3,
    "event_negative_records_per_patient": 1,
    "negative_anchors_per_record": 4,
    "chunk_seconds": 60,
    "strictly_causal": True,
    "candidate_gate_used": False,
    "outer_held_accessed": False,
    "new_held_axis_consumed": False,
}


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


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, value, allow_pickle=False)


def _model_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _gt_10_metrics(
    truth: Sequence[object],
    alarms: Sequence[object],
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


def _threshold_grid_metrics(
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    true_events: Sequence[object],
) -> list[dict[str, object]]:
    selected_codes = {int(value) for value in np.unique(store.record_codes[rows])}
    truth = [event for event in true_events if int(event.record_id) in selected_codes]
    grid: list[dict[str, object]] = []
    base_alarm = base_runner._base_alarm()
    for threshold in v2_runner._threshold_grid(probabilities):
        config = replace(base_alarm, seizure_threshold=float(threshold))
        alarms, durations, _records = alarms_from_complete_records(
            store, rows, probabilities, config
        )
        overall = _finite_metric_dict(
            event_metrics(
                truth, alarms, durations, EARLY_TOLERANCE_SECONDS
            )
        )
        gt_10 = _gt_10_metrics(truth, alarms, durations)
        grid.append(
            {
                "threshold": float(threshold),
                "event_sensitivity": float(overall["event_sensitivity"]),
                "gt_10_event_sensitivity": float(gt_10["event_sensitivity"]),
                "detected_events": int(overall["detected_events"]),
                "events": int(overall["events"]),
                "gt_10_detected_events": int(gt_10["detected_events"]),
                "gt_10_events": int(gt_10["events"]),
                "false_alarms": int(overall["false_alarms"]),
                "false_alarms_per_hour": float(overall["false_alarms_per_hour"]),
                "duty_cycle": float(overall["alarm_duty_cycle"]),
            }
        )
    return grid


def _select_threshold(grid: Sequence[Mapping[str, object]]) -> dict[str, object]:
    annotated: list[dict[str, object]] = []
    for raw in grid:
        row = dict(raw)
        gate = {
            "overall_sensitivity_passed": float(row["event_sensitivity"]) >= 0.80,
            "gt_10_sensitivity_passed": float(row["gt_10_event_sensitivity"]) >= 0.80,
            "false_alarms_passed": float(row["false_alarms_per_hour"]) <= 5.60,
            "duty_cycle_passed": float(row["duty_cycle"]) <= 0.10,
        }
        gate["passed"] = bool(all(gate.values()))
        row["gate"] = gate
        annotated.append(row)
    feasible = [row for row in annotated if bool(row["gate"]["passed"])]
    sensitivity_feasible = [
        row
        for row in annotated
        if bool(row["gate"]["overall_sensitivity_passed"])
        and bool(row["gate"]["gt_10_sensitivity_passed"])
        and bool(row["gate"]["duty_cycle_passed"])
    ]
    if feasible:
        selected = min(
            feasible,
            key=lambda row: (
                float(row["false_alarms_per_hour"]),
                float(row["duty_cycle"]),
                -float(row["threshold"]),
            ),
        )
        decision = "source_gate_pass_nonpromotable"
    elif sensitivity_feasible:
        selected = min(
            sensitivity_feasible,
            key=lambda row: (
                float(row["false_alarms_per_hour"]),
                float(row["duty_cycle"]),
                -float(row["threshold"]),
            ),
        )
        decision = "controlled_reject"
    else:
        selected = max(
            annotated,
            key=lambda row: (
                min(
                    float(row["event_sensitivity"]),
                    float(row["gt_10_event_sensitivity"]),
                ),
                float(row["event_sensitivity"]),
                float(row["gt_10_event_sensitivity"]),
                -float(row["false_alarms_per_hour"]),
                -float(row["duty_cycle"]),
                float(row["threshold"]),
            ),
        )
        decision = "controlled_reject"
    return {
        "decision": decision,
        "promotable": False,
        "gates": {
            "minimum_event_sensitivity": 0.80,
            "minimum_gt_10_event_sensitivity": 0.80,
            "maximum_false_alarms_per_hour": 5.60,
            "maximum_duty_cycle": 0.10,
        },
        "feasible_thresholds": len(feasible),
        "sensitivity_feasible_thresholds": len(sensitivity_feasible),
        "selected": selected,
        "grid": annotated,
    }


def _plan_sha256(plan: object) -> str:
    digest = hashlib.sha256()
    for name in (
        "row_indices",
        "bag_offsets",
        "bag_labels",
        "bag_weights",
        "bag_patient_codes",
        "bag_record_codes",
        "bag_kinds",
    ):
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(getattr(plan, name)).tobytes(order="C"))
    return digest.hexdigest()


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite event-MIL result: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = v1_runner._PeakRSSMonitor()
    monitor.__enter__()
    store = None
    source = None
    resource = None
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        source_result, held_rows, _source_probabilities = (
            source_audit._load_authenticated_source(source_audit.DEFAULT_SOURCE)
        )
        checkpoint_path = source_audit.DEFAULT_SOURCE / "model_state.pt"
        if _sha256(checkpoint_path) != SOURCE_MODEL_STATE_SHA256:
            raise ValueError("high-recall source checkpoint fingerprint mismatch")
        store = load_train_timeline_store(
            v1_runner.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=v1_runner.TIMELINE_SCHEMA_SHA256,
        )
        patient_codes = v1_runner._patient_code_map(store)
        all_codes = set(patient_codes.values())
        held_codes = {int(value) for value in np.unique(store.patient_codes[held_rows])}
        outer_held_codes = {
            int(value)
            for value in np.unique(
                store.patient_codes[np.asarray(store.outer_folds == OUTER_FOLD)]
            )
        }
        train_codes = all_codes - held_codes - outer_held_codes
        if (
            len(held_codes) != 19
            or not train_codes
            or train_codes & held_codes
            or train_codes & outer_held_codes
            or held_codes & outer_held_codes
            or np.any(store.outer_folds[held_rows] == OUTER_FOLD)
        ):
            raise RuntimeError("reconstructed event-MIL patient partitions are invalid")
        _audit_rows, _edf_root, true_events = v1_runner._load_bound_train_sources(
            store,
            v1_runner.DEFAULT_TRAIN_AUDIT,
            v1_runner.DEFAULT_TRAIN_DURATIONS,
            v1_runner.DEFAULT_TRAIN_EVENTS,
        )
        sampling = EventMILSamplingConfig(
            seed=SEED,
            positive_anchors_per_run=RUN_CONTRACT["positive_anchors_per_run"],
            event_free_negative_records_per_patient=RUN_CONTRACT[
                "event_free_negative_records_per_patient"
            ],
            event_negative_records_per_patient=RUN_CONTRACT[
                "event_negative_records_per_patient"
            ],
            negative_anchors_per_record=RUN_CONTRACT["negative_anchors_per_record"],
            short_event_weight=2.0,
            medium_event_weight=1.5,
        )
        plan = build_event_mil_bag_plan(
            store.labels,
            store.patient_codes,
            store.record_codes,
            train_patient_codes=train_codes,
            held_patient_codes=all_codes - train_codes,
            config=sampling,
        )
        source, source_evidence = load_event_mil_historical_hybrid_source(
            store,
            packed_manifest_path=v1_runner.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=v1_runner.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=base_runner.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=base_runner.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        model_payload = dict(source_result["model_config"])
        model_payload["local_seconds"] = tuple(model_payload["local_seconds"])
        model_payload["depths"] = tuple(model_payload["depths"])
        model_config = EndToEndConvNeXtConfig(**model_payload)
        model = CausalConvNeXt1DEndToEnd(model_config)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        if _model_sha256(model) != str(source_result["training"]["final_model_sha256"]):
            raise RuntimeError("loaded high-recall checkpoint state mismatch")
        _progress(
            "event_mil_training_started",
            bags=int(plan.bag_labels.size),
            positive_bags=plan.positive_bags,
            negative_bags=plan.negative_bags,
            endpoint_rows=int(plan.row_indices.size),
            train_patients=len(train_codes),
            held_patients=len(held_codes),
        )

        def on_training_progress(values: dict[str, object]) -> None:
            _progress("event_mil_training_progress", **values)

        training = train_event_mil_model(
            model,
            store,
            plan,
            source,
            seed=SEED,
            epochs=RUN_CONTRACT["epochs"],
            bags_per_batch=RUN_CONTRACT["bags_per_batch"],
            maximum_endpoints_per_batch=RUN_CONTRACT[
                "maximum_endpoints_per_batch"
            ],
            learning_rate=RUN_CONTRACT["learning_rate"],
            weight_decay=RUN_CONTRACT["weight_decay"],
            positive_pool_temperature=RUN_CONTRACT[
                "positive_pool_temperature"
            ],
            row_bce_weight=RUN_CONTRACT["row_bce_weight"],
            progress_every_steps=250,
            progress_callback=on_training_progress,
        )
        _progress("event_mil_dense_scoring_started", held_patients=len(held_codes))
        scored = score_records_dense_streaming(
            model,
            store,
            held_codes,
            source,
            chunk_seconds=RUN_CONTRACT["chunk_seconds"],
        )
        if not np.array_equal(scored.row_indices, held_rows):
            raise RuntimeError("event-MIL target score axis differs from frozen inner1")
        _progress("event_mil_threshold_scan_started", rows=int(scored.row_indices.size))
        threshold_grid = _threshold_grid_metrics(
            store,
            scored.row_indices,
            scored.probabilities,
            true_events,
        )
        selection = _select_threshold(threshold_grid)
        selected_threshold = float(selection["selected"]["threshold"])
        selected_alarm = replace(
            base_runner._base_alarm(), seizure_threshold=selected_threshold
        )
        selected_metrics = evaluate_timeline_partition(
            store,
            scored.row_indices,
            scored.probabilities,
            true_events=true_events,
            alarm_config=selected_alarm,
            early_detection_tolerance_seconds=EARLY_TOLERANCE_SECONDS,
        )
        selected_alarms, durations, _records = alarms_from_complete_records(
            store, scored.row_indices, scored.probabilities, selected_alarm
        )
        selected_truth = [
            event for event in true_events if event.record_id in durations
        ]
        selected_metrics["gt_10"] = _gt_10_metrics(
            selected_truth, selected_alarms, durations
        )
        resource = monitor.finish()
        if resource["passed"] is not True:
            selection["decision"] = "controlled_reject"
            selection["resource_gate_forced_reject"] = True
        model_path = staging / "model_state.pt"
        torch.save(model.state_dict(), model_path)
        _write_npy(
            staging / "row_indices.i64.npy",
            np.asarray(scored.row_indices, dtype="<i8"),
        )
        _write_npy(
            staging / "probabilities.f32.npy",
            np.asarray(scored.probabilities, dtype="<f4"),
        )
        source_snapshot = source.snapshot()
        elapsed = time.perf_counter() - started
        baseline_event = source_result["metrics"]["event"]
        baseline_gt_10_detected = (
            int(source_result["metrics"]["duration_strata"]["10_30"]["detected_events"])
            + int(source_result["metrics"]["duration_strata"]["30_60"]["detected_events"])
            + int(source_result["metrics"]["duration_strata"]["gt_60"]["detected_events"])
        )
        baseline_gt_10_events = (
            int(source_result["metrics"]["duration_strata"]["10_30"]["events"])
            + int(source_result["metrics"]["duration_strata"]["30_60"]["events"])
            + int(source_result["metrics"]["duration_strata"]["gt_60"]["events"])
        )
        result = {
            "schema_version": "convnext1d_event_mil_inner1_result_v1",
            "scope": SCOPE,
            "promotable": False,
            "decision": selection["decision"],
            "outer_held_accessed": False,
            "new_held_axis_consumed": False,
            "tusz_split": "train",
            "candidate_gate_used": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "transformer_accessed": False,
            "run_contract": RUN_CONTRACT,
            "source": {
                "scope": source_result["scope"],
                "manifest_sha256": source_audit.SOURCE_MANIFEST_SHA256,
                "model_state_file_sha256": SOURCE_MODEL_STATE_SHA256,
                "model_state_sha256": source_result["training"]["final_model_sha256"],
                "fold_manifest_provenance_sha256": source_audit.SOURCE_FOLD_MANIFEST_SHA256,
                "consumed_inner1_rows_sha256": source_audit.SOURCE_ROWS_SHA256,
            },
            "partition": {
                "train_patients": len(train_codes),
                "inner1_held_patients": len(held_codes),
                "excluded_outer2_patients": len(outer_held_codes),
                "patient_sets_pairwise_disjoint": True,
            },
            "sampling_config": asdict(sampling),
            "bag_plan": {
                "sha256": _plan_sha256(plan),
                "bags": int(plan.bag_labels.size),
                "positive_bags": plan.positive_bags,
                "negative_bags": plan.negative_bags,
                "event_free_negative_bags": int(np.count_nonzero(plan.bag_kinds == -1)),
                "event_record_negative_bags": int(np.count_nonzero(plan.bag_kinds == 0)),
                "endpoint_rows": int(plan.row_indices.size),
                "provenance": list(plan.provenance),
            },
            "model_config": asdict(model_config),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "training": training,
            "selection": selection,
            "alarm_config": asdict(selected_alarm),
            "metrics": selected_metrics,
            "comparison_to_high_recall_source": {
                "baseline_event_sensitivity": float(baseline_event["event_sensitivity"]),
                "observed_event_sensitivity": float(
                    selected_metrics["event"]["event_sensitivity"]
                ),
                "event_sensitivity_delta": float(
                    selected_metrics["event"]["event_sensitivity"]
                    - float(baseline_event["event_sensitivity"])
                ),
                "baseline_gt_10_event_sensitivity": (
                    baseline_gt_10_detected / baseline_gt_10_events
                ),
                "observed_gt_10_event_sensitivity": float(
                    selected_metrics["gt_10"]["event_sensitivity"]
                ),
                "baseline_false_alarms_per_hour": float(
                    baseline_event["false_alarms_per_hour"]
                ),
                "observed_false_alarms_per_hour": float(
                    selected_metrics["event"]["false_alarms_per_hour"]
                ),
            },
            "resource": {
                **resource,
                "elapsed_seconds": elapsed,
                "model_state_bytes": model_path.stat().st_size,
                "scored_rows": int(scored.row_indices.size),
                "source_snapshot": source_snapshot,
            },
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "device": "cpu",
                "torch_num_threads": torch.get_num_threads(),
            },
        }
        result_path = staging / "result.json"
        _write_json(result_path, result)
        artifacts = {
            "model_state.pt": _sha256(model_path),
            "probabilities.f32.npy": _sha256(staging / "probabilities.f32.npy"),
            "result.json": _sha256(result_path),
            "row_indices.i64.npy": _sha256(staging / "row_indices.i64.npy"),
        }
        manifest = {
            "schema_version": "convnext1d_event_mil_inner1_artifact_v1",
            "scope": SCOPE,
            "promotable": False,
            "decision": selection["decision"],
            "outer_held_accessed": False,
            "new_held_axis_consumed": False,
            "artifacts_sha256": artifacts,
            "result_sha256": artifacts["result.json"],
            "source_manifest_sha256": source_audit.SOURCE_MANIFEST_SHA256,
            "code_sha256": {
                "runner": _sha256(Path(__file__).resolve()),
                "event_mil_core": _sha256(
                    SCRIPT_DIR
                    / "optimized_pipeline"
                    / "convnext1d_event_mil_training.py"
                ),
                "event_mil_source": _sha256(
                    SCRIPT_DIR
                    / "optimized_pipeline"
                    / "convnext1d_event_mil_source.py"
                ),
            },
        }
        _write_json(staging / "manifest.json", manifest)
        os.replace(staging, output)
        _progress(
            "event_mil_completed",
            decision=manifest["decision"],
            result_sha256=manifest["result_sha256"],
        )
        return manifest
    except Exception:
        if resource is None:
            resource = monitor.finish()
        failure = {
            "schema_version": "convnext1d_event_mil_inner1_failure_v1",
            "scope": SCOPE,
            "promotable": False,
            "outer_held_accessed": False,
            "new_held_axis_consumed": False,
            "elapsed_seconds": time.perf_counter() - started,
            "resource": resource,
        }
        failure_path = output.with_name(output.name + ".FAILED.json")
        if not failure_path.exists():
            _write_json(failure_path, failure)
        raise
    finally:
        if source is not None:
            source.close()
        if store is not None:
            store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(_canonical(run(args.output_dir)).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
