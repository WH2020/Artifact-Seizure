"""Publish the posthoc fold-3 dual-ConvNeXt OR complementarity diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Sequence
import uuid

import numpy as np

from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract
from Seizure_Detection import train_tusz_convnext1d_duration_recall_fold3_ablation_v9 as v9
from Seizure_Detection import train_tusz_convnext1d_duration_hard_negative_fold3_v10 as v10
from Seizure_Detection.optimized_pipeline.convnext1d_dual_checkpoint_or_v10 import (
    DualCheckpointORConfigV10,
    fuse_dual_checkpoint_or_v10,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    evaluate_timeline_partition,
)


SCOPE = "posthoc_train_fold3_dual_convnext_or_complementarity_v10"
V9_MANIFEST_SHA256 = v10.V9_MANIFEST_SHA256
V10_MANIFEST_SHA256 = "7919de38b12778496c2392692611cffe347290b0d45a1b32baff25c4a9983bdb"
DEFAULT_OUTPUT = (
    v9.REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "fold3_dual_or_diagnostic_v10_seed46"
)


def build_dry_run_contract() -> dict[str, object]:
    return {
        "schema_version": "convnext1d_dual_checkpoint_or_contract_v10",
        "scope": SCOPE,
        "source_split": "train",
        "selection_scope": "posthoc_fold3_complementarity_diagnostic",
        "thresholds": asdict(DualCheckpointORConfigV10()),
        "strictly_causal": True,
        "future_dependency_samples": 0,
        "backfill_used": False,
        "models": 2,
        "parameter_count": 60866,
        "candidate_gate_used": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "transformer_accessed": False,
        "dev_eval_accessed": False,
        "outer_held_accessed": False,
        "fold0_accessed": False,
        "require_guard_present": False,
        "promotable": False,
    }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    with path.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def _load_manifest(root: Path, expected_sha256: str, schema: str) -> dict[str, object]:
    path = root / "manifest.json"
    if not path.is_file() or _sha256(path) != expected_sha256:
        raise ValueError("dual-OR source manifest fingerprint mismatch")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != schema or value.get("promotable") is not False:
        raise ValueError("dual-OR source manifest contract mismatch")
    return value


def _load_array(root: Path, manifest: dict[str, object], name: str, dtype: str):
    artifacts = manifest.get("artifacts_sha256")
    path = root / name
    if not isinstance(artifacts, dict) or name not in artifacts or _sha256(path) != str(artifacts[name]):
        raise ValueError(f"dual-OR {name} fingerprint mismatch")
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if value.dtype != np.dtype(dtype) or value.ndim != 1:
        raise ValueError(f"dual-OR {name} dtype or shape mismatch")
    return value


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite dual-OR diagnostic: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    store = None
    try:
        v9_manifest = _load_manifest(
            v9.DEFAULT_OUTPUT,
            V9_MANIFEST_SHA256,
            "convnext1d_duration_recall_artifact_v9",
        )
        v10_manifest = _load_manifest(
            v10.DEFAULT_OUTPUT,
            V10_MANIFEST_SHA256,
            "convnext1d_duration_hard_negative_artifact_v10",
        )
        baseline_rows = _load_array(v9.DEFAULT_OUTPUT, v9_manifest, "row_indices.i64.npy", "<i8")
        baseline_probability = _load_array(
            v9.DEFAULT_OUTPUT, v9_manifest, "baseline_probabilities.f32.npy", "<f4"
        )
        duration_rows = _load_array(v10.DEFAULT_OUTPUT, v10_manifest, "row_indices.i64.npy", "<i8")
        duration_probability = _load_array(
            v10.DEFAULT_OUTPUT, v10_manifest, "probabilities.f32.npy", "<f4"
        )
        fused = fuse_dual_checkpoint_or_v10(
            baseline_rows,
            baseline_probability,
            duration_rows,
            duration_probability,
        )
        store, _patient_codes, route, *_unused = v9._prepare_plans()
        selected_codes = set(np.unique(store.patient_codes[fused.row_indices]).astype(int).tolist())
        if selected_codes != set(route.validation_codes):
            raise RuntimeError("dual-OR axis is not exactly fold3")
        validation_records = [
            record
            for record in store.records
            if int(record["record_code"]) in route.validation_record_codes
        ]
        events, truth_audit = v9._load_fold3_truth(
            source_contract.DEFAULT_TRAIN_EVENTS,
            expected_sha256=v9.FROZEN_TRAIN_EVENTS_SHA256,
            validation_patients=set(route.validation_patients),
            validation_records=validation_records,
        )
        metrics = evaluate_timeline_partition(
            store,
            fused.row_indices,
            fused.decisions.astype(np.float32),
            true_events=events,
            alarm_config=v9._base_alarm(0.5),
            early_detection_tolerance_seconds=v9.EARLY_TOLERANCE_SECONDS,
        )
        baseline_metrics = evaluate_timeline_partition(
            store,
            baseline_rows,
            baseline_probability,
            true_events=events,
            alarm_config=v9._base_alarm(0.45),
            early_detection_tolerance_seconds=v9.EARLY_TOLERANCE_SECONDS,
        )
        long_metrics = v9._long_summary(metrics)
        baseline_long = v9._long_summary(baseline_metrics)
        v9_result = json.loads((v9.DEFAULT_OUTPUT / "result.json").read_text(encoding="utf-8"))
        v10_result = json.loads((v10.DEFAULT_OUTPUT / "result.json").read_text(encoding="utf-8"))
        rows = int(fused.row_indices.size)
        sequential_seconds = float(
            v9_result["phase_timing"]["baseline_scoring_seconds"]
            + v10_result["phase_timing"]["fold3_scoring_seconds"]
        )
        result = {
            "schema_version": "convnext1d_dual_checkpoint_or_result_v10",
            "scope": SCOPE,
            "source_split": "train",
            "decision": "diagnostic_improvement_but_controlled_reject_nonpromotable_v10",
            "promotable": False,
            "run_contract": build_dry_run_contract(),
            "selection_audit": {
                "thresholds_selected_posthoc_on_fold3": True,
                "independent_threshold_calibration_completed": False,
                "fold0_consumed_and_not_reopened": True,
            },
            "fusion": dict(fused.audit),
            "metrics": metrics,
            "gt10_metrics": long_metrics,
            "matched_baseline_fine_diagnostic": {
                "threshold": 0.45,
                "metrics": baseline_metrics,
                "gt10_metrics": baseline_long,
            },
            "delta_vs_matched_baseline": {
                "event_sensitivity": float(metrics["event"]["event_sensitivity"])
                - float(baseline_metrics["event"]["event_sensitivity"]),
                "gt10_event_sensitivity": float(long_metrics["event_sensitivity"])
                - float(baseline_long["event_sensitivity"]),
                "false_alarms_per_hour": float(metrics["event"]["false_alarms_per_hour"])
                - float(baseline_metrics["event"]["false_alarms_per_hour"]),
            },
            "parameter_count": 60866,
            "sequential_inference_estimate": {
                "fold3_rows": rows,
                "source_stage_seconds_sum": sequential_seconds,
                "decisions_per_second": rows / sequential_seconds,
                "models_run_sequentially": True,
                "activation_buffers_can_be_reused": True,
            },
            "truth_audit": truth_audit,
            "fold0_accessed": False,
            "outer_held_accessed": False,
            "candidate_gate_used": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "transformer_accessed": False,
            "dev_eval_accessed": False,
            "source_manifests": {
                "v9": V9_MANIFEST_SHA256,
                "v10": V10_MANIFEST_SHA256,
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        _write_json(staging / "result.json", result)
        artifacts = {"result.json": _sha256(staging / "result.json")}
        manifest = {
            "schema_version": "convnext1d_dual_checkpoint_or_artifact_v10",
            "scope": SCOPE,
            "decision": result["decision"],
            "promotable": False,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        print(
            _canonical(
                {
                    "phase": "dual_or_diagnostic_published",
                    "output": str(output),
                    "manifest_sha256": _sha256(output / "manifest.json"),
                    "event_sensitivity": metrics["event"]["event_sensitivity"],
                    "gt10_sensitivity": long_metrics["event_sensitivity"],
                    "false_alarms_per_hour": metrics["event"]["false_alarms_per_hour"],
                }
            ).decode("utf-8"),
            flush=True,
        )
        return result
    except BaseException as error:
        try:
            _write_json(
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
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
