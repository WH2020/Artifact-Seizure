"""Run one train-only inner-fold ConvNeXt1D v3 training ablation.

This is a non-promotable efficiency/quality gate before another complete
outer-2 diagnostic.  It never reads the outer-held partition, XGBoost scores,
TCN artifacts, TUSZ dev, or TUSZ eval.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid
from typing import Mapping

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_tusz_convnext1d_end_to_end_single_fold as v1_runner
import run_tusz_convnext1d_end_to_end_single_fold_v2 as v2_runner
from optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    TimelineSamplingConfig,
    build_training_sample_plan,
    load_train_timeline_store,
)
from optimized_pipeline.convnext1d_end_to_end_evidence_v3 import (
    build_failure_evidence_v3,
    freeze_run_provenance_v3,
)
from optimized_pipeline.convnext1d_end_to_end_run_support_v3 import (
    load_streaming_hybrid_source_v3,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    evaluate_timeline_partition,
    freeze_threshold_from_inner_oof,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    score_records_dense_streaming,
    train_model_from_sample_plan_buffered_v3,
)
from optimized_pipeline.postprocessing import AlarmConfig


OUTER_FOLD = 2
INNER_FOLD = 1
SEED = 43
FALLBACK_MANIFEST_SHA256 = (
    "5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945"
)
V2_RESULT_MANIFEST_SHA256 = (
    "27d8cb55ee864277173cdd899df4d8567eb5e744bebcf7af080cabd2acfb6b3f"
)
DEFAULT_FALLBACK_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "train_streaming_fallback_v3_seed42"
    / "trusted_manifest.json"
)
DEFAULT_V2_RESULT = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "single_fold_outer2_diagnostic_v2_seed42"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "inner1_training_ablation_v3_seed43"
)
RUN_CONTRACT = {
    "scope": "train_only_outer2_inner1_nonpromotable_ablation_v3",
    "outer_fold": OUTER_FOLD,
    "inner_fold": INNER_FOLD,
    "epochs": 2,
    "batch_size": 8,
    "shuffle_buffer_rows": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "chunk_seconds": 60,
    "candidate_gate_used": False,
    "outer_held_accessed": False,
    "decision_time_semantics": "window_end_available_time_no_backfill",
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
    with path.open("rb") as handle:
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


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _code_paths() -> dict[str, Path]:
    pipeline = SCRIPT_DIR / "optimized_pipeline"
    return {
        "runner_v3_inner_ablation": Path(__file__).resolve(),
        "runner_v1_source_binding": SCRIPT_DIR / "run_tusz_convnext1d_end_to_end_single_fold.py",
        "runner_v2_metric_helpers": SCRIPT_DIR / "run_tusz_convnext1d_end_to_end_single_fold_v2.py",
        "model": pipeline / "convnext1d_end_to_end.py",
        "confirmation_backbone_packed_loader": pipeline / "convnext1d_confirmation.py",
        "single_fold_core_v2": pipeline / "convnext1d_end_to_end_single_fold_v2.py",
        "single_fold_core_v3": pipeline / "convnext1d_end_to_end_single_fold_v3.py",
        "signal_source_v3": pipeline / "convnext1d_end_to_end_signal_source_v3.py",
        "run_support_v3": pipeline / "convnext1d_end_to_end_run_support_v3.py",
        "evidence_v3": pipeline / "convnext1d_end_to_end_evidence_v3.py",
        "metrics": pipeline / "metrics.py",
        "postprocessing": pipeline / "postprocessing.py",
        "official_edf_reader": SCRIPT_DIR / "prepare_tusz_convnext1d_nested_store.py",
    }


def _source_paths() -> dict[str, Path]:
    result = {
        name: path for name, (path, _digest) in v2_runner._fixed_source_paths().items()
    }
    timeline = v1_runner.DEFAULT_TIMELINE_STORE
    for name in (
        "labels.i8",
        "outer_fold.i8",
        "patient_code.u16",
        "record_code.u16",
        "starts.f64",
        "records.jsonl",
    ):
        result[f"timeline_{name}"] = timeline / name
    result["trusted_fallback_build_evidence"] = (
        DEFAULT_FALLBACK_MANIFEST.parent / "build_evidence.json"
    )
    result["v2_result_manifest_posthoc"] = DEFAULT_V2_RESULT / "manifest.json"
    return result


def _hash_declared(paths: Mapping[str, str | Path]) -> dict[str, str]:
    return {name: _sha256(Path(path)) for name, path in sorted(paths.items())}


def _runtime() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "device": "cpu",
    }


def _base_alarm() -> AlarmConfig:
    return AlarmConfig(
        seizure_threshold=0.5,
        artifact_suppression=0.0,
        seizure_override_threshold=0.9,
        vote_window=1,
        votes_required=1,
        min_alarm_seconds=1.0,
        merge_gap_seconds=0.0,
        refractory_seconds=30.0,
    )


def _select_threshold(
    store: object,
    rows: np.ndarray,
    probabilities: np.ndarray,
    true_events: list[object],
    provenance: str,
) -> tuple[object, AlarmConfig, list[dict[str, float]], dict[str, object]]:
    frozen, alarm, grid = freeze_threshold_from_inner_oof(
        store,
        rows,
        probabilities,
        true_events=true_events,
        thresholds=v2_runner._threshold_grid(probabilities),
        outer_fold=OUTER_FOLD,
        provenance_sha256=provenance,
        minimum_event_sensitivity=0.80,
        base_alarm_config=_base_alarm(),
        early_detection_tolerance_seconds=30.0,
        allow_diagnostic_fallback=True,
    )
    metrics = evaluate_timeline_partition(
        store,
        rows,
        probabilities,
        true_events=true_events,
        alarm_config=alarm,
        early_detection_tolerance_seconds=30.0,
    )
    return frozen, alarm, grid, metrics


def _load_v2_inner1_posthoc(
    store: object,
    expected_rows: np.ndarray,
    true_events: list[object],
) -> dict[str, object]:
    manifest_path = DEFAULT_V2_RESULT / "manifest.json"
    if _sha256(manifest_path) != V2_RESULT_MANIFEST_SHA256:
        raise ValueError("published v2 result manifest fingerprint mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result_path = DEFAULT_V2_RESULT / "result.json"
    if _sha256(result_path) != str(manifest["result_sha256"]):
        raise ValueError("published v2 result fingerprint mismatch")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    descriptor = next(
        row for row in result["inner_oof"]["stages"] if int(row["inner_fold"]) == INNER_FOLD
    )
    stage = DEFAULT_V2_RESULT / "inner_oof" / f"inner{INNER_FOLD}"
    row_path = stage / "row_indices.i64.npy"
    score_path = stage / "probabilities.f32.npy"
    if (
        _sha256(row_path) != str(descriptor["row_indices_sha256"])
        or _sha256(score_path) != str(descriptor["probabilities_sha256"])
    ):
        raise ValueError("published v2 inner1 artifact fingerprint mismatch")
    rows = np.load(row_path, allow_pickle=False)
    scores = np.load(score_path, allow_pickle=False)
    if not np.array_equal(rows, expected_rows) or scores.shape != rows.shape:
        raise ValueError("published v2 inner1 axis differs from v3 ablation")
    provenance = hashlib.sha256(
        _canonical(
            {
                "v2_manifest_sha256": V2_RESULT_MANIFEST_SHA256,
                "row_sha256": descriptor["row_indices_sha256"],
                "score_sha256": descriptor["probabilities_sha256"],
            }
        )
    ).hexdigest()
    frozen, alarm, grid, metrics = _select_threshold(
        store, rows, scores, true_events, provenance
    )
    return {
        "role": "posthoc_same_inner_axis_reference_only",
        "manifest_sha256": V2_RESULT_MANIFEST_SHA256,
        "threshold": asdict(frozen),
        "alarm_config": asdict(alarm),
        "metrics": metrics,
        "threshold_grid": grid,
    }


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite inner ablation: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    code_paths = _code_paths()
    source_paths = _source_paths()
    frozen_provenance = freeze_run_provenance_v3(
        code_paths=code_paths,
        source_paths=source_paths,
        trusted_cache_manifest_path=DEFAULT_FALLBACK_MANIFEST,
        expected_cache_manifest_sha256=FALLBACK_MANIFEST_SHA256,
    )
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
        store = load_train_timeline_store(
            v1_runner.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=v1_runner.TIMELINE_SCHEMA_SHA256,
        )
        fold = v1_runner._load_json(
            v1_runner.DEFAULT_FOLD_MANIFEST,
            v1_runner.FROZEN_SOURCE_SHA256["fold_manifest"],
            "frozen patient fold manifest",
        )
        inner_assignment, outer_training, outer_held = v1_runner._validate_outer_manifest(
            fold, store
        )
        patient_codes = v1_runner._patient_code_map(store)
        all_codes = set(patient_codes.values())
        _audit_rows, _edf_root, true_events = v1_runner._load_bound_train_sources(
            store,
            v1_runner.DEFAULT_TRAIN_AUDIT,
            v1_runner.DEFAULT_TRAIN_DURATIONS,
            v1_runner.DEFAULT_TRAIN_EVENTS,
        )
        inner_held_patients = {
            patient for patient, fold_id in inner_assignment.items() if fold_id == INNER_FOLD
        }
        inner_train_patients = outer_training - inner_held_patients
        if inner_held_patients & outer_held or inner_train_patients & outer_held:
            raise RuntimeError("outer-held patient entered the inner ablation")
        train_codes = {patient_codes[patient] for patient in inner_train_patients}
        held_codes = {patient_codes[patient] for patient in inner_held_patients}
        plan = build_training_sample_plan(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=train_codes,
            held_patient_codes=all_codes - train_codes,
            config=TimelineSamplingConfig(
                seed=SEED,
                max_positive_per_record=8,
                max_negative_per_record=16,
                background_negative_per_record=1,
                negative_to_positive_ratio=2.0,
                short_event_weight=2.0,
                medium_event_weight=1.5,
            ),
        )
        source, source_evidence = load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=v1_runner.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=v1_runner.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        model_config = EndToEndConvNeXtConfig(chunk_seconds=RUN_CONTRACT["chunk_seconds"])
        torch.manual_seed(SEED)
        model = CausalConvNeXt1DEndToEnd(model_config)
        _progress(
            "inner_ablation_training_started",
            sampled_rows=int(plan.row_indices.size),
            epochs=RUN_CONTRACT["epochs"],
            batch_size=RUN_CONTRACT["batch_size"],
        )
        training = train_model_from_sample_plan_buffered_v3(
            model,
            store,
            plan,
            source,
            seed=SEED,
            epochs=RUN_CONTRACT["epochs"],
            batch_size=RUN_CONTRACT["batch_size"],
            shuffle_buffer_rows=RUN_CONTRACT["shuffle_buffer_rows"],
            learning_rate=RUN_CONTRACT["learning_rate"],
            weight_decay=RUN_CONTRACT["weight_decay"],
        )
        _progress("inner_ablation_scoring_started", held_patients=len(held_codes))
        scored = score_records_dense_streaming(
            model,
            store,
            held_codes,
            source,
            chunk_seconds=RUN_CONTRACT["chunk_seconds"],
        )
        provenance = hashlib.sha256(
            _canonical(
                {
                    "training": training,
                    "row_sha256": hashlib.sha256(
                        np.asarray(scored.row_indices, dtype="<i8").tobytes(order="C")
                    ).hexdigest(),
                }
            )
        ).hexdigest()
        frozen, alarm, grid, metrics = _select_threshold(
            store,
            scored.row_indices,
            scored.probabilities,
            true_events,
            provenance,
        )
        v2_reference = _load_v2_inner1_posthoc(
            store, scored.row_indices, true_events
        )
        new_selected = frozen.selected_metrics
        old_selected = v2_reference["threshold"]["selected_metrics"]
        decision = (
            "continue_to_complete_outer2_v3"
            if float(new_selected["event_sensitivity"])
            >= max(0.80, float(old_selected["event_sensitivity"]))
            else "controlled_stop_before_complete_outer2"
        )
        resource = monitor.finish()
        if resource["passed"] is not True:
            decision = "controlled_stop_before_complete_outer2"
        source_snapshot = source.snapshot()
        model_path = staging / "model_state.pt"
        torch.save(model.state_dict(), model_path)
        _write_npy(staging / "row_indices.i64.npy", np.asarray(scored.row_indices, dtype="<i8"))
        _write_npy(
            staging / "probabilities.f32.npy",
            np.asarray(scored.probabilities, dtype="<f4"),
        )
        code_at_end = _hash_declared(frozen_provenance.code_paths)
        source_at_end = _hash_declared(frozen_provenance.source_paths)
        if (
            code_at_end != dict(frozen_provenance.code_sha256_at_start)
            or source_at_end != dict(frozen_provenance.source_sha256_at_start)
            or _sha256(DEFAULT_FALLBACK_MANIFEST)
            != frozen_provenance.trusted_cache_manifest_sha256
        ):
            raise RuntimeError("inner ablation source/code drift detected")
        result = {
            "schema_version": "convnext1d_inner_training_ablation_result_v3",
            "scope": RUN_CONTRACT["scope"],
            "promotable": False,
            "decision": decision,
            "outer_held_accessed": False,
            "candidate_gate_used": False,
            "xgboost_scores_accessed": False,
            "tcn_accessed": False,
            "model_config": asdict(model_config),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "run_contract": RUN_CONTRACT,
            "training": training,
            "threshold": asdict(frozen),
            "alarm_config": asdict(alarm),
            "metrics": metrics,
            "threshold_grid": grid,
            "v2_same_inner_reference": v2_reference,
            "comparison": {
                "selected_event_sensitivity_delta": float(new_selected["event_sensitivity"])
                - float(old_selected["event_sensitivity"]),
                "selected_false_alarms_per_hour_delta": float(new_selected["false_alarms_per_hour"])
                - float(old_selected["false_alarms_per_hour"]),
                "selected_duty_cycle_delta": float(new_selected["duty_cycle"])
                - float(old_selected["duty_cycle"]),
            },
            "source": source_evidence,
            "source_snapshot": source_snapshot,
            "resource": resource,
            "runtime": _runtime(),
            "provenance": {
                "code_sha256_at_start": dict(frozen_provenance.code_sha256_at_start),
                "source_sha256_at_start": dict(frozen_provenance.source_sha256_at_start),
                "trusted_cache_manifest_sha256": frozen_provenance.trusted_cache_manifest_sha256,
                "code_sha256_at_end": code_at_end,
                "source_sha256_at_end": source_at_end,
                "drift_detected": False,
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_inner_training_ablation_artifact_v3",
            "scope": result["scope"],
            "promotable": False,
            "decision": decision,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "resource": resource,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "inner_ablation_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=decision,
            event_sensitivity=float(new_selected["event_sensitivity"]),
        )
        return result
    except BaseException as error:
        if resource is None and monitor._thread.is_alive():
            resource = monitor.finish()
        try:
            failure = build_failure_evidence_v3(
                frozen_provenance,
                error,
                code_paths=code_paths,
                source_paths=source_paths,
                resource=resource,
                elapsed_seconds=time.perf_counter() - started,
            )
            _write_json(staging / "failure.json", failure)
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            _progress("inner_ablation_failed", evidence=str(failed), error_type=type(error).__name__)
        except BaseException:
            pass
        raise
    finally:
        if source is not None:
            source.close()
        if store is not None:
            store.close()
        gc.collect()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
