"""Warm-start ConvNeXt1D on cached train-only hard negatives."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
import torch

import train_tusz_convnext1d_event_sampling_ablation_v3 as event_base
import train_tusz_convnext1d_hard_negative_ablation_v3 as hard_base
import train_tusz_convnext1d_inner_ablation_v3 as base
from optimized_pipeline.convnext1d_end_to_end import load_train_timeline_store
from optimized_pipeline.convnext1d_end_to_end_evidence_v3 import (
    build_failure_evidence_v3,
    freeze_run_provenance_v3,
)
from optimized_pipeline.convnext1d_end_to_end_hard_negative_finetune_v3 import (
    TeacherAlignedFineTuneConfigV3,
    build_teacher_aligned_finetune_plan_v3,
)
from optimized_pipeline.convnext1d_end_to_end_run_support_v3 import (
    load_streaming_hybrid_source_v3,
)
from optimized_pipeline.convnext1d_end_to_end_sampling_v3 import (
    EventBalancedSamplingConfigV3,
    build_event_balanced_sample_plan_v3,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    train_model_from_sample_plan,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    score_records_dense_streaming,
)


MINING_MANIFEST_SHA256 = (
    "7b7bfc7a761f952d47c4c21deb8baa9d27d4d83f11c66f49bbdb954c80b3f508"
)
DEFAULT_MINING_ARTIFACT = (
    base.REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "inner1_hard_negative_ablation_v3_seed43"
)
DEFAULT_OUTPUT = (
    base.REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "inner1_hard_negative_finetune_ablation_v3_seed43"
)
RUN_CONTRACT = {
    "scope": "train_only_outer2_inner1_teacher_aligned_hard_negative_finetune_v3",
    "outer_fold": base.OUTER_FOLD,
    "inner_fold": base.INNER_FOLD,
    "warm_start_teacher_manifest_sha256": hard_base.TEACHER_MANIFEST_SHA256,
    "mining_manifest_sha256": MINING_MANIFEST_SHA256,
    "epochs": 1,
    "batch_size": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "chunk_seconds": 60,
    "negative_budget_fraction": 0.40,
    "hard_fraction_within_budget": 0.50,
    "max_hard_negative_per_record": 4,
    "min_hard_negative_spacing_seconds": 10,
    "pre_event_guard_seconds": 30,
    "post_event_guard_seconds": 60,
    "candidate_gate_used": False,
    "outer_held_rows_accessed": False,
    "decision_time_semantics": "window_end_available_time_no_backfill",
    "continuation_gate": (
        "frozen_threshold_sensitivity_ge_v2_and_fa_h_le_1p10_times_v2_and_duty_le_0p10"
    ),
}


def _code_paths() -> dict[str, Path]:
    paths = hard_base._code_paths()
    paths["runner_v3_hard_negative_helpers"] = paths.pop(
        "runner_v3_hard_negative_ablation"
    )
    paths["runner_v3_hard_negative_finetune"] = Path(__file__).resolve()
    paths["hard_negative_finetune_v3"] = (
        base.SCRIPT_DIR
        / "optimized_pipeline"
        / "convnext1d_end_to_end_hard_negative_finetune_v3.py"
    )
    return paths


def _source_paths() -> dict[str, Path]:
    paths = hard_base._source_paths()
    paths["mining_manifest"] = DEFAULT_MINING_ARTIFACT / "manifest.json"
    paths["mining_result"] = DEFAULT_MINING_ARTIFACT / "result.json"
    paths["mining_train_rows"] = (
        DEFAULT_MINING_ARTIFACT / "teacher_train_row_indices.i64.npy"
    )
    paths["mining_train_probabilities"] = (
        DEFAULT_MINING_ARTIFACT / "teacher_train_probabilities.f32.npy"
    )
    return paths


def _array_data_sha256(value: np.ndarray, dtype: str) -> str:
    array = np.asarray(value)
    digest = hashlib.sha256()
    block_rows = 1_000_000
    for start in range(0, array.size, block_rows):
        digest.update(
            np.asarray(array[start : start + block_rows], dtype=np.dtype(dtype)).tobytes(
                order="C"
            )
        )
    return digest.hexdigest()


def _load_authenticated_mining_cache() -> tuple[
    np.ndarray, np.ndarray, dict[str, object]
]:
    manifest_path = DEFAULT_MINING_ARTIFACT / "manifest.json"
    if base._sha256(manifest_path) != MINING_MANIFEST_SHA256:
        raise ValueError("fine-tune mining manifest fingerprint mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version")
        != "convnext1d_hard_negative_ablation_artifact_v3"
        or manifest.get("scope")
        != "train_only_outer2_inner1_model_native_hard_negative_ablation_v3"
        or manifest.get("promotable") is not False
    ):
        raise ValueError("fine-tune mining artifact contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, dict):
        raise ValueError("fine-tune mining artifact hashes are missing")
    names = (
        "result.json",
        "teacher_train_row_indices.i64.npy",
        "teacher_train_probabilities.f32.npy",
    )
    for name in names:
        expected = hard_base._full_sha256(
            artifacts.get(name), f"fine-tune mining {name} hash"
        )
        if base._sha256(DEFAULT_MINING_ARTIFACT / name) != expected:
            raise ValueError("fine-tune mining artifact content mismatch")
    result_path = DEFAULT_MINING_ARTIFACT / "result.json"
    if artifacts["result.json"] != manifest.get("result_sha256"):
        raise ValueError("fine-tune mining result hash mismatch")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    scoring = result.get("teacher_train_scoring")
    if (
        result.get("schema_version") != "convnext1d_hard_negative_ablation_result_v3"
        or result.get("scope") != manifest["scope"]
        or result.get("promotable") is not False
        or result.get("outer_held_accessed") is not False
        or result.get("candidate_gate_used") is not False
        or result.get("xgboost_scores_accessed_before_threshold_freeze") is not False
        or result.get("tcn_accessed") is not False
        or not isinstance(scoring, dict)
        or scoring.get("partition") != "inner_train_complete_timeline"
        or int(scoring.get("future_dependency_samples", -1)) != 0
    ):
        raise ValueError("fine-tune mining result is not isolated train-only evidence")
    row_path = DEFAULT_MINING_ARTIFACT / "teacher_train_row_indices.i64.npy"
    probability_path = (
        DEFAULT_MINING_ARTIFACT / "teacher_train_probabilities.f32.npy"
    )
    rows = np.load(row_path, allow_pickle=False, mmap_mode="r")
    probabilities = np.load(probability_path, allow_pickle=False, mmap_mode="r")
    if (
        rows.ndim != 1
        or probabilities.shape != rows.shape
        or rows.dtype != np.dtype("<i8")
        or probabilities.dtype != np.dtype("<f4")
        or rows.size != int(scoring.get("row_count", -1))
        or np.any(np.diff(rows) <= 0)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise ValueError("fine-tune mining arrays are invalid")
    row_data_sha = _array_data_sha256(rows, "<i8")
    probability_data_sha = _array_data_sha256(probabilities, "<f4")
    if (
        row_data_sha != scoring.get("row_sha256")
        or probability_data_sha != scoring.get("probability_sha256")
    ):
        raise ValueError("fine-tune mining array payload hash mismatch")
    return rows, probabilities, {
        "manifest_sha256": MINING_MANIFEST_SHA256,
        "row_count": int(rows.size),
        "row_sha256": row_data_sha,
        "probability_sha256": probability_data_sha,
        "source_sha256": scoring["source_sha256"],
        "future_dependency_samples": 0,
        "partition": scoring["partition"],
        "candidate_gate_used": False,
        "xgboost_scores_used": False,
    }


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite hard-negative fine-tune: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    code_paths = _code_paths()
    source_paths = _source_paths()
    frozen_provenance = freeze_run_provenance_v3(
        code_paths=code_paths,
        source_paths=source_paths,
        trusted_cache_manifest_path=base.DEFAULT_FALLBACK_MANIFEST,
        expected_cache_manifest_sha256=base.FALLBACK_MANIFEST_SHA256,
    )
    monitor = base.v1_runner._PeakRSSMonitor()
    monitor.__enter__()
    store = None
    source = None
    resource = None
    try:
        torch.manual_seed(base.SEED)
        np.random.seed(base.SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        store = load_train_timeline_store(
            base.v1_runner.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=base.v1_runner.TIMELINE_SCHEMA_SHA256,
        )
        fold = base.v1_runner._load_json(
            base.v1_runner.DEFAULT_FOLD_MANIFEST,
            base.v1_runner.FROZEN_SOURCE_SHA256["fold_manifest"],
            "frozen patient fold manifest",
        )
        inner_assignment, outer_training, outer_held = base.v1_runner._validate_outer_manifest(
            fold, store
        )
        patient_codes = base.v1_runner._patient_code_map(store)
        all_codes = set(patient_codes.values())
        _audit_rows, _edf_root, true_events = base.v1_runner._load_bound_train_sources(
            store,
            base.v1_runner.DEFAULT_TRAIN_AUDIT,
            base.v1_runner.DEFAULT_TRAIN_DURATIONS,
            base.v1_runner.DEFAULT_TRAIN_EVENTS,
        )
        inner_held_patients = {
            patient
            for patient, fold_id in inner_assignment.items()
            if fold_id == base.INNER_FOLD
        }
        inner_train_patients = outer_training - inner_held_patients
        if inner_held_patients & outer_held or inner_train_patients & outer_held:
            raise RuntimeError("outer-held patient entered hard-negative fine-tune")
        train_codes = {patient_codes[patient] for patient in inner_train_patients}
        held_codes = {patient_codes[patient] for patient in inner_held_patients}

        base_sampling = EventBalancedSamplingConfigV3(
            seed=base.SEED,
            positive_samples_per_run=event_base.RUN_CONTRACT[
                "positive_samples_per_run"
            ],
            max_negative_per_record=event_base.RUN_CONTRACT[
                "max_negative_per_record"
            ],
            background_negative_per_record=event_base.RUN_CONTRACT[
                "background_negative_per_record"
            ],
            negative_to_positive_ratio=event_base.RUN_CONTRACT[
                "negative_to_positive_ratio"
            ],
            short_event_weight=2.0,
            medium_event_weight=1.5,
        )
        base_plan = build_event_balanced_sample_plan_v3(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=train_codes,
            held_patient_codes=all_codes - train_codes,
            config=base_sampling,
        )
        cached_rows, cached_probabilities, cache_evidence = (
            _load_authenticated_mining_cache()
        )
        fine_config = TeacherAlignedFineTuneConfigV3(
            seed=base.SEED,
            negative_budget_fraction=RUN_CONTRACT["negative_budget_fraction"],
            hard_fraction_within_budget=RUN_CONTRACT[
                "hard_fraction_within_budget"
            ],
            max_hard_negative_per_record=RUN_CONTRACT[
                "max_hard_negative_per_record"
            ],
            min_hard_negative_spacing_seconds=RUN_CONTRACT[
                "min_hard_negative_spacing_seconds"
            ],
            pre_event_guard_seconds=RUN_CONTRACT["pre_event_guard_seconds"],
            post_event_guard_seconds=RUN_CONTRACT["post_event_guard_seconds"],
        )
        fine_plan = build_teacher_aligned_finetune_plan_v3(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            base_plan=base_plan,
            teacher_row_indices=cached_rows,
            teacher_probabilities=cached_probabilities,
            train_patient_codes=train_codes,
            held_patient_codes=all_codes - train_codes,
            config=fine_config,
        )
        del cached_rows
        del cached_probabilities
        gc.collect()
        source, source_evidence = load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=base.v1_runner.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=base.v1_runner.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=base.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=base.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        model, teacher_evidence, teacher_posthoc = hard_base._load_authenticated_teacher()
        warm_start_sha = hard_base._state_sha256(model)
        if warm_start_sha != teacher_evidence["model_state_sha256"]:
            raise RuntimeError("fine-tune warm-start teacher hash changed before training")
        base._progress(
            "hard_negative_finetune_started",
            sampled_rows=int(fine_plan.plan.row_indices.size),
            positive_rows=int(
                np.sum(np.asarray(store.labels[fine_plan.plan.row_indices]) == 1)
            ),
            negative_rows=int(
                np.sum(np.asarray(store.labels[fine_plan.plan.row_indices]) == 0)
            ),
            hard_negative_rows=int(fine_plan.hard_negative_rows.size),
        )
        training = train_model_from_sample_plan(
            model,
            store,
            fine_plan.plan,
            source,
            seed=base.SEED,
            epochs=RUN_CONTRACT["epochs"],
            batch_size=RUN_CONTRACT["batch_size"],
            learning_rate=RUN_CONTRACT["learning_rate"],
            weight_decay=RUN_CONTRACT["weight_decay"],
        )
        if training["initial_model_sha256"] != warm_start_sha:
            raise RuntimeError("fine-tune training did not start from the authenticated teacher")
        base._progress("hard_negative_finetune_scoring_started", held_patients=len(held_codes))
        scored = score_records_dense_streaming(
            model,
            store,
            held_codes,
            source,
            chunk_seconds=RUN_CONTRACT["chunk_seconds"],
        )
        provenance = hashlib.sha256(
            base._canonical(
                {
                    "training": training,
                    "fine_tune": fine_plan.audit,
                    "cache": cache_evidence,
                    "held_row_sha256": hashlib.sha256(
                        np.asarray(scored.row_indices, dtype="<i8").tobytes(order="C")
                    ).hexdigest(),
                }
            )
        ).hexdigest()
        frozen, alarm, grid, metrics = base._select_threshold(
            store,
            scored.row_indices,
            scored.probabilities,
            true_events,
            provenance,
        )
        v2_reference = base._load_v2_inner1_posthoc(
            store, scored.row_indices, true_events
        )
        new_pareto = event_base._pareto_summary(grid)
        old_pareto = event_base._pareto_summary(v2_reference["threshold_grid"])
        new_selected = dict(frozen.selected_metrics)
        old_selected = dict(v2_reference["threshold"]["selected_metrics"])
        resource = monitor.finish()
        gate = {
            "resource_passed": resource["passed"] is True,
            "frozen_sensitivity_noninferior": (
                float(new_selected["event_sensitivity"])
                >= float(old_selected["event_sensitivity"])
            ),
            "frozen_fa_h_within_10_percent": (
                float(new_selected["false_alarms_per_hour"])
                <= 1.10 * float(old_selected["false_alarms_per_hour"])
            ),
            "frozen_duty_feasible": float(new_selected["duty_cycle"]) <= 0.10,
        }
        decision = (
            "eligible_for_complete_outer2_review"
            if all(gate.values())
            else "controlled_stop_before_complete_outer2"
        )
        source_snapshot = source.snapshot()
        torch.save(model.state_dict(), staging / "model_state.pt")
        base._write_npy(
            staging / "row_indices.i64.npy", np.asarray(scored.row_indices, dtype="<i8")
        )
        base._write_npy(
            staging / "probabilities.f32.npy",
            np.asarray(scored.probabilities, dtype="<f4"),
        )
        base._write_npy(
            staging / "hard_negative_rows.i64.npy",
            np.asarray(fine_plan.hard_negative_rows, dtype="<i8"),
        )
        base._write_npy(
            staging / "background_negative_rows.i64.npy",
            np.asarray(fine_plan.background_negative_rows, dtype="<i8"),
        )
        code_at_end = base._hash_declared(frozen_provenance.code_paths)
        source_at_end = base._hash_declared(frozen_provenance.source_paths)
        if (
            code_at_end != dict(frozen_provenance.code_sha256_at_start)
            or source_at_end != dict(frozen_provenance.source_sha256_at_start)
            or base._sha256(base.DEFAULT_FALLBACK_MANIFEST)
            != frozen_provenance.trusted_cache_manifest_sha256
        ):
            raise RuntimeError("hard-negative fine-tune source/code drift detected")
        result = {
            "schema_version": "convnext1d_hard_negative_finetune_result_v3",
            "scope": RUN_CONTRACT["scope"],
            "promotable": False,
            "decision": decision,
            "continuation_gate": gate,
            "outer_held_accessed": False,
            "outer_held_access_semantics": "rows_waveforms_predictions_thresholds_metrics_not_used",
            "outer_partition_metadata_authenticated": True,
            "candidate_gate_used": False,
            "xgboost_scores_accessed_before_threshold_freeze": False,
            "tcn_accessed": False,
            "run_contract": RUN_CONTRACT,
            "base_sampling_config": asdict(base_sampling),
            "fine_tune_config": asdict(fine_config),
            "fine_tune_audit": fine_plan.audit,
            "mining_cache": cache_evidence,
            "warm_start_teacher": teacher_evidence,
            "teacher_inner_held_reference_posthoc": teacher_posthoc,
            "model_config": asdict(model.config),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "training": training,
            "threshold": asdict(frozen),
            "alarm_config": asdict(alarm),
            "metrics": metrics,
            "threshold_grid": grid,
            "pareto_at_duty_le_0p10": new_pareto,
            "v2_same_inner_reference": v2_reference,
            "v2_pareto_at_duty_le_0p10": old_pareto,
            "source": source_evidence,
            "source_snapshot": source_snapshot,
            "resource": resource,
            "runtime": base._runtime(),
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
        base._write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): base._sha256(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_hard_negative_finetune_artifact_v3",
            "scope": result["scope"],
            "promotable": False,
            "decision": decision,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "resource": resource,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        base._write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        base._progress(
            "hard_negative_finetune_published",
            output=str(output),
            manifest_sha256=base._sha256(output / "manifest.json"),
            decision=decision,
            frozen_sensitivity=new_selected["event_sensitivity"],
            frozen_false_alarms_per_hour=new_selected["false_alarms_per_hour"],
            frozen_duty_cycle=new_selected["duty_cycle"],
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
            base._write_json(staging / "failure.json", failure)
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            base._progress(
                "hard_negative_finetune_failed",
                evidence=str(failed),
                error_type=type(error).__name__,
            )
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
