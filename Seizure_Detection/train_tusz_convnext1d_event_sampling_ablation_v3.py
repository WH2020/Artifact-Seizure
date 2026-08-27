"""Evaluate event-balanced ConvNeXt1D sampling on train-only inner1."""

from __future__ import annotations

from dataclasses import asdict
import gc
import hashlib
import os
from pathlib import Path
import time
import uuid

import numpy as np
import torch

import train_tusz_convnext1d_inner_ablation_v3 as base
from optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    load_train_timeline_store,
)
from optimized_pipeline.convnext1d_end_to_end_evidence_v3 import (
    build_failure_evidence_v3,
    freeze_run_provenance_v3,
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


DEFAULT_OUTPUT = (
    base.REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "inner1_event_sampling_ablation_v3_seed43"
)
RUN_CONTRACT = {
    "scope": "train_only_outer2_inner1_event_sampling_ablation_v3",
    "outer_fold": base.OUTER_FOLD,
    "inner_fold": base.INNER_FOLD,
    "epochs": 1,
    "batch_size": 4,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "chunk_seconds": 60,
    "positive_samples_per_run": 3,
    "max_negative_per_record": 24,
    "background_negative_per_record": 1,
    "negative_to_positive_ratio": 2.0,
    "candidate_gate_used": False,
    "outer_held_accessed": False,
    "decision_time_semantics": "window_end_available_time_no_backfill",
    "continuation_gate": (
        "duty_le_0p10_max_sensitivity_ge_v2_and_fa_h_le_1p10_times_v2"
    ),
}


def _code_paths() -> dict[str, Path]:
    paths = base._code_paths()
    paths["runner_v3_inner_ablation_helpers"] = paths.pop(
        "runner_v3_inner_ablation"
    )
    paths["runner_v3_event_sampling_ablation"] = Path(__file__).resolve()
    paths["event_sampling_v3"] = (
        base.SCRIPT_DIR
        / "optimized_pipeline"
        / "convnext1d_end_to_end_sampling_v3.py"
    )
    return paths


def _pareto_summary(grid: list[dict[str, float]]) -> dict[str, float]:
    feasible = [row for row in grid if float(row["duty_cycle"]) <= 0.10]
    if not feasible:
        raise RuntimeError("threshold grid has no duty-feasible setting")
    maximum = max(float(row["event_sensitivity"]) for row in feasible)
    selected = min(
        (row for row in feasible if float(row["event_sensitivity"]) == maximum),
        key=lambda row: (
            float(row["false_alarms_per_hour"]),
            float(row["duty_cycle"]),
            -float(row["threshold"]),
        ),
    )
    return {name: float(value) for name, value in selected.items()}


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite event-sampling ablation: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    code_paths = _code_paths()
    source_paths = base._source_paths()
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
            raise RuntimeError("outer-held patient entered event-sampling ablation")
        train_codes = {patient_codes[patient] for patient in inner_train_patients}
        held_codes = {patient_codes[patient] for patient in inner_held_patients}
        sampling = EventBalancedSamplingConfigV3(
            seed=base.SEED,
            positive_samples_per_run=RUN_CONTRACT["positive_samples_per_run"],
            max_negative_per_record=RUN_CONTRACT["max_negative_per_record"],
            background_negative_per_record=RUN_CONTRACT[
                "background_negative_per_record"
            ],
            negative_to_positive_ratio=RUN_CONTRACT["negative_to_positive_ratio"],
            short_event_weight=2.0,
            medium_event_weight=1.5,
        )
        plan = build_event_balanced_sample_plan_v3(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=train_codes,
            held_patient_codes=all_codes - train_codes,
            config=sampling,
        )
        source, source_evidence = load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=base.v1_runner.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=base.v1_runner.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=base.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=base.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        model_config = EndToEndConvNeXtConfig(chunk_seconds=RUN_CONTRACT["chunk_seconds"])
        torch.manual_seed(base.SEED)
        model = CausalConvNeXt1DEndToEnd(model_config)
        base._progress(
            "event_sampling_training_started",
            sampled_rows=int(plan.row_indices.size),
            positive_rows=int(np.sum(np.asarray(store.labels[plan.row_indices]) == 1)),
            negative_rows=int(np.sum(np.asarray(store.labels[plan.row_indices]) == 0)),
        )
        training = train_model_from_sample_plan(
            model,
            store,
            plan,
            source,
            seed=base.SEED,
            epochs=RUN_CONTRACT["epochs"],
            batch_size=RUN_CONTRACT["batch_size"],
            learning_rate=RUN_CONTRACT["learning_rate"],
            weight_decay=RUN_CONTRACT["weight_decay"],
        )
        base._progress("event_sampling_scoring_started", held_patients=len(held_codes))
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
                    "sampling": asdict(sampling),
                    "row_sha256": hashlib.sha256(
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
        new_pareto = _pareto_summary(grid)
        old_pareto = _pareto_summary(v2_reference["threshold_grid"])
        resource = monitor.finish()
        gate = {
            "resource_passed": resource["passed"] is True,
            "max_sensitivity_noninferior": (
                new_pareto["event_sensitivity"]
                >= old_pareto["event_sensitivity"]
            ),
            "fa_h_within_10_percent": (
                new_pareto["false_alarms_per_hour"]
                <= 1.10 * old_pareto["false_alarms_per_hour"]
            ),
            "duty_feasible": new_pareto["duty_cycle"] <= 0.10,
        }
        decision = (
            "continue_to_complete_outer2_v3"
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
        code_at_end = base._hash_declared(frozen_provenance.code_paths)
        source_at_end = base._hash_declared(frozen_provenance.source_paths)
        if (
            code_at_end != dict(frozen_provenance.code_sha256_at_start)
            or source_at_end != dict(frozen_provenance.source_sha256_at_start)
            or base._sha256(base.DEFAULT_FALLBACK_MANIFEST)
            != frozen_provenance.trusted_cache_manifest_sha256
        ):
            raise RuntimeError("event-sampling ablation source/code drift detected")
        result = {
            "schema_version": "convnext1d_event_sampling_ablation_result_v3",
            "scope": RUN_CONTRACT["scope"],
            "promotable": False,
            "decision": decision,
            "continuation_gate": gate,
            "outer_held_accessed": False,
            "candidate_gate_used": False,
            "xgboost_scores_accessed": False,
            "tcn_accessed": False,
            "run_contract": RUN_CONTRACT,
            "sampling_config": asdict(sampling),
            "sampling_provenance": list(plan.provenance),
            "model_config": asdict(model_config),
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
            "schema_version": "convnext1d_event_sampling_ablation_artifact_v3",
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
            "event_sampling_ablation_published",
            output=str(output),
            manifest_sha256=base._sha256(output / "manifest.json"),
            decision=decision,
            max_sensitivity=new_pareto["event_sensitivity"],
            false_alarms_per_hour=new_pareto["false_alarms_per_hour"],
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
                "event_sampling_ablation_failed",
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


def main() -> None:
    run()


if __name__ == "__main__":
    main()
