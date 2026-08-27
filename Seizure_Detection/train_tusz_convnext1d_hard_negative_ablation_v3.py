"""Evaluate model-native hard-negative sampling on train-only inner1.

The published event-balanced ConvNeXt is used only as a frozen teacher on the
inner-training timeline.  Its inner-held predictions and thresholds never
select training rows.  This diagnostic is non-promotable and stops before
outer-held waveform access unless its predefined inner quality gate passes.
"""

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
from typing import Mapping

import numpy as np
import torch

import train_tusz_convnext1d_event_sampling_ablation_v3 as event_base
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
from optimized_pipeline.convnext1d_end_to_end_hard_negative_v3 import (
    ModelNativeHardNegativeConfigV3,
    build_model_native_hard_negative_plan_v3,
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


TEACHER_MANIFEST_SHA256 = (
    "5cceb87078c5a95ae29f5297d226553d14b862f6e65302b3e1e5e17998b0596f"
)
DEFAULT_TEACHER_ARTIFACT = (
    base.REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "inner1_event_sampling_ablation_v3_seed43"
)
DEFAULT_OUTPUT = (
    base.REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "inner1_hard_negative_ablation_v3_seed43"
)
RUN_CONTRACT = {
    "scope": "train_only_outer2_inner1_model_native_hard_negative_ablation_v3",
    "outer_fold": base.OUTER_FOLD,
    "inner_fold": base.INNER_FOLD,
    "teacher_scope": "same_inner_train_event_balanced_convnext_weights_only",
    "teacher_manifest_sha256": TEACHER_MANIFEST_SHA256,
    "epochs": 1,
    "batch_size": 4,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "chunk_seconds": 60,
    "hard_negative_fraction": 0.60,
    "max_hard_negative_per_record": 8,
    "min_hard_negative_spacing_seconds": 10,
    "pre_event_guard_seconds": 30,
    "post_event_guard_seconds": 60,
    "candidate_gate_used": False,
    "outer_held_rows_accessed": False,
    "decision_time_semantics": "window_end_available_time_no_backfill",
    "continuation_gate": (
        "duty_le_0p10_max_sensitivity_ge_v2_and_fa_h_le_1p10_times_v2"
    ),
}


def _state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _code_paths() -> dict[str, Path]:
    paths = base._code_paths()
    paths["runner_v3_inner_ablation_helpers"] = paths.pop(
        "runner_v3_inner_ablation"
    )
    paths["runner_v3_event_sampling_helpers"] = Path(event_base.__file__).resolve()
    paths["runner_v3_hard_negative_ablation"] = Path(__file__).resolve()
    paths["event_sampling_v3"] = (
        base.SCRIPT_DIR
        / "optimized_pipeline"
        / "convnext1d_end_to_end_sampling_v3.py"
    )
    paths["hard_negative_v3"] = (
        base.SCRIPT_DIR
        / "optimized_pipeline"
        / "convnext1d_end_to_end_hard_negative_v3.py"
    )
    return paths


def _source_paths() -> dict[str, Path]:
    paths = base._source_paths()
    paths["teacher_manifest"] = DEFAULT_TEACHER_ARTIFACT / "manifest.json"
    paths["teacher_result"] = DEFAULT_TEACHER_ARTIFACT / "result.json"
    paths["teacher_model_state"] = DEFAULT_TEACHER_ARTIFACT / "model_state.pt"
    return paths


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def _load_authenticated_teacher() -> tuple[
    CausalConvNeXt1DEndToEnd, dict[str, object], dict[str, object]
]:
    manifest_path = DEFAULT_TEACHER_ARTIFACT / "manifest.json"
    if base._sha256(manifest_path) != TEACHER_MANIFEST_SHA256:
        raise ValueError("hard-negative teacher manifest fingerprint mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version")
        != "convnext1d_event_sampling_ablation_artifact_v3"
        or manifest.get("scope")
        != "train_only_outer2_inner1_event_sampling_ablation_v3"
        or manifest.get("promotable") is not False
    ):
        raise ValueError("hard-negative teacher artifact contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, dict):
        raise ValueError("hard-negative teacher artifact hashes are missing")
    result_path = DEFAULT_TEACHER_ARTIFACT / "result.json"
    model_path = DEFAULT_TEACHER_ARTIFACT / "model_state.pt"
    result_sha = _full_sha256(artifacts.get("result.json"), "teacher result hash")
    model_sha = _full_sha256(artifacts.get("model_state.pt"), "teacher model hash")
    if (
        result_sha != _full_sha256(manifest.get("result_sha256"), "manifest result hash")
        or base._sha256(result_path) != result_sha
        or base._sha256(model_path) != model_sha
    ):
        raise ValueError("hard-negative teacher artifact content mismatch")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    contract = result.get("run_contract")
    training = result.get("training")
    if (
        result.get("schema_version")
        != "convnext1d_event_sampling_ablation_result_v3"
        or result.get("scope") != manifest["scope"]
        or result.get("promotable") is not False
        or result.get("candidate_gate_used") is not False
        or result.get("xgboost_scores_accessed") is not False
        or result.get("tcn_accessed") is not False
        or result.get("outer_held_accessed") is not False
        or not isinstance(contract, dict)
        or int(contract.get("outer_fold", -1)) != base.OUTER_FOLD
        or int(contract.get("inner_fold", -1)) != base.INNER_FOLD
        or not isinstance(training, dict)
        or int(training.get("future_samples_read", -1)) != 0
    ):
        raise ValueError("hard-negative teacher result is not an isolated causal fit")

    raw_config = result.get("model_config")
    if not isinstance(raw_config, dict):
        raise ValueError("hard-negative teacher model config is missing")
    config_values = dict(raw_config)
    config_values["local_seconds"] = tuple(config_values["local_seconds"])
    config_values["depths"] = tuple(config_values["depths"])
    config = EndToEndConvNeXtConfig(**config_values)
    expected_config = EndToEndConvNeXtConfig(chunk_seconds=60)
    if asdict(config) != asdict(expected_config):
        raise ValueError("hard-negative teacher architecture differs from the frozen model")
    try:
        state = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError as error:
        raise RuntimeError("safe weights-only teacher loading is unavailable") from error
    if not isinstance(state, Mapping) or not state:
        raise ValueError("hard-negative teacher state is invalid")
    teacher = CausalConvNeXt1DEndToEnd(config)
    teacher.load_state_dict(state, strict=True)
    state_sha = _state_sha256(teacher)
    if state_sha != _full_sha256(
        training.get("final_model_sha256"), "teacher final-model hash"
    ):
        raise ValueError("hard-negative teacher state/config hash mismatch")
    reference = {
        "manifest_sha256": TEACHER_MANIFEST_SHA256,
        "model_artifact_sha256": model_sha,
        "model_state_sha256": state_sha,
        "training_sampled_rows": int(training["sampled_rows"]),
        "training_positive_rows": int(training["positive_rows"]),
        "training_negative_rows": int(training["negative_rows"]),
        "training_future_samples_read": int(training["future_samples_read"]),
        "candidate_gate_used": False,
        "xgboost_scores_used": False,
        "outer_held_rows_used_for_teacher_fit": False,
    }
    posthoc = {
        "pareto_at_duty_le_0p10": result["pareto_at_duty_le_0p10"],
        "selected_metrics": result["threshold"]["selected_metrics"],
    }
    return teacher, reference, posthoc


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite hard-negative ablation: {output}")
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
            raise RuntimeError("outer-held patient entered hard-negative ablation")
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
        source, source_evidence = load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=base.v1_runner.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=base.v1_runner.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=base.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=base.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        teacher, teacher_evidence, teacher_posthoc = _load_authenticated_teacher()
        if (
            int(np.sum(np.asarray(store.labels[base_plan.row_indices]) == 1))
            != teacher_evidence["training_positive_rows"]
            or int(np.sum(np.asarray(store.labels[base_plan.row_indices]) == 0))
            != teacher_evidence["training_negative_rows"]
        ):
            raise RuntimeError("reconstructed teacher sampling budget differs from its fit")

        base._progress(
            "hard_negative_teacher_scoring_started",
            train_patients=len(train_codes),
            train_rows=int(
                np.count_nonzero(
                    np.isin(
                        store.patient_codes,
                        np.fromiter(sorted(train_codes), dtype=np.int64),
                    )
                )
            ),
        )
        teacher_scored = score_records_dense_streaming(
            teacher,
            store,
            train_codes,
            source,
            chunk_seconds=RUN_CONTRACT["chunk_seconds"],
        )
        base._write_npy(
            staging / "teacher_train_row_indices.i64.npy",
            np.asarray(teacher_scored.row_indices, dtype="<i8"),
        )
        base._write_npy(
            staging / "teacher_train_probabilities.f32.npy",
            np.asarray(teacher_scored.probabilities, dtype="<f4"),
        )
        hard_config = ModelNativeHardNegativeConfigV3(
            seed=base.SEED,
            hard_negative_fraction=RUN_CONTRACT["hard_negative_fraction"],
            max_hard_negative_per_record=RUN_CONTRACT[
                "max_hard_negative_per_record"
            ],
            min_hard_negative_spacing_seconds=RUN_CONTRACT[
                "min_hard_negative_spacing_seconds"
            ],
            pre_event_guard_seconds=RUN_CONTRACT["pre_event_guard_seconds"],
            post_event_guard_seconds=RUN_CONTRACT["post_event_guard_seconds"],
        )
        mined = build_model_native_hard_negative_plan_v3(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            base_plan=base_plan,
            teacher_row_indices=teacher_scored.row_indices,
            teacher_probabilities=teacher_scored.probabilities,
            train_patient_codes=train_codes,
            held_patient_codes=all_codes - train_codes,
            config=hard_config,
        )
        base._write_npy(
            staging / "hard_negative_rows.i64.npy",
            np.asarray(mined.hard_negative_rows, dtype="<i8"),
        )
        base._write_npy(
            staging / "background_negative_rows.i64.npy",
            np.asarray(mined.background_negative_rows, dtype="<i8"),
        )
        teacher_scoring_evidence = {
            "row_count": int(teacher_scored.row_indices.size),
            "row_sha256": hashlib.sha256(
                np.asarray(teacher_scored.row_indices, dtype="<i8").tobytes(order="C")
            ).hexdigest(),
            "probability_sha256": hashlib.sha256(
                np.asarray(teacher_scored.probabilities, dtype="<f4").tobytes(
                    order="C"
                )
            ).hexdigest(),
            "source_sha256": teacher_scored.source_sha256,
            "future_dependency_samples": int(
                teacher_scored.future_dependency_samples
            ),
            "partition": "inner_train_complete_timeline",
        }
        del teacher_scored
        del teacher
        gc.collect()

        model_config = EndToEndConvNeXtConfig(
            chunk_seconds=RUN_CONTRACT["chunk_seconds"]
        )
        torch.manual_seed(base.SEED)
        model = CausalConvNeXt1DEndToEnd(model_config)
        base._progress(
            "hard_negative_student_training_started",
            sampled_rows=int(mined.plan.row_indices.size),
            positive_rows=int(
                np.sum(np.asarray(store.labels[mined.plan.row_indices]) == 1)
            ),
            negative_rows=int(
                np.sum(np.asarray(store.labels[mined.plan.row_indices]) == 0)
            ),
            hard_negative_rows=int(mined.hard_negative_rows.size),
        )
        training = train_model_from_sample_plan(
            model,
            store,
            mined.plan,
            source,
            seed=base.SEED,
            epochs=RUN_CONTRACT["epochs"],
            batch_size=RUN_CONTRACT["batch_size"],
            learning_rate=RUN_CONTRACT["learning_rate"],
            weight_decay=RUN_CONTRACT["weight_decay"],
        )
        base._progress("hard_negative_inner_scoring_started", held_patients=len(held_codes))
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
                    "mining": mined.audit,
                    "teacher": teacher_scoring_evidence,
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
        code_at_end = base._hash_declared(frozen_provenance.code_paths)
        source_at_end = base._hash_declared(frozen_provenance.source_paths)
        if (
            code_at_end != dict(frozen_provenance.code_sha256_at_start)
            or source_at_end != dict(frozen_provenance.source_sha256_at_start)
            or base._sha256(base.DEFAULT_FALLBACK_MANIFEST)
            != frozen_provenance.trusted_cache_manifest_sha256
        ):
            raise RuntimeError("hard-negative ablation source/code drift detected")
        result = {
            "schema_version": "convnext1d_hard_negative_ablation_result_v3",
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
            "hard_negative_config": asdict(hard_config),
            "hard_negative_audit": mined.audit,
            "teacher": teacher_evidence,
            "teacher_train_scoring": teacher_scoring_evidence,
            "teacher_inner_held_reference_posthoc": teacher_posthoc,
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
            "schema_version": "convnext1d_hard_negative_ablation_artifact_v3",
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
            "hard_negative_ablation_published",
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
                "hard_negative_ablation_failed",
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
