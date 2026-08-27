"""Mine folds-1/2 hard negatives and fine-tune the duration ConvNeXt v10."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Sequence
from types import SimpleNamespace
import uuid

import numpy as np
import torch

from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract
from Seizure_Detection import train_tusz_convnext1d_duration_recall_fold3_ablation_v9 as v9
from Seizure_Detection import train_tusz_convnext1d_transformer_balanced_oof_v1 as balanced
from Seizure_Detection.optimized_pipeline import convnext1d_end_to_end_run_support_v3 as source_loader
from Seizure_Detection.optimized_pipeline.convnext1d_bce_training_audit_v1 import (
    BCE_OBJECTIVE_NAME,
    train_model_from_sample_plan_bce_audited_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_duration_hard_negative_v10 import (
    DurationHardNegativeConfigV10,
    build_duration_hard_negative_plan_v10,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    TrainingSamplePlan,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    _model_sha256,
    evaluate_timeline_partition,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    score_records_dense_streaming,
)
from Seizure_Detection.optimized_pipeline.convnext1d_packed_builder_compat_v1 import (
    load_packed_signal_source_focal_compat_v1,
)


SCOPE = "train_only_folds12_duration_hard_negative_to_fold3_v10"
SEED = 46
V9_MANIFEST_SHA256 = "d66500d3f2f8d1c2259c05e57e493b4ac7319398b444f534153e4ef1fd77b1c0"
V9_MODEL_STATE_SHA256 = "626260e80d2d951ed6410cec43fd2385173eb0bf6b3b955536326d0558696fe2"
FIXED_THRESHOLD = 0.4666666666666667
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024
TEACHER_CACHE = (
    v9.REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "fold3_hard_negative_v10_seed46.FAILED-b3a3110da7fc44d495f03f39f8da2ce2"
)
TEACHER_CACHE_FAILURE_SHA256 = "717ae75ea622de4ea4d9420ee9a546e08820c999cc27f3f2f5f588f9b089570b"
TEACHER_CACHE_ROWS_SHA256 = "a16c55fbf3598c714b7c607024e91af4be00aa677eeae0cf57bb8da439c49ae4"
TEACHER_CACHE_PROBABILITIES_SHA256 = "d1199d0e4462da484767f69b3f9604636e630572ae58e65a04a0f7db20af000f"
DEFAULT_OUTPUT = (
    v9.REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "fold3_hard_negative_v10_seed46"
)


def build_dry_run_contract() -> dict[str, object]:
    return {
        "schema_version": "convnext1d_duration_hard_negative_contract_v10",
        "scope": SCOPE,
        "source_split": "train",
        "teacher_scan_inner_folds": [1, 2],
        "validation_inner_fold": 3,
        "sealed_inner_fold": 0,
        "fold0_labels_waveforms_probabilities_accessed": False,
        "fold3_used_for_training_or_mining": False,
        "outer_held_accessed": False,
        "warm_start_v9_manifest_sha256": V9_MANIFEST_SHA256,
        "warm_start_v9_model_state_sha256": V9_MODEL_STATE_SHA256,
        "warm_start_v9_resource_gate_passed": False,
        "fixed_threshold_from_v9": FIXED_THRESHOLD,
        "threshold_reselected_for_primary_gate": False,
        "epochs": 1,
        "batch_size": 4,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "dense_scoring_chunk_seconds": 120,
        "authenticated_teacher_cache_reused": True,
        "teacher_cache_rows": 1600376,
        "hard_negative": asdict(DurationHardNegativeConfigV10()),
        "candidate_gate_used": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "transformer_accessed": False,
        "dev_eval_accessed": False,
        "require_guard_present": False,
        "promotable": False,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}).decode("utf-8"), flush=True)


def _load_v9_manifest() -> dict[str, object]:
    path = v9.DEFAULT_OUTPUT / "manifest.json"
    if not path.is_file() or _sha256(path) != V9_MANIFEST_SHA256:
        raise ValueError("v9 duration-recall manifest fingerprint mismatch")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts_sha256")
    if (
        manifest.get("schema_version") != "convnext1d_duration_recall_artifact_v9"
        or manifest.get("scope") != v9.SCOPE
        or manifest.get("promotable") is not False
        or not isinstance(artifacts, dict)
    ):
        raise ValueError("v9 duration-recall artifact contract mismatch")
    for name in ("duration_model_state.pt", "result.json", "frozen_baseline_threshold.json"):
        if name not in artifacts or _sha256(v9.DEFAULT_OUTPUT / name) != str(artifacts[name]):
            raise ValueError(f"v9 {name} content mismatch")
    return manifest


def _load_warm_start(manifest: dict[str, object]) -> CausalConvNeXt1DEndToEnd:
    model = CausalConvNeXt1DEndToEnd(EndToEndConvNeXtConfig(chunk_seconds=120))
    state = torch.load(
        v9.DEFAULT_OUTPUT / "duration_model_state.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    if _model_sha256(model) != V9_MODEL_STATE_SHA256:
        raise ValueError("v9 warm-start semantic model fingerprint mismatch")
    return model


def _load_v9_reference_after_predictions(manifest: dict[str, object]) -> dict[str, object]:
    result = json.loads((v9.DEFAULT_OUTPUT / "result.json").read_text(encoding="utf-8"))
    threshold = json.loads(
        (v9.DEFAULT_OUTPUT / "frozen_baseline_threshold.json").read_text(encoding="utf-8")
    )
    if (
        result.get("schema_version") != "convnext1d_duration_recall_result_v9"
        or result.get("fold0_access_audit", {}).get("labels_accessed") is not False
        or result.get("fold0_access_audit", {}).get("waveforms_accessed") is not False
        or result.get("fold0_access_audit", {}).get("probabilities_accessed") is not False
        or float(threshold.get("threshold", -1)) != FIXED_THRESHOLD
        or threshold.get("selected_before_duration_training") is not True
    ):
        raise ValueError("v9 post-prediction reference contract mismatch")
    return result


def _load_authenticated_teacher_cache(store: object, route: object):
    paths = {
        "failure": TEACHER_CACHE / "failure.json",
        "rows": TEACHER_CACHE / "teacher_row_indices.i64.npy",
        "probabilities": TEACHER_CACHE / "teacher_probabilities.f32.npy",
    }
    expected = {
        "failure": TEACHER_CACHE_FAILURE_SHA256,
        "rows": TEACHER_CACHE_ROWS_SHA256,
        "probabilities": TEACHER_CACHE_PROBABILITIES_SHA256,
    }
    if any(not path.is_file() or _sha256(path) != expected[name] for name, path in paths.items()):
        raise ValueError("v10 teacher cache fingerprint mismatch")
    failure = json.loads(paths["failure"].read_text(encoding="utf-8"))
    cached_resource = failure.get("resource")
    if (
        failure.get("scope") != SCOPE
        or failure.get("error") != "v10 capped hard-negative pool cannot meet its exact budget"
        or not isinstance(cached_resource, dict)
        or cached_resource.get("passed") is not True
    ):
        raise ValueError("v10 teacher cache failure provenance is invalid")
    rows = np.load(paths["rows"], mmap_mode="r", allow_pickle=False)
    probabilities = np.load(paths["probabilities"], mmap_mode="r", allow_pickle=False)
    expected_rows = np.concatenate(
        [
            np.arange(int(record["row_start"]), int(record["row_stop"]), dtype=np.int64)
            for record in store.records
            if int(record["record_code"]) in route.train_record_codes
        ]
    )
    if (
        rows.dtype != np.dtype("<i8")
        or probabilities.dtype != np.dtype("<f4")
        or rows.shape != probabilities.shape
        or not np.array_equal(np.asarray(rows), expected_rows)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("v10 teacher cache axis or probabilities are invalid")
    return SimpleNamespace(
        row_indices=rows,
        probabilities=probabilities,
        future_dependency_samples=0,
        source_sha256=None,
    ), {
        "reused": True,
        "failure_sha256": TEACHER_CACHE_FAILURE_SHA256,
        "row_file_sha256": TEACHER_CACHE_ROWS_SHA256,
        "probability_file_sha256": TEACHER_CACHE_PROBABILITIES_SHA256,
        "rows": int(rows.size),
        "complete_folds_1_and_2_axis_verified": True,
        "fold0_rows": 0,
        "fold3_rows": 0,
        "outer_held_rows": 0,
        "original_scan_resource": cached_resource,
    }


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite v10 result: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = source_contract._PeakRSSMonitor()
    monitor.__enter__()
    store = None
    source = None
    resource = None
    original_packed_loader = source_loader.load_packed_signal_source
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        manifest = _load_v9_manifest()
        model = _load_warm_start(manifest)
        (
            store,
            patient_codes,
            route,
            _baseline_plan,
            _baseline_sampling,
            duration_plan_raw,
            duration_sampling,
        ) = v9._prepare_plans()
        duration_plan = TrainingSamplePlan(
            row_indices=np.asarray(duration_plan_raw.row_indices, dtype=np.int64),
            sample_weights=np.asarray(duration_plan_raw.sample_weights, dtype=np.float32),
            provenance=tuple(duration_plan_raw.provenance),
        )
        source_loader.load_packed_signal_source = load_packed_signal_source_focal_compat_v1
        source, source_evidence = source_loader.load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=balanced.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=balanced.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=balanced.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=balanced.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )

        _progress("v10_teacher_cache_authentication_started", train_patients=len(route.train_codes))
        teacher, teacher_cache_audit = _load_authenticated_teacher_cache(store, route)
        teacher_seconds = 0.0
        _write_npy(staging / "teacher_row_indices.i64.npy", np.asarray(teacher.row_indices, dtype="<i8"))
        _write_npy(
            staging / "teacher_probabilities.f32.npy",
            np.asarray(teacher.probabilities, dtype="<f4"),
        )
        hard_config = DurationHardNegativeConfigV10()
        held_codes = set(patient_codes.values()) - set(route.train_codes)
        hard_plan = build_duration_hard_negative_plan_v10(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            base_plan=duration_plan,
            teacher_row_indices=teacher.row_indices,
            teacher_probabilities=teacher.probabilities,
            train_patient_codes=set(route.train_codes),
            held_patient_codes=held_codes,
            config=hard_config,
        )
        teacher_audit = {
            **teacher_cache_audit,
            "rows": int(len(teacher.row_indices)),
            "row_sha256": hashlib.sha256(
                np.asarray(teacher.row_indices, dtype="<i8").tobytes(order="C")
            ).hexdigest(),
            "probability_sha256": hashlib.sha256(
                np.asarray(teacher.probabilities, dtype="<f4").tobytes(order="C")
            ).hexdigest(),
            "future_dependency_samples": int(teacher.future_dependency_samples),
            "source_sha256": teacher.source_sha256,
            "fold0_rows_scored": 0,
            "fold3_rows_scored": 0,
            "outer_held_rows_scored": 0,
        }
        del teacher
        gc.collect()

        phase_started = time.perf_counter()
        _progress(
            "v10_hard_negative_finetune_started",
            sampled_rows=int(len(hard_plan.plan.row_indices)),
            hard_negative_rows=int(len(hard_plan.hard_negative_rows)),
        )
        warm_sha = _model_sha256(model)
        training = train_model_from_sample_plan_bce_audited_v1(
            model,
            store,
            hard_plan.plan,
            source,
            seed=SEED,
            epochs=1,
            batch_size=4,
            learning_rate=1e-4,
            weight_decay=1e-4,
        )
        training_seconds = time.perf_counter() - phase_started
        if (
            training.get("training_objective") != BCE_OBJECTIVE_NAME
            or training.get("initial_model_sha256") != warm_sha
        ):
            raise RuntimeError("v10 training did not warm-start from v9")
        torch.save(model.state_dict(), staging / "model_state.pt")

        phase_started = time.perf_counter()
        _progress("v10_fold3_scoring_started", validation_patients=len(route.validation_codes))
        scored = score_records_dense_streaming(
            model,
            store,
            set(route.validation_codes),
            source,
            chunk_seconds=120,
        )
        scoring_seconds = time.perf_counter() - phase_started
        _write_npy(staging / "row_indices.i64.npy", np.asarray(scored.row_indices, dtype="<i8"))
        _write_npy(staging / "probabilities.f32.npy", np.asarray(scored.probabilities, dtype="<f4"))

        # Validation truth and prior fold-3 outcomes are first opened only after
        # v10 model fitting and fold-3 probabilities are complete.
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
            scored.row_indices,
            scored.probabilities,
            true_events=events,
            alarm_config=v9._base_alarm(FIXED_THRESHOLD),
            early_detection_tolerance_seconds=v9.EARLY_TOLERANCE_SECONDS,
        )
        selected, grid = v9._select_envelope(
            store,
            np.asarray(scored.row_indices),
            np.asarray(scored.probabilities),
            events,
        )
        reference = _load_v9_reference_after_predictions(manifest)
        baseline = reference["fixed_threshold_comparison"]["baseline_metrics"]
        pre_hard = reference["fixed_threshold_comparison"]["duration_metrics"]
        baseline_long = reference["fixed_threshold_comparison"]["baseline_gt10"]
        current_long = v9._long_summary(metrics)
        current_event = metrics["event"]
        baseline_event = baseline["event"]
        current_10_30 = current_long["by_stratum"]["10_30"]
        baseline_10_30 = baseline_long["by_stratum"]["10_30"]
        resource = monitor.finish()
        resource.update(
            {
                "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
                "passed": int(resource["sampled_peak_rss_delta_bytes"]) < HARD_RSS_DELTA_BYTES,
            }
        )
        gate = {
            "resource_passed": resource["passed"] is True,
            "teacher_cache_resource_passed": (
                teacher_audit["original_scan_resource"]["passed"] is True
            ),
            "fixed_threshold_false_alarm_budget_passed": (
                float(current_event["false_alarms_per_hour"])
                <= v9.FALSE_ALARMS_PER_HOUR_BUDGET
            ),
            "fixed_threshold_gt10_sensitivity_improved_vs_matched_baseline": (
                int(current_long["detected_events"]) > int(baseline_long["detected_events"])
            ),
            "fixed_threshold_10_30_noninferior_vs_matched_baseline": (
                float(current_10_30["event_sensitivity"])
                >= float(baseline_10_30["event_sensitivity"])
            ),
            "fixed_threshold_overall_noninferior_vs_matched_baseline": (
                float(current_event["event_sensitivity"])
                >= float(baseline_event["event_sensitivity"])
            ),
        }
        decision = (
            "source_fold3_duration_hard_negative_gate_passed_nonpromotable_v10"
            if all(gate.values())
            else "controlled_reject_source_fold3_duration_hard_negative_v10"
        )
        source_snapshot = source.snapshot()
        result = {
            "schema_version": "convnext1d_duration_hard_negative_result_v10",
            "scope": SCOPE,
            "source_split": "train",
            "decision": decision,
            "promotable": False,
            "run_contract": build_dry_run_contract(),
            "route": route.to_artifact(),
            "warm_start": {
                "manifest_sha256": V9_MANIFEST_SHA256,
                "model_state_sha256": V9_MODEL_STATE_SHA256,
                "resource_gate_passed": False,
                "role": "nonpromotable_diagnostic_warm_start",
            },
            "duration_sampling_config": asdict(duration_sampling),
            "hard_negative_config": asdict(hard_config),
            "teacher_scan": teacher_audit,
            "hard_negative_audit": dict(hard_plan.audit),
            "training": training,
            "parameter_count": sum(value.numel() for value in model.parameters()),
            "fixed_threshold": FIXED_THRESHOLD,
            "fixed_threshold_metrics": metrics,
            "fixed_threshold_gt10": current_long,
            "matched_baseline_metrics": baseline,
            "matched_baseline_gt10": baseline_long,
            "pre_hard_duration_metrics": pre_hard,
            "same_budget_pareto_diagnostic": {
                "promotable": False,
                "selected": selected,
                "grid": grid,
            },
            "gate": gate,
            "fold0_access_audit": {
                "labels_accessed": False,
                "waveforms_accessed": False,
                "probabilities_accessed": False,
                "events_used": False,
            },
            "fold3_used_for_training_or_mining": False,
            "fold3_truth_opened_after_predictions": True,
            "truth_audit": truth_audit,
            "candidate_gate_used": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "transformer_accessed": False,
            "dev_eval_accessed": False,
            "resource": resource,
            "phase_timing": {
                "teacher_scoring_seconds": teacher_seconds,
                "hard_negative_training_seconds": training_seconds,
                "fold3_scoring_seconds": scoring_seconds,
                "teacher_decisions_per_second": None,
                "fold3_decisions_per_second": len(scored.row_indices) / scoring_seconds,
            },
            "source": {**source_evidence, "final_snapshot": source_snapshot},
            "elapsed_seconds": time.perf_counter() - started,
        }
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.iterdir())
            if path.is_file()
        }
        manifest_out = {
            "schema_version": "convnext1d_duration_hard_negative_artifact_v10",
            "scope": SCOPE,
            "decision": decision,
            "promotable": False,
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "resource": resource,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest_out)
        staging.replace(output)
        _progress(
            "v10_published",
            output=str(output),
            decision=decision,
            manifest_sha256=_sha256(output / "manifest.json"),
            gt10_sensitivity=current_long["event_sensitivity"],
            ten30_sensitivity=current_10_30["event_sensitivity"],
            false_alarms_per_hour=current_event["false_alarms_per_hour"],
        )
        return result
    except BaseException as error:
        if resource is None and monitor._thread.is_alive():
            resource = monitor.finish()
        try:
            _write_json(
                staging / "failure.json",
                {
                    "schema_version": "convnext1d_duration_hard_negative_failure_v10",
                    "scope": SCOPE,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "resource": resource,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            _progress("v10_failed", evidence=str(failed), error_type=type(error).__name__)
        except BaseException:
            pass
        raise
    finally:
        source_loader.load_packed_signal_source = original_packed_loader
        if source is not None:
            source.close()
        if store is not None:
            store.close()
        gc.collect()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.dry_run:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
