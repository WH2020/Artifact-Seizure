"""Sparse hard-negative and patient-balanced CNN+Transformer inner diagnostic.

The warm-start teacher is the authenticated causal CNN+Transformer v2 model.
Only negative rows from its frozen inner-training sample plan are scored for
mining.  Inner-held data is evaluation-only; outer-held, XGBoost scores and
all TCN inputs remain outside this permanently non-promotable experiment.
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
from typing import Mapping, Sequence
import uuid

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract
from Seizure_Detection import train_tusz_convnext1d_transformer_inner_ablation_v1 as base
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    TrainingSamplePlan,
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_evidence_v3 import (
    build_failure_evidence_v3,
    freeze_run_provenance_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_run_support_v3 import (
    load_streaming_hybrid_source_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_sampling_v3 import (
    EventBalancedSamplingConfigV3,
    build_event_balanced_sample_plan_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    train_model_from_sample_plan_buffered_v3,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_end_to_end import (
    CausalConvNeXtTransformer1DEndToEnd,
    ConvNeXtTransformer1DConfig,
    score_records_dense_cnn_transformer_streaming,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_hard_negative_v2 import (
    HardNegativeFineTuneConfigV2,
    build_patient_balanced_hard_negative_plan_v2,
    freeze_local_encoder_v2,
    model_state_sha256,
    parameter_partition_sha256_v2,
    score_training_rows_causal_v2,
)


OUTER_FOLD = 2
INNER_FOLD = 1
SEED = 43
TEACHER_MANIFEST_SHA256 = (
    "32e94008cba86f7b43cc1203122b82bb740c1abd527e1035a8b8668670b6a2fd"
)
DEFAULT_TEACHER_ARTIFACT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner1_diagnostic_v2_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner1_hard_negative_patient_balanced_v2_seed43"
)


_RUN_CONTRACT = {
    "scope": "train_only_outer2_inner1_cnn_transformer_hard_negative_v2",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "inner_fold": INNER_FOLD,
    "seed": SEED,
    "warm_start_teacher_manifest_sha256": TEACHER_MANIFEST_SHA256,
    "candidate_pool": "inner_train_base_negative_plan_only",
    "max_candidate_rows": 10_000,
    "hard_negative_per_patient": 2,
    "background_negative_per_patient": 2,
    "max_hard_negative_per_record": 2,
    "hard_negative_spacing_seconds": 10,
    "pre_event_guard_seconds": 30,
    "post_event_guard_seconds": 60,
    "max_finetune_rows": 7_000,
    "mining_batch_size": 8,
    "epochs": 1,
    "batch_size": 8,
    "shuffle_buffer_rows": 128,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "endpoint_batch_size": 10,
    "local_encoder_frozen": True,
    "inner_held_scores_used_for_training": False,
    "inner_held_role": "final_evaluation_only",
    "outer_held_scoring_allowed": False,
    "outer_held_truth_used": False,
    "full_train_truth_file_authenticated_after_scoring": True,
    "candidate_gate_used": False,
    "xgboost_role": "comparison_only_not_input_not_gate",
    "xgboost_scores_accessed": False,
    "tcn_accessed": False,
    "promotable": False,
    "preferred_rss_delta_limit_bytes": base.PREFERRED_RSS_DELTA_BYTES,
    "hard_rss_delta_limit_bytes": base.HARD_RSS_DELTA_BYTES,
    "scoring_source_read_mode": "exact_one_second_no_future_prefetch",
    "physical_future_signal_reads_allowed": False,
}


def build_dry_run_contract() -> dict[str, object]:
    return dict(_RUN_CONTRACT)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value))


def _write_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, np.asarray(value), allow_pickle=False)


def _progress(phase: str, **values: object) -> None:
    print(json.dumps({"phase": phase, **values}, sort_keys=True), flush=True)


def _runtime() -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
    }


def validate_reconstructed_base_plan(
    plan: TrainingSamplePlan,
    *,
    expected_rows: int,
    expected_row_sha256: str,
) -> dict[str, object]:
    if not isinstance(plan, TrainingSamplePlan):
        raise TypeError("reconstructed base plan must be a TrainingSamplePlan")
    rows = np.asarray(plan.row_indices, dtype="<i8")
    expected_digest = _full_sha256(
        expected_row_sha256, "authenticated teacher sampled-row hash"
    )
    observed = hashlib.sha256(rows.tobytes(order="C")).hexdigest()
    if rows.ndim != 1 or rows.size != int(expected_rows) or observed != expected_digest:
        raise ValueError("reconstructed base plan differs from the authenticated teacher axis")
    return {"rows": int(rows.size), "row_sha256": observed}


def load_authenticated_teacher() -> tuple[
    CausalConvNeXtTransformer1DEndToEnd,
    dict[str, object],
    dict[str, object],
]:
    """Load only manifest/result/model state; held prediction arrays stay unopened."""

    manifest_path = DEFAULT_TEACHER_ARTIFACT / "manifest.json"
    if _sha256(manifest_path) != TEACHER_MANIFEST_SHA256:
        raise ValueError("CNN+Transformer teacher manifest fingerprint mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != "cnn_transformer_inner_diagnostic_artifact_v2"
        or manifest.get("scope") != "train_only_outer2_inner1_cnn_transformer_diagnostic_v2"
        or manifest.get("promotable") is not False
    ):
        raise ValueError("CNN+Transformer teacher artifact contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, dict):
        raise ValueError("CNN+Transformer teacher artifact hashes are missing")
    result_path = DEFAULT_TEACHER_ARTIFACT / "result.json"
    model_path = DEFAULT_TEACHER_ARTIFACT / "model_state.pt"
    result_sha = _full_sha256(artifacts.get("result.json"), "teacher result hash")
    model_artifact_sha = _full_sha256(artifacts.get("model_state.pt"), "teacher model hash")
    if (
        result_sha != _full_sha256(manifest.get("result_sha256"), "manifest result hash")
        or _sha256(result_path) != result_sha
        or _sha256(model_path) != model_artifact_sha
    ):
        raise ValueError("CNN+Transformer teacher artifact content mismatch")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    contract = result.get("run_contract")
    training = result.get("training")
    partition = result.get("partition_evidence")
    if (
        result.get("schema_version") != "unified_confirmation_result_v1"
        or result.get("scope") != manifest["scope"]
        or result.get("promotable") is not False
        or result.get("candidate_gate_used") is not False
        or result.get("xgboost_scores_accessed") is not False
        or result.get("tcn_accessed") is not False
        or result.get("outer_held_accessed") is not False
        or not isinstance(contract, dict)
        or int(contract.get("outer_fold", -1)) != OUTER_FOLD
        or int(contract.get("inner_fold", -1)) != INNER_FOLD
        or not isinstance(training, dict)
        or int(training.get("future_samples_read", -1)) != 0
        or not isinstance(partition, dict)
        or partition.get("outer_held_waveforms_read") is not False
        or partition.get("outer_held_scores_computed") is not False
        or partition.get("outer_held_truth_used") is not False
    ):
        raise ValueError("CNN+Transformer teacher is not an isolated causal fit")
    raw_config = result.get("model_config")
    if not isinstance(raw_config, dict):
        raise ValueError("CNN+Transformer teacher model config is missing")
    config_values = dict(raw_config)
    config_values["conv_depths"] = tuple(config_values["conv_depths"])
    config_values["local_seconds"] = tuple(config_values["local_seconds"])
    config = ConvNeXtTransformer1DConfig(**config_values)
    if asdict(config) != asdict(ConvNeXtTransformer1DConfig()):
        raise ValueError("CNN+Transformer teacher architecture differs from the frozen model")
    try:
        state = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError as error:
        raise RuntimeError("safe weights-only teacher loading is unavailable") from error
    if not isinstance(state, Mapping) or not state:
        raise ValueError("CNN+Transformer teacher state is invalid")
    teacher = CausalConvNeXtTransformer1DEndToEnd(config)
    teacher.load_state_dict(state, strict=True)
    state_sha = model_state_sha256(teacher)
    if state_sha != _full_sha256(training.get("final_model_sha256"), "teacher state hash"):
        raise ValueError("CNN+Transformer teacher state/config hash mismatch")
    sampled_rows = int(partition.get("sampled_rows", -1))
    sampled_sha = _full_sha256(
        partition.get("sampled_rows_sha256"), "teacher sampled-row hash"
    )
    evidence = {
        "manifest_sha256": TEACHER_MANIFEST_SHA256,
        "result_artifact_sha256": result_sha,
        "model_artifact_sha256": model_artifact_sha,
        "model_state_sha256": state_sha,
        "sampled_rows": sampled_rows,
        "sampled_rows_sha256": sampled_sha,
        "training_positive_rows": int(training.get("positive_rows", -1)),
        "training_negative_rows": int(training.get("negative_rows", -1)),
        "training_future_samples_read": 0,
        "inner_held_prediction_payloads_opened": False,
        "inner_held_scores_used_for_training": False,
        "outer_held_rows_used_for_teacher_fit": False,
        "candidate_gate_used": False,
        "xgboost_scores_used": False,
        "tcn_accessed": False,
    }
    reference = {
        "selected_metrics": dict(result.get("threshold", {}).get("selected_metrics", {})),
        "threshold_grid": [dict(row) for row in result.get("threshold_grid", [])],
        "diagnostic_gate": dict(result.get("diagnostic_gate", {})),
        "model_metrics": dict(result.get("model_metrics", {})),
    }
    return teacher, evidence, reference


def _pareto_summary(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    normalized: list[dict[str, float]] = []
    for raw in rows:
        try:
            row = {
                "event_sensitivity": float(raw["event_sensitivity"]),
                "false_alarms_per_hour": float(raw["false_alarms_per_hour"]),
                "duty_cycle": float(raw["duty_cycle"]),
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Pareto threshold row is invalid") from error
        if not all(np.isfinite(list(row.values()))):
            raise ValueError("Pareto threshold row contains nonfinite metrics")
        normalized.append(row)
    if not normalized:
        return {
            "rows": 0,
            "joint_feasible_points": 0,
            "min_fa_h_at_sensitivity_gate": None,
            "max_sensitivity_at_fa_gate": None,
        }
    duty = [row for row in normalized if row["duty_cycle"] <= base.MAXIMUM_DUTY_CYCLE]
    sensitivity_feasible = [
        row for row in duty if row["event_sensitivity"] >= base.MINIMUM_EVENT_SENSITIVITY
    ]
    fa_feasible = [
        row for row in duty if row["false_alarms_per_hour"] <= base.MAXIMUM_FALSE_ALARMS_PER_HOUR
    ]
    joint = [
        row
        for row in sensitivity_feasible
        if row["false_alarms_per_hour"] <= base.MAXIMUM_FALSE_ALARMS_PER_HOUR
    ]
    return {
        "rows": len(normalized),
        "joint_feasible_points": len(joint),
        "min_fa_h_at_sensitivity_gate": (
            min(row["false_alarms_per_hour"] for row in sensitivity_feasible)
            if sensitivity_feasible
            else None
        ),
        "max_sensitivity_at_fa_gate": (
            max(row["event_sensitivity"] for row in fa_feasible) if fa_feasible else None
        ),
    }


def compare_pareto_diagnostics(
    new_rows: Sequence[Mapping[str, object]],
    reference_rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    new = _pareto_summary(new_rows)
    reference = _pareto_summary(reference_rows)
    new_min_fa = new["min_fa_h_at_sensitivity_gate"]
    old_min_fa = reference["min_fa_h_at_sensitivity_gate"]
    new_max_sensitivity = new["max_sensitivity_at_fa_gate"]
    old_max_sensitivity = reference["max_sensitivity_at_fa_gate"]
    min_fa_improved = bool(
        new_min_fa is not None
        and (old_min_fa is None or float(new_min_fa) < float(old_min_fa) - 1e-12)
    )
    min_fa_not_worse = bool(
        new_min_fa is not None
        and (old_min_fa is None or float(new_min_fa) <= float(old_min_fa) + 1e-12)
    )
    max_sensitivity_improved = bool(
        new_max_sensitivity is not None
        and (
            old_max_sensitivity is None
            or float(new_max_sensitivity) > float(old_max_sensitivity) + 1e-12
        )
    )
    max_sensitivity_not_worse = bool(
        new_max_sensitivity is not None
        and (
            old_max_sensitivity is None
            or float(new_max_sensitivity) >= float(old_max_sensitivity) - 1e-12
        )
    )
    joint_improved = int(new["joint_feasible_points"]) > int(
        reference["joint_feasible_points"]
    )
    improved = bool(
        joint_improved
        or (min_fa_improved and max_sensitivity_not_worse)
        or (max_sensitivity_improved and min_fa_not_worse)
    )
    return {
        "schema_version": "cnn_transformer_same_inner_pareto_comparison_v2",
        "new": new,
        "reference": reference,
        "min_fa_h_at_sensitivity_gate_improved": min_fa_improved,
        "min_fa_h_at_sensitivity_gate_not_worse": min_fa_not_worse,
        "max_sensitivity_at_fa_gate_improved": max_sensitivity_improved,
        "max_sensitivity_at_fa_gate_not_worse": max_sensitivity_not_worse,
        "joint_feasible_count_improved": joint_improved,
        "pareto_improved": improved,
        "scope": "same_inner_repeated_tuning_nonpromotable_diagnostic",
    }


def _code_paths() -> dict[str, Path]:
    paths = base._code_paths()
    paths["cnn_transformer_hard_negative_runner_v2"] = Path(__file__).resolve()
    paths["cnn_transformer_hard_negative_v2"] = (
        SCRIPT_DIR / "optimized_pipeline" / "convnext1d_transformer_hard_negative_v2.py"
    )
    return paths


def _source_paths() -> dict[str, Path]:
    paths = base._source_paths()
    paths.update(
        {
            "teacher_manifest": DEFAULT_TEACHER_ARTIFACT / "manifest.json",
            "teacher_result": DEFAULT_TEACHER_ARTIFACT / "result.json",
            "teacher_model_state": DEFAULT_TEACHER_ARTIFACT / "model_state.pt",
        }
    )
    return paths


def _hash_declared(paths: Mapping[str, str | Path]) -> dict[str, str]:
    return {name: _sha256(path) for name, path in sorted(paths.items())}


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite hard-negative diagnostic: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    code_paths = _code_paths()
    source_paths = _source_paths()
    frozen = freeze_run_provenance_v3(
        code_paths=code_paths,
        source_paths=source_paths,
        trusted_cache_manifest_path=base.DEFAULT_FALLBACK_MANIFEST,
        expected_cache_manifest_sha256=base.FALLBACK_MANIFEST_SHA256,
    )
    monitor = source_contract._PeakRSSMonitor()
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
            source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=source_contract.TIMELINE_SCHEMA_SHA256,
        )
        fold = source_contract._load_json(
            source_contract.DEFAULT_FOLD_MANIFEST,
            source_contract.FROZEN_SOURCE_SHA256["fold_manifest"],
            "frozen patient fold manifest",
        )
        inner_assignment, outer_training, outer_held = source_contract._validate_outer_manifest(
            fold, store
        )
        patient_codes = source_contract._patient_code_map(store)
        partition = base.derive_inner_partition(
            inner_assignment=inner_assignment,
            outer_training=outer_training,
            outer_held=outer_held,
            patient_codes=patient_codes,
        )
        inner_held_record_ids = {
            str(int(record["record_code"]))
            for record in store.records
            if int(record["patient_code"]) in partition.inner_held_codes
        }
        outer_held_record_ids = {
            str(int(record["record_code"]))
            for record in store.records
            if int(record["patient_code"]) in partition.outer_held_codes
        }
        sampling = EventBalancedSamplingConfigV3(
            seed=SEED,
            positive_samples_per_run=3,
            max_negative_per_record=24,
            background_negative_per_record=1,
            negative_to_positive_ratio=2.0,
            short_event_weight=2.0,
            medium_event_weight=1.5,
        )
        all_codes = set(patient_codes.values())
        base_plan = build_event_balanced_sample_plan_v3(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=set(partition.inner_train_codes),
            held_patient_codes=all_codes - set(partition.inner_train_codes),
            config=sampling,
        )
        model, teacher_evidence, teacher_reference = load_authenticated_teacher()
        base_plan_evidence = validate_reconstructed_base_plan(
            base_plan,
            expected_rows=int(teacher_evidence["sampled_rows"]),
            expected_row_sha256=str(teacher_evidence["sampled_rows_sha256"]),
        )
        labels_for_plan = np.asarray(store.labels[base_plan.row_indices], dtype=np.int8)
        candidate_rows = np.asarray(
            base_plan.row_indices[labels_for_plan == 0], dtype=np.int64
        )
        if candidate_rows.size != int(teacher_evidence["training_negative_rows"]):
            raise RuntimeError("authenticated teacher negative budget did not reconstruct")
        source, source_evidence = load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=source_contract.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=source_contract.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=base.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=base.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )

        _progress("sparse_inner_train_mining_started", rows=int(candidate_rows.size))
        mining_started = time.perf_counter()
        mined_scores = score_training_rows_causal_v2(
            model,
            store,
            candidate_rows,
            source,
            allowed_patient_codes=partition.inner_train_codes,
            forbidden_patient_codes=partition.inner_held_codes | partition.outer_held_codes,
            batch_size=int(_RUN_CONTRACT["mining_batch_size"]),
            max_rows=int(_RUN_CONTRACT["max_candidate_rows"]),
        )
        mining_elapsed = time.perf_counter() - mining_started
        fine_config = HardNegativeFineTuneConfigV2(
            seed=SEED,
            hard_negative_per_patient=int(_RUN_CONTRACT["hard_negative_per_patient"]),
            background_negative_per_patient=int(
                _RUN_CONTRACT["background_negative_per_patient"]
            ),
            max_hard_negative_per_record=int(
                _RUN_CONTRACT["max_hard_negative_per_record"]
            ),
            min_hard_negative_spacing_seconds=int(
                _RUN_CONTRACT["hard_negative_spacing_seconds"]
            ),
            pre_event_guard_seconds=int(_RUN_CONTRACT["pre_event_guard_seconds"]),
            post_event_guard_seconds=int(_RUN_CONTRACT["post_event_guard_seconds"]),
            max_candidate_rows=int(_RUN_CONTRACT["max_candidate_rows"]),
            max_finetune_rows=int(_RUN_CONTRACT["max_finetune_rows"]),
        )
        fine_plan = build_patient_balanced_hard_negative_plan_v2(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            base_plan=base_plan,
            candidate_negative_rows=mined_scores.row_indices,
            candidate_probabilities=mined_scores.probabilities,
            train_patient_codes=partition.inner_train_codes,
            held_patient_codes=partition.inner_held_codes | partition.outer_held_codes,
            config=fine_config,
        )
        warm_start_sha = model_state_sha256(model)
        if warm_start_sha != teacher_evidence["model_state_sha256"]:
            raise RuntimeError("warm-start teacher state changed during sparse mining")
        freeze_audit = freeze_local_encoder_v2(model)
        _progress(
            "patient_balanced_finetune_started",
            rows=int(fine_plan.plan.row_indices.size),
            hard_rows=int(fine_plan.hard_negative_rows.size),
            background_rows=int(fine_plan.background_negative_rows.size),
            trainable_parameters=int(freeze_audit["trainable_parameters"]),
        )
        training_started = time.perf_counter()
        training = train_model_from_sample_plan_buffered_v3(
            model,
            store,
            fine_plan.plan,
            source,
            seed=SEED,
            epochs=int(_RUN_CONTRACT["epochs"]),
            batch_size=int(_RUN_CONTRACT["batch_size"]),
            shuffle_buffer_rows=int(_RUN_CONTRACT["shuffle_buffer_rows"]),
            learning_rate=float(_RUN_CONTRACT["learning_rate"]),
            weight_decay=float(_RUN_CONTRACT["weight_decay"]),
        )
        training_elapsed = time.perf_counter() - training_started
        after_partition = parameter_partition_sha256_v2(model)
        freeze_audit = {
            **freeze_audit,
            "after": after_partition,
            "local_encoder_unchanged": (
                after_partition["local_encoder_sha256"]
                == freeze_audit["before"]["local_encoder_sha256"]
            ),
            "trainable_remainder_changed": (
                after_partition["remainder_sha256"]
                != freeze_audit["before"]["remainder_sha256"]
            ),
        }
        if (
            training["initial_model_sha256"] != warm_start_sha
            or freeze_audit["local_encoder_unchanged"] is not True
            or freeze_audit["trainable_remainder_changed"] is not True
        ):
            raise RuntimeError("fine-tune parameter freeze/update audit failed")

        _progress(
            "hard_negative_inner_held_scoring_started",
            held_patients=len(partition.inner_held_codes),
        )
        scoring_started = time.perf_counter()
        scored = score_records_dense_cnn_transformer_streaming(
            model,
            store,
            set(partition.inner_held_codes),
            source,
            endpoint_batch_size=int(_RUN_CONTRACT["endpoint_batch_size"]),
        )
        scoring_elapsed = time.perf_counter() - scoring_started
        base.validate_scoring_and_threshold_scope(
            source_split="train",
            scored_patient_codes=set(scored.patient_codes),
            scored_row_patient_codes=np.asarray(
                store.patient_codes[scored.row_indices], dtype=np.int64
            ).tolist(),
            inner_held_codes=partition.inner_held_codes,
            outer_held_codes=partition.outer_held_codes,
            outer_held_accessed=False,
        )
        # Truth is not present during mining, fine-tuning or waveform scoring.
        # Authenticate the complete train source only now, filter the held
        # diagnostic partition immediately, and release the full event tuple.
        _audit, _edf_root, all_true_events = source_contract._load_bound_train_sources(
            store,
            source_contract.DEFAULT_TRAIN_AUDIT,
            source_contract.DEFAULT_TRAIN_DURATIONS,
            source_contract.DEFAULT_TRAIN_EVENTS,
        )
        inner_held_true_events = base.filter_inner_held_true_events(
            all_true_events,
            inner_held_record_ids=inner_held_record_ids,
            outer_held_record_ids=outer_held_record_ids,
        )
        del all_true_events
        partition_evidence = base.build_partition_evidence(
            inner_train_patient_ids=partition.inner_train_patients,
            inner_held_patient_ids=partition.inner_held_patients,
            outer_held_patient_ids=partition.outer_held_patients,
            inner_held_record_ids=tuple(sorted(inner_held_record_ids)),
            outer_held_record_ids=tuple(sorted(outer_held_record_ids)),
            sampled_rows=fine_plan.plan.row_indices,
            scored_rows=scored.row_indices,
            scored_record_ids=tuple(str(value) for value in scored.record_codes),
            scored_source_sha256=scored.source_sha256,
            inner_held_true_events=inner_held_true_events,
        )
        threshold_started = time.perf_counter()
        threshold, alarm, grid, metrics = base._select_inner_diagnostic_threshold(
            store,
            scored.row_indices,
            scored.probabilities,
            inner_held_true_events,
        )
        threshold_elapsed = time.perf_counter() - threshold_started
        pareto = compare_pareto_diagnostics(grid, teacher_reference["threshold_grid"])
        source_snapshot = source.snapshot()

        torch.save(model.state_dict(), staging / "model_state.pt")
        _write_npy(staging / "row_indices.i64.npy", np.asarray(scored.row_indices, dtype="<i8"))
        _write_npy(
            staging / "probabilities.f32.npy", np.asarray(scored.probabilities, dtype="<f4")
        )
        _write_npy(
            staging / "mining_negative_rows.i64.npy",
            np.asarray(mined_scores.row_indices, dtype="<i8"),
        )
        _write_npy(
            staging / "mining_probabilities.f32.npy",
            np.asarray(mined_scores.probabilities, dtype="<f4"),
        )
        _write_npy(
            staging / "hard_negative_rows.i64.npy",
            np.asarray(fine_plan.hard_negative_rows, dtype="<i8"),
        )
        _write_npy(
            staging / "background_negative_rows.i64.npy",
            np.asarray(fine_plan.background_negative_rows, dtype="<i8"),
        )
        resource = monitor.finish()
        diagnostic_gate = base.assess_diagnostic_gate(
            selected_metrics=threshold["selected_metrics"], resource=resource
        )
        code_at_end = _hash_declared(frozen.code_paths)
        source_at_end = _hash_declared(frozen.source_paths)
        drift = (
            code_at_end != dict(frozen.code_sha256_at_start)
            or source_at_end != dict(frozen.source_sha256_at_start)
            or _sha256(base.DEFAULT_FALLBACK_MANIFEST)
            != frozen.trusted_cache_manifest_sha256
        )
        if drift:
            raise RuntimeError("hard-negative diagnostic code/source drift detected")
        diagnostic_reference = {
            "schema_version": "cnn_transformer_hard_negative_reference_v2",
            "teacher": teacher_evidence,
            "teacher_selected_metrics": teacher_reference["selected_metrics"],
            "same_inner_pareto_comparison": pareto,
            "formal_xgboost_comparison_status": "not_evaluated_single_inner_diagnostic",
            "same_inner_repeated_tuning_warning": True,
        }
        result = base.make_unified_diagnostic_result(
            model_config=asdict(model.config),
            parameter_count=model.parameter_count,
            training=training,
            threshold=threshold,
            alarm_config=asdict(alarm),
            model_metrics=metrics,
            threshold_grid=grid,
            diagnostic_gate=diagnostic_gate,
            resource=resource,
            source={**source_evidence, "snapshot": source_snapshot},
            partition_evidence=partition_evidence,
            diagnostic_reference=diagnostic_reference,
            phase_timing={
                "mining_elapsed_seconds": mining_elapsed,
                "training_elapsed_seconds": training_elapsed,
                "scoring_elapsed_seconds": scoring_elapsed,
                "threshold_evaluation_elapsed_seconds": threshold_elapsed,
                "scored_decisions": int(scored.row_indices.size),
                "end_to_end_scoring_decisions_per_second": float(
                    scored.row_indices.size / scoring_elapsed
                ),
            },
            provenance={
                "code_sha256_at_start": dict(frozen.code_sha256_at_start),
                "source_sha256_at_start": dict(frozen.source_sha256_at_start),
                "trusted_cache_manifest_sha256": frozen.trusted_cache_manifest_sha256,
                "code_sha256_at_end": code_at_end,
                "source_sha256_at_end": source_at_end,
                "drift_detected": False,
            },
            elapsed_seconds=time.perf_counter() - started,
        )
        result.update(
            {
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "promotion_status": "same_inner_repeated_tuning_never_promotable",
                "decision": "controlled_stop_no_outer_access",
                "exploration_conclusion": (
                    "joint_gate_passed_requires_independent_inner_confirmation"
                    if diagnostic_gate["all_required_passed"]
                    else "pareto_improved_but_joint_gate_failed"
                    if pareto["pareto_improved"]
                    else "controlled_reject_no_pareto_improvement"
                ),
                "base_sampling_config": asdict(sampling),
                "base_plan_evidence": base_plan_evidence,
                "mining": dict(mined_scores.audit),
                "fine_tune_config": asdict(fine_config),
                "fine_tune_plan": dict(fine_plan.audit),
                "freeze_audit": freeze_audit,
                "warm_start_teacher": teacher_evidence,
                "same_inner_teacher_reference": teacher_reference,
                "same_inner_pareto_comparison": pareto,
                "runtime": _runtime(),
            }
        )
        _write_json(staging / "result.json", result)
        artifacts = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": "cnn_transformer_hard_negative_inner_artifact_v2",
            "scope": result["scope"],
            "promotable": False,
            "decision": result["decision"],
            "exploration_conclusion": result["exploration_conclusion"],
            "diagnostic_gate": diagnostic_gate,
            "pareto_improved": pareto["pareto_improved"],
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "resource": resource,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "hard_negative_diagnostic_published",
            output=str(output),
            manifest_sha256=_sha256(output / "manifest.json"),
            decision=result["decision"],
            exploration_conclusion=result["exploration_conclusion"],
        )
        return result
    except BaseException as error:
        if resource is None and monitor._thread.is_alive():
            resource = monitor.finish()
        try:
            failure = build_failure_evidence_v3(
                frozen,
                error,
                code_paths=code_paths,
                source_paths=source_paths,
                resource=resource,
                elapsed_seconds=time.perf_counter() - started,
            )
            _write_json(staging / "failure.json", failure)
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
            _progress(
                "hard_negative_diagnostic_failed",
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
    parser.add_argument("--dry-run-contract", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.dry_run_contract:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return
    run(args.output_dir)


if __name__ == "__main__":
    main()
