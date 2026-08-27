"""One-shot frozen fold-0 confirmation of the ConvNeXt v7 artifact veto.

Models and calibrators are fit only from TUSZ-train source folds 1/2/3.  Fold 0
is opened once for the predeclared baseline, fixed-fusion, and fixed-veto
operating points.  No feature, weight, or threshold search is permitted.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence
import uuid

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection import (  # noqa: E402
    diagnose_tusz_convnext1d_episode_fusion_false_alarms_v6 as v6r,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_episode_artifact_veto_source_v7 as v7r,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_episode_notification_source_v4 as v4r,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_episode_ranker_mlp_source_v5 as v5r,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_artifact_veto_confirmation_v8 import (  # noqa: E402
    build_target_confirmation_gate_v8,
    fit_frozen_target_thresholds_v8,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_artifact_veto_v7 import (  # noqa: E402
    ARTIFACT_VETO_FEATURES_V7,
    apply_episode_artifact_veto_v7,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_notification_v4 import (  # noqa: E402
    EPISODE_NOTIFICATION_FEATURE_NAMES_V4,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_ranker_mlp_v5 import (  # noqa: E402
    EPISODE_MLP_FEATURE_NAMES_V5,
    augment_causal_episode_features_v5,
)
from Seizure_Detection.optimized_pipeline.convnext1d_oof_calibration_v1 import (  # noqa: E402
    PlattScalerV1,
    apply_platt_scaler_v1,
)


SOURCE_FOLDS = (1, 2, 3)
TARGET_FOLD = 0
SEED = 43
FROZEN_FUSION_THRESHOLD = v6r.FROZEN_THRESHOLD
EXPECTED_V6R1_MANIFEST_SHA256 = v7r.EXPECTED_V6R1_MANIFEST_SHA256
EXPECTED_V7_MANIFEST_SHA256 = (
    "2aa678c8c41a6edebfbdb29f9a70f8ee724dc8ccaece5d61bc3a2f155cfe86e4"
)
DEFAULT_V6R1_ROOT = v7r.DEFAULT_V6R1_ROOT
DEFAULT_V7_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_episode_ranker_mlp"
    / "source_artifact_veto_v7_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_episode_ranker_mlp"
    / "target_fold0_artifact_veto_confirmation_v8_seed43"
)
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024


_RUN_CONTRACT = {
    "schema_version": "convnext1d_episode_artifact_veto_fold0_contract_v8",
    "scope": "tusz_train_one_shot_frozen_fold0_confirmation_v8",
    "source_split": "train",
    "training_folds": list(SOURCE_FOLDS),
    "target_fold": TARGET_FOLD,
    "target_fold_access_authorized": True,
    "target_fold_used_for_fit": False,
    "target_fold_used_for_calibration": False,
    "target_fold_used_for_threshold": False,
    "target_metrics_used_for_selection": False,
    "predeclared_operating_points": [
        "raw_convnext_candidate_baseline",
        "fixed_v4_v5_fusion",
        "fixed_v4_v5_fusion_plus_v7_artifact_veto",
    ],
    "fusion_v4_logit_weight": v6r.FUSION_V4_LOGIT_WEIGHT,
    "fusion_v5_logit_weight": v6r.FUSION_V5_LOGIT_WEIGHT,
    "fusion_threshold": FROZEN_FUSION_THRESHOLD,
    "artifact_veto_features": list(ARTIFACT_VETO_FEATURES_V7),
    "artifact_veto_direction": "strict_upper_tail",
    "feature_search_allowed": False,
    "weight_search_allowed": False,
    "threshold_search_allowed": False,
    "notification_seconds": 1.0,
    "merge_gap_seconds": 0.0,
    "refractory_seconds": 30.0,
    "event_tolerance_seconds": 30.0,
    "transformer_probability_files_opened": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "dev_eval_accessed": False,
    "outer_held_accessed": False,
    "formal_nested_oof_authorized": False,
}


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, expected_sha256: str | None = None) -> object:
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"JSON fingerprint mismatch: {path}")
    return json.loads(raw.decode("utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.write_text(_canonical(value) + "\n", encoding="utf-8")


def _write_npy(path: Path, values: np.ndarray) -> None:
    with path.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)


def _progress(phase: str, **values: object) -> None:
    print(_canonical({"phase": phase, **values}), flush=True)


def build_dry_run_contract() -> dict[str, object]:
    return json.loads(_canonical(_RUN_CONTRACT))


def _resource_gate(resource: Mapping[str, object]) -> dict[str, object]:
    delta = int(resource["sampled_peak_rss_delta_bytes"])
    return {
        **dict(resource),
        "preferred_rss_delta_limit_bytes": PREFERRED_RSS_DELTA_BYTES,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
        "preferred_passed": bool(delta <= PREFERRED_RSS_DELTA_BYTES),
        "hard_passed": bool(delta < HARD_RSS_DELTA_BYTES),
        "passed": bool(delta < HARD_RSS_DELTA_BYTES),
    }


def _authenticate_v7(root: Path) -> tuple[Mapping[str, object], Mapping[str, object]]:
    manifest = _load_json(root / "manifest.json", EXPECTED_V7_MANIFEST_SHA256)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version")
        != "convnext1d_episode_artifact_veto_artifact_v7"
        or manifest.get("target_fold_accessed") is not False
        or manifest.get("promotable") is not False
        or manifest.get("dev_eval_accessed") is not False
        or manifest.get("outer_held_accessed") is not False
    ):
        raise ValueError("v7 source route manifest is invalid")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ValueError("v7 artifact hashes are missing")
    expected = artifacts.get("result.json")
    if not isinstance(expected, str) or _sha256(root / "result.json") != expected:
        raise ValueError("v7 result fingerprint mismatch")
    result = _load_json(root / "result.json")
    if (
        not isinstance(result, Mapping)
        or result.get("decision")
        != "source_gate_passed_posthoc_route_nonpromotable_v7"
        or not isinstance(result.get("gate"), Mapping)
        or result["gate"].get("passed_for_route_evidence") is not True
        or result.get("target_fold_accessed") is not False
    ):
        raise ValueError("v7 source route did not authorize frozen confirmation")
    return manifest, result


def _authenticate_source_result(
    root: Path,
    *,
    expected_manifest_sha256: str,
    expected_schema: str,
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    manifest = _load_json(root / "manifest.json", expected_manifest_sha256)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != expected_schema
        or manifest.get("source_split") != "train"
        or manifest.get("target_fold_accessed") is not False
        or manifest.get("dev_eval_accessed") is not False
        or manifest.get("outer_held_accessed") is not False
        or manifest.get("transformer_probability_files_opened") is not False
        or manifest.get("xgboost_accessed") is not False
        or manifest.get("tcn_accessed") is not False
    ):
        raise ValueError(f"source result contract mismatch: {root}")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ValueError("source result hashes are missing")
    expected = artifacts.get("result.json")
    if not isinstance(expected, str) or _sha256(root / "result.json") != expected:
        raise ValueError("source result fingerprint mismatch")
    result = _load_json(root / "result.json")
    if not isinstance(result, Mapping) or result.get("target_fold_accessed") is not False:
        raise ValueError("source result unexpectedly opened target")
    return manifest, result


def _target_v5_cache(*, axis: object, events: Sequence[object]) -> object:
    base = v4r._load_candidate_cache_v4(
        fold=TARGET_FOLD,
        cache_root=v4r.DEFAULT_V1_CACHE_ROOT,
        axis=axis,
        events=events,
        expected=v4r.TARGET_CACHE_SHA256[TARGET_FOLD],
    )
    augmented = augment_causal_episode_features_v5(
        row_indices=base.rows,
        record_codes=base.record_codes,
        v4_features=base.features,
        convnext_probabilities=base.convnext_probabilities,
    )
    result = replace(
        base,
        features=augmented.features,
        episode_ids=augmented.episode_ids,
        episode_start_mask=augmented.episode_start_mask,
        feature_audit={
            **dict(augmented.audit),
            "base_v4_audit": dict(base.feature_audit),
        },
    )
    del base, augmented
    gc.collect()
    return result


def _failure_publish(staging: Path, output: Path, error: BaseException) -> Path:
    if not staging.exists():
        return output
    _write_json(
        staging / "failure.json",
        {
            "schema_version": "convnext1d_episode_artifact_veto_fold0_failure_v8",
            "error_type": type(error).__name__,
            "error": str(error),
            "run_contract": build_dry_run_contract(),
        },
    )
    failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
    staging.replace(failed)
    return failed


def run_v8(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    v6r1_root: Path = DEFAULT_V6R1_ROOT,
    v7_root: Path = DEFAULT_V7_ROOT,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    v6r1_root = Path(v6r1_root).resolve()
    v7_root = Path(v7_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite fold0 confirmation: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    monitor = v4r.source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    try:
        code_sha256 = {
            "runner": _sha256(Path(__file__).resolve()),
            "core_module": _sha256(
                REPO_ROOT
                / "Seizure_Detection"
                / "optimized_pipeline"
                / "convnext1d_episode_artifact_veto_confirmation_v8.py"
            ),
            "core_tests": _sha256(
                REPO_ROOT
                / "tests"
                / "test_tusz_convnext1d_episode_artifact_veto_confirmation_v8.py"
            ),
            "runner_tests": _sha256(
                REPO_ROOT
                / "tests"
                / "test_evaluate_tusz_convnext1d_episode_artifact_veto_fold0_v8.py"
            ),
            "v7_runner_dependency": _sha256(Path(v7r.__file__).resolve()),
            "v6r1_runner_dependency": _sha256(Path(v6r.__file__).resolve()),
            "v4_runner_dependency": _sha256(Path(v4r.__file__).resolve()),
            "v5_runner_dependency": _sha256(Path(v5r.__file__).resolve()),
        }
        _progress("fold0_confirmation_source_authentication_started")
        v7_manifest, v7_result = _authenticate_v7(v7_root)
        v4_manifest, v4_result = _authenticate_source_result(
            v6r.DEFAULT_V4_ROOT,
            expected_manifest_sha256=v6r.EXPECTED_V4_MANIFEST_SHA256,
            expected_schema="convnext1d_episode_notification_artifact_v4",
        )
        v5_manifest, v5_result = _authenticate_source_result(
            v6r.DEFAULT_V5_ROOT,
            expected_manifest_sha256=v6r.EXPECTED_V5_MANIFEST_SHA256,
            expected_schema="convnext1d_episode_ranker_mlp_artifact_v5",
        )
        (
            _v6_manifest,
            alarm_rows,
            alarm_classes,
            alarm_folds,
            alarm_features,
            _v6_result,
        ) = v7r._authenticate_v6r1(v6r1_root)
        target_thresholds = fit_frozen_target_thresholds_v8(
            features=alarm_features,
            alarm_classes=alarm_classes,
            fold_codes=alarm_folds,
            feature_names=EPISODE_MLP_FEATURE_NAMES_V5,
        )
        threshold_audit = {
            "schema_version": "convnext1d_episode_artifact_veto_target_threshold_v8",
            "feature_names": list(target_thresholds.feature_names),
            "thresholds": list(target_thresholds.thresholds),
            "training_folds": list(target_thresholds.training_folds),
            "associated_training_alarms": target_thresholds.associated_training_alarms,
            "associated_training_alarm_rows_sha256": v7r._array_sha256(
                alarm_rows[alarm_classes != 0]
            ),
            "target_fold_rows_used": 0,
            "target_fold_outcomes_used": False,
        }
        source4 = v4_result.get("source")
        source5 = v5_result.get("source")
        if not isinstance(source4, Mapping) or not isinstance(source5, Mapping):
            raise ValueError("source result payload is missing")
        calibrator4 = PlattScalerV1(**dict(source4["oof_calibrator"]))
        calibrator5 = PlattScalerV1(**dict(source5["oof_calibrator"]))
        if EPISODE_MLP_FEATURE_NAMES_V5[: len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4)] != (
            EPISODE_NOTIFICATION_FEATURE_NAMES_V4
        ):
            raise RuntimeError("v4/v5 causal feature prefix drifted")

        with load_train_timeline_store(
            v4r.source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=v4r.source_contract.TIMELINE_SCHEMA_SHA256,
        ) as store:
            montage_by_record, train_audit_sha = v4r.v1._load_montage_codes_by_record_v1(
                store
            )
            montage_lookup = np.empty(len(store.records), dtype=np.uint8)
            for code, montage in montage_by_record.items():
                montage_lookup[int(code)] = np.uint8(montage)
            axes = {
                fold: v4r._load_fold_axis_v4(
                    fold=fold,
                    input_root=v4r.DEFAULT_INPUT_ROOT,
                    store=store,
                    montage_lookup=montage_lookup,
                )
                for fold in (*SOURCE_FOLDS, TARGET_FOLD)
            }
            partition_audit = v4r._validate_patient_isolation_v4(axes)
            all_events, events_by_fold, truth_audit = v4r._load_events_for_axes_v4(
                store, axes
            )
            del all_events
            source_caches = {
                fold: v5r._load_v5_cache(
                    fold=fold,
                    cache_root=v4r.DEFAULT_V1_CACHE_ROOT,
                    axis=axes[fold],
                    events=events_by_fold[fold],
                )
                for fold in SOURCE_FOLDS
            }
            source_v4_views = {
                fold: replace(
                    source_caches[fold],
                    features=source_caches[fold].features[
                        :, : len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4)
                    ],
                )
                for fold in SOURCE_FOLDS
            }
            _progress("fold0_confirmation_final_source_models_fitting")
            v4_outcome = v4r._fit_model_v4(SOURCE_FOLDS, source_v4_views)
            v5_outcome = v5r._fit_model_v5(SOURCE_FOLDS, source_caches)
            final_model_audit = {
                "v4": v4r._model_mapping(v4_outcome),
                "v5": v5r._model_mapping(v5_outcome),
                "target_fold_used_for_fit": False,
                "training_folds": list(SOURCE_FOLDS),
            }
            del source_v4_views, source_caches
            gc.collect()

            _progress("fold0_confirmation_target_opened_once")
            target_cache = _target_v5_cache(
                axis=axes[TARGET_FOLD],
                events=events_by_fold[TARGET_FOLD],
            )
            target_v4_features = target_cache.features[
                :, : len(EPISODE_NOTIFICATION_FEATURE_NAMES_V4)
            ]
            v4_raw = v4_outcome.model.predict_proba(
                target_v4_features, target_cache.montage_codes
            )
            v5_raw = v5_outcome.model.predict_proba(
                target_cache.features, target_cache.montage_codes
            )
            target_v4_scores = apply_platt_scaler_v1(v4_raw, calibrator4)
            target_v5_scores = apply_platt_scaler_v1(v5_raw, calibrator5)
            fused_scores = v6r.fixed_fusion_probabilities_v6(
                target_v4_scores, target_v5_scores
            )
            fusion_pulses = v4r.causal_single_notification_pulses_v4(
                scores=fused_scores,
                row_indices=target_cache.rows,
                record_codes=target_cache.record_codes,
                threshold=FROZEN_FUSION_THRESHOLD,
            )
            veto_pulses = apply_episode_artifact_veto_v7(
                notification_pulses=fusion_pulses,
                features=target_cache.features,
                feature_names=EPISODE_MLP_FEATURE_NAMES_V5,
                thresholds=target_thresholds.thresholds,
            )
            baseline_full = {
                TARGET_FOLD: v4r._full_decision(
                    target_cache,
                    axes[TARGET_FOLD],
                    np.ones(target_cache.rows.size, dtype=np.uint8),
                )
            }
            fusion_full = {
                TARGET_FOLD: v4r._full_decision(
                    target_cache, axes[TARGET_FOLD], fusion_pulses
                )
            }
            veto_full = {
                TARGET_FOLD: v4r._full_decision(
                    target_cache, axes[TARGET_FOLD], veto_pulses
                )
            }
            target_events = events_by_fold[TARGET_FOLD]
            baseline_metrics, target_rows, baseline_decisions = v4r._full_metrics_v4(
                store=store,
                folds=(TARGET_FOLD,),
                axes=axes,
                decisions=baseline_full,
                events=target_events,
                include_per_patient=False,
            )
            fusion_metrics, fusion_rows, fusion_decisions = v4r._full_metrics_v4(
                store=store,
                folds=(TARGET_FOLD,),
                axes=axes,
                decisions=fusion_full,
                events=target_events,
                include_per_patient=False,
            )
            target_metrics, veto_rows, veto_decisions = v4r._full_metrics_v4(
                store=store,
                folds=(TARGET_FOLD,),
                axes=axes,
                decisions=veto_full,
                events=target_events,
                include_per_patient=True,
            )
            if not (
                np.array_equal(target_rows, fusion_rows)
                and np.array_equal(target_rows, veto_rows)
            ):
                raise RuntimeError("fold0 operating-point axes disagree")
            baseline_projection = v4r._metric_projection(baseline_metrics)
            fusion_projection = v4r._metric_projection(fusion_metrics)
            target_projection = v4r._metric_projection(target_metrics)
            target_montage = v4r._montage_metrics_v4(
                folds=(TARGET_FOLD,),
                axes=axes,
                baseline=baseline_full,
                candidate=veto_full,
            )
            incremental_montage = v4r._montage_metrics_v4(
                folds=(TARGET_FOLD,),
                axes=axes,
                baseline=fusion_full,
                candidate=veto_full,
            )
            tcp_le = next(
                row for row in target_montage if row["montage"] == "02_tcp_le"
            )
            operating_gate = v4r.evaluate_episode_notification_gate_v4(
                baseline_event_sensitivity=float(
                    baseline_projection["event_sensitivity"]
                ),
                candidate_event_sensitivity=float(
                    target_projection["event_sensitivity"]
                ),
                baseline_false_alarms_per_hour=float(
                    baseline_projection["false_alarms_per_hour"]
                ),
                candidate_false_alarms_per_hour=float(
                    target_projection["false_alarms_per_hour"]
                ),
                candidate_duty_cycle=float(target_projection["duty_cycle"]),
                baseline_tcp_le_negative_fpr=float(
                    tcp_le["baseline_negative_fpr"]
                ),
                candidate_tcp_le_negative_fpr=float(
                    tcp_le["candidate_negative_fpr"]
                ),
            )
            resource = _resource_gate(monitor.finish())
            monitor_finished = True
            confirmation_gate = build_target_confirmation_gate_v8(
                fusion_detected_events=int(fusion_projection["detected_events"]),
                candidate_detected_events=int(target_projection["detected_events"]),
                fusion_false_alarms_per_hour=float(
                    fusion_projection["false_alarms_per_hour"]
                ),
                candidate_false_alarms_per_hour=float(
                    target_projection["false_alarms_per_hour"]
                ),
                target_operating_gate_passed=bool(operating_gate["passed"]),
                resource_gate_passed=bool(resource["passed"]),
            )
            decision = (
                "untouched_fold0_confirmation_pass_nonpromotable_v8"
                if confirmation_gate["passed"]
                else "controlled_reject_untouched_fold0_confirmation_failed_v8"
            )
            result = {
                "schema_version": "convnext1d_episode_artifact_veto_fold0_result_v8",
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "decision": decision,
                "baseline_metrics": baseline_projection,
                "fixed_fusion_metrics": fusion_projection,
                "metrics": target_projection,
                "baseline_event_metrics": baseline_metrics["event"],
                "fixed_fusion_event_metrics": fusion_metrics["event"],
                "event_metrics": target_metrics["event"],
                "operating_gate": operating_gate,
                "confirmation_gate": confirmation_gate,
                "montage_negative_window_metrics": target_montage,
                "incremental_montage_metrics": incremental_montage,
                "patient_distribution": v4r.v1.metric_runtime._patient_distribution(
                    target_metrics
                ),
                "threshold_audit": threshold_audit,
                "notification_audit": {
                    "target_candidate_rows": int(target_cache.rows.size),
                    "fixed_fusion_episode_notifications": int(
                        np.sum(fusion_pulses)
                    ),
                    "accepted_episode_notifications": int(np.sum(veto_pulses)),
                    "vetoed_episode_notifications": int(
                        np.sum(fusion_pulses - veto_pulses)
                    ),
                    "notifications_created": 0,
                },
                "final_model_audit": final_model_audit,
                "partition_audit": partition_audit,
                "truth_audit": truth_audit,
                "resource": resource,
                "target_fold_accessed": True,
                "target_fold_used_for_fit": False,
                "target_fold_used_for_calibration": False,
                "target_fold_used_for_threshold": False,
                "target_metrics_used_for_selection": False,
                "further_target_tuning_allowed": False,
                "formal_nested_oof_authorized": False,
                "promotable": False,
                "transformer_probability_files_opened": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "dev_eval_accessed": False,
                "outer_held_accessed": False,
                "v7_manifest_sha256": EXPECTED_V7_MANIFEST_SHA256,
                "v6r1_manifest_sha256": EXPECTED_V6R1_MANIFEST_SHA256,
                "v4_manifest_sha256": v6r.EXPECTED_V4_MANIFEST_SHA256,
                "v5_manifest_sha256": v6r.EXPECTED_V5_MANIFEST_SHA256,
                "train_audit_sha256": train_audit_sha,
                "timeline_schema_sha256": store.schema_sha256,
                "code_sha256": code_sha256,
                "elapsed_seconds": time.perf_counter() - started,
            }
            _write_npy(staging / "target_rows.i64.npy", target_rows.astype("<i8"))
            _write_npy(
                staging / "target_candidate_rows.i64.npy",
                target_cache.rows.astype("<i8"),
            )
            _write_npy(
                staging / "target_v4_scores.f32.npy", target_v4_scores.astype("<f4")
            )
            _write_npy(
                staging / "target_v5_scores.f32.npy", target_v5_scores.astype("<f4")
            )
            _write_npy(
                staging / "target_fused_scores.f32.npy", fused_scores.astype("<f4")
            )
            _write_npy(
                staging / "target_fusion_pulses.u8.npy", fusion_pulses.astype("u1")
            )
            _write_npy(
                staging / "target_veto_pulses.u8.npy", veto_pulses.astype("u1")
            )
            _write_npy(
                staging / "target_baseline_decisions.u8.npy",
                baseline_decisions.astype("u1"),
            )
            _write_npy(
                staging / "target_fusion_decisions.u8.npy",
                fusion_decisions.astype("u1"),
            )
            _write_npy(
                staging / "target_veto_decisions.u8.npy", veto_decisions.astype("u1")
            )
            _write_json(staging / "target_thresholds.json", threshold_audit)
            _write_json(staging / "final_models.json", final_model_audit)
            _write_json(staging / "result.json", result)

        artifacts = {
            path.name: _sha256(path)
            for path in sorted(staging.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema_version": "convnext1d_episode_artifact_veto_fold0_artifact_v8",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "decision": result["decision"],
            "result_sha256": artifacts["result.json"],
            "artifacts_sha256": artifacts,
            "input_manifest_sha256": {
                "v7": EXPECTED_V7_MANIFEST_SHA256,
                "v6r1": EXPECTED_V6R1_MANIFEST_SHA256,
                "v4": v6r.EXPECTED_V4_MANIFEST_SHA256,
                "v5": v6r.EXPECTED_V5_MANIFEST_SHA256,
            },
            "input_result_sha256": {
                "v7": v7_manifest["artifacts_sha256"]["result.json"],
                "v4": v4_manifest["artifacts_sha256"]["result.json"],
                "v5": v5_manifest["artifacts_sha256"]["result.json"],
            },
            "code_sha256": code_sha256,
            "resource": result["resource"],
            "target_fold_accessed": True,
            "target_fold_used_for_fit": False,
            "target_fold_used_for_threshold": False,
            "target_metrics_used_for_selection": False,
            "further_target_tuning_allowed": False,
            "formal_nested_oof_authorized": False,
            "promotable": False,
            "transformer_probability_files_opened": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "dev_eval_accessed": False,
            "outer_held_accessed": False,
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        _progress(
            "fold0_confirmation_complete",
            output=str(output),
            decision=result["decision"],
            manifest_sha256=_sha256(output / "manifest.json"),
        )
        return result
    except BaseException as error:
        failed = _failure_publish(staging, output, error)
        _progress(
            "fold0_confirmation_failed",
            failed_output=str(failed),
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not monitor_finished:
            monitor.finish()
        gc.collect()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--v6r1-root", type=Path, default=DEFAULT_V6R1_ROOT)
    parser.add_argument("--v7-root", type=Path, default=DEFAULT_V7_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        print(json.dumps(build_dry_run_contract(), indent=2, sort_keys=True))
        return 0
    result = run_v8(
        args.output,
        v6r1_root=args.v6r1_root,
        v7_root=args.v7_root,
    )
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "baseline_metrics": result["baseline_metrics"],
                "fixed_fusion_metrics": result["fixed_fusion_metrics"],
                "metrics": result["metrics"],
                "confirmation_gate": result["confirmation_gate"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
