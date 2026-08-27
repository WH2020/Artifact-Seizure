"""Evaluate a two-feature causal artifact veto on sealed TUSZ train source folds.

This is route evidence, not a promotable model result: the two feature families
were selected after the v6 source false-alarm attribution.  Each numerical
threshold is nevertheless fit leave-one-source-fold-out, and fold 0 remains
sealed.
"""

from __future__ import annotations

import argparse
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
    train_tusz_convnext1d_episode_notification_source_v4 as v4r,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_episode_ranker_mlp_source_v5 as v5r,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_artifact_veto_v7 import (  # noqa: E402
    ARTIFACT_VETO_FEATURES_V7,
    apply_episode_artifact_veto_v7,
    fit_leave_one_fold_thresholds_v7,
)
from Seizure_Detection.optimized_pipeline.convnext1d_episode_ranker_mlp_v5 import (  # noqa: E402
    EPISODE_MLP_FEATURE_NAMES_V5,
)


SOURCE_FOLDS = (1, 2, 3)
TARGET_FOLD = 0
SEED = 43
EXPECTED_V6R1_MANIFEST_SHA256 = (
    "8b2b57f674215314c59b9ea50dbf66aa52078463898c101f4d6d88eafba508e8"
)
DEFAULT_V6R1_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_episode_ranker_mlp"
    / "fusion_false_alarm_attribution_v6r1_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_episode_ranker_mlp"
    / "source_artifact_veto_v7_seed43"
)
TARGET_CACHE_SHA256: dict[int, dict[str, str]] = {}
PREFERRED_RSS_DELTA_BYTES = 480 * 1024 * 1024
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024


_RUN_CONTRACT = {
    "schema_version": "convnext1d_episode_artifact_veto_contract_v7",
    "scope": "train_only_source_nested_artifact_veto_route_v7",
    "source_split": "train",
    "source_folds": list(SOURCE_FOLDS),
    "target_fold": TARGET_FOLD,
    "target_fold_accessed": False,
    "fixed_fusion_v4_logit_weight": v6r.FUSION_V4_LOGIT_WEIGHT,
    "fixed_fusion_v5_logit_weight": v6r.FUSION_V5_LOGIT_WEIGHT,
    "fixed_fusion_threshold": v6r.FROZEN_THRESHOLD,
    "artifact_veto_features": list(ARTIFACT_VETO_FEATURES_V7),
    "artifact_veto_direction": "strict_upper_tail",
    "leave_one_fold_threshold_fit": True,
    "posthoc_feature_route": True,
    "model_training_allowed": False,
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
    "promotable": False,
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


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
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


def _authenticate_v6r1(
    root: Path,
) -> tuple[
    Mapping[str, object],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Mapping[str, object],
]:
    manifest = _load_json(root / "manifest.json", EXPECTED_V6R1_MANIFEST_SHA256)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version")
        != "convnext1d_episode_fusion_false_alarm_artifact_v6"
        or manifest.get("source_split") != "train"
        or manifest.get("target_fold_accessed") is not False
        or manifest.get("promotable") is not False
        or manifest.get("transformer_probability_files_opened") is not False
        or manifest.get("xgboost_accessed") is not False
        or manifest.get("tcn_accessed") is not False
        or manifest.get("dev_eval_accessed") is not False
        or manifest.get("outer_held_accessed") is not False
    ):
        raise ValueError("v6r1 attribution contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ValueError("v6r1 artifact hashes are missing")
    required = (
        "alarm_rows.i64.npy",
        "alarm_class.u8.npy",
        "alarm_fold.i8.npy",
        "alarm_features.f32.npy",
        "feature_names.json",
        "result.json",
    )
    for name in required:
        expected = artifacts.get(name)
        path = root / name
        if not isinstance(expected, str) or _sha256(path) != expected:
            raise ValueError(f"v6r1 artifact fingerprint mismatch: {name}")
    rows = np.load(root / "alarm_rows.i64.npy", mmap_mode="r", allow_pickle=False)
    classes = np.load(root / "alarm_class.u8.npy", mmap_mode="r", allow_pickle=False)
    folds = np.load(root / "alarm_fold.i8.npy", mmap_mode="r", allow_pickle=False)
    features = np.load(
        root / "alarm_features.f32.npy", mmap_mode="r", allow_pickle=False
    )
    feature_payload = _load_json(root / "feature_names.json")
    result = _load_json(root / "result.json")
    if not isinstance(feature_payload, Mapping) or not isinstance(result, Mapping):
        raise ValueError("v6r1 JSON payload is invalid")
    feature_names = tuple(feature_payload.get("feature_names", ()))
    if (
        rows.dtype != np.dtype("<i8")
        or rows.ndim != 1
        or rows.size == 0
        or np.unique(rows).size != rows.size
        or classes.dtype != np.dtype("u1")
        or classes.shape != rows.shape
        or not np.isin(classes, [0, 1, 2]).all()
        or folds.dtype != np.dtype("i1")
        or folds.shape != rows.shape
        or not np.isin(folds, SOURCE_FOLDS).all()
        or features.dtype != np.dtype("<f4")
        or features.shape != (rows.size, len(feature_names))
        or feature_names != EPISODE_MLP_FEATURE_NAMES_V5
    ):
        raise ValueError("v6r1 alarm attribution axis is invalid")
    return manifest, rows, classes, folds, features, result


def _failure_publish(staging: Path, output: Path, error: BaseException) -> Path:
    if not staging.exists():
        return output
    _write_json(
        staging / "failure.json",
        {
            "schema_version": "convnext1d_episode_artifact_veto_failure_v7",
            "error_type": type(error).__name__,
            "error": str(error),
            "run_contract": build_dry_run_contract(),
        },
    )
    failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
    staging.replace(failed)
    return failed


def run_v7(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    v6r1_root: Path = DEFAULT_V6R1_ROOT,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    v6r1_root = Path(v6r1_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite v7 artifact veto: {output}")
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
                / "convnext1d_episode_artifact_veto_v7.py"
            ),
            "core_tests": _sha256(
                REPO_ROOT / "tests" / "test_tusz_convnext1d_episode_artifact_veto_v7.py"
            ),
            "runner_tests": _sha256(
                REPO_ROOT
                / "tests"
                / "test_train_tusz_convnext1d_episode_artifact_veto_source_v7.py"
            ),
            "v6r1_runner_dependency": _sha256(Path(v6r.__file__).resolve()),
            "v4_runner_dependency": _sha256(Path(v4r.__file__).resolve()),
            "v5_runner_dependency": _sha256(Path(v5r.__file__).resolve()),
        }
        _progress("artifact_veto_authentication_started")
        (
            v6_manifest,
            alarm_rows,
            alarm_classes,
            alarm_folds,
            alarm_features,
            v6_result,
        ) = _authenticate_v6r1(v6r1_root)
        thresholds_by_fold = {
            fold: fit_leave_one_fold_thresholds_v7(
                features=alarm_features,
                alarm_classes=alarm_classes,
                fold_codes=alarm_folds,
                feature_names=EPISODE_MLP_FEATURE_NAMES_V5,
                held_fold=fold,
            )
            for fold in SOURCE_FOLDS
        }
        threshold_audit = {
            str(fold): {
                "held_fold": fold,
                "training_folds": list(thresholds_by_fold[fold].training_folds),
                "associated_training_alarms": thresholds_by_fold[
                    fold
                ].associated_training_alarms,
                "feature_names": list(ARTIFACT_VETO_FEATURES_V7),
                "thresholds": list(thresholds_by_fold[fold].thresholds),
                "associated_training_alarm_rows_sha256": _array_sha256(
                    alarm_rows[(alarm_folds != fold) & (alarm_classes != 0)]
                ),
                "held_fold_outcomes_used": False,
            }
            for fold in SOURCE_FOLDS
        }

        _, v4_rows, v4_scores = v6r._authenticate_input(
            v6r.DEFAULT_V4_ROOT,
            expected_manifest_sha256=v6r.EXPECTED_V4_MANIFEST_SHA256,
            expected_schema="convnext1d_episode_notification_artifact_v4",
        )
        _, v5_rows, v5_scores = v6r._authenticate_input(
            v6r.DEFAULT_V5_ROOT,
            expected_manifest_sha256=v6r.EXPECTED_V5_MANIFEST_SHA256,
            expected_schema="convnext1d_episode_ranker_mlp_artifact_v5",
        )
        if not np.array_equal(v4_rows, v5_rows):
            raise ValueError("v4/v5 source candidate axes differ")
        fused_scores = v6r.fixed_fusion_probabilities_v6(v4_scores, v5_scores)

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
                for fold in SOURCE_FOLDS
            }
            partition_audit = v4r._validate_patient_isolation_v4(axes)
            source_events, events_by_fold, truth_audit = v4r._load_events_for_axes_v4(
                store, axes
            )
            caches = {
                fold: v5r._load_v5_cache(
                    fold=fold,
                    cache_root=v4r.DEFAULT_V1_CACHE_ROOT,
                    axis=axes[fold],
                    events=events_by_fold[fold],
                )
                for fold in SOURCE_FOLDS
            }
            base_pulses: dict[int, np.ndarray] = {}
            veto_pulses: dict[int, np.ndarray] = {}
            veto_audit: dict[str, object] = {}
            for fold in SOURCE_FOLDS:
                positions = np.searchsorted(v4_rows, caches[fold].rows)
                if not np.array_equal(v4_rows[positions], caches[fold].rows):
                    raise RuntimeError("fold candidate rows do not map to fusion axis")
                fold_scores = fused_scores[positions]
                base = v4r.causal_single_notification_pulses_v4(
                    scores=fold_scores,
                    row_indices=caches[fold].rows,
                    record_codes=caches[fold].record_codes,
                    threshold=v6r.FROZEN_THRESHOLD,
                )
                candidate = apply_episode_artifact_veto_v7(
                    notification_pulses=base,
                    features=caches[fold].features,
                    feature_names=EPISODE_MLP_FEATURE_NAMES_V5,
                    thresholds=thresholds_by_fold[fold].thresholds,
                )
                base_pulses[fold] = base
                veto_pulses[fold] = candidate
                veto_audit[str(fold)] = {
                    "candidate_rows": int(base.size),
                    "base_episode_notifications": int(np.sum(base)),
                    "accepted_episode_notifications": int(np.sum(candidate)),
                    "vetoed_episode_notifications": int(np.sum(base - candidate)),
                    "notifications_created": 0,
                    "threshold_training_folds": list(
                        thresholds_by_fold[fold].training_folds
                    ),
                }

            baseline_full = {
                fold: v4r._full_decision(
                    caches[fold],
                    axes[fold],
                    np.ones(caches[fold].rows.size, dtype=np.uint8),
                )
                for fold in SOURCE_FOLDS
            }
            fusion_full = {
                fold: v4r._full_decision(caches[fold], axes[fold], base_pulses[fold])
                for fold in SOURCE_FOLDS
            }
            veto_full = {
                fold: v4r._full_decision(caches[fold], axes[fold], veto_pulses[fold])
                for fold in SOURCE_FOLDS
            }
            fusion_metrics, fusion_rows, fusion_decisions = v4r._full_metrics_v4(
                store=store,
                folds=SOURCE_FOLDS,
                axes=axes,
                decisions=fusion_full,
                events=source_events,
                include_per_patient=False,
            )
            source_metrics, source_rows, source_decisions = v4r._full_metrics_v4(
                store=store,
                folds=SOURCE_FOLDS,
                axes=axes,
                decisions=veto_full,
                events=source_events,
                include_per_patient=True,
            )
            if not np.array_equal(fusion_rows, source_rows):
                raise RuntimeError("v7 full metric axes drifted")
            fusion_projection = v4r._metric_projection(fusion_metrics)
            source_projection = v4r._metric_projection(source_metrics)
            expected_v6_metrics = v6_result.get("metrics")
            if not isinstance(expected_v6_metrics, Mapping) or any(
                not math.isclose(
                    float(fusion_projection[key]),
                    float(expected_v6_metrics[key]),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                for key in (
                    "event_sensitivity",
                    "false_alarms_per_hour",
                    "duty_cycle",
                )
            ):
                raise RuntimeError("recomputed fusion metrics disagree with v6r1")
            source_montage = v4r._montage_metrics_v4(
                folds=SOURCE_FOLDS,
                axes=axes,
                baseline=baseline_full,
                candidate=veto_full,
            )
            tcp_le_row = next(
                row for row in source_montage if row["montage"] == "02_tcp_le"
            )
            gate = v4r.evaluate_episode_notification_gate_v4(
                baseline_event_sensitivity=float(
                    v4r.SOURCE_CONVNEXT_BASELINE["event_sensitivity"]
                ),
                candidate_event_sensitivity=float(
                    source_projection["event_sensitivity"]
                ),
                baseline_false_alarms_per_hour=float(
                    v4r.SOURCE_CONVNEXT_BASELINE["false_alarms_per_hour"]
                ),
                candidate_false_alarms_per_hour=float(
                    source_projection["false_alarms_per_hour"]
                ),
                candidate_duty_cycle=float(source_projection["duty_cycle"]),
                baseline_tcp_le_negative_fpr=float(
                    tcp_le_row["baseline_negative_fpr"]
                ),
                candidate_tcp_le_negative_fpr=float(
                    tcp_le_row["candidate_negative_fpr"]
                ),
            )
            source_resource = _resource_gate(monitor.finish())
            monitor_finished = True
            gate = {
                **gate,
                "schema_version": "convnext1d_episode_artifact_veto_gate_v7",
                "posthoc_feature_route": True,
                "promotable": False,
                "passed_for_route_evidence": bool(gate["passed"]),
                "passed_for_formal_promotion": False,
            }
            result = {
                "schema_version": "convnext1d_episode_artifact_veto_result_v7",
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "decision": (
                    "source_gate_passed_posthoc_route_nonpromotable_v7"
                    if gate["passed"]
                    else "controlled_reject_source_gate_failed_v7"
                ),
                "metrics": source_projection,
                "fixed_fusion_metrics": fusion_projection,
                "incremental_vs_fixed_fusion": {
                    "detected_event_change": int(
                        source_projection["detected_events"]
                        - fusion_projection["detected_events"]
                    ),
                    "event_sensitivity_change": float(
                        source_projection["event_sensitivity"]
                        - fusion_projection["event_sensitivity"]
                    ),
                    "false_alarms_per_hour_change": float(
                        source_projection["false_alarms_per_hour"]
                        - fusion_projection["false_alarms_per_hour"]
                    ),
                    "false_alarm_reduction_fraction": float(
                        1.0
                        - source_projection["false_alarms_per_hour"]
                        / fusion_projection["false_alarms_per_hour"]
                    ),
                },
                "gate": gate,
                "montage_negative_window_metrics": source_montage,
                "threshold_audit": threshold_audit,
                "veto_audit": veto_audit,
                "patient_distribution": v4r.v1.metric_runtime._patient_distribution(
                    source_metrics
                ),
                "partition_audit": partition_audit,
                "truth_audit": truth_audit,
                "resource": source_resource,
                "route_limitations": {
                    "feature_route_selected_after_v6_source_attribution": True,
                    "held_fold_thresholds_are_fold_isolated": True,
                    "untouched_validation_opened": False,
                    "formal_acceptance": False,
                    "recommended_next_step": (
                        "freeze the two-feature route before any untouched validation"
                    ),
                },
                "target": None,
                "target_fold_accessed": False,
                "formal_nested_oof_authorized": False,
                "promotable": False,
                "transformer_probability_files_opened": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "dev_eval_accessed": False,
                "outer_held_accessed": False,
                "v6r1_manifest_sha256": EXPECTED_V6R1_MANIFEST_SHA256,
                "train_audit_sha256": train_audit_sha,
                "timeline_schema_sha256": store.schema_sha256,
                "code_sha256": code_sha256,
                "elapsed_seconds": time.perf_counter() - started,
            }
            _write_npy(staging / "source_rows.i64.npy", source_rows.astype("<i8"))
            _write_npy(
                staging / "source_fixed_fusion_decisions.u8.npy",
                fusion_decisions.astype("u1"),
            )
            _write_npy(
                staging / "source_artifact_veto_decisions.u8.npy",
                source_decisions.astype("u1"),
            )
            _write_json(staging / "thresholds.json", threshold_audit)
            _write_json(staging / "result.json", result)

        artifact_names = sorted(path.name for path in staging.iterdir() if path.is_file())
        artifacts_sha256 = {name: _sha256(staging / name) for name in artifact_names}
        manifest = {
            "schema_version": "convnext1d_episode_artifact_veto_artifact_v7",
            "scope": _RUN_CONTRACT["scope"],
            "source_split": "train",
            "decision": result["decision"],
            "result_sha256": artifacts_sha256["result.json"],
            "thresholds_sha256": artifacts_sha256["thresholds.json"],
            "artifacts_sha256": artifacts_sha256,
            "input_manifest_sha256": {
                "v6r1": EXPECTED_V6R1_MANIFEST_SHA256,
                "v4": v6r.EXPECTED_V4_MANIFEST_SHA256,
                "v5": v6r.EXPECTED_V5_MANIFEST_SHA256,
            },
            "input_v6r1_result_sha256": v6_manifest["artifacts_sha256"][
                "result.json"
            ],
            "code_sha256": code_sha256,
            "resource": result["resource"],
            "target_fold_accessed": False,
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
            "artifact_veto_complete",
            output=str(output),
            decision=result["decision"],
            manifest_sha256=_sha256(output / "manifest.json"),
        )
        return result
    except BaseException as error:
        failed = _failure_publish(staging, output, error)
        _progress(
            "artifact_veto_failed",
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
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        print(json.dumps(build_dry_run_contract(), indent=2, sort_keys=True))
        return 0
    result = run_v7(args.output, v6r1_root=args.v6r1_root)
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "metrics": result["metrics"],
                "gate": result["gate"],
                "target_fold_accessed": result["target_fold_accessed"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
