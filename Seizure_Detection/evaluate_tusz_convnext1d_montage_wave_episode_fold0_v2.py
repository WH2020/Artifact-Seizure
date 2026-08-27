"""Evaluate strict-causal episode persistence over montage-wave v1 scores.

This is a train-only, same-fold, non-promotable diagnostic.  All models and
calibrators come from source inner folds 1/2/3 in the authenticated v1 result.
Only the v2 operating threshold is re-frozen on source nested OOF scores before
one evaluation on inner fold 0.  No waveform, Transformer, XGBoost, or TCN file
is opened.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence
import uuid

import numpy as np

from Seizure_Detection import (
    train_tusz_convnext1d_montage_wave_confirmation_fold0_v1 as v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_confirmation_v1 import (
    FrozenMontageWaveLinearConfirmerV1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_episode_v2 import (
    causal_candidate_episode_max_v2,
    count_positive_runs_v2,
)
from Seizure_Detection.optimized_pipeline.convnext1d_oof_calibration_v1 import (
    PlattScalerV1,
    apply_platt_scaler_v1,
    probability_quantile_grid_v1,
    select_threshold_metric_v1,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTER_FOLD = 2
TARGET_INNER_FOLD = 0
SOURCE_INNER_FOLDS = (1, 2, 3)
THRESHOLD_QUANTILE_POINTS = 17
EXPECTED_V1_MANIFEST_SHA256 = (
    "12a9c8c43bb3a18609126741b51a21f410c0ba0ec25db082a9ce3afdb20662fc"
)
DEFAULT_V1_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_montage_wave_confirmation"
    / "outer2_inner0_wave_confirmation_v1_seed43"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_montage_wave_confirmation"
    / "outer2_inner0_episode_persistence_v2_seed43"
)


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


_RUN_CONTRACT = {
    "schema_version": "convnext1d_montage_wave_episode_run_contract_v2",
    "scope": "train_only_outer2_inner0_montage_wave_episode_diagnostic_v2",
    "source_split": "train",
    "outer_fold": OUTER_FOLD,
    "target_inner_fold": TARGET_INNER_FOLD,
    "source_inner_folds": list(SOURCE_INNER_FOLDS),
    "input_stage": "montage_wave_confirmation_v1",
    "method": "strict_causal_candidate_episode_running_max_v2",
    "source_inner_oof_for_threshold": True,
    "target_fold_used_for_fit": False,
    "target_fold_used_for_threshold": False,
    "backfill_past_outputs": False,
    "candidate_can_create_new_alarms": False,
    "waveforms_opened": False,
    "model_checkpoints_opened": False,
    "transformer_accessed": False,
    "transformer_probability_files_opened": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "outer_held_accessed": False,
    "dev_eval_accessed": False,
    "future_dependency_samples_added": 0,
    "same_fold_posthoc_diagnostic": True,
    "promotable": False,
}


def build_dry_run_contract() -> dict[str, object]:
    return json.loads(_canonical(_RUN_CONTRACT))


@dataclass(frozen=True)
class _SourceCacheV2:
    fold: int
    positions: np.ndarray
    rows: np.ndarray
    features: np.ndarray
    montage_codes: np.ndarray


def _authenticate_v1(
    root: Path,
) -> tuple[Mapping[str, object], Mapping[str, object], Mapping[str, object]]:
    manifest = v1._load_json(root / "manifest.json", EXPECTED_V1_MANIFEST_SHA256)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version")
        != "convnext1d_montage_wave_confirmation_artifact_v1"
        or manifest.get("promotable") is not False
    ):
        raise ValueError("v1 waveform manifest contract mismatch")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ValueError("v1 artifact hash map is missing")
    result_path = root / "result.json"
    result_sha = v1._sha256(result_path)
    if result_sha != artifacts.get("result.json") or result_sha != manifest.get(
        "result_sha256"
    ):
        raise ValueError("v1 result fingerprint mismatch")
    result = v1._load_json(result_path)
    contract = result.get("run_contract") if isinstance(result, Mapping) else None
    if (
        not isinstance(result, Mapping)
        or result.get("schema_version")
        != "convnext1d_montage_wave_confirmation_result_v1"
        or result.get("stage_a_passed") is not False
        or result.get("promotable") is not False
        or not isinstance(contract, Mapping)
        or contract.get("source_split") != "train"
        or contract.get("target_fold_used_for_fit") is not False
        or contract.get("target_fold_used_for_threshold") is not False
        or contract.get("transformer_accessed") is not False
        or contract.get("dev_eval_accessed") is not False
        or contract.get("outer_held_accessed") is not False
    ):
        raise ValueError("v1 result isolation contract mismatch")
    return manifest, result, artifacts


def _used_array(
    root: Path,
    artifacts: Mapping[str, object],
    filename: str,
    *,
    mmap: bool = True,
) -> np.ndarray:
    path = root / filename
    if v1._sha256(path) != artifacts.get(filename):
        raise ValueError(f"v1 artifact fingerprint mismatch: {filename}")
    return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)


def _load_source_cache_v2(
    *,
    root: Path,
    artifacts: Mapping[str, object],
    fold: int,
    data: v1._FoldDataV1,
    candidate_decisions: np.ndarray,
) -> _SourceCacheV2:
    positions = np.flatnonzero(np.asarray(candidate_decisions) == 1).astype(np.int64)
    rows = _used_array(root, artifacts, f"fold{fold}_candidate_rows.i64.npy")
    features = _used_array(
        root, artifacts, f"fold{fold}_candidate_features.f32.npy"
    )
    montage = _used_array(root, artifacts, f"fold{fold}_candidate_montage.u8.npy")
    if (
        rows.dtype != np.dtype("<i8")
        or rows.shape != (positions.size,)
        or not np.array_equal(rows, data.rows[positions])
        or features.dtype != np.dtype("<f4")
        or features.shape != (positions.size, 49)
        or montage.dtype != np.dtype("u1")
        or montage.shape != (positions.size,)
        or not np.array_equal(montage, data.montage_codes[positions])
    ):
        raise ValueError(f"v1 source feature cache mismatch for fold {fold}")
    return _SourceCacheV2(
        fold=fold,
        positions=positions,
        rows=rows,
        features=features,
        montage_codes=montage,
    )


def _model_from_mapping(payload: Mapping[str, object]) -> FrozenMontageWaveLinearConfirmerV1:
    return FrozenMontageWaveLinearConfirmerV1(
        feature_names=tuple(str(value) for value in payload["feature_names"]),
        centers_by_montage=tuple(
            tuple(float(value) for value in row)
            for row in payload["centers_by_montage"]
        ),
        scales_by_montage=tuple(
            tuple(float(value) for value in row)
            for row in payload["scales_by_montage"]
        ),
        weights=tuple(float(value) for value in payload["weights"]),
        bias=float(payload["bias"]),
        l2=float(payload["l2"]),
        iterations=int(payload["iterations"]),
        objective=float(payload["objective"]),
        training_rows=int(payload["training_rows"]),
        positive_rows=int(payload["positive_rows"]),
    )


def _platt_from_mapping(payload: Mapping[str, object]) -> PlattScalerV1:
    return PlattScalerV1(
        slope=float(payload["slope"]),
        intercept=float(payload["intercept"]),
        epsilon=float(payload["epsilon"]),
        l2=float(payload["l2"]),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        training_rows=int(payload["training_rows"]),
        positive_rows=int(payload["positive_rows"]),
        objective=float(payload["objective"]),
    )


def _close_mmaps(values: Sequence[np.ndarray]) -> None:
    for value in values:
        mmap = getattr(value, "_mmap", None)
        if mmap is not None:
            mmap.close()


def run_v2(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    v1_root: Path = DEFAULT_V1_ROOT,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    root = Path(v1_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite episode v2 output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    monitor = v1.source_contract._PeakRSSMonitor()
    monitor.__enter__()
    monitor_finished = False
    opened: list[np.ndarray] = []
    try:
        manifest, prior, artifacts = _authenticate_v1(root)
        authenticated = {
            fold: v1._authenticate_convnext_fold_v1(v1.DEFAULT_INPUT_ROOT, fold)
            for fold in range(4)
        }
        with load_train_timeline_store(
            v1.source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=v1.source_contract.TIMELINE_SCHEMA_SHA256,
        ) as store:
            montage_by_record, train_audit_sha = v1._load_montage_codes_by_record_v1(
                store
            )
            data = {
                fold: v1._fold_data_v1(
                    authenticated[fold],
                    store=store,
                    montage_codes_by_record=montage_by_record,
                )
                for fold in range(4)
            }
            patients_by_fold = {
                fold: {int(value) for value in np.unique(data[fold].patient_codes)}
                for fold in range(4)
            }
            partition = v1.validate_wave_partition_v1(
                target_fold=TARGET_INNER_FOLD,
                source_folds=SOURCE_INNER_FOLDS,
                patient_codes_by_fold=patients_by_fold,
            )
            _events, events_by_fold, truth_audit = v1._selected_events_v1(store, data)
            (
                candidate_probabilities,
                candidate_decisions,
                source_baseline,
                target_baseline,
                route_audit,
            ) = v1._build_convnext_candidate_routes_v1(
                store=store,
                data=data,
                events_by_fold=events_by_fold,
            )
            del candidate_probabilities
            for key in ("event_sensitivity", "false_alarms_per_hour", "duty_cycle"):
                if not math.isclose(
                    float(target_baseline[key]),
                    float(prior["convnext_candidate"]["target_projection"][key]),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise ValueError(f"v1 target baseline reproduction mismatch: {key}")

            caches = {
                fold: _load_source_cache_v2(
                    root=root,
                    artifacts=artifacts,
                    fold=fold,
                    data=data[fold],
                    candidate_decisions=candidate_decisions[fold],
                )
                for fold in SOURCE_INNER_FOLDS
            }
            opened.extend(
                value
                for cache in caches.values()
                for value in (cache.rows, cache.features, cache.montage_codes)
            )
            calibrator = _platt_from_mapping(prior["source_threshold"]["calibrator"])
            source_episode_scores: dict[int, np.ndarray] = {}
            source_scoring: dict[str, object] = {}
            for fold in SOURCE_INNER_FOLDS:
                model_payload = prior["nested_source_models"][str(fold)]["model"]
                model = _model_from_mapping(model_payload)
                raw = model.predict_proba(
                    caches[fold].features, caches[fold].montage_codes
                )
                calibrated = apply_platt_scaler_v1(raw, calibrator)
                full = np.zeros(data[fold].rows.size, dtype=np.float32)
                full[caches[fold].positions] = calibrated
                held = causal_candidate_episode_max_v2(
                    full, candidate_decisions[fold], data[fold].record_codes
                )
                source_episode_scores[fold] = held
                source_scoring[str(fold)] = {
                    "candidate_rows": int(caches[fold].rows.size),
                    "model_parameter_count": int(model.parameter_count),
                    "future_dependency_samples_added": 0,
                    "backfill_past_outputs": False,
                }
                del raw, calibrated, full, model
            source_rows, combined_source_scores = v1._combine_fold_values_v1(
                SOURCE_INNER_FOLDS,
                data,
                source_episode_scores,
                dtype=np.dtype("<f4"),
            )
            source_events = sorted(
                event
                for fold in SOURCE_INNER_FOLDS
                for event in events_by_fold[fold]
            )
            threshold_grid = probability_quantile_grid_v1(
                combined_source_scores, quantile_points=THRESHOLD_QUANTILE_POINTS
            )
            metric_grid = v1.metric_runtime._evaluate_threshold_grid(
                store,
                source_rows,
                combined_source_scores,
                source_events,
                threshold_grid,
            )
            sensitivity_floor = max(
                0.0,
                float(source_baseline["event_sensitivity"])
                - v1.WaveStageAGateV1().maximum_sensitivity_drop,
            )
            selection = select_threshold_metric_v1(
                metric_grid,
                minimum_event_sensitivity=sensitivity_floor,
                maximum_duty_cycle=0.10,
            )
            threshold = float(selection["threshold"])

            prior_rows = _used_array(root, artifacts, "row_indices.i64.npy")
            baseline_file = _used_array(
                root, artifacts, "convnext_candidate_decisions.u8.npy"
            )
            prior_scores = _used_array(root, artifacts, "confirmation_scores.f32.npy")
            opened.extend((prior_rows, baseline_file, prior_scores))
            if (
                not np.array_equal(prior_rows, data[TARGET_INNER_FOLD].rows)
                or not np.array_equal(
                    baseline_file, candidate_decisions[TARGET_INNER_FOLD]
                )
            ):
                raise ValueError("v1 target axis or candidate decisions changed")
            target_scores = causal_candidate_episode_max_v2(
                prior_scores,
                baseline_file,
                data[TARGET_INNER_FOLD].record_codes,
            )
            metrics = v1.metric_runtime._evaluate_operating_point(
                store,
                data[TARGET_INNER_FOLD].rows,
                target_scores,
                true_events=events_by_fold[TARGET_INNER_FOLD],
                alarm_config=v1.metric_runtime._base_alarm(threshold),
                include_per_patient=True,
            )
            projection = v1.metric_runtime._metric_projection(metrics)
            patient_distribution = v1.metric_runtime._patient_distribution(metrics)
            target_decisions = np.asarray(target_scores >= threshold, dtype=np.uint8)
            if np.any((target_decisions == 1) & (baseline_file == 0)):
                raise RuntimeError("episode persistence created a noncandidate output")
            montage_metrics = v1._target_montage_metrics_v1(
                data=data[TARGET_INNER_FOLD],
                baseline_decisions=baseline_file,
                candidate_decisions=target_decisions,
            )
            tcp_le = next(
                row for row in montage_metrics if row["montage"] == "02_tcp_le"
            )
            gate = v1.evaluate_wave_stage_a_gate_v1(
                baseline_event_sensitivity=float(target_baseline["event_sensitivity"]),
                candidate_event_sensitivity=float(projection["event_sensitivity"]),
                baseline_false_alarms_per_hour=float(
                    target_baseline["false_alarms_per_hour"]
                ),
                candidate_false_alarms_per_hour=float(
                    projection["false_alarms_per_hour"]
                ),
                candidate_duty_cycle=float(projection["duty_cycle"]),
                baseline_tcp_le_negative_fpr=float(tcp_le["baseline_negative_fpr"]),
                candidate_tcp_le_negative_fpr=float(tcp_le["candidate_negative_fpr"]),
            )
            prior_threshold = float(prior["source_threshold"]["selection"]["threshold"])
            fragmentation = {
                "baseline_candidate_positive_runs": count_positive_runs_v2(
                    baseline_file, data[TARGET_INNER_FOLD].record_codes
                ),
                "v1_positive_runs": count_positive_runs_v2(
                    np.asarray(prior_scores >= prior_threshold),
                    data[TARGET_INNER_FOLD].record_codes,
                ),
                "v2_positive_runs": count_positive_runs_v2(
                    target_decisions, data[TARGET_INNER_FOLD].record_codes
                ),
                "v1_threshold": prior_threshold,
                "v2_threshold": threshold,
            }
            resource = v1._resource_gate_v1(monitor.finish())
            monitor_finished = True
            decision = (
                str(gate["decision"])
                if resource["hard_passed"]
                else "controlled_reject_episode_v2_resource_gate"
            )
            result = {
                "schema_version": "convnext1d_montage_wave_episode_result_v2",
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "partition_audit": partition,
                "truth_audit": truth_audit,
                "source_baseline": source_baseline,
                "target_baseline": target_baseline,
                "candidate_routes": route_audit,
                "source_threshold": {
                    "selection": selection,
                    "metric_grid": metric_grid,
                    "minimum_event_sensitivity": sensitivity_floor,
                    "maximum_duty_cycle": 0.10,
                    "target_fold_used": False,
                },
                "source_scoring": source_scoring,
                "target": {
                    "metrics": metrics,
                    "projection": projection,
                    "patient_distribution": patient_distribution,
                },
                "fragmentation": fragmentation,
                "montage": montage_metrics,
                "stage_a_gate": gate,
                "parameter_count": prior["parameter_count"],
                "resource": resource,
                "provenance": {
                    "v1_manifest_sha256": EXPECTED_V1_MANIFEST_SHA256,
                    "v1_result_sha256": manifest["result_sha256"],
                    "timeline_schema_sha256": v1.source_contract.TIMELINE_SCHEMA_SHA256,
                    "train_audit_sha256": train_audit_sha,
                    "train_events_sha256": v1.FROZEN_TRAIN_EVENTS_SHA256,
                    "runner_sha256": v1._sha256(Path(__file__)),
                    "episode_module_sha256": v1._sha256(
                        REPO_ROOT
                        / "Seizure_Detection"
                        / "optimized_pipeline"
                        / "convnext1d_montage_wave_episode_v2.py"
                    ),
                    "transformer_files_hashed_or_opened": [],
                },
                "stage_a_passed": bool(gate["passed"] and resource["hard_passed"]),
                "formal_nested_oof_authorized": False,
                "same_fold_posthoc_diagnostic": True,
                "waveforms_opened": False,
                "transformer_accessed": False,
                "transformer_probability_files_opened": False,
                "outer_held_accessed": False,
                "dev_eval_accessed": False,
                "xgboost_accessed": False,
                "tcn_accessed": False,
                "promotable": False,
                "decision": decision,
            }
            v1._write_npy(
                staging / "episode_confirmation_scores.f32.npy",
                target_scores.astype("<f4", copy=False),
            )
            v1._write_npy(
                staging / "episode_confirmation_decisions.u8.npy",
                target_decisions.astype("u1", copy=False),
            )
            v1._write_json(staging / "result.json", result)
            output_artifacts = {
                path.name: v1._sha256(path)
                for path in sorted(staging.iterdir())
                if path.is_file()
            }
            v1._write_json(
                staging / "manifest.json",
                {
                    "schema_version": "convnext1d_montage_wave_episode_artifact_v2",
                    "scope": result["scope"],
                    "decision": decision,
                    "stage_a_passed": result["stage_a_passed"],
                    "formal_nested_oof_authorized": False,
                    "promotable": False,
                    "artifacts_sha256": output_artifacts,
                    "result_sha256": output_artifacts["result.json"],
                    "input_v1_manifest_sha256": EXPECTED_V1_MANIFEST_SHA256,
                    "resource": resource,
                },
            )
        _close_mmaps(opened)
        opened.clear()
        staging.replace(output)
        v1._progress(
            "montage_wave_episode_v2_published",
            output=str(output),
            manifest_sha256=v1._sha256(output / "manifest.json"),
            decision=result["decision"],
            stage_a_passed=result["stage_a_passed"],
            event_sensitivity=projection["event_sensitivity"],
            false_alarms_per_hour=projection["false_alarms_per_hour"],
            duty_cycle=projection["duty_cycle"],
        )
        return result
    except Exception:
        _close_mmaps(opened)
        if staging.exists():
            failed = output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex)
            staging.replace(failed)
        raise
    finally:
        if not monitor_finished:
            monitor.__exit__(None, None, None)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--v1-root", type=Path, default=DEFAULT_V1_ROOT)
    parser.add_argument("--dry-run-contract", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run_contract:
        print(json.dumps(build_dry_run_contract(), sort_keys=True))
        return 0
    run_v2(args.output_dir, v1_root=args.v1_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
