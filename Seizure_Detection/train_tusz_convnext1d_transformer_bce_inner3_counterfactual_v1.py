"""Run the post-hoc same-inner3 weighted-BCE counterfactual.

This diagnostic reuses the exact focal inner3 route, sample plan, architecture,
fusion, threshold, and alarm contract.  Only the training objective returns to
the validated weighted BCE baseline.  Because inner3 held metrics were already
observed in the focal run, this result is permanently non-promotable and may
only be used to diagnose the loss-function effect.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from typing import Iterator, Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection import (  # noqa: E402
    run_tusz_convnext1d_end_to_end_single_fold as source_contract,
)
from Seizure_Detection import (  # noqa: E402
    train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1 as fresh,
)
from Seizure_Detection.optimized_pipeline import (  # noqa: E402
    convnext1d_end_to_end_run_support_v3 as source_loader,
)
from Seizure_Detection.optimized_pipeline.convnext1d_bce_training_audit_v1 import (  # noqa: E402
    BCE_OBJECTIVE_NAME,
    train_model_from_sample_plan_bce_audited_v1,
    train_model_from_sample_plan_buffered_bce_audited_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_packed_builder_compat_v1 import (  # noqa: E402
    FROZEN_PACKED_BUILDER_CODE_SHA256,
    load_packed_signal_source_focal_compat_v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_focal_confirmation_v1 import (  # noqa: E402
    FROZEN_INNER_FOLD,
    FROZEN_OUTER_FOLD,
    FROZEN_SEED,
    FROZEN_THRESHOLD,
    derive_focal_inner3_route_v1,
    validate_focal_inner3_route_v1,
)


EXPECTED_INNER_TRAIN_PATIENTS = 541
EXPECTED_INNER_HELD_PATIENTS = 19
EXPECTED_OUTER_HELD_PATIENTS = 19
EXPECTED_INNER_HELD_RECORDS = 426
EXPECTED_INNER_HELD_ROWS = 239_779
EXPECTED_SAMPLE_ROWS = 12_346
EXPECTED_POSITIVE_ROWS = 3_398
EXPECTED_NEGATIVE_ROWS = 8_948
EXPECTED_SAMPLE_ROW_SHA256 = (
    "104e04fcd15b5ee1823562a5a6b3255d5ca4db7b2ff1f430f516ad7cc9f42444"
)
EXPECTED_SAMPLE_WEIGHT_SHA256 = (
    "df4392eab4150d312a9bc31944b101987bf9b52163fd07171202be8b58840c14"
)
EXPECTED_HELD_ROW_SHA256 = (
    "a4881823d34601bd02cb10cad4d4d3871797b3bab8e6b2fdf3aaa0d36eb0827f"
)
FOLD_MANIFEST_SHA256 = (
    "313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083"
)
FOLD_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner0_maximum_fresh_confirmation_v1_seed43"
    / "recovered_fold_manifest.json"
)
FOCAL_REFERENCE_MANIFEST_SHA256 = (
    "3aa668de28088e10684ce3a43a2c1d4a5c61ac5ff9000709bf09fb82a9fce640"
)
FOCAL_REFERENCE_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner3_maximum_focal_confirmation_v1_seed43"
    / "manifest.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner3_maximum_bce_counterfactual_v1_seed43"
)
DEFAULT_RESUME_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner3_maximum_bce_counterfactual_v1_seed43.resume-v1"
)
_ORIGINAL_CODE_PATHS = fresh._code_paths
_ORIGINAL_SMALL_SOURCE_PATHS = fresh._small_source_paths
_ORIGINAL_VALIDATE_SCORED_AXIS = fresh._validate_scored_axis


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def build_dry_run_contract() -> dict[str, object]:
    """Return the frozen post-hoc BCE contract without signal or truth access."""

    contract = fresh.build_dry_run_contract()
    contract.update(
        {
            "schema_version": "cnn_transformer_bce_inner3_counterfactual_contract_v1",
            "scope": "train_only_outer2_inner3_bce_counterfactual_v1",
            "outer_fold": FROZEN_OUTER_FOLD,
            "inner_fold": FROZEN_INNER_FOLD,
            "seed": FROZEN_SEED,
            "threshold": FROZEN_THRESHOLD,
            "frozen_threshold": FROZEN_THRESHOLD,
            "training_objective": BCE_OBJECTIVE_NAME,
            "counterfactual_against": "inner3_focal_gamma2",
            "counterfactual_reference_manifest_sha256": FOCAL_REFERENCE_MANIFEST_SHA256,
            "held_partition_previously_evaluated": True,
            "posthoc_diagnostic_only": True,
            "inner_train_patients": EXPECTED_INNER_TRAIN_PATIENTS,
            "inner_held_patients": EXPECTED_INNER_HELD_PATIENTS,
            "outer_held_patients": EXPECTED_OUTER_HELD_PATIENTS,
            "inner_held_records": EXPECTED_INNER_HELD_RECORDS,
            "inner_held_rows": EXPECTED_INNER_HELD_ROWS,
            "sampled_rows": EXPECTED_SAMPLE_ROWS,
            "positive_rows": EXPECTED_POSITIVE_ROWS,
            "negative_rows": EXPECTED_NEGATIVE_ROWS,
            "sample_row_sha256": EXPECTED_SAMPLE_ROW_SHA256,
            "sample_weight_sha256": EXPECTED_SAMPLE_WEIGHT_SHA256,
            "held_row_sha256": EXPECTED_HELD_ROW_SHA256,
            "fold_manifest_sha256": FOLD_MANIFEST_SHA256,
            "optimization_variable": "weighted_bce_vs_focal_gamma2_only",
            "architecture_changed": False,
            "sampling_changed": False,
            "fusion_changed": False,
            "threshold_changed": False,
            "focal_metrics_used_for_model_weights_or_threshold": False,
            "outer_held_accessed": False,
            "packed_builder_code_sha256": dict(FROZEN_PACKED_BUILDER_CODE_SHA256),
            "packed_builder_compatibility_scope": "explicit_bce_counterfactual_runner_only",
            "packed_manifest_index_shard_and_toctou_checks_retained": True,
            "result_schema_version": "cnn_transformer_fresh_inner_confirmation_result_v1",
            "comparison_schema_version": "causal_seizure_confirmation_comparison_v1",
            "promotable": False,
        }
    )
    transformer = dict(contract["transformer"])
    transformer["training_objective"] = BCE_OBJECTIVE_NAME
    transformer["endpoint_batch_change_role"] = (
        "batch16_execution_prevalidated_by_architecture_and_saved_model_equivalence"
    )
    contract["transformer"] = transformer
    convnext = dict(contract["convnext"])
    convnext["training_objective"] = BCE_OBJECTIVE_NAME
    contract["convnext"] = convnext
    return json.loads(_canonical(contract).decode("utf-8"))


def _bce_code_paths() -> dict[str, Path]:
    result = dict(_ORIGINAL_CODE_PATHS())
    result["bce_training_audit"] = (
        REPO_ROOT
        / "Seizure_Detection"
        / "optimized_pipeline"
        / "convnext1d_bce_training_audit_v1.py"
    )
    result["packed_builder_compatibility"] = (
        REPO_ROOT
        / "Seizure_Detection"
        / "optimized_pipeline"
        / "convnext1d_packed_builder_compat_v1.py"
    )
    result["same_inner3_route"] = (
        REPO_ROOT
        / "Seizure_Detection"
        / "optimized_pipeline"
        / "convnext1d_transformer_focal_confirmation_v1.py"
    )
    result["bce_counterfactual_runner"] = Path(__file__).resolve()
    return result


def _bce_small_source_paths() -> dict[str, Path]:
    result = dict(_ORIGINAL_SMALL_SOURCE_PATHS())
    result["focal_counterfactual_reference_manifest"] = FOCAL_REFERENCE_MANIFEST
    return result


def _build_comparison_projection_v1(
    *,
    metrics: Mapping[str, object],
    selected_metrics: Mapping[str, object],
    gate: Mapping[str, object],
    resource: Mapping[str, object],
    phase_timing: Mapping[str, object],
) -> dict[str, object]:
    return {
        "schema_version": "causal_seizure_confirmation_comparison_v1",
        "scope": "train_only_outer2_inner3_bce_counterfactual_v1",
        "source_split": "train",
        "outer_fold": FROZEN_OUTER_FOLD,
        "inner_fold": FROZEN_INNER_FOLD,
        "evaluation_partition": "reused_inner3_held_posthoc_counterfactual",
        "held_partition_previously_evaluated": True,
        "posthoc_diagnostic_only": True,
        "model_family": "causal_convnext1d_cnn_tiny_transformer_fixed_maximum",
        "optimization_variable": "weighted_bce_vs_focal_gamma2_only",
        "training_objective": BCE_OBJECTIVE_NAME,
        "counterfactual_reference_manifest_sha256": FOCAL_REFERENCE_MANIFEST_SHA256,
        "candidate_policy": "none_full_timeline_dense_scan",
        "candidate_gate_used": False,
        "xgboost_model_input": False,
        "tcn_accessed": False,
        "operator": fresh.FROZEN_OPERATOR,
        "threshold": FROZEN_THRESHOLD,
        "threshold_count": 1,
        "threshold_search_used": False,
        "alarm": {
            "merge_gap_seconds": 0.0,
            "refractory_seconds": 30.0,
            "early_detection_tolerance_seconds": 30.0,
        },
        "parameter_count": 30_433 + 74_689,
        "metrics": {
            "selected": dict(selected_metrics),
            "event": dict(metrics["event"]),
            "window": dict(metrics["window"]),
            "probability": dict(metrics["probability"]),
            "duration_strata": dict(metrics["duration_strata"]),
            "per_patient": list(metrics["per_patient"]),
        },
        "causality": {
            "convnext_future_dependency_samples": 0,
            "convnext_physical_prefetch": "bounded_60s_chunk_offline_only",
            "transformer_future_dependency_samples": 0,
            "transformer_physical_future_signal_reads": False,
        },
        "resource": dict(resource),
        "phase_timing": dict(phase_timing),
        "gate": dict(gate),
        "decision": gate["decision"],
        "promotable": False,
        "outer_held_accessed": False,
    }


def _validate_bce_scored_axis(
    scored: object, store: object, route: object, label: str
) -> dict[str, object]:
    evidence = _ORIGINAL_VALIDATE_SCORED_AXIS(scored, store, route, label)
    if evidence.get("row_sha256") != EXPECTED_HELD_ROW_SHA256:
        raise RuntimeError(f"{label} BCE inner3 held row fingerprint drift")
    return evidence


@contextmanager
def patched_bce_counterfactual_runner_v1() -> Iterator[object]:
    """Apply one post-hoc BCE run and restore all shared module bindings."""

    replacements = {
        "INNER_FOLD": FROZEN_INNER_FOLD,
        "EXPECTED_INNER_TRAIN_PATIENTS": EXPECTED_INNER_TRAIN_PATIENTS,
        "EXPECTED_INNER_HELD_PATIENTS": EXPECTED_INNER_HELD_PATIENTS,
        "EXPECTED_OUTER_HELD_PATIENTS": EXPECTED_OUTER_HELD_PATIENTS,
        "EXPECTED_INNER_HELD_RECORDS": EXPECTED_INNER_HELD_RECORDS,
        "EXPECTED_INNER_HELD_ROWS": EXPECTED_INNER_HELD_ROWS,
        "EXPECTED_SAMPLE_ROWS": EXPECTED_SAMPLE_ROWS,
        "EXPECTED_POSITIVE_ROWS": EXPECTED_POSITIVE_ROWS,
        "EXPECTED_NEGATIVE_ROWS": EXPECTED_NEGATIVE_ROWS,
        "EXPECTED_SAMPLE_ROW_SHA256": EXPECTED_SAMPLE_ROW_SHA256,
        "EXPECTED_SAMPLE_WEIGHT_SHA256": EXPECTED_SAMPLE_WEIGHT_SHA256,
        "DEFAULT_OUTPUT": DEFAULT_OUTPUT,
        "DEFAULT_RESUME_ROOT": DEFAULT_RESUME_ROOT,
        "_RUN_CONTRACT": build_dry_run_contract(),
        "derive_fresh_inner_partition_v1": derive_focal_inner3_route_v1,
        "validate_frozen_inner1_route_v1": validate_focal_inner3_route_v1,
        "train_model_from_sample_plan": train_model_from_sample_plan_bce_audited_v1,
        "train_model_from_sample_plan_buffered_v3": train_model_from_sample_plan_buffered_bce_audited_v1,
        "_code_paths": _bce_code_paths,
        "_small_source_paths": _bce_small_source_paths,
        "_validate_scored_axis": _validate_bce_scored_axis,
        "_build_comparison_projection_v1": _build_comparison_projection_v1,
    }
    previous = {name: getattr(fresh, name) for name in replacements}
    previous_fold_manifest = source_contract.DEFAULT_FOLD_MANIFEST
    previous_packed_signal_loader = source_loader.load_packed_signal_source
    try:
        for name, value in replacements.items():
            setattr(fresh, name, value)
        source_contract.DEFAULT_FOLD_MANIFEST = FOLD_MANIFEST
        source_loader.load_packed_signal_source = (
            load_packed_signal_source_focal_compat_v1
        )
        yield fresh
    finally:
        source_loader.load_packed_signal_source = previous_packed_signal_loader
        source_contract.DEFAULT_FOLD_MANIFEST = previous_fold_manifest
        for name, value in previous.items():
            setattr(fresh, name, value)


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if fresh._sha256(FOLD_MANIFEST) != FOLD_MANIFEST_SHA256:
        raise ValueError("BCE counterfactual fold manifest fingerprint mismatch")
    if fresh._sha256(FOCAL_REFERENCE_MANIFEST) != FOCAL_REFERENCE_MANIFEST_SHA256:
        raise ValueError("BCE counterfactual focal reference fingerprint mismatch")
    with patched_bce_counterfactual_runner_v1():
        return fresh.run(Path(output_dir))


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run-contract", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run_contract:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
