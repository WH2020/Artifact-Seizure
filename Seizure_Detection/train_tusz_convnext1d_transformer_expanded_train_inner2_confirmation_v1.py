"""Run the untouched inner2 expanded-training ConvNeXt + Transformer check.

This entry point reuses the authenticated fresh-confirmation executor inside a
scoped in-process configuration context.  It changes only the train/held route
and its frozen row/sample expectations; model architecture, seed, fusion,
threshold, alarm semantics, causality rules, and resource gates stay fixed.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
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
from Seizure_Detection.optimized_pipeline.convnext1d_transformer_expanded_train_confirmation_v1 import (  # noqa: E402
    FROZEN_INNER_FOLD,
    FROZEN_OUTER_FOLD,
    FROZEN_SEED,
    FROZEN_THRESHOLD,
    derive_expanded_train_inner2_route_v1,
    validate_expanded_train_inner2_route_v1,
)


EXPECTED_INNER_TRAIN_PATIENTS = 541
EXPECTED_INNER_HELD_PATIENTS = 19
EXPECTED_OUTER_HELD_PATIENTS = 19
EXPECTED_INNER_HELD_RECORDS = 421
EXPECTED_INNER_HELD_ROWS = 268_102
EXPECTED_SAMPLE_ROWS = 12_183
EXPECTED_POSITIVE_ROWS = 3_505
EXPECTED_NEGATIVE_ROWS = 8_678
EXPECTED_SAMPLE_ROW_SHA256 = (
    "85f79b80f74cb603e3bd99c2a80d9e62de99652b518ed47c77d37e3f67a4d834"
)
EXPECTED_SAMPLE_WEIGHT_SHA256 = (
    "42fe10bf77160ff95e9e713471d9fb46a030845124b91d718b2a2b42f972631c"
)
EXPECTED_HELD_ROW_SHA256 = (
    "d5e370c934ee82898e99a53830e26a299746d8a45e075bfda6077d036e66fde5"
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
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner2_maximum_expanded_train_confirmation_v1_seed43"
)
DEFAULT_RESUME_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner2_maximum_expanded_train_confirmation_v1_seed43.resume-v1"
)
_ORIGINAL_CODE_PATHS = fresh._code_paths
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
    """Return the frozen inner2 contract without loading any signal or truth."""

    contract = fresh.build_dry_run_contract()
    contract.update(
        {
            "schema_version": "cnn_transformer_expanded_train_inner2_confirmation_contract_v1",
            "scope": "train_only_outer2_inner2_expanded_train_confirmation_v1",
            "outer_fold": FROZEN_OUTER_FOLD,
            "inner_fold": FROZEN_INNER_FOLD,
            "seed": FROZEN_SEED,
            "threshold": FROZEN_THRESHOLD,
            "frozen_threshold": FROZEN_THRESHOLD,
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
            "optimization_variable": "inner_train_patient_coverage_57_to_541_only",
            "architecture_changed": False,
            "fusion_changed": False,
            "threshold_changed": False,
            "previous_inner0_metrics_used_for_threshold_or_model_selection": False,
            "outer_held_accessed": False,
            "result_schema_version": "cnn_transformer_fresh_inner_confirmation_result_v1",
            "comparison_schema_version": "causal_seizure_confirmation_comparison_v1",
        }
    )
    transformer = dict(contract["transformer"])
    transformer["endpoint_batch_change_role"] = (
        "batch16_execution_prevalidated_by_architecture_and_saved_model_equivalence"
    )
    contract["transformer"] = transformer
    return json.loads(_canonical(contract).decode("utf-8"))


def _expanded_code_paths() -> dict[str, Path]:
    result = dict(_ORIGINAL_CODE_PATHS())
    result["expanded_train_route"] = (
        REPO_ROOT
        / "Seizure_Detection"
        / "optimized_pipeline"
        / "convnext1d_transformer_expanded_train_confirmation_v1.py"
    )
    result["expanded_train_runner"] = Path(__file__).resolve()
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
        "scope": "train_only_outer2_inner2_expanded_train_confirmation_v1",
        "source_split": "train",
        "outer_fold": FROZEN_OUTER_FOLD,
        "evaluation_partition": "fresh_inner2_held",
        "model_family": "causal_convnext1d_cnn_tiny_transformer_fixed_maximum",
        "optimization_variable": "inner_train_patient_coverage_57_to_541_only",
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


def _validate_expanded_scored_axis(
    scored: object, store: object, route: object, label: str
) -> dict[str, object]:
    evidence = _ORIGINAL_VALIDATE_SCORED_AXIS(scored, store, route, label)
    if evidence.get("row_sha256") != EXPECTED_HELD_ROW_SHA256:
        raise RuntimeError(f"{label} expanded inner2 held row fingerprint drift")
    return evidence


@contextmanager
def patched_fresh_runner_v1() -> Iterator[object]:
    """Apply inner2 constants only for one executor call, then restore them."""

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
        "derive_fresh_inner_partition_v1": derive_expanded_train_inner2_route_v1,
        "validate_frozen_inner1_route_v1": validate_expanded_train_inner2_route_v1,
        "_code_paths": _expanded_code_paths,
        "_validate_scored_axis": _validate_expanded_scored_axis,
        "_build_comparison_projection_v1": _build_comparison_projection_v1,
    }
    previous = {name: getattr(fresh, name) for name in replacements}
    previous_fold_manifest = source_contract.DEFAULT_FOLD_MANIFEST
    try:
        for name, value in replacements.items():
            setattr(fresh, name, value)
        source_contract.DEFAULT_FOLD_MANIFEST = FOLD_MANIFEST
        yield fresh
    finally:
        source_contract.DEFAULT_FOLD_MANIFEST = previous_fold_manifest
        for name, value in previous.items():
            setattr(fresh, name, value)


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if fresh._sha256(FOLD_MANIFEST) != FOLD_MANIFEST_SHA256:
        raise ValueError("expanded-training fold manifest fingerprint mismatch")
    with patched_fresh_runner_v1():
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
