"""Target-assisted upper-bound diagnostic for consecutive-confirmation latch v3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence
import uuid

import numpy as np

from Seizure_Detection import (
    evaluate_tusz_convnext1d_montage_wave_episode_fold0_v2 as episode_v2,
)
from Seizure_Detection import (
    train_tusz_convnext1d_montage_wave_confirmation_fold0_v1 as v1,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    load_train_timeline_store,
)
from Seizure_Detection.optimized_pipeline.convnext1d_montage_wave_latch_v3 import (
    causal_consecutive_confirm_latch_v3,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_V1_ROOT = episode_v2.DEFAULT_V1_ROOT
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_montage_wave_confirmation"
    / "outer2_inner0_latch_feasibility_v3_seed43"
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
    "schema_version": "convnext1d_montage_wave_latch_feasibility_contract_v3",
    "scope": "train_only_outer2_inner0_target_assisted_latch_upper_bound_v3",
    "source_split": "train",
    "outer_fold": 2,
    "target_inner_fold": 0,
    "consecutive_grid": [2, 3, 4, 5],
    "threshold_grid_source": "v1_source_nested_oof_metric_grid",
    "target_metrics_used_for_ranking": True,
    "upper_bound_only": True,
    "deployment_selection_allowed": False,
    "formal_nested_oof_authorized": False,
    "waveforms_opened": False,
    "transformer_accessed": False,
    "transformer_probability_files_opened": False,
    "xgboost_accessed": False,
    "tcn_accessed": False,
    "outer_held_accessed": False,
    "dev_eval_accessed": False,
    "promotable": False,
}


def build_dry_run_contract() -> dict[str, object]:
    return json.loads(_canonical(_RUN_CONTRACT))


def run_v3(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    v1_root: Path = DEFAULT_V1_ROOT,
) -> dict[str, object]:
    output = Path(output_dir).resolve()
    root = Path(v1_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite latch feasibility: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    opened: list[np.ndarray] = []
    try:
        manifest, prior, artifacts = episode_v2._authenticate_v1(root)
        scores = episode_v2._used_array(
            root, artifacts, "confirmation_scores.f32.npy"
        )
        candidates = episode_v2._used_array(
            root, artifacts, "convnext_candidate_decisions.u8.npy"
        )
        rows_axis = episode_v2._used_array(root, artifacts, "row_indices.i64.npy")
        opened.extend((scores, candidates, rows_axis))
        authenticated = v1._authenticate_convnext_fold_v1(v1.DEFAULT_INPUT_ROOT, 0)
        with load_train_timeline_store(
            v1.source_contract.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=v1.source_contract.TIMELINE_SCHEMA_SHA256,
        ) as store:
            montage, train_audit_sha = v1._load_montage_codes_by_record_v1(store)
            data = v1._fold_data_v1(
                authenticated,
                store=store,
                montage_codes_by_record=montage,
            )
            if not np.array_equal(rows_axis, data.rows):
                raise ValueError("v1 target row axis changed")
            _events, events_by_fold, truth_audit = v1._selected_events_v1(
                store, {0: data}
            )
            baseline = prior["convnext_candidate"]["target_projection"]
            sensitivity_floor = float(baseline["event_sensitivity"]) - 0.02
            maximum_fa = float(baseline["false_alarms_per_hour"]) * 0.80
            thresholds = sorted(
                {
                    float(row["threshold"])
                    for row in prior["source_threshold"]["metric_grid"]
                }
            )
            tcp_mask = (data.labels == 0) & (data.montage_codes == 1)
            baseline_tcp = int(np.count_nonzero(tcp_mask & (candidates == 1)))
            if baseline_tcp <= 0:
                raise ValueError("target TCP-LE baseline has no positive negative windows")
            grid: list[dict[str, object]] = []
            for consecutive in _RUN_CONTRACT["consecutive_grid"]:
                for threshold in thresholds:
                    decisions = causal_consecutive_confirm_latch_v3(
                        scores,
                        candidates,
                        data.record_codes,
                        threshold=threshold,
                        consecutive_required=int(consecutive),
                    )
                    metrics = v1.metric_runtime._evaluate_operating_point(
                        store,
                        data.rows,
                        decisions,
                        true_events=events_by_fold[0],
                        alarm_config=v1.metric_runtime._base_alarm(0.5),
                        include_per_patient=False,
                    )
                    projection = v1.metric_runtime._metric_projection(metrics)
                    retained_tcp = int(
                        np.count_nonzero(tcp_mask & (decisions == 1))
                    )
                    tcp_reduction = 1.0 - retained_tcp / baseline_tcp
                    checks = {
                        "event_sensitivity_noninferior": bool(
                            projection["event_sensitivity"] >= sensitivity_floor
                        ),
                        "false_alarm_reduction_passed": bool(
                            projection["false_alarms_per_hour"] <= maximum_fa
                        ),
                        "duty_cycle_passed": bool(projection["duty_cycle"] <= 0.10),
                        "tcp_le_fpr_reduction_passed": bool(tcp_reduction >= 0.30),
                    }
                    grid.append(
                        {
                            "consecutive_required": int(consecutive),
                            "threshold": threshold,
                            "projection": projection,
                            "tcp_le_fpr_reduction": tcp_reduction,
                            **checks,
                            "all_acceptance_conditions_passed": all(checks.values()),
                        }
                    )
            noninferior_duty = [
                row
                for row in grid
                if row["event_sensitivity_noninferior"] and row["duty_cycle_passed"]
            ]
            ordered = sorted(
                noninferior_duty,
                key=lambda row: (
                    float(row["projection"]["false_alarms_per_hour"]),
                    -float(row["projection"]["event_sensitivity"]),
                ),
            )
            gate_passes = sum(
                bool(row["all_acceptance_conditions_passed"]) for row in grid
            )
            decision = (
                "target_upper_bound_contains_gate_pass_but_is_nonpromotable"
                if gate_passes
                else "controlled_reject_no_target_upper_bound_operating_point"
            )
            result = {
                "schema_version": "convnext1d_montage_wave_latch_feasibility_result_v3",
                "scope": _RUN_CONTRACT["scope"],
                "run_contract": build_dry_run_contract(),
                "baseline": baseline,
                "criteria": {
                    "minimum_event_sensitivity": sensitivity_floor,
                    "maximum_false_alarms_per_hour": maximum_fa,
                    "maximum_duty_cycle": 0.10,
                    "minimum_tcp_le_fpr_reduction": 0.30,
                },
                "grid_points": len(grid),
                "thresholds": thresholds,
                "consecutive_grid": _RUN_CONTRACT["consecutive_grid"],
                "all_acceptance_conditions_passed_count": gate_passes,
                "event_noninferior_and_duty_feasible_count": len(noninferior_duty),
                "best_event_noninferior_and_duty_feasible": (
                    ordered[0] if ordered else None
                ),
                "grid": grid,
                "truth_audit": truth_audit,
                "provenance": {
                    "v1_manifest_sha256": episode_v2.EXPECTED_V1_MANIFEST_SHA256,
                    "v1_result_sha256": manifest["result_sha256"],
                    "timeline_schema_sha256": v1.source_contract.TIMELINE_SCHEMA_SHA256,
                    "train_audit_sha256": train_audit_sha,
                    "train_events_sha256": v1.FROZEN_TRAIN_EVENTS_SHA256,
                    "runner_sha256": v1._sha256(Path(__file__)),
                    "latch_module_sha256": v1._sha256(
                        REPO_ROOT
                        / "Seizure_Detection"
                        / "optimized_pipeline"
                        / "convnext1d_montage_wave_latch_v3.py"
                    ),
                },
                "formal_nested_oof_authorized": False,
                "promotable": False,
                "decision": decision,
            }
            v1._write_json(staging / "result.json", result)
            result_sha = v1._sha256(staging / "result.json")
            v1._write_json(
                staging / "manifest.json",
                {
                    "schema_version": "convnext1d_montage_wave_latch_feasibility_artifact_v3",
                    "scope": result["scope"],
                    "decision": decision,
                    "grid_points": len(grid),
                    "gate_pass_count": gate_passes,
                    "formal_nested_oof_authorized": False,
                    "promotable": False,
                    "result_sha256": result_sha,
                    "input_v1_manifest_sha256": (
                        episode_v2.EXPECTED_V1_MANIFEST_SHA256
                    ),
                },
            )
        episode_v2._close_mmaps(opened)
        opened.clear()
        staging.replace(output)
        v1._progress(
            "montage_wave_latch_feasibility_v3_published",
            output=str(output),
            manifest_sha256=v1._sha256(output / "manifest.json"),
            decision=decision,
            grid_points=len(grid),
            gate_pass_count=gate_passes,
            noninferior_duty_feasible_count=len(noninferior_duty),
        )
        return result
    except Exception:
        episode_v2._close_mmaps(opened)
        if staging.exists():
            staging.replace(output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex))
        raise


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
    run_v3(args.output_dir, v1_root=args.v1_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
