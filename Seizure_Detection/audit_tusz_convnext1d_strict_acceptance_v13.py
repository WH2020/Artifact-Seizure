"""Reclassify immutable v12 evidence under the corrected strict product gate.

This audit reads only the already-published v12 result artifact.  It never
opens EEG, the train-event CSV, fold 0, dev/eval, or any model checkpoint, and
it cannot tune thresholds or postprocessing on the consumed outer holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Mapping, Sequence
import uuid


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SCOPE = "immutable_v12_strict_product_acceptance_reclassification_v13"
V12_ROOT = (
    REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "outer_held_dual_or_shared_postprocess_v12_seed46"
)
V12_MANIFEST_SHA256 = "9c5a33514b1eafd8e5f6759a4f22e6cd613da5564906da120f6706be3a3b24af"
V12_RESULT_SHA256 = "5b80095aefa57975ff2bd99c5794e45ace65fede779e5b02589cabddc2970ce1"
OVERALL_EVENT_SENSITIVITY_MINIMUM = 0.80
GT10_EVENT_SENSITIVITY_MINIMUM = 0.80
FALSE_ALARMS_PER_HOUR_MAXIMUM = 5.6
ALARM_DUTY_CYCLE_MAXIMUM = 0.10
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "strict_acceptance_audit_v13_seed46"
)


def build_dry_run_contract() -> dict[str, object]:
    return {
        "schema_version": "convnext1d_strict_acceptance_contract_v13",
        "scope": SCOPE,
        "source_split": "train",
        "evaluation_source": "immutable_published_v12_result_only",
        "source_v12_manifest_sha256": V12_MANIFEST_SHA256,
        "source_v12_result_sha256": V12_RESULT_SHA256,
        "gate": {
            "overall_event_sensitivity_minimum": OVERALL_EVENT_SENSITIVITY_MINIMUM,
            "gt10_event_sensitivity_minimum": GT10_EVENT_SENSITIVITY_MINIMUM,
            "false_alarms_per_hour_maximum": FALSE_ALARMS_PER_HOUR_MAXIMUM,
            "alarm_duty_cycle_maximum": ALARM_DUTY_CYCLE_MAXIMUM,
        },
        "gate_basis": (
            "absolute_product_target_after_removing_xgboost_as_candidate_gate"
        ),
        "all_gate_checks_required": True,
        "v11_regression_gate_is_product_acceptance": False,
        "threshold_retuning_permitted": False,
        "postprocess_retuning_permitted": False,
        "reuse_consumed_outer_held_for_selection": False,
        "outer_truth_source_reopened": False,
        "outer_waveforms_reopened": False,
        "fold0_accessed": False,
        "dev_eval_accessed": False,
        "xgboost_candidate_gate_used": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "transformer_accessed": False,
        "require_guard_present": False,
        "promotable": False,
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


def load_authenticated_v12() -> tuple[dict[str, object], dict[str, object]]:
    manifest_path = V12_ROOT / "manifest.json"
    result_path = V12_ROOT / "result.json"
    if not manifest_path.is_file() or _sha256(manifest_path) != V12_MANIFEST_SHA256:
        raise ValueError("v12 manifest fingerprint mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts_sha256")
    if (
        manifest.get("schema_version")
        != "convnext1d_outer_held_confirmation_artifact_v12"
        or manifest.get("outer_truth_opened") is not True
        or manifest.get("rerun_permitted") is not False
        or manifest.get("promotable") is not False
        or not isinstance(artifacts, dict)
        or artifacts.get("result.json") != V12_RESULT_SHA256
        or manifest.get("result_sha256") != V12_RESULT_SHA256
        or not result_path.is_file()
        or _sha256(result_path) != V12_RESULT_SHA256
    ):
        raise ValueError("v12 immutable artifact contract mismatch")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if (
        result.get("schema_version")
        != "convnext1d_outer_held_confirmation_result_v12"
        or result.get("source_split") != "train"
        or result.get("promotable") is not False
        or result.get("fold0_accessed") is not False
        or result.get("outer_held_accessed") is not True
        or result.get("dev_eval_accessed") is not False
        or result.get("one_shot_confirmation", {}).get("outer_truth_opened_once")
        is not True
        or result.get("one_shot_confirmation", {}).get("rerun_permitted")
        is not False
    ):
        raise ValueError("v12 immutable result contract mismatch")
    return result, manifest


def evaluate_strict_gate(
    *,
    overall_sensitivity: float,
    gt10_sensitivity: float,
    false_alarms_per_hour: float,
    alarm_duty_cycle: float,
) -> dict[str, object]:
    observed = {
        "overall_event_sensitivity": float(overall_sensitivity),
        "gt10_event_sensitivity": float(gt10_sensitivity),
        "false_alarms_per_hour": float(false_alarms_per_hour),
        "alarm_duty_cycle": float(alarm_duty_cycle),
    }
    if not all(math.isfinite(value) for value in observed.values()):
        raise ValueError("strict product gate received nonfinite evidence")
    if (
        observed["overall_event_sensitivity"] < 0
        or observed["overall_event_sensitivity"] > 1
        or observed["gt10_event_sensitivity"] < 0
        or observed["gt10_event_sensitivity"] > 1
        or observed["false_alarms_per_hour"] < 0
        or observed["alarm_duty_cycle"] < 0
        or observed["alarm_duty_cycle"] > 1
    ):
        raise ValueError("strict product gate evidence is outside its valid range")
    checks = {
        "overall_event_sensitivity": observed["overall_event_sensitivity"]
        >= OVERALL_EVENT_SENSITIVITY_MINIMUM,
        "gt10_event_sensitivity": observed["gt10_event_sensitivity"]
        >= GT10_EVENT_SENSITIVITY_MINIMUM,
        "false_alarms_per_hour": observed["false_alarms_per_hour"]
        <= FALSE_ALARMS_PER_HOUR_MAXIMUM,
        "alarm_duty_cycle": observed["alarm_duty_cycle"]
        <= ALARM_DUTY_CYCLE_MAXIMUM,
    }
    return {
        "schema_version": "convnext1d_strict_product_gate_v13",
        "required": build_dry_run_contract()["gate"],
        "observed": observed,
        "checks": checks,
        "passed": all(checks.values()),
    }


def gate_published_v12(result: Mapping[str, object]) -> dict[str, object]:
    try:
        event = result["metrics"]["event"]
        long_event = result["gt10_metrics"]
        return evaluate_strict_gate(
            overall_sensitivity=float(event["event_sensitivity"]),
            gt10_sensitivity=float(long_event["event_sensitivity"]),
            false_alarms_per_hour=float(event["false_alarms_per_hour"]),
            alarm_duty_cycle=float(event["alarm_duty_cycle"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("v12 metrics are incomplete for the strict product gate") from error


def build_audit_result(result: Mapping[str, object]) -> dict[str, object]:
    gate = gate_published_v12(result)
    observed = gate["observed"]
    required = gate["required"]
    nonseizure_hours = float(result["metrics"]["event"]["nonseizure_hours"])
    current_false_alarms = int(result["metrics"]["event"]["false_alarms"])
    maximum_false_alarms = math.floor(
        FALSE_ALARMS_PER_HOUR_MAXIMUM * nonseizure_hours + 1e-12
    )
    return {
        "schema_version": "convnext1d_strict_acceptance_audit_result_v13",
        "scope": SCOPE,
        "source_split": "train",
        "decision": "controlled_reject_strict_product_gate_v13",
        "promotable": False,
        "contract": build_dry_run_contract(),
        "strict_product_gate": gate,
        "legacy_v12_regression_gate": {
            "gate": result["confirmation_gate"],
            "classification": "regression_only_not_product_acceptance",
            "passed": bool(result["confirmation_gate"]["passed"]),
        },
        "gap_to_product_gate": {
            "overall_event_sensitivity_points": float(
                observed["overall_event_sensitivity"]
                - required["overall_event_sensitivity_minimum"]
            ),
            "gt10_event_sensitivity_points": float(
                observed["gt10_event_sensitivity"]
                - required["gt10_event_sensitivity_minimum"]
            ),
            "false_alarms_per_hour": float(
                observed["false_alarms_per_hour"]
                - required["false_alarms_per_hour_maximum"]
            ),
            "alarm_duty_cycle_points": float(
                observed["alarm_duty_cycle"]
                - required["alarm_duty_cycle_maximum"]
            ),
            "current_false_alarms": current_false_alarms,
            "maximum_false_alarms_at_fixed_nonseizure_hours": maximum_false_alarms,
            "minimum_false_alarms_to_remove": max(
                0, current_false_alarms - maximum_false_alarms
            ),
        },
        "formal_acceptance": {
            "accepted": False,
            "failed_checks": [
                name for name, passed in gate["checks"].items() if not passed
            ],
            "reason": (
                "overall_and_gt10_sensitivity_are_far_below_80_percent_and_fa_h_exceeds_5p6"
            ),
        },
        "next_action": {
            "retraining_required": True,
            "threshold_only_optimization_recommended": False,
            "reason": (
                "thresholds_cannot_be_selected_on_consumed_v12_and_the_sensitivity_gap_exceeds_40_points"
            ),
            "reuse_v12_outer_held_for_selection": False,
            "reuse_v12_outer_held_for_confirmation": False,
            "use_training_patient_inner_oof_for_design": True,
            "require_fresh_patient_held_out_axis_for_confirmation": True,
            "xgboost_candidate_gate_required": False,
            "tcn_required": False,
            "transformer_required": False,
        },
        "source_evidence": {
            "v12_manifest_sha256": V12_MANIFEST_SHA256,
            "v12_result_sha256": V12_RESULT_SHA256,
            "outer_truth_source_reopened": False,
            "outer_waveforms_reopened": False,
            "fold0_accessed": False,
            "dev_eval_accessed": False,
        },
    }


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite strict acceptance audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    try:
        source_result, _source_manifest = load_authenticated_v12()
        result = build_audit_result(source_result)
        result["elapsed_seconds"] = time.perf_counter() - started
        _write_json(staging / "result.json", result)
        result_sha = _sha256(staging / "result.json")
        manifest = {
            "schema_version": "convnext1d_strict_acceptance_audit_artifact_v13",
            "scope": SCOPE,
            "decision": result["decision"],
            "strict_product_gate_passed": False,
            "promotable": False,
            "source_v12_manifest_sha256": V12_MANIFEST_SHA256,
            "source_v12_result_sha256": V12_RESULT_SHA256,
            "result_sha256": result_sha,
            "artifacts_sha256": {"result.json": result_sha},
            "outer_truth_source_reopened": False,
            "fold0_accessed": False,
            "elapsed_seconds": result["elapsed_seconds"],
        }
        _write_json(staging / "manifest.json", manifest)
        staging.replace(output)
        print(
            _canonical(
                {
                    "phase": "strict_acceptance_audit_published",
                    "output": str(output),
                    "manifest_sha256": _sha256(output / "manifest.json"),
                    "decision": result["decision"],
                    "failed_checks": result["formal_acceptance"]["failed_checks"],
                    "outer_truth_source_reopened": False,
                }
            ).decode("utf-8"),
            flush=True,
        )
        return result
    except BaseException as error:
        try:
            _write_json(
                staging / "failure.json",
                {
                    "schema_version": "convnext1d_strict_acceptance_audit_failure_v13",
                    "scope": SCOPE,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "outer_truth_source_reopened": False,
                    "fold0_accessed": False,
                },
            )
            staging.replace(output.with_name(output.name + ".FAILED-" + uuid.uuid4().hex))
        except BaseException:
            pass
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.dry_run:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
