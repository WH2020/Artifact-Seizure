"""Combine the train-only event-MIL ConvNeXt with causal alarm budgeting."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import diagnose_tusz_convnext1d_high_recall_alarm_budget_inner1_v14 as budget_runner
import run_tusz_convnext1d_end_to_end_single_fold as v1_runner
from optimized_pipeline.convnext1d_causal_alarm_budget_v14 import (
    CausalAlarmBudgetConfig,
    select_strict_diagnostic_result_v14,
)
from optimized_pipeline.convnext1d_end_to_end import load_train_timeline_store


SOURCE = (
    REPO_ROOT / "output" / "convnext1d_event_mil" / "inner1_finetune_v1_seed47"
)
OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_event_mil"
    / "alarm_budget_posthoc_v1_seed47"
)
SOURCE_MANIFEST_SHA256 = (
    "a7ccf539ce6d9f830c47402fa19b430a9084da2616fdf68cf8cd6e1df6734e61"
)
SOURCE_RESULT_SHA256 = (
    "1088934bfb87792d1e092169e623384fdb059d0443deb98e96d175a24c90f288"
)
SOURCE_ROWS_SHA256 = (
    "9e677df0da7da1cea51318df6913b1304d743465a218f7aa3bf53b7e8ae2b4ad"
)
SOURCE_PROBABILITIES_SHA256 = (
    "f5244941613e580c93ac83cc6eb1cde16dc5e5f9b76a75188f6759f01dba6357"
)
SCOPE = "consumed_inner1_event_mil_alarm_budget_posthoc_v1"


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value))


def _load_source() -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    expected = {
        SOURCE / "manifest.json": SOURCE_MANIFEST_SHA256,
        SOURCE / "result.json": SOURCE_RESULT_SHA256,
        SOURCE / "row_indices.i64.npy": SOURCE_ROWS_SHA256,
        SOURCE / "probabilities.f32.npy": SOURCE_PROBABILITIES_SHA256,
    }
    for path, digest in expected.items():
        if not path.is_file() or _sha256(path) != digest:
            raise ValueError(f"event-MIL source fingerprint mismatch: {path.name}")
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((SOURCE / "result.json").read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version")
        != "convnext1d_event_mil_inner1_artifact_v1"
        or manifest.get("result_sha256") != SOURCE_RESULT_SHA256
        or manifest.get("promotable") is not False
        or manifest.get("outer_held_accessed") is not False
        or manifest.get("new_held_axis_consumed") is not False
        or result.get("promotable") is not False
        or result.get("outer_held_accessed") is not False
    ):
        raise ValueError("event-MIL source contract mismatch")
    rows = np.load(SOURCE / "row_indices.i64.npy", mmap_mode="r", allow_pickle=False)
    probabilities = np.load(
        SOURCE / "probabilities.f32.npy", mmap_mode="r", allow_pickle=False
    )
    if rows.dtype != np.int64 or probabilities.dtype != np.float32 or rows.shape != probabilities.shape:
        raise ValueError("event-MIL source arrays are invalid")
    return result, rows, probabilities


def _grid() -> tuple[CausalAlarmBudgetConfig, ...]:
    result: list[CausalAlarmBudgetConfig] = []
    for threshold in (0.55, 0.575, 0.60, 0.625):
        overrides = sorted(
            {
                threshold,
                max(threshold, 0.65),
                max(threshold, 0.70),
                0.80,
                0.90,
                1.00,
            }
        )
        for override in overrides:
            for refill in (120.0, 300.0, 600.0, 900.0):
                for capacity, initial in ((1, 1), (1, 0), (2, 1)):
                    for consecutive in (1, 2):
                        result.append(
                            CausalAlarmBudgetConfig(
                                seizure_threshold=threshold,
                                override_threshold=override,
                                refill_seconds=refill,
                                capacity=capacity,
                                initial_tokens=initial,
                                minimum_consecutive=consecutive,
                                refractory_seconds=30.0,
                            )
                        )
    unique = tuple(dict.fromkeys(result))
    if not unique:
        raise RuntimeError("event-MIL alarm-budget grid is empty")
    return unique


def run(output_dir: Path = OUTPUT) -> dict[str, object]:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite event-MIL budget result: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    try:
        source_result, rows, probabilities = _load_source()
        store = load_train_timeline_store(
            v1_runner.DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=v1_runner.TIMELINE_SCHEMA_SHA256,
        )
        try:
            _audit, _edf_root, true_events = v1_runner._load_bound_train_sources(
                store,
                v1_runner.DEFAULT_TRAIN_AUDIT,
                v1_runner.DEFAULT_TRAIN_DURATIONS,
                v1_runner.DEFAULT_TRAIN_EVENTS,
            )
            configs = _grid()
            print(
                _canonical(
                    {
                        "phase": "event_mil_budget_grid_started",
                        "configurations": len(configs),
                        "rows": int(rows.size),
                    }
                ).decode("utf-8"),
                flush=True,
            )
            metric_rows: list[dict[str, object]] = []
            for index, config in enumerate(configs, start=1):
                metric, _alarms, _durations, _records = budget_runner._grid_metric_row(
                    config,
                    store=store,
                    rows=rows,
                    probabilities=probabilities,
                    truth_all=true_events,
                )
                metric_rows.append(metric)
                if index % 48 == 0 or index == len(configs):
                    print(
                        _canonical(
                            {
                                "phase": "event_mil_budget_grid_progress",
                                "completed": index,
                                "configurations": len(configs),
                            }
                        ).decode("utf-8"),
                        flush=True,
                    )
            selection = select_strict_diagnostic_result_v14(metric_rows)
            selection["scope"] = SCOPE
            selected_config = CausalAlarmBudgetConfig(
                **dict(selection["selected"]["config"])
            )
            selected_metrics = budget_runner._full_selected_metrics(
                store=store,
                rows=rows,
                probabilities=probabilities,
                truth_all=true_events,
                config=selected_config,
            )
        finally:
            store.close()
        result = {
            "schema_version": "convnext1d_event_mil_alarm_budget_result_v1",
            "scope": SCOPE,
            "promotable": False,
            "outer_held_accessed": False,
            "new_held_axis_consumed": False,
            "tusz_split": "train",
            "source": {
                "manifest_sha256": SOURCE_MANIFEST_SHA256,
                "result_sha256": SOURCE_RESULT_SHA256,
                "rows_sha256": SOURCE_ROWS_SHA256,
                "probabilities_sha256": SOURCE_PROBABILITIES_SHA256,
                "baseline_event": source_result["metrics"]["event"],
                "baseline_gt_10": source_result["metrics"]["gt_10"],
            },
            "selection": selection,
            "selected_metrics": selected_metrics,
            "grid": metric_rows,
            "resource": {
                "elapsed_seconds": time.perf_counter() - started,
                "input_array_bytes": int(rows.nbytes + probabilities.nbytes),
            },
        }
        result_path = staging / "result.json"
        _write_json(result_path, result)
        manifest = {
            "schema_version": "convnext1d_event_mil_alarm_budget_artifact_v1",
            "scope": SCOPE,
            "promotable": False,
            "decision": selection["decision"],
            "outer_held_accessed": False,
            "new_held_axis_consumed": False,
            "result_sha256": _sha256(result_path),
            "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "code_sha256": {
                "runner": _sha256(Path(__file__).resolve()),
                "budget_core": _sha256(
                    SCRIPT_DIR
                    / "optimized_pipeline"
                    / "convnext1d_causal_alarm_budget_v14.py"
                ),
            },
        }
        _write_json(staging / "manifest.json", manifest)
        os.replace(staging, output)
        return manifest
    except Exception:
        failure = {
            "schema_version": "convnext1d_event_mil_alarm_budget_failure_v1",
            "scope": SCOPE,
            "promotable": False,
            "outer_held_accessed": False,
            "new_held_axis_consumed": False,
            "elapsed_seconds": time.perf_counter() - started,
        }
        failed = output.with_name(output.name + ".FAILED.json")
        if not failed.exists():
            _write_json(failed, failure)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(_canonical(run(args.output_dir)).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
