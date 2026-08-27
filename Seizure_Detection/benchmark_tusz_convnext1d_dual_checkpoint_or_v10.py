"""Benchmark two causal ConvNeXt checkpoints sequentially on one fold-3 patient."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Sequence
import uuid

import numpy as np
import torch

from Seizure_Detection import evaluate_tusz_convnext1d_dual_checkpoint_or_fold3_v10 as dual
from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract
from Seizure_Detection import train_tusz_convnext1d_duration_hard_negative_fold3_v10 as v10
from Seizure_Detection import train_tusz_convnext1d_duration_recall_fold3_ablation_v9 as v9
from Seizure_Detection.optimized_pipeline.convnext1d_dual_checkpoint_or_v10 import (
    fuse_dual_checkpoint_or_v10,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
)
from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    score_records_dense_streaming,
)


SCOPE = "train_fold3_single_patient_dual_convnext_inference_benchmark_v10"
HARD_RSS_DELTA_BYTES = 512 * 1024 * 1024
DEFAULT_OUTPUT = (
    v9.REPO_ROOT
    / "output"
    / "convnext1d_duration_recall"
    / "fold3_dual_or_resource_benchmark_v10_seed46.json"
)


def build_dry_run_contract() -> dict[str, object]:
    return {
        "schema_version": "convnext1d_dual_checkpoint_resource_contract_v10",
        "scope": SCOPE,
        "source_split": "train",
        "benchmark_scope": "single_fold3_patient_sequential_inference",
        "models": 2,
        "parameter_count": 60866,
        "chunk_seconds": 60,
        "strictly_causal": True,
        "future_dependency_samples": 0,
        "fold0_accessed": False,
        "outer_held_accessed": False,
        "dev_eval_accessed": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "transformer_accessed": False,
        "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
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


def _authenticated_checkpoint(
    root: Path,
    manifest: dict[str, object],
    name: str,
) -> Path:
    artifacts = manifest.get("artifacts_sha256")
    path = root / name
    if (
        not isinstance(artifacts, dict)
        or name not in artifacts
        or not path.is_file()
        or _sha256(path) != str(artifacts[name])
    ):
        raise ValueError(f"dual benchmark {name} fingerprint mismatch")
    return path


def _load_model(checkpoint: Path) -> CausalConvNeXt1DEndToEnd:
    model = CausalConvNeXt1DEndToEnd(EndToEndConvNeXtConfig(chunk_seconds=60))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _smallest_validation_patient(store: object, validation_codes: set[int]) -> tuple[int, str, int]:
    totals: dict[int, tuple[str, int]] = {}
    for record in store.records:
        code = int(record["patient_code"])
        if code not in validation_codes:
            continue
        patient = str(record["patient_id"])
        rows = int(record["row_stop"]) - int(record["row_start"])
        prior = totals.get(code)
        if prior is None:
            totals[code] = (patient, rows)
        elif prior[0] != patient:
            raise ValueError("fold3 patient identity is inconsistent")
        else:
            totals[code] = (patient, prior[1] + rows)
    if set(totals) != set(validation_codes):
        raise ValueError("fold3 validation patient coverage is incomplete")
    code, (patient, rows) = min(totals.items(), key=lambda item: (item[1][1], item[0]))
    return code, patient, rows


def run(output_path: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output_path).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite dual benchmark: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    store = None
    source = None
    original_packed_loader = v9.source_loader.load_packed_signal_source
    try:
        v9_manifest = dual._load_manifest(
            v9.DEFAULT_OUTPUT,
            dual.V9_MANIFEST_SHA256,
            "convnext1d_duration_recall_artifact_v9",
        )
        v10_manifest = dual._load_manifest(
            v10.DEFAULT_OUTPUT,
            dual.V10_MANIFEST_SHA256,
            "convnext1d_duration_hard_negative_artifact_v10",
        )
        baseline_checkpoint = _authenticated_checkpoint(
            v9.DEFAULT_OUTPUT, v9_manifest, "baseline_model_state.pt"
        )
        duration_checkpoint = _authenticated_checkpoint(
            v10.DEFAULT_OUTPUT, v10_manifest, "model_state.pt"
        )
        store, patient_codes, route, *_unused = v9._prepare_plans()
        patient_code, patient_id, expected_rows = _smallest_validation_patient(
            store, set(route.validation_codes)
        )
        v9.source_loader.load_packed_signal_source = (
            v9.load_packed_signal_source_focal_compat_v1
        )
        source, source_evidence = v9.source_loader.load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=v9.balanced.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=v9.balanced.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=v9.balanced.DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=v9.balanced.FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        baseline_model = _load_model(baseline_checkpoint)
        duration_model = _load_model(duration_checkpoint)
        parameter_count = sum(value.numel() for value in baseline_model.parameters()) + sum(
            value.numel() for value in duration_model.parameters()
        )
        if parameter_count != 60866:
            raise RuntimeError("dual benchmark parameter count drift")
        gc.collect()
        monitor = source_contract._PeakRSSMonitor()
        monitor.__enter__()
        started = time.perf_counter()
        baseline_started = time.perf_counter()
        baseline = score_records_dense_streaming(
            baseline_model,
            store,
            {patient_code},
            source,
            chunk_seconds=60,
        )
        baseline_seconds = time.perf_counter() - baseline_started
        duration_started = time.perf_counter()
        duration = score_records_dense_streaming(
            duration_model,
            store,
            {patient_code},
            source,
            chunk_seconds=60,
        )
        duration_seconds = time.perf_counter() - duration_started
        fused = fuse_dual_checkpoint_or_v10(
            baseline.row_indices,
            baseline.probabilities,
            duration.row_indices,
            duration.probabilities,
        )
        elapsed = time.perf_counter() - started
        resource = monitor.finish()
        resource.update(
            {
                "hard_rss_delta_limit_bytes_exclusive": HARD_RSS_DELTA_BYTES,
                "passed": int(resource["sampled_peak_rss_delta_bytes"])
                < HARD_RSS_DELTA_BYTES,
            }
        )
        if (
            len(fused.row_indices) != expected_rows
            or baseline.future_dependency_samples != 0
            or duration.future_dependency_samples != 0
            or fused.audit["future_dependency_samples"] != 0
        ):
            raise RuntimeError("dual benchmark coverage or causality audit failed")
        result = {
            "schema_version": "convnext1d_dual_checkpoint_resource_result_v10",
            "scope": SCOPE,
            "contract": build_dry_run_contract(),
            "patient_id": patient_id,
            "patient_code": patient_code,
            "record_codes": list(baseline.record_codes),
            "rows": len(fused.row_indices),
            "baseline_seconds": baseline_seconds,
            "duration_seconds": duration_seconds,
            "sequential_seconds": elapsed,
            "sequential_decisions_per_second": len(fused.row_indices) / elapsed,
            "parameter_count": parameter_count,
            "resource": resource,
            "fusion_audit": dict(fused.audit),
            "source_evidence": source_evidence,
            "source_snapshot": source.snapshot(),
            "checkpoint_sha256": {
                "baseline": _sha256(baseline_checkpoint),
                "duration": _sha256(duration_checkpoint),
            },
            "fold0_accessed": False,
            "outer_held_accessed": False,
            "dev_eval_accessed": False,
            "xgboost_accessed": False,
            "tcn_accessed": False,
            "transformer_accessed": False,
            "promotable": False,
        }
        with temporary.open("xb") as handle:
            handle.write(_canonical(result))
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(output)
        print(
            _canonical(
                {
                    "phase": "dual_resource_benchmark_published",
                    "output": str(output),
                    "sha256": _sha256(output),
                    "patient_id": patient_id,
                    "rows": len(fused.row_indices),
                    "sequential_decisions_per_second": result[
                        "sequential_decisions_per_second"
                    ],
                    "sampled_peak_rss_delta_bytes": resource[
                        "sampled_peak_rss_delta_bytes"
                    ],
                    "resource_passed": resource["passed"],
                }
            ).decode("utf-8"),
            flush=True,
        )
        return result
    finally:
        v9.source_loader.load_packed_signal_source = original_packed_loader
        if source is not None:
            source.close()
        if store is not None:
            store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.dry_run:
        print(_canonical(build_dry_run_contract()).decode("utf-8"))
        return 0
    run(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
