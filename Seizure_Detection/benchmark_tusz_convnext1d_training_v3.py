"""Train-only microbenchmark for bounded buffered ConvNeXt1D v3 training."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import run_tusz_convnext1d_end_to_end_single_fold as v1_runner
from optimized_pipeline.convnext1d_end_to_end import (
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    TimelineSamplingConfig,
    TrainingSamplePlan,
    build_training_sample_plan,
    load_train_timeline_store,
)
from optimized_pipeline.convnext1d_end_to_end_run_support_v3 import (
    load_streaming_hybrid_source_v3,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v2 import (
    train_model_from_sample_plan as train_v2,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold_v3 import (
    train_model_from_sample_plan_buffered_v3,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
FALLBACK_MANIFEST_SHA256 = (
    "5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945"
)
DEFAULT_FALLBACK_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "train_streaming_fallback_v3_seed42"
    / "trusted_manifest.json"
)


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


def _subset_plan(plan: TrainingSamplePlan, limit: int) -> TrainingSamplePlan:
    rows = np.asarray(plan.row_indices, dtype=np.int64)
    weights = np.asarray(plan.sample_weights, dtype=np.float32)
    if limit > rows.size:
        raise ValueError("microbenchmark sample limit exceeds the inner plan")
    return TrainingSamplePlan(
        row_indices=np.array(rows[:limit], dtype=np.int64, copy=True),
        sample_weights=np.array(weights[:limit], dtype=np.float32, copy=True),
        provenance=tuple(plan.provenance) + (f"microbenchmark_prefix_{limit}",),
    )


def run(sample_limit: int = 512) -> dict[str, object]:
    if isinstance(sample_limit, bool) or sample_limit <= 0:
        raise ValueError("sample_limit must be positive")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    torch.use_deterministic_algorithms(True)
    store = load_train_timeline_store(
        v1_runner.DEFAULT_TIMELINE_STORE,
        expected_schema_sha256=v1_runner.TIMELINE_SCHEMA_SHA256,
    )
    source = None
    try:
        fold = v1_runner._load_json(
            v1_runner.DEFAULT_FOLD_MANIFEST,
            v1_runner.FROZEN_SOURCE_SHA256["fold_manifest"],
            "frozen patient fold manifest",
        )
        inner_assignment, outer_training, _outer_held = v1_runner._validate_outer_manifest(
            fold, store
        )
        patient_codes = v1_runner._patient_code_map(store)
        all_codes = set(patient_codes.values())
        inner_held = {
            patient for patient, inner in inner_assignment.items() if inner == 1
        }
        train_codes = {patient_codes[patient] for patient in outer_training - inner_held}
        plan = build_training_sample_plan(
            store.labels,
            store.patient_codes,
            store.record_codes,
            store.outer_folds,
            train_patient_codes=train_codes,
            held_patient_codes=all_codes - train_codes,
            config=TimelineSamplingConfig(
                seed=43,
                max_positive_per_record=8,
                max_negative_per_record=16,
                background_negative_per_record=1,
                negative_to_positive_ratio=2.0,
                short_event_weight=2.0,
                medium_event_weight=1.5,
            ),
        )
        plan = _subset_plan(plan, sample_limit)
        source, source_evidence = load_streaming_hybrid_source_v3(
            store,
            packed_manifest_path=v1_runner.DEFAULT_PACKED_MANIFEST,
            expected_packed_manifest_sha256=v1_runner.PACKED_MANIFEST_SHA256,
            fallback_manifest_path=DEFAULT_FALLBACK_MANIFEST,
            expected_fallback_manifest_sha256=FALLBACK_MANIFEST_SHA256,
            expected_patient_codes=patient_codes,
        )
        configs = (
            ("v2_batch4", train_v2, {"epochs": 1, "batch_size": 4}),
            (
                "v3_batch8_buffer256",
                train_model_from_sample_plan_buffered_v3,
                {"epochs": 1, "batch_size": 8, "shuffle_buffer_rows": 256},
            ),
            (
                "v3_batch16_buffer256",
                train_model_from_sample_plan_buffered_v3,
                {"epochs": 1, "batch_size": 16, "shuffle_buffer_rows": 256},
            ),
            (
                "v3_batch32_buffer512",
                train_model_from_sample_plan_buffered_v3,
                {"epochs": 1, "batch_size": 32, "shuffle_buffer_rows": 512},
            ),
        )
        reports = []
        model_config = EndToEndConvNeXtConfig(chunk_seconds=60)
        for name, trainer, options in configs:
            torch.manual_seed(43)
            model = CausalConvNeXt1DEndToEnd(model_config)
            monitor = v1_runner._PeakRSSMonitor()
            monitor.__enter__()
            started = time.perf_counter()
            audit = trainer(
                model,
                store,
                plan,
                source,
                seed=43,
                learning_rate=1e-3,
                weight_decay=1e-4,
                **options,
            )
            elapsed = time.perf_counter() - started
            resource = monitor.finish()
            reports.append(
                {
                    "name": name,
                    "configuration": dict(options),
                    "elapsed_seconds": elapsed,
                    "sample_presentations": int(
                        audit.get("sample_presentations", audit["sampled_rows"] * audit["epochs"])
                    ),
                    "samples_per_second": int(
                        audit.get("sample_presentations", audit["sampled_rows"] * audit["epochs"])
                    )
                    / elapsed,
                    "optimizer_steps": int(audit["optimizer_steps"]),
                    "mean_training_loss": float(audit["mean_training_loss"]),
                    "final_training_loss": float(audit["final_training_loss"]),
                    "resource": resource,
                }
            )
            del model
            gc.collect()
        return {
            "schema_version": "convnext1d_training_microbenchmark_v3",
            "scope": "train_only_nonpromotable_microbenchmark",
            "promotable": False,
            "inner_fold": 1,
            "sample_limit": sample_limit,
            "model_config": asdict(model_config),
            "parameter_count": sum(
                parameter.numel()
                for parameter in CausalConvNeXt1DEndToEnd(model_config).parameters()
            ),
            "source": source_evidence,
            "source_snapshot": source.snapshot(),
            "benchmark_code_sha256": _sha256(Path(__file__).resolve()),
            "reports": reports,
        }
    finally:
        if source is not None:
            source.close()
        store.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-limit", type=int, default=512)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run(args.sample_limit)
    raw = _canonical(result)
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite benchmark: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(raw)
    print(raw.decode("utf-8"), flush=True)


if __name__ == "__main__":
    main()
