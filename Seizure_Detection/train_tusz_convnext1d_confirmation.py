"""Reproducible smoke/resource runner for causal ConvNeXt1D confirmation.

Formal TUSZ evaluation is intentionally fail-closed until candidate-aligned raw
EEG and the frozen train-only fold manifest are supplied.  Synthetic mode tests
the engineering path only and can never produce an acceptance decision.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from optimized_pipeline.convnext1d_confirmation import (
    FROZEN_FOLD_MANIFEST_SHA256,
    CandidateSequenceDataset,
    ConvNeXt1DConfig,
    ConvNeXt1DConfirmation,
    FormalEvaluationConfig,
    ResourceLimits,
    assess_acceptance,
    benchmark_candidate_model,
    benchmark_columnar_candidate_store_load,
    benchmark_training_step,
    build_nested_oof_folds,
    load_and_validate_fold_manifest,
    load_candidate_store,
    run_formal_nested_oof,
)
from optimized_pipeline.convnext1d_nested_store import (
    NestedCandidateStore,
    benchmark_nested_selection_validation,
    run_nested_formal_oof,
)


DEFAULT_MANIFEST = Path(
    "results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42/"
    "patient_fold_manifest.json"
)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def atomic_write_text(path: Path, content: str) -> None:
    """Flush a same-directory temporary file before atomic summary replacement."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise


def run_synthetic_smoke(seed: int = 42) -> dict[str, object]:
    """Exercise model, optimisation, folds, threshold, and resource gate."""

    set_deterministic(seed)
    config = ConvNeXt1DConfig(
        channels=8,
        sample_rate_hz=20,
        history_seconds=30,
        local_seconds=(2, 5),
        width=12,
        depths=(1, 1, 1),
        kernel_size=5,
        expansion=2,
        dropout=0.0,
    )
    generator = torch.Generator().manual_seed(seed)
    batch_size = 12
    signal = torch.randn(
        batch_size,
        config.channels,
        config.history_samples,
        generator=generator,
    )
    labels = torch.tensor([0, 1] * (batch_size // 2), dtype=torch.float32)
    # A causal signal signature immediately preceding the decision time.
    time_axis = torch.arange(2 * config.sample_rate_hz, dtype=torch.float32)
    signature = 2.0 * torch.sin(2.0 * torch.pi * 4.0 * time_axis / config.sample_rate_hz)
    signal[labels == 1, :4, -signature.numel() :] += signature[None, None, :]
    lead_mask = torch.ones(batch_size, config.channels)
    lead_mask[0, 6:] = 0.0
    valid_mask = torch.ones(batch_size, config.history_samples)

    model = ConvNeXt1DConfirmation(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    model.train()
    initial_loss = None
    final_loss = None
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_logits_sequence(signal, lead_mask, valid_mask)[:, -1]
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        if initial_loss is None:
            initial_loss = float(loss.detach())
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach())

    model.eval()
    with torch.inference_mode():
        probabilities = model(signal, lead_mask, valid_mask).cpu().numpy()
    patients = np.repeat([f"synthetic_p{i}" for i in range(8)], 2)
    records = np.asarray([f"synthetic_r{i}_{j}" for i in range(8) for j in range(2)])
    folds = build_nested_oof_folds(
        patients,
        records,
        source_split="train",
        outer_splits=4,
        inner_splits=3,
        random_state=seed,
    )
    synthetic_threshold = float(np.median(probabilities))
    resources = benchmark_candidate_model(
        model,
        batch_size=4,
        iterations=3,
        warmup=1,
        limits=ResourceLimits(
            max_parameters=250_000,
            max_activation_tensor_volume_bytes=256 * 1024 * 1024,
            min_candidates_per_second=0.1,
        ),
    )
    acceptance = assess_acceptance(
        baseline_event_sensitivity=0.0,
        baseline_false_alarms_per_hour=1.0,
        candidate_event_sensitivity=0.0,
        candidate_false_alarms_per_hour=1.0,
        evidence_bundle={"evidence_scope": "synthetic_only"},
    )
    return {
        "mode": "synthetic_smoke",
        "evidence_scope": "synthetic_only_not_for_model_acceptance",
        "seed": seed,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "probability_shape": list(probabilities.shape),
        "probability_finite": bool(np.isfinite(probabilities).all()),
        "nested_outer_folds": len({fold.outer_fold_id for fold in folds}),
        "nested_outer_inner_combinations": len(folds),
        "synthetic_threshold_not_frozen": synthetic_threshold,
        "threshold_status": "not_eligible_for_official_freezing",
        "resources": resources,
        "acceptance": acceptance,
    }


def run_resource_benchmark(seed: int = 42) -> dict[str, object]:
    set_deterministic(seed)
    config = ConvNeXt1DConfig()
    model = ConvNeXt1DConfirmation(config)
    history = config.history_samples
    recordings = {("resource_patient", "resource_record"): np.zeros(
        (config.channels, history + 4), dtype=np.float32
    )}
    candidates = [
        {"patient_id": "resource_patient", "record_id": "resource_record",
         "end_sample": history + index, "label": index % 2}
        for index in range(4)
    ]
    dataset = CandidateSequenceDataset(
        recordings, candidates, history_samples=history, channels=config.channels
    )
    return {
        "mode": "resource_benchmark",
        "config": {
            "channels": config.channels,
            "sample_rate_hz": config.sample_rate_hz,
            "history_seconds": config.history_seconds,
            "local_seconds": list(config.local_seconds),
            "width": config.width,
            "depths": list(config.depths),
        },
        "resources": benchmark_training_step(
            model, dataset,
            batch_size=4,
            limits=ResourceLimits(),
        ),
    }


def run_formal(
    *,
    candidate_store: Path,
    manifest_path: Path,
    expected_provenance_path: Path,
    output_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
) -> dict[str, object]:
    """Run only after the real training-step resource gate passes."""

    store_header = json.loads(candidate_store.read_text(encoding="utf-8"))
    if store_header.get("schema_version") == "convnext1d_candidate_store_v2":
        raise RuntimeError(
            "official formal rejects global v2 OOF candidate selection leakage; "
            "an audited outer-specific convnext1d_candidate_store_v3 is required"
        )
    if store_header.get("schema_version") != "convnext1d_candidate_store_v3":
        raise ValueError("official formal requires candidate store v3")

    manifest = load_and_validate_fold_manifest(
        manifest_path, FROZEN_FOLD_MANIFEST_SHA256
    )
    expected_provenance = json.loads(
        expected_provenance_path.read_text(encoding="utf-8")
    )
    if not isinstance(expected_provenance, dict):
        raise ValueError("expected provenance JSON must contain an object")
    nested = NestedCandidateStore.load(
        candidate_store, manifest, expected_provenance
    )
    resource_limits = ResourceLimits()
    def resources_for(view):
        store = view.store
        model_config = ConvNeXt1DConfig(
            channels=store.channels, sample_rate_hz=store.sample_rate_hz,
            history_seconds=store.history_seconds, local_seconds=store.local_seconds,
        )
        return benchmark_training_step(
            ConvNeXt1DConfirmation(model_config), store.dataset(),
            batch_size=batch_size, limits=resource_limits,
        )
    return run_nested_formal_oof(
        nested, FormalEvaluationConfig(epochs=epochs, batch_size=batch_size, seed=seed),
        resources_for,
        output_dir=output_dir,
        max_open_mmaps=resource_limits.max_open_mmaps,
    )


def run_columnar_store_smoke(
    *, candidate_store: Path, manifest_path: Path,
    expected_provenance_path: Path,
) -> dict[str, object]:
    """Benchmark JSON parsing plus validated v2 memmap load/close."""

    manifest = load_and_validate_fold_manifest(
        manifest_path, FROZEN_FOLD_MANIFEST_SHA256
    )
    expected = json.loads(expected_provenance_path.read_text(encoding="utf-8"))
    if not isinstance(expected, dict):
        raise ValueError("expected provenance JSON must contain an object")
    return {
        "mode": "columnar_store_smoke",
        "resources": benchmark_columnar_candidate_store_load(
            candidate_store, manifest, expected
        ),
    }


def run_nested_store_smoke(
    *, candidate_store: Path, manifest_path: Path,
    expected_provenance_path: Path,
) -> dict[str, object]:
    """Validate all five v3 score/selection axes and measure their peak RSS."""

    manifest = load_and_validate_fold_manifest(
        manifest_path, FROZEN_FOLD_MANIFEST_SHA256
    )
    expected = json.loads(expected_provenance_path.read_text(encoding="utf-8"))
    if not isinstance(expected, dict) or not isinstance(expected.get("outer_views"), dict):
        raise ValueError("v3 expected provenance requires an outer_views object")
    nested = NestedCandidateStore.load(
        candidate_store, manifest, expected
    )
    return {
        "mode": "nested_store_smoke",
        "schema_version": "convnext1d_candidate_store_v3",
        "resources": benchmark_nested_selection_validation(nested),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("synthetic-smoke", "resource-benchmark", "columnar-store-smoke",
                 "nested-store-smoke",
                 "validate-manifest", "formal"),
        default="synthetic-smoke",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate-store", type=Path)
    parser.add_argument("--expected-provenance", type=Path)
    parser.add_argument("--formal-output-dir", type=Path,
                        default=Path("output/convnext1d_confirmation/formal_oof"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.mode == "synthetic-smoke":
        result = run_synthetic_smoke(args.seed)
    elif args.mode == "resource-benchmark":
        result = run_resource_benchmark(args.seed)
    elif args.mode == "columnar-store-smoke":
        if args.candidate_store is None:
            parser.error("--candidate-store is required for --mode columnar-store-smoke")
        if args.expected_provenance is None:
            parser.error("--expected-provenance is required for --mode columnar-store-smoke")
        result = run_columnar_store_smoke(
            candidate_store=args.candidate_store,
            manifest_path=args.manifest,
            expected_provenance_path=args.expected_provenance,
        )
    elif args.mode == "nested-store-smoke":
        if args.candidate_store is None:
            parser.error("--candidate-store is required for --mode nested-store-smoke")
        if args.expected_provenance is None:
            parser.error("--expected-provenance is required for --mode nested-store-smoke")
        result = run_nested_store_smoke(
            candidate_store=args.candidate_store,
            manifest_path=args.manifest,
            expected_provenance_path=args.expected_provenance,
        )
    elif args.mode == "validate-manifest":
        manifest = load_and_validate_fold_manifest(
            args.manifest, FROZEN_FOLD_MANIFEST_SHA256
        )
        result = {
            "mode": "validate_manifest",
            "path": str(args.manifest),
            "sha256": FROZEN_FOLD_MANIFEST_SHA256,
            "top_level_keys": sorted(manifest.payload),
            "outer_folds_count": manifest.payload["outer_folds_count"],
            "inner_folds_count": manifest.payload["inner_folds_count"],
        }
    else:
        if args.candidate_store is None:
            parser.error("--candidate-store is required for --mode formal")
        if args.expected_provenance is None:
            parser.error("--expected-provenance is required for --mode formal")
        result = run_formal(
            candidate_store=args.candidate_store,
            manifest_path=args.manifest,
            expected_provenance_path=args.expected_provenance,
            output_dir=args.formal_output_dir,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.output is not None:
        atomic_write_text(args.output, rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
