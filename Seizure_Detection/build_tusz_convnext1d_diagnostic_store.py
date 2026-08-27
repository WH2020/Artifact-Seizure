"""CLI for the non-promotable ConvNeXt1D diagnostic reference store.

This entry point never trains a model, reads EEG, computes predictions, or audits
predictions.  It can only normalize externally supplied diagnostic metrics after
an authenticated resource/provenance preflight.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import uuid

if __package__ in (None, ""):
    # Support the documented ``python Seizure_Detection/<script>.py`` form.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Seizure_Detection.optimized_pipeline.convnext1d_diagnostic_store import (
    DiagnosticStoreError,
    DiagnosticStoreGapError,
    build_diagnostic_store,
    load_diagnostic_store,
    normalize_external_diagnostic_metrics,
)


def _read_object(path: Path, label: str) -> dict[str, object]:
    try:
        with path.open("rb") as handle:
            value = json.load(handle)
    except (OSError, ValueError, TypeError) as exc:
        raise DiagnosticStoreError(f"invalid {label} JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise DiagnosticStoreError(f"{label} JSON must be an object")
    return value


def _write_exclusive_atomic(path: Path, value: object) -> None:
    if path.exists():
        raise DiagnosticStoreError(f"output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f"{path.name}.building-{uuid.uuid4().hex}")
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    try:
        with staging.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise DiagnosticStoreError(
                "concurrent publisher created the output; refusing replacement"
            )
        os.rename(staging, path)
    except BaseException:
        # A partial metrics JSON is not useful diagnostic evidence.  The store
        # builder itself retains FAILED evidence for source/build failures.
        try:
            staging.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build/verify the non-promotable ConvNeXt1D diagnostic store"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="build the authenticated reference store")
    build.add_argument("--candidate-plan", type=Path, required=True)
    build.add_argument("--packed-signals", type=Path, required=True)
    build.add_argument("--columnar-store", type=Path, required=True)
    build.add_argument("--expected-packed-manifest-sha256", required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument(
        "--gap-evidence-json",
        type=Path,
        help=(
            "atomically persist an expected held+nested-OOF coverage gap; "
            "the build still exits as failed and never creates the store"
        ),
    )
    build.add_argument(
        "--max-rss-delta-bytes", type=int, default=512 * 1024 * 1024
    )

    verify = subparsers.add_parser("verify", help="rehash and validate a published store")
    verify.add_argument("--store", type=Path, required=True)
    verify.add_argument("--expected-store-manifest-sha256", required=True)

    normalize = subparsers.add_parser(
        "normalize-external-diagnostic-metrics",
        help="normalize external metrics only; performs no model/EEG/prediction audit",
    )
    normalize.add_argument("--store", type=Path, required=True)
    normalize.add_argument("--expected-store-manifest-sha256", required=True)
    normalize.add_argument("--outer-fold", type=int, choices=range(5), required=True)
    normalize.add_argument("--resource-preflight-json", type=Path, required=True)
    normalize.add_argument("--metrics-json", type=Path, required=True)
    normalize.add_argument("--output-json", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "build":
        try:
            result = build_diagnostic_store(
                args.candidate_plan,
                args.packed_signals,
                args.columnar_store,
                args.output_dir,
                expected_packed_manifest_sha256=args.expected_packed_manifest_sha256,
                max_rss_delta_bytes=args.max_rss_delta_bytes,
            )
        except DiagnosticStoreGapError as exc:
            if args.gap_evidence_json is not None:
                _write_exclusive_atomic(
                    args.gap_evidence_json,
                    {
                        "schema_version": "convnext1d_diagnostic_gap_v1",
                        "status": "failed",
                        "acceptance_conclusion": "controlled_reject",
                        "promotable": False,
                        "store_output_created": False,
                        "gap_evidence": exc.gap_evidence,
                    },
                )
            raise
        print(json.dumps(result, sort_keys=True))
        return 0
    if args.command == "verify":
        with load_diagnostic_store(
            args.store,
            expected_manifest_sha256=args.expected_store_manifest_sha256,
        ) as store:
            outer_folds = store.manifest["outer_folds"]
            result = {
                "status": "verified",
                "format_id": store.manifest["format_id"],
                "scope": store.manifest["scope"],
                "promotable": False,
                "acceptance_conclusion": "controlled_reject",
                "records": store.manifest["records"],
                "held_candidates": sum(
                    int(row["held_candidates"]) for row in outer_folds
                ),
                "train_oof_candidates": sum(
                    int(row["train_oof_candidates"]) for row in outer_folds
                ),
            }
        print(json.dumps(result, sort_keys=True))
        return 0
    if args.command == "normalize-external-diagnostic-metrics":
        preflight_path: Path = args.resource_preflight_json
        metrics_path: Path = args.metrics_json
        preflight = _read_object(preflight_path, "external resource/provenance preflight")
        metrics = _read_object(metrics_path, "external diagnostic metrics")
        result = normalize_external_diagnostic_metrics(
            args.store,
            expected_store_manifest_sha256=args.expected_store_manifest_sha256,
            outer_fold=args.outer_fold,
            resource_preflight=preflight,
            external_metrics=metrics,
        )
        _write_exclusive_atomic(args.output_json, result)
        print(json.dumps(result, sort_keys=True))
        return 0
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DiagnosticStoreError as exc:
        failure = {"status": "failed", "error": str(exc)}
        if isinstance(exc, DiagnosticStoreGapError):
            failure["gap_evidence"] = exc.gap_evidence
        print(json.dumps(failure, sort_keys=True), file=sys.stderr)
        raise SystemExit(2)
