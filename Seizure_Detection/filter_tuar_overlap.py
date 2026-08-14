"""Remove specified cross-dataset patient tokens from a TUAR WindowBatch."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
except ImportError:
    from optimized_pipeline.contracts import WindowBatch


DEFAULT_TUEP_OVERLAP = (
    "aaaaagxr", "aaaaajqo", "aaaaakfq", "aaaaalzg",
    "aaaaamhb", "aaaaamoa", "aaaaapre",
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def filter_batch(
    input_path,
    output_path,
    audit_path,
    overlap_tokens=DEFAULT_TUEP_OVERLAP,
):
    batch = WindowBatch.from_npz(input_path)
    overlap_tokens = tuple(sorted(set(str(token) for token in overlap_tokens)))
    raw_tokens = np.asarray([str(value).split("::", 1)[-1] for value in batch.patient_ids])
    remove_mask = np.isin(raw_tokens, overlap_tokens)
    keep = np.flatnonzero(~remove_mask)
    filtered = batch.subset(keep)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    filtered.to_npz(output_path)

    remaining_tokens = set(
        str(value).split("::", 1)[-1] for value in filtered.patient_ids
    )
    removed_tokens = sorted(set(raw_tokens[remove_mask].tolist()))
    payload = {
        "format_version": 1,
        "input": str(Path(input_path).resolve()),
        "output": str(Path(output_path).resolve()),
        "input_sha256": _sha256(input_path),
        "output_sha256": _sha256(output_path),
        "feature_schema_id": filtered.feature_schema_id,
        "feature_dim": int(filtered.features.shape[1]),
        "window_seconds": float(filtered.window_seconds),
        "excluded_overlap_patients": list(overlap_tokens),
        "excluded_patients_present": removed_tokens,
        "excluded_patient_count": len(removed_tokens),
        "excluded_window_count": int(remove_mask.sum()),
        "excluded_record_count": int(np.unique(batch.record_ids[remove_mask]).size),
        "excluded_positive_windows": int(batch.labels[remove_mask].sum()),
        "input_counts": {
            "windows": int(batch.size),
            "positive_windows": int(batch.labels.sum()),
            "patients": int(np.unique(batch.patient_ids).size),
            "records": int(np.unique(batch.record_ids).size),
        },
        "output_counts": {
            "windows": int(filtered.size),
            "positive_windows": int(filtered.labels.sum()),
            "patients": int(np.unique(filtered.patient_ids).size),
            "records": int(np.unique(filtered.record_ids).size),
        },
        "remaining_overlap_tokens": sorted(remaining_tokens.intersection(overlap_tokens)),
        "all_features_finite": bool(np.isfinite(filtered.features).all()),
        "row_alignment_verified": bool(
            filtered.features.shape[0] == filtered.labels.size == filtered.patient_ids.size
            == filtered.record_ids.size == filtered.starts_seconds.size
        ),
    }
    if payload["remaining_overlap_tokens"]:
        raise AssertionError("overlap tokens remain after filtering")
    Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
    Path(audit_path).write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=DEFAULT_TUEP_OVERLAP,
        help="Raw patient tokens to remove from TUAR",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            filter_batch(args.input, args.output, args.audit, args.exclude),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
