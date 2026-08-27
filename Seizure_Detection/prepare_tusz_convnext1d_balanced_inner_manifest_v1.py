"""Prepare an independent 140/140/140/140 ConvNeXt inner-fold manifest.

Only the frozen TUSZ train timeline and the recovered outer-2 manifest are
opened.  Official event truth and every outer-2-held label remain untouched.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid
from typing import Mapping, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Seizure_Detection.optimized_pipeline.convnext1d_balanced_inner_oof_v1 import (
    PatientBalanceStatsV1,
    assign_balanced_inner_folds_v1,
    build_balanced_outer_manifest_v1,
)


SCOPE = "train_only_outer2_balanced_inner_manifest_v1"
OUTER_FOLD = 2
INNER_FOLDS = 4
SEED = 43
EXPECTED_TRAINING_PATIENTS = 560
EXPECTED_PATIENTS_PER_FOLD = 140
SOURCE_MANIFEST_SHA256 = (
    "313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083"
)
SOURCE_MANIFEST = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "outer2_inner0_maximum_fresh_confirmation_v1_seed43"
    / "recovered_fold_manifest.json"
)
TIMELINE_SCHEMA_SHA256 = (
    "5021493c578fdb702e81542be9002133de0a2ebfb4d347d7f11c82ced3fbdd81"
)
DEFAULT_TIMELINE_STORE = (
    REPO_ROOT / "output" / "convnext1d_confirmation" / "train_columnar_v1"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_transformer"
    / "balanced_inner_manifest_v1_seed43"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    payload = _canonical_bytes(value)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _load_source_manifest(path: Path) -> dict[str, object]:
    if not path.is_file() or _sha256(path) != SOURCE_MANIFEST_SHA256:
        raise ValueError("recovered source manifest fingerprint mismatch")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("recovered source manifest is invalid JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("recovered source manifest must be an object")
    return payload


def build_dry_run_contract() -> dict[str, object]:
    return {
        "scope": SCOPE,
        "source_split": "train",
        "outer_fold": OUTER_FOLD,
        "inner_folds": INNER_FOLDS,
        "seed": SEED,
        "expected_training_patients": EXPECTED_TRAINING_PATIENTS,
        "expected_patients_per_fold": EXPECTED_PATIENTS_PER_FOLD,
        "source_manifest": str(SOURCE_MANIFEST),
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "timeline_store": str(DEFAULT_TIMELINE_STORE),
        "timeline_schema_sha256": TIMELINE_SCHEMA_SHA256,
        "timeline_labels_used": True,
        "event_truth_used": False,
        "outer_held_labels_used": False,
        "outer_held_truth_used": False,
        "xgboost_accessed": False,
        "tcn_accessed": False,
        "dev_eval_accessed": False,
        "shared_manifest_modified": False,
        "output": str(DEFAULT_OUTPUT),
    }


def _positive_runs(labels: np.ndarray) -> int:
    values = np.asarray(labels)
    if values.ndim != 1 or values.size <= 0 or not np.isin(values, (0, 1)).all():
        raise ValueError("record labels must be a nonempty binary vector")
    return int(values[0] == 1) + int(
        np.count_nonzero((values[1:] == 1) & (values[:-1] == 0))
    )


def collect_outer_training_patient_stats_v1(
    store: object,
    training_patients: set[str],
    outer_held_patients: set[str],
) -> tuple[dict[str, PatientBalanceStatsV1], dict[str, object]]:
    """Aggregate labels record by record without indexing an outer-held row."""

    if not training_patients or not outer_held_patients or training_patients & outer_held_patients:
        raise ValueError("outer train/held patient sets are invalid")
    accumulators = {
        patient: {"rows": 0, "positive_rows": 0, "positive_runs": 0, "records": 0}
        for patient in training_patients
    }
    selected_rows = 0
    skipped_outer_held_rows = 0
    selected_records = 0
    skipped_outer_held_records = 0
    observed_patients: set[str] = set()
    for record in store.records:
        patient = str(record["patient_id"])
        start = int(record["row_start"])
        stop = int(record["row_stop"])
        if stop <= start:
            raise ValueError("timeline record boundary is invalid")
        observed_patients.add(patient)
        if patient in outer_held_patients:
            # Deliberately do not form a labels slice on this branch.
            skipped_outer_held_rows += stop - start
            skipped_outer_held_records += 1
            continue
        if patient not in training_patients:
            raise ValueError("timeline contains a patient outside recovered outer partition")
        labels = store.labels[start:stop]
        positive_rows = int(np.count_nonzero(labels))
        bucket = accumulators[patient]
        bucket["rows"] += stop - start
        bucket["positive_rows"] += positive_rows
        bucket["positive_runs"] += _positive_runs(labels)
        bucket["records"] += 1
        selected_rows += stop - start
        selected_records += 1
    if observed_patients != training_patients | outer_held_patients:
        raise ValueError("timeline and recovered manifest patient universes disagree")
    stats = {
        patient: PatientBalanceStatsV1(patient_id=patient, **values)
        for patient, values in accumulators.items()
    }
    if len(stats) != EXPECTED_TRAINING_PATIENTS or any(row.records <= 0 for row in stats.values()):
        raise ValueError("outer-training patient coverage is incomplete")
    audit = {
        "selected_training_patients": len(stats),
        "selected_training_records": selected_records,
        "selected_training_rows": selected_rows,
        "skipped_outer_held_patients": len(outer_held_patients),
        "skipped_outer_held_records": skipped_outer_held_records,
        "skipped_outer_held_rows": skipped_outer_held_rows,
        "outer_held_labels_indexed": False,
        "event_truth_indexed": False,
    }
    return stats, audit


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    # Keep the heavyweight Torch-dependent training contract out of pure unit
    # test imports.  It is loaded only for an actual authenticated preparation.
    from Seizure_Detection import run_tusz_convnext1d_end_to_end_single_fold as source_contract

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    store = None
    try:
        source = _load_source_manifest(SOURCE_MANIFEST)
        store = source_contract.load_train_timeline_store(
            DEFAULT_TIMELINE_STORE,
            expected_schema_sha256=TIMELINE_SCHEMA_SHA256,
        )
        _old_inner, training, outer_held = source_contract._validate_outer_manifest(
            source, store
        )
        if len(training) != EXPECTED_TRAINING_PATIENTS:
            raise ValueError("unexpected recovered outer-training patient count")
        stats, label_access_audit = collect_outer_training_patient_stats_v1(
            store, training, outer_held
        )
        assignment, balance_audit = assign_balanced_inner_folds_v1(
            tuple(stats.values()), folds=INNER_FOLDS, seed=SEED
        )
        balanced = build_balanced_outer_manifest_v1(
            source,
            assignment=assignment,
            patient_stats=stats,
            outer_fold=OUTER_FOLD,
            seed=SEED,
        )
        counts = [sum(value == fold for value in assignment.values()) for fold in range(INNER_FOLDS)]
        if counts != [EXPECTED_PATIENTS_PER_FOLD] * INNER_FOLDS:
            raise RuntimeError("balanced manifest patient-count gate failed")

        manifest_name = "balanced_patient_fold_manifest.json"
        audit_name = "balance_audit.json"
        _write_json(staging / manifest_name, balanced)
        complete_audit = {
            "scope": SCOPE,
            "source_split": "train",
            "outer_fold": OUTER_FOLD,
            "seed": SEED,
            "label_access": label_access_audit,
            "balance": balance_audit,
            "patient_stats": [asdict(stats[patient]) for patient in sorted(stats)],
        }
        _write_json(staging / audit_name, complete_audit)
        result_manifest = {
            **build_dry_run_contract(),
            "status": "complete",
            "promotable": False,
            "purpose": "balanced_inner_oof_partition_only",
            "output": str(output),
            "elapsed_seconds": time.perf_counter() - started,
            "fold_patient_counts": counts,
            "fold_totals": balance_audit["fold_totals"],
            "assignment_sha256": balance_audit["assignment_sha256"],
            "source_manifest_rechecked": _sha256(SOURCE_MANIFEST) == SOURCE_MANIFEST_SHA256,
            "artifacts_sha256": {
                manifest_name: _sha256(staging / manifest_name),
                audit_name: _sha256(staging / audit_name),
            },
        }
        if not result_manifest["source_manifest_rechecked"]:
            raise RuntimeError("recovered source manifest changed during preparation")
        _write_json(staging / "manifest.json", result_manifest)
        staging.replace(output)
        return {
            "output": str(output),
            "manifest": str(output / "manifest.json"),
            "manifest_sha256": _sha256(output / "manifest.json"),
            "fold_patient_counts": counts,
            "fold_totals": balance_audit["fold_totals"],
            "elapsed_seconds": result_manifest["elapsed_seconds"],
        }
    except BaseException:
        if staging.exists() and staging.parent == output.parent:
            shutil.rmtree(staging)
        raise
    finally:
        if store is not None:
            store.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = build_dry_run_contract() if args.dry_run else run(args.output)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
