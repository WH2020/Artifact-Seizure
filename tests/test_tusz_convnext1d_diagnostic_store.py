from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stdout

import numpy as np

from Seizure_Detection.optimized_pipeline.convnext1d_confirmation import (
    FROZEN_FOLD_MANIFEST_SHA256,
)
from Seizure_Detection.optimized_pipeline.convnext1d_diagnostic_store import (
    DiagnosticStoreError,
    DiagnosticStoreGapError,
    build_diagnostic_store,
    load_diagnostic_store,
    normalize_external_diagnostic_metrics,
    _PeakRssSampler,
)
from Seizure_Detection.build_tusz_convnext1d_diagnostic_store import main as diagnostic_cli_main


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")), "utf-8")


def _flat(path: Path, value: object, dtype: str) -> None:
    np.asarray(value, dtype=dtype).tofile(path)


class SyntheticPackedBackend:
    """Test double for the official authenticated packed backend loader."""

    def __init__(
        self,
        manifest_path: Path,
        expected_sha: str,
        records: list[dict[str, object]],
        candidate_record_indices: set[int],
    ):
        root = manifest_path.parent
        if _sha(manifest_path) != expected_sha:
            raise DiagnosticStoreError("packed manifest SHA mismatch")
        manifest = json.loads(manifest_path.read_text("utf-8"))
        if manifest["schema_version"] != "packed_signal_shards_v1":
            raise DiagnosticStoreError("wrong packed format")
        for name, expected in manifest["artifacts_sha256"].items():
            if _sha(root / name) != expected:
                raise DiagnosticStoreError("packed artifact hash mismatch")
        self.manifest = manifest
        self.record_code = np.load(root / "record_code.npy", mmap_mode="r")
        self.patient_code = np.load(root / "patient_code.npy", mmap_mode="r")
        self.shard_id = np.load(root / "shard_id.npy", mmap_mode="r")
        self.byte_offset = np.load(root / "byte_offset.npy", mmap_mode="r")
        self.samples = np.load(root / "samples.npy", mmap_mode="r")
        self.lead_mask = np.load(root / "lead_mask.npy", mmap_mode="r")
        self._arrays = [
            self.record_code,
            self.patient_code,
            self.shard_id,
            self.byte_offset,
            self.samples,
            self.lead_mask,
        ]
        if set(self.record_code.astype(int).tolist()) != candidate_record_indices:
            raise DiagnosticStoreError("packed union mismatch")
        if max(candidate_record_indices, default=-1) >= len(records):
            raise DiagnosticStoreError("packed record outside records")

    def close(self) -> None:
        for value in self._arrays:
            mmap = getattr(value, "_mmap", None)
            if mmap is not None:
                mmap.close()


def _packed_loader(path: Path, expected_sha: str, records, candidate_record_indices):
    return SyntheticPackedBackend(path, expected_sha, records, candidate_record_indices)


def _make_fixture(root: Path, packed_mode: str = "combined") -> dict[str, object]:
    candidate = root / "candidate"
    columnar = root / "columnar"
    packed = root / "packed"
    candidate.mkdir()
    columnar.mkdir()
    packed.mkdir()

    records = 15
    rows = records
    record_code = np.arange(rows, dtype="<u2")
    patient_code = np.arange(rows, dtype="<u2")
    outer_fold = (np.arange(rows) % 5).astype("i1")
    starts = np.zeros(rows, dtype="<f8")
    labels = (np.arange(rows) % 2).astype("i1")
    _flat(columnar / "record_code.u16", record_code, "<u2")
    _flat(columnar / "patient_code.u16", patient_code, "<u2")
    _flat(columnar / "outer_fold.i8", outer_fold, "i1")
    _flat(columnar / "starts.f64", starts, "<f8")
    _flat(columnar / "labels.i8", labels, "i1")
    (columnar / "features.f32").write_bytes(b"poison: never open")
    with (columnar / "records.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for code in range(records):
            handle.write(
                json.dumps(
                    {
                        "record_code": code,
                        "record_id": f"record-{code}",
                        "patient_code": code,
                        "patient_id": f"patient-{code}",
                        "outer_fold": code % 5,
                        "row_start": code,
                        "row_stop": code + 1,
                        "windows": 1,
                        "duration_seconds": 1.0,
                        "edf_relative_path": f"train/p{code}/record-{code}.edf",
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
    output_hashes = {}
    for name in (
        "features.f32",
        "labels.i8",
        "outer_fold.i8",
        "patient_code.u16",
        "record_code.u16",
        "records.jsonl",
        "starts.f64",
    ):
        output_hashes[name] = _sha(columnar / name)
    _json(
        columnar / "schema.json",
        {
            "format_version": 1,
            "scope": "complete_official_train",
            "promotable": True,
            "rows": rows,
            "records": records,
            "feature_dim": 80,
            "window_seconds": 1.0,
            "output_sha256": output_hashes,
            "columns": {
                "features.f32": {"dtype": "<f4", "shape": [rows, 80]},
                "labels.i8": {"dtype": "|i1", "shape": [rows]},
                "outer_fold.i8": {"dtype": "|i1", "shape": [rows]},
                "patient_code.u16": {"dtype": "<u2", "shape": [rows]},
                "record_code.u16": {"dtype": "<u2", "shape": [rows]},
                "starts.f64": {"dtype": "<f8", "shape": [rows]},
            },
        },
    )

    held_scores = np.asarray(
        [0.5, 0.1, 0.7, 0.2, 0.8, 0.3, 0.6, 0.1, 0.9, 0.4, 0.2, 0.75, 0.1, 0.55, 0.2],
        dtype="<f4",
    )
    held_thresholds = np.full(rows, 0.5, dtype="<f4")
    held_bitmap = held_scores >= held_thresholds
    _flat(candidate / "held_scores.f32", held_scores, "<f4")
    _flat(candidate / "held_thresholds.f32", held_thresholds, "<f4")
    _flat(candidate / "held_candidate_bitmap.u8", held_bitmap, "u1")
    artifacts: dict[str, str] = {}
    outer_entries = []
    audit_files = {
        "schema.json": {"sha256": _sha(columnar / "schema.json")},
        "records.jsonl": {"sha256": output_hashes["records.jsonl"]},
        "labels.i8": {"sha256": output_hashes["labels.i8"]},
        "outer_fold.i8": {"sha256": output_hashes["outer_fold.i8"]},
        "patient_code.u16": {"sha256": output_hashes["patient_code.u16"]},
        "record_code.u16": {"sha256": output_hashes["record_code.u16"]},
        "starts.f64": {"sha256": output_hashes["starts.f64"]},
        "train_durations": {"sha256": hashlib.sha256(b"durations").hexdigest()},
        "train_events": {"sha256": hashlib.sha256(b"events").hexdigest()},
    }
    oof_union: set[int] = set()
    held_union: set[int] = set()
    for outer in range(5):
        directory = candidate / f"outer{outer}"
        directory.mkdir()
        held_axis = np.flatnonzero(outer_fold == outer).astype("<i8")
        local_bitmap = held_bitmap[held_axis]
        held_candidate_axis = held_axis[local_bitmap]
        held_union.update(record_code[held_candidate_axis].astype(int).tolist())
        oof_axis = np.flatnonzero(outer_fold != outer).astype("<i8")
        oof_scores = np.asarray(
            [0.5 if index == 0 else (0.65 if int(row) % 3 == 0 else 0.1) for index, row in enumerate(oof_axis)],
            dtype="<f4",
        )
        oof_inner = (np.arange(oof_axis.size) % 4).astype("i1")
        oof_selected = oof_axis[oof_scores >= np.float32(0.5)]
        oof_union.update(record_code[oof_selected].astype(int).tolist())
        payload = {
            "timeline_source_row_index.i64": (held_axis, "<i8"),
            "scores.f32": (held_scores[held_axis], "<f4"),
            "labels.i8": (labels[held_axis], "i1"),
            "candidate_bitmap.u8": (local_bitmap, "u1"),
            "candidate_source_row_index.i64": (held_candidate_axis, "<i8"),
            "stage_provenance.u8": (np.zeros(held_axis.size), "u1"),
            "oof_source_row_index.i64": (oof_axis, "<i8"),
            "oof_scores.f32": (oof_scores, "<f4"),
            "oof_inner_fold.i8": (oof_inner, "i1"),
        }
        local_hashes = {}
        for name, (values, dtype) in payload.items():
            _flat(directory / name, values, dtype)
            local_hashes[name] = _sha(directory / name)
            artifacts[f"outer{outer}/{name}"] = local_hashes[name]
        inner_tokens = {}
        for inner in range(4):
            token = hashlib.sha256(f"outer{outer}-inner{inner}".encode()).hexdigest()
            inner_tokens[str(inner)] = token
            audit_files[f"nested_artifact:outer{outer}_inner{inner}/training_audit.json"] = {
                "sha256": token
            }
        final_token = hashlib.sha256(f"outer{outer}-final".encode()).hexdigest()
        audit_files[f"nested_artifact:outer{outer}_outer_final/training_audit.json"] = {
            "sha256": final_token
        }
        outer_entries.append(
            {
                "outer_fold": outer,
                "path": f"outer{outer}",
                "timeline_rows": int(held_axis.size),
                "candidates": int(held_candidate_axis.size),
                "oof_rows": int(oof_axis.size),
                "alarm_config": {"seizure_threshold": 0.5},
                "inner_audit_tokens": inner_tokens,
                "outer_final_audit_token": final_token,
                "artifacts_sha256": local_hashes,
                "timeline_axis_sha256": local_hashes["timeline_source_row_index.i64"],
                "candidate_axis_sha256": local_hashes["candidate_source_row_index.i64"],
            }
        )
    for name in ("held_scores.f32", "held_thresholds.f32", "held_candidate_bitmap.u8"):
        artifacts[name] = _sha(candidate / name)
    candidate_manifest = {
        "format_id": "tusz_xgb_candidate_plan_v1",
        "format_version": 1,
        "scope": "non_promotable_constraint_diagnostic_v1",
        "promotable": False,
        "candidate_rule": "current_window_xgb_score_gte_outer_frozen_alarm_threshold",
        "source_snapshot": {
            "rows": rows,
            "nested_verification": {
                "scope": "formal_frozen_nested_stages_v1",
                "promotable": True,
                "passed": True,
                "stages": 25,
                "nested_stage_manifest_sha256": hashlib.sha256(b"stages").hexdigest(),
            },
            "files": audit_files,
        },
        "outer_folds": outer_entries,
        "artifacts_sha256": artifacts,
    }
    _json(candidate / "candidate_plan_manifest_v1.json", candidate_manifest)
    candidate_sha = _sha(candidate / "candidate_plan_manifest_v1.json")

    combined = held_union | oof_union
    packed_codes = sorted(held_union if packed_mode == "held_only" else combined)
    arrays = {
        "patient_code.npy": np.asarray(packed_codes, dtype="<u2"),
        "record_code.npy": np.asarray(packed_codes, dtype="<u2"),
        "shard_id.npy": np.zeros(len(packed_codes), dtype="<u2"),
        "byte_offset.npy": np.arange(len(packed_codes), dtype="<u8") * 8 * 50 * 4,
        "samples.npy": np.full(len(packed_codes), 50, dtype="<u4"),
        "lead_mask.npy": np.ones((len(packed_codes), 8), dtype="u1"),
    }
    if packed_codes:
        arrays["lead_mask.npy"][-1, 3] = 0
    for name, values in arrays.items():
        np.save(packed / name, values, allow_pickle=False)
    _json(
        packed / "source_index.json",
        [{"record_code": code, "record_id": f"record-{code}"} for code in packed_codes],
    )
    np.zeros((len(packed_codes), 8, 50), dtype="<f4").tofile(packed / "signals-000.raw")
    packed_artifacts = {
        name: _sha(packed / name)
        for name in list(arrays) + ["source_index.json", "signals-000.raw"]
    }
    descriptors = {
        name.removesuffix(".npy"): {
            "path": name,
            "sha256": packed_artifacts[name],
            "size_bytes": (packed / name).stat().st_size,
            "dtype": values.dtype.str,
            "shape": list(values.shape),
        }
        for name, values in arrays.items()
    }
    _json(
        packed / "packed_signal_manifest.json",
        {
            "schema_version": "packed_signal_shards_v1",
            "scope": "non_promotable_diagnostic_packed_signals_v1",
            "promotable": False,
            "source_split": "train",
            "sample_rate_hz": 50,
            "channels": 8,
            "record_count": len(packed_codes),
            "index_columns": descriptors,
            "shards": [{
                "shard_id": 0, "path": "signals-000.raw",
                "sha256": packed_artifacts["signals-000.raw"],
                "size_bytes": (packed / "signals-000.raw").stat().st_size,
                "records": len(packed_codes),
            }],
            "source_index": {
                "path": "source_index.json", "sha256": packed_artifacts["source_index.json"],
                "records": len(packed_codes),
            },
            "artifacts_sha256": packed_artifacts,
        },
    )
    return {
        "candidate": candidate,
        "candidate_sha": candidate_sha,
        "columnar": columnar,
        "packed": packed,
        "packed_sha": _sha(packed / "packed_signal_manifest.json"),
        "held_union": held_union,
        "oof_union": oof_union,
        "combined": combined,
    }


class DiagnosticStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.fixture = _make_fixture(self.root)
        self.output = self.root / "store"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _build(self, **kwargs):
        return build_diagnostic_store(
            self.fixture["candidate"], self.fixture["packed"], self.fixture["columnar"], self.output,
            expected_packed_manifest_sha256=self.fixture["packed_sha"],
            expected_candidate_manifest_sha256=self.fixture["candidate_sha"],
            packed_loader=_packed_loader, max_rss_delta_bytes=64 * 1024 * 1024, **kwargs,
        )

    def _store_sha(self) -> str:
        return _sha(self.output / "diagnostic_store_manifest_v1.json")

    def _rehash_candidate(self, outer: int, name: str) -> None:
        manifest_path = self.fixture["candidate"] / "candidate_plan_manifest_v1.json"
        manifest = json.loads(manifest_path.read_text("utf-8"))
        path = self.fixture["candidate"] / f"outer{outer}" / name
        digest = _sha(path)
        manifest["outer_folds"][outer]["artifacts_sha256"][name] = digest
        manifest["artifacts_sha256"][f"outer{outer}/{name}"] = digest
        _json(manifest_path, manifest)
        self.fixture["candidate_sha"] = _sha(manifest_path)

    def _rebind_columnar_source(self) -> None:
        manifest_path = self.fixture["candidate"] / "candidate_plan_manifest_v1.json"
        manifest = json.loads(manifest_path.read_text("utf-8"))
        schema_path = self.fixture["columnar"] / "schema.json"
        schema = json.loads(schema_path.read_text("utf-8"))
        files = manifest["source_snapshot"]["files"]
        files["schema.json"]["sha256"] = _sha(schema_path)
        for name in (
            "records.jsonl", "labels.i8", "outer_fold.i8", "patient_code.u16",
            "record_code.u16", "starts.f64",
        ):
            files[name]["sha256"] = schema["output_sha256"][name]
        _json(manifest_path, manifest)
        self.fixture["candidate_sha"] = _sha(manifest_path)

    def test_build_reference_store_uses_real_schema_and_keeps_all_records(self) -> None:
        manifest = self._build()
        self.assertFalse(manifest["promotable"])
        self.assertEqual(manifest["acceptance_conclusion"], "controlled_reject")
        self.assertEqual(manifest["records"], 15)
        self.assertEqual(manifest["combined_record_union_count"], len(self.fixture["combined"]))
        with load_diagnostic_store(
            self.output, expected_manifest_sha256=self._store_sha(), expected_outer=0
        ) as store:
            self.assertEqual(len(store.records), 15)
            outer = store.outer(0)
            self.assertTrue(np.all(outer.train_candidate_end_samples == 50))
            self.assertTrue(np.all(outer.held_candidate_end_samples == 50))

    def test_verify_cli_reports_held_and_train_candidate_totals(self) -> None:
        manifest = self._build()
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            status = diagnostic_cli_main([
                "verify", "--store", str(self.output),
                "--expected-store-manifest-sha256", self._store_sha(),
            ])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(status, 0)
        self.assertEqual(
            payload["held_candidates"],
            sum(int(row["held_candidates"]) for row in manifest["outer_folds"]),
        )
        self.assertEqual(
            payload["train_oof_candidates"],
            sum(int(row["train_oof_candidates"]) for row in manifest["outer_folds"]),
        )

    def test_held_only_packed_fails_before_staging_with_exact_gap_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = _make_fixture(root, packed_mode="held_only")
            target = root / "store"
            with self.assertRaises(DiagnosticStoreGapError) as caught:
                build_diagnostic_store(
                    fixture["candidate"], fixture["packed"], fixture["columnar"], target,
                    expected_packed_manifest_sha256=fixture["packed_sha"],
                    expected_candidate_manifest_sha256=fixture["candidate_sha"], packed_loader=_packed_loader,
                )
            evidence = caught.exception.gap_evidence
            self.assertEqual(
                evidence["missing_combined_record_codes"],
                sorted(fixture["combined"] - fixture["held_union"]),
            )
            self.assertEqual(evidence["packed_record_count"], len(fixture["held_union"]))
            self.assertEqual(len(evidence["per_outer"]), 5)
            self.assertFalse(target.exists())
            self.assertEqual(list(root.glob("store.building-*")), [])
            self.assertEqual(list(root.glob("store.FAILED-*")), [])

    def test_build_cli_atomically_persists_gap_evidence_without_masking_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            evidence_path = root / "gap.json"
            evidence = {
                "scope": "non_promotable_nested_candidate_packed_gap_v1",
                "candidate_manifest_sha256": "a" * 64,
                "packed_manifest_sha256": "b" * 64,
                "missing_combined_record_codes": [2, 7],
                "acceptance_conclusion": "controlled_reject",
                "promotable": False,
            }
            with mock.patch(
                "Seizure_Detection.build_tusz_convnext1d_diagnostic_store.build_diagnostic_store",
                side_effect=DiagnosticStoreGapError(evidence),
            ):
                with self.assertRaises(DiagnosticStoreGapError):
                    diagnostic_cli_main([
                        "build",
                        "--candidate-plan", str(root / "candidate"),
                        "--packed-signals", str(root / "packed"),
                        "--columnar-store", str(root / "columnar"),
                        "--expected-packed-manifest-sha256", "b" * 64,
                        "--output-dir", str(root / "store"),
                        "--gap-evidence-json", str(evidence_path),
                    ])
            payload = json.loads(evidence_path.read_text("utf-8"))
            self.assertEqual(payload["schema_version"], "convnext1d_diagnostic_gap_v1")
            self.assertEqual(payload["status"], "failed")
            self.assertEqual(payload["acceptance_conclusion"], "controlled_reject")
            self.assertFalse(payload["promotable"])
            self.assertFalse(payload["store_output_created"])
            self.assertEqual(payload["gap_evidence"], evidence)
            self.assertFalse((root / "store").exists())
            self.assertEqual(list(root.glob("gap.json.building-*")), [])

    def test_oof_threshold_equality_is_selected_and_inner_axis_is_preserved(self) -> None:
        self._build()
        with load_diagnostic_store(
            self.output, expected_manifest_sha256=self._store_sha(), expected_outer=0
        ) as store:
            outer = store.outer(0)
            self.assertEqual(float(outer.train_candidate_scores[0]), 0.5)
            self.assertIn(int(outer.train_candidate_inner_folds[0]), range(4))

    def test_rejects_oof_axis_gap_and_bad_inner_fold(self) -> None:
        for name, mutate, message in (
            ("oof_source_row_index.i64", lambda a: a.__setitem__(0, 0), "OOF axis"),
            ("oof_inner_fold.i8", lambda a: a.__setitem__(0, 4), "inner fold"),
        ):
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    fixture = _make_fixture(root)
                    path = fixture["candidate"] / "outer0" / name
                    dtype = "<i8" if name.endswith("i64") else "i1"
                    values = np.fromfile(path, dtype=dtype)
                    mutate(values)
                    values.tofile(path)
                    manifest_path = fixture["candidate"] / "candidate_plan_manifest_v1.json"
                    manifest = json.loads(manifest_path.read_text("utf-8"))
                    digest = _sha(path)
                    manifest["outer_folds"][0]["artifacts_sha256"][name] = digest
                    manifest["artifacts_sha256"][f"outer0/{name}"] = digest
                    _json(manifest_path, manifest)
                    with self.assertRaisesRegex(DiagnosticStoreError, message):
                        build_diagnostic_store(
                            fixture["candidate"], fixture["packed"], fixture["columnar"], root / "out",
                            expected_packed_manifest_sha256=fixture["packed_sha"],
                            expected_candidate_manifest_sha256=_sha(manifest_path), packed_loader=_packed_loader,
                        )

    def test_rejects_held_scatter_leakage(self) -> None:
        path = self.fixture["candidate"] / "outer0" / "timeline_source_row_index.i64"
        values = np.fromfile(path, dtype="<i8")
        values[0] = 1
        values.tofile(path)
        self._rehash_candidate(0, path.name)
        with self.assertRaisesRegex(DiagnosticStoreError, "held axis"):
            self._build()

    def test_rejects_candidate_axis_not_bidirectional(self) -> None:
        path = self.fixture["candidate"] / "outer0" / "candidate_source_row_index.i64"
        values = np.fromfile(path, dtype="<i8")
        values[0] += 5
        values.tofile(path)
        self._rehash_candidate(0, path.name)
        with self.assertRaisesRegex(DiagnosticStoreError, "candidate.*held"):
            self._build()

    def test_never_opens_features_matrix(self) -> None:
        original = Path.open

        def guarded(path, *args, **kwargs):
            if path.name == "features.f32":
                raise AssertionError("features.f32 opened")
            return original(path, *args, **kwargs)

        with mock.patch.object(Path, "open", guarded):
            self._build()

    def test_expected_packed_manifest_sha_is_mandatory_and_exact(self) -> None:
        with self.assertRaisesRegex(DiagnosticStoreError, "packed manifest SHA"):
            build_diagnostic_store(
                self.fixture["candidate"], self.fixture["packed"], self.fixture["columnar"], self.output,
                expected_packed_manifest_sha256="0" * 64,
                expected_candidate_manifest_sha256=self.fixture["candidate_sha"], packed_loader=_packed_loader,
            )

    def test_record_bound_end_sample_is_strict(self) -> None:
        starts = np.memmap(self.fixture["columnar"] / "starts.f64", mode="r+", dtype="<f8")
        starts[0] = 1.0
        starts.flush()
        del starts
        schema_path = self.fixture["columnar"] / "schema.json"
        schema = json.loads(schema_path.read_text("utf-8"))
        schema["output_sha256"]["starts.f64"] = _sha(self.fixture["columnar"] / "starts.f64")
        _json(schema_path, schema)
        self._rebind_columnar_source()
        with self.assertRaisesRegex(DiagnosticStoreError, "record-bounded"):
            self._build()

    def test_source_toctou_fails_atomically_with_failed_evidence(self) -> None:
        path = self.fixture["columnar"] / "starts.f64"

        def drift():
            with path.open("ab") as handle:
                handle.write(b"drift")

        with self.assertRaisesRegex(DiagnosticStoreError, "source drift"):
            self._build(before_publish_hook=drift)
        self.assertFalse(self.output.exists())
        failed = list(self.root.glob("store.FAILED-*"))
        self.assertEqual(len(failed), 1)
        self.assertEqual(json.loads((failed[0] / "FAILED.json").read_text("utf-8"))["status"], "failed")

    def test_build_resource_gate_includes_axis_audit_and_leaves_no_target(self) -> None:
        samples = iter((0, 100 * 1024 * 1024))
        with self.assertRaisesRegex(DiagnosticStoreError, "resource gate"):
            self._build(rss_probe=lambda: next(samples))
        self.assertFalse(self.output.exists())
        self.assertEqual(len(list(self.root.glob("store.FAILED-*"))), 1)

    def test_explicit_promotion_request_fails_closed(self) -> None:
        with self.assertRaisesRegex(DiagnosticStoreError, "formal promotion"):
            self._build(request_promotable=True)

    def _axis_hashes(self, outer_fold: int) -> dict[str, str]:
        manifest = json.loads(
            (self.output / "diagnostic_store_manifest_v1.json").read_text("utf-8")
        )
        artifacts = manifest["outer_folds"][outer_fold]["artifacts_sha256"]
        return {
            "held_candidate_axis_sha256": artifacts[
                "held_candidate_source_row_index.i64"
            ]["sha256"],
            "train_candidate_axis_sha256": artifacts[
                "train_candidate_source_row_index.i64"
            ]["sha256"],
        }

    def _external_preflight(self, outer_fold: int = 2) -> dict[str, object]:
        manifest = json.loads(
            (self.output / "diagnostic_store_manifest_v1.json").read_text("utf-8")
        )
        coverage = manifest["packed_coverage_evidence"]
        hashes = {
            "model_sha256": "1" * 64,
            "config_sha256": "2" * 64,
            "candidate_manifest_sha256": coverage["candidate_manifest_sha256"],
            "packed_manifest_sha256": coverage["packed_manifest_sha256"],
            "store_manifest_sha256": self._store_sha(),
            "prediction_sha256": "3" * 64,
            "candidate_axis_sha256": manifest["candidate_axis_sha256"],
            "model_audit_sha256": "4" * 64,
            "prediction_audit_sha256": "5" * 64,
            "candidate_audit_sha256": "6" * 64,
            "mmap_audit_sha256": "7" * 64,
            **self._axis_hashes(outer_fold),
        }
        return {
            **hashes,
            "outer_fold": outer_fold,
            "passed": True,
            "parameters": 1000,
            "max_parameters": 10000,
            "activation_peak_bytes": 2000,
            "max_activation_peak_bytes": 20000,
            "rss_start_bytes": 1000,
            "sampled_peak_rss_bytes": 4000,
            "sampled_peak_rss_delta_bytes": 3000,
            "max_sampled_peak_rss_delta_bytes": 30000,
            "candidates_per_second": 25.0,
        }

    def _external_metrics(self, outer_fold: int = 2) -> dict[str, object]:
        return {
            "model_name": "convnext1d_confirmation",
            "event_sensitivity": 0.8,
            "false_alarms_per_hour": 10.0,
            "duty_cycle": 0.05,
            "latency_seconds": 2.0,
            "window_metrics": {"auroc": 0.7},
            "patient_metrics": [],
            "duration_metrics": {
                "le_10s": {"events": 1, "sensitivity": 1.0},
                "10_30s": {"events": 1, "sensitivity": 1.0},
                "30_60s": {"events": 1, "sensitivity": 1.0},
                "gt_60s": {"events": 1, "sensitivity": 1.0},
            },
            "threshold": 0.5,
            "fold_manifest_sha256": "8" * 64,
            "event_merge_semantics": "overlap_only",
            "alarm_config": {
                "seizure_threshold": 0.5,
                "artifact_suppression": 0.0,
                "seizure_override_threshold": 0.9,
                "vote_window": 1,
                "votes_required": 1,
                "min_alarm_seconds": 1.0,
                "merge_gap_seconds": 0.0,
                "refractory_seconds": 60.0,
            },
            "outer_fold": outer_fold,
            **self._axis_hashes(outer_fold),
        }

    def test_external_normalization_requires_complete_preflight_before_builder(self) -> None:
        self._build()
        called = []
        with self.assertRaisesRegex(DiagnosticStoreError, "preflight is incomplete"):
            normalize_external_diagnostic_metrics(
                self.output,
                expected_store_manifest_sha256=self._store_sha(),
                outer_fold=2,
                resource_preflight={"passed": True},
                external_metrics=self._external_metrics(),
                comparison_builder=lambda **kwargs: called.append(kwargs) or {},
            )
        self.assertEqual(called, [])

    def test_external_normalization_reuses_comparison_v1_and_disclaims_execution(self) -> None:
        self._build()
        calls = []

        def comparison_builder(**kwargs):
            calls.append(kwargs)
            return {
                "schema_version": "candidate_confirmation_comparison_v1",
                "acceptance": kwargs["acceptance"],
                "event_metrics": {
                    "event_sensitivity": kwargs["event_sensitivity"],
                    "false_alarms_per_hour": kwargs["false_alarms_per_hour"],
                    "latency_seconds": kwargs["latency_seconds"],
                },
                "duration_strata": kwargs["duration_metrics"],
            }

        result = normalize_external_diagnostic_metrics(
            self.output,
            expected_store_manifest_sha256=self._store_sha(),
            outer_fold=3,
            resource_preflight=self._external_preflight(3),
            external_metrics=self._external_metrics(3),
            comparison_builder=comparison_builder,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["schema_version"], "candidate_confirmation_comparison_v1")
        self.assertEqual(result["acceptance"]["decision"], "controlled_reject")
        provenance = result["diagnostic_provenance"]
        self.assertFalse(provenance["model_executed"])
        self.assertFalse(provenance["eeg_read"])
        self.assertFalse(provenance["predictions_computed"])
        self.assertFalse(provenance["prediction_audit_performed"])

    def test_published_loader_requires_expected_manifest_sha(self) -> None:
        self._build()
        with self.assertRaises(TypeError):
            load_diagnostic_store(self.output)

    def test_global_held_bitmap_must_match_all_local_scatters(self) -> None:
        path = self.fixture["candidate"] / "held_candidate_bitmap.u8"
        values = np.fromfile(path, dtype="u1")
        values[0] ^= 1
        values.tofile(path)
        manifest_path = self.fixture["candidate"] / "candidate_plan_manifest_v1.json"
        manifest = json.loads(manifest_path.read_text("utf-8"))
        manifest["artifacts_sha256"][path.name] = _sha(path)
        _json(manifest_path, manifest)
        self.fixture["candidate_sha"] = _sha(manifest_path)
        with self.assertRaisesRegex(DiagnosticStoreError, "global held bitmap"):
            self._build()

    def test_loader_rejects_deleted_artifact_hash_even_with_new_manifest_sha(self) -> None:
        self._build()
        manifest_path = self.output / "diagnostic_store_manifest_v1.json"
        manifest = json.loads(manifest_path.read_text("utf-8"))
        manifest["artifacts_sha256"].pop("outer0/held_candidate_score.f32")
        _json(manifest_path, manifest)
        with self.assertRaisesRegex(DiagnosticStoreError, "artifact key"):
            load_diagnostic_store(
                self.output, expected_manifest_sha256=_sha(manifest_path)
            )

    def test_repeated_outer_view_reuses_mmaps(self) -> None:
        self._build()
        manifest_path = self.output / "diagnostic_store_manifest_v1.json"
        with load_diagnostic_store(
            self.output,
            expected_manifest_sha256=_sha(manifest_path),
            expected_outer=0,
        ) as store:
            first = store.outer(0)
            mapped = len(store._arrays)
            second = store.outer(0)
            self.assertIs(first, second)
            self.assertEqual(len(store._arrays), mapped)

    def test_builder_reports_continuous_sampled_peak_rss(self) -> None:
        manifest = self._build()
        resource = manifest["resource"]
        self.assertIn("sampled_peak_rss_bytes", resource)
        self.assertIn("10ms", resource["measurement"])

    def test_external_normalizer_exists_and_old_eval_name_is_not_exported(self) -> None:
        from Seizure_Detection.optimized_pipeline import convnext1d_diagnostic_store as module

        self.assertTrue(hasattr(module, "normalize_external_diagnostic_metrics"))
        self.assertNotIn("run_single_outer_diagnostic", module.__all__)

    def test_candidate_source_snapshot_binds_columnar_and_event_truth(self) -> None:
        manifest_path = self.fixture["candidate"] / "candidate_plan_manifest_v1.json"
        manifest = json.loads(manifest_path.read_text("utf-8"))
        manifest["source_snapshot"]["files"]["labels.i8"]["sha256"] = "0" * 64
        _json(manifest_path, manifest)
        self.fixture["candidate_sha"] = _sha(manifest_path)
        with self.assertRaisesRegex(DiagnosticStoreError, "source_snapshot.*labels"):
            self._build()
        manifest = json.loads(manifest_path.read_text("utf-8"))
        manifest["source_snapshot"]["files"]["labels.i8"]["sha256"] = _sha(
            self.fixture["columnar"] / "labels.i8"
        )
        manifest["source_snapshot"]["files"].pop("train_events")
        _json(manifest_path, manifest)
        self.fixture["candidate_sha"] = _sha(manifest_path)
        with self.assertRaisesRegex(DiagnosticStoreError, "event truth"):
            self._build()

    def test_patient_cannot_appear_in_two_outer_folds(self) -> None:
        records_path = self.fixture["columnar"] / "records.jsonl"
        records = [json.loads(line) for line in records_path.read_text("utf-8").splitlines()]
        records[1]["patient_code"] = records[0]["patient_code"]
        records[1]["patient_id"] = records[0]["patient_id"]
        records_path.write_text(
            "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in records),
            "utf-8",
        )
        patient_codes = np.memmap(
            self.fixture["columnar"] / "patient_code.u16", mode="r+", dtype="<u2"
        )
        patient_codes[1] = patient_codes[0]
        patient_codes.flush()
        del patient_codes
        schema_path = self.fixture["columnar"] / "schema.json"
        schema = json.loads(schema_path.read_text("utf-8"))
        schema["output_sha256"]["records.jsonl"] = _sha(records_path)
        schema["output_sha256"]["patient_code.u16"] = _sha(
            self.fixture["columnar"] / "patient_code.u16"
        )
        _json(schema_path, schema)
        self._rebind_columnar_source()
        with self.assertRaisesRegex(DiagnosticStoreError, "patient.*multiple outer"):
            self._build()

    def test_zero_candidate_records_are_explicitly_supported(self) -> None:
        manifest = self._build()
        self.assertEqual(
            manifest["zero_combined_candidate_records"], 15 - len(self.fixture["combined"])
        )
        with load_diagnostic_store(
            self.output, expected_manifest_sha256=self._store_sha()
        ) as store:
            zero = [row for row in store.records if not row["has_combined_candidate"]]
            self.assertGreater(len(zero), 0)
            self.assertTrue(all(row["lead_mask"] is None for row in zero))

    def test_loader_rejects_manifest_and_dtype_shape_tampering(self) -> None:
        self._build()
        manifest_path = self.output / "diagnostic_store_manifest_v1.json"
        original_sha = self._store_sha()
        manifest = json.loads(manifest_path.read_text("utf-8"))
        manifest["scope"] = "crafted"
        _json(manifest_path, manifest)
        with self.assertRaisesRegex(DiagnosticStoreError, "manifest SHA"):
            load_diagnostic_store(
                self.output, expected_manifest_sha256=original_sha
            )
        manifest["scope"] = "non_promotable_constraint_diagnostic_v1"
        descriptor = manifest["artifacts_sha256"]["outer0/held_candidate_score.f32"]
        descriptor["dtype"] = "<f8"
        manifest["outer_folds"][0]["artifacts_sha256"][
            "held_candidate_score.f32"
        ]["dtype"] = "<f8"
        _json(manifest_path, manifest)
        with self.assertRaisesRegex(DiagnosticStoreError, "dtype/shape"):
            load_diagnostic_store(
                self.output, expected_manifest_sha256=_sha(manifest_path)
            )

    def test_loader_rechecks_state_before_outer_use(self) -> None:
        self._build()
        store = load_diagnostic_store(
            self.output, expected_manifest_sha256=self._store_sha(), expected_outer=0
        )
        try:
            with (self.output / "outer0" / "held_candidate_score.f32").open("ab") as handle:
                handle.write(b"drift")
            with self.assertRaisesRegex(DiagnosticStoreError, "source drift"):
                store.outer(0)
        finally:
            store.close()

    def test_concurrent_target_is_never_replaced(self) -> None:
        marker = self.output / "owner.txt"

        def competitor():
            self.output.mkdir()
            marker.write_text("competitor", "utf-8")

        with self.assertRaisesRegex(DiagnosticStoreError, "concurrent publisher"):
            self._build(before_publish_hook=competitor)
        self.assertEqual(marker.read_text("utf-8"), "competitor")
        self.assertEqual(len(list(self.root.glob("store.FAILED-*"))), 1)

    def test_external_normalization_rejects_hash_binding_mismatch(self) -> None:
        self._build()
        preflight = self._external_preflight(0)
        preflight["prediction_sha256"] = "not-a-hash"
        with self.assertRaisesRegex(DiagnosticStoreError, "SHA-256"):
            normalize_external_diagnostic_metrics(
                self.output,
                expected_store_manifest_sha256=self._store_sha(),
                outer_fold=0,
                resource_preflight=preflight,
                external_metrics=self._external_metrics(0),
                comparison_builder=lambda **_: {},
            )

    def test_external_preflight_and_metrics_must_bind_same_outer_axes(self) -> None:
        self._build()
        preflight = self._external_preflight()
        metrics = self._external_metrics()
        preflight["outer_fold"] = 0
        metrics["outer_fold"] = 4
        preflight["held_candidate_axis_sha256"] = "a" * 64
        preflight["train_candidate_axis_sha256"] = "b" * 64
        metrics["held_candidate_axis_sha256"] = "a" * 64
        metrics["train_candidate_axis_sha256"] = "b" * 64
        with self.assertRaisesRegex(DiagnosticStoreError, "outer_fold"):
            normalize_external_diagnostic_metrics(
                self.output,
                expected_store_manifest_sha256=self._store_sha(),
                outer_fold=4,
                resource_preflight=preflight,
                external_metrics=metrics,
                comparison_builder=lambda **_: {
                    "schema_version": "candidate_confirmation_comparison_v1",
                    "acceptance": {"decision": "controlled_reject"},
                },
            )

    def test_final_manifest_rewrite_is_followed_by_artifact_rehash(self) -> None:
        def tamper(staging: Path):
            path = staging / "outer0" / "held_candidate_score.f32"
            raw = bytearray(path.read_bytes())
            raw[0] ^= 1
            path.write_bytes(raw)

        with self.assertRaisesRegex(DiagnosticStoreError, "final artifact"):
            self._build(after_final_manifest_write_hook=tamper)
        self.assertFalse(self.output.exists())

    def test_rss_sampler_join_alive_is_fail_closed(self) -> None:
        sampler = _PeakRssSampler(lambda: 1)

        class StuckThread:
            def join(self, timeout=None):
                return None

            def is_alive(self):
                return True

        sampler._thread = StuckThread()
        with self.assertRaisesRegex(DiagnosticStoreError, "sampler thread"):
            sampler.stop()

    def test_official_comparison_result_path_with_patient_metrics(self) -> None:
        self._build()
        preflight = self._external_preflight()
        metrics = self._external_metrics()
        metrics["patient_metrics"] = [
            {"patient_id": "p0", "event_sensitivity": 1.0}
        ]
        metrics["fold_manifest_sha256"] = FROZEN_FOLD_MANIFEST_SHA256
        result = normalize_external_diagnostic_metrics(
            self.output,
            expected_store_manifest_sha256=self._store_sha(),
            outer_fold=2,
            resource_preflight=preflight,
            external_metrics=metrics,
        )
        self.assertEqual(result["schema_version"], "candidate_confirmation_comparison_v1")
        self.assertEqual(result["acceptance"]["decision"], "controlled_reject")

    def test_external_preflight_rss_evidence_is_arithmetically_bound(self) -> None:
        self._build()
        preflight = self._external_preflight(2)
        preflight["rss_start_bytes"] = 1000
        preflight["sampled_peak_rss_bytes"] = 1_000_000_000
        preflight["sampled_peak_rss_delta_bytes"] = 0
        preflight["max_sampled_peak_rss_delta_bytes"] = 1
        with self.assertRaisesRegex(DiagnosticStoreError, "RSS delta"):
            normalize_external_diagnostic_metrics(
                self.output,
                expected_store_manifest_sha256=self._store_sha(),
                outer_fold=2,
                resource_preflight=preflight,
                external_metrics=self._external_metrics(2),
                comparison_builder=lambda **_: {
                    "schema_version": "candidate_confirmation_comparison_v1",
                    "acceptance": {"decision": "controlled_reject"},
                },
            )


if __name__ == "__main__":
    unittest.main()
