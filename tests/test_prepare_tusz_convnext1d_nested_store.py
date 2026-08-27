import json
import hashlib
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

import prepare_tusz_convnext1d_nested_store as preparer
from optimized_pipeline.selection import (
    select_seizure_only_alarm_config as shared_select_seizure_only_alarm_config,
)

from prepare_tusz_convnext1d_nested_store import (
    CausalResampleConfig,
    FORMAL_XGB_STAGE_CONFIG_V1,
    NpyZipMemberReader,
    XGBStageConfig,
    causal_resample_ceribell8,
    bind_train_edf_path,
    convert_train_npz_to_columnar,
    output_source_indices,
    resolve_xgb_stage_partition,
    run_xgb_nested_build,
    run_xgb_stage,
    verify_xgb_nested_artifact,
    verify_xgb_stage_artifact,
    validate_columnar_store,
    FROZEN_TRAIN_EVENTS_SHA256,
    candidate_bitmap_from_threshold,
    load_overlap_only_train_events,
    CandidatePlanConfig,
    freeze_xgb_alarm_config,
    duration_stratified_event_metrics,
    build_xgb_candidate_plan,
    select_diagnostic_alarm_config_from_candidates,
    freeze_xgb_alarm_config_diagnostic,
    build_xgb_candidate_plan_diagnostic,
    verify_xgb_candidate_plan_diagnostic_artifact,
    PackedSignalBuildConfig,
    build_packed_signal_shards_from_records,
    _map_packed_resume_boundaries,
    _verify_packed_record_bytes,
    _build_official_packed_source_snapshot,
    resume_packed_signal_shards,
)


class PackedSignalShardBuildTests(unittest.TestCase):
    def _records(self):
        return [
            {
                "patient_code": 0,
                "record_code": 0,
                "patient_id": "p0",
                "record_id": "r0",
                "duration_seconds": 2.0,
                "edf_path": "train/p0/r0.edf",
            },
            {
                "patient_code": 1,
                "record_code": 1,
                "patient_id": "p1",
                "record_id": "r1",
                "duration_seconds": 3.0,
                "edf_path": "train/p1/r1.edf",
            },
        ]

    @staticmethod
    def _network_oserror(winerror):
        error = OSError(f"synthetic network error {winerror}")
        error.winerror = winerror
        return error

    def test_packed_edf_reader_retries_only_transient_network_errors_before_success(self):
        signal = np.zeros((8, 50), dtype=np.float32)
        metadata = {"lead_mask": [1] * 8, "edf_sha256": "a" * 64}
        calls = []
        sleeps = []

        def reader(path, **kwargs):
            calls.append((path, kwargs))
            if len(calls) < 3:
                raise self._network_oserror(1231)
            return signal, metadata

        with mock.patch.object(
            preparer, "read_ceribell8_edf_50hz", side_effect=reader
        ):
            observed_signal, observed_metadata = (
                preparer._read_ceribell8_edf_50hz_with_transient_retry(
                    "record.edf",
                    train_audit="audit.json",
                    _attempts=4,
                    _delay_seconds=0.25,
                    _sleep=sleeps.append,
                )
            )
        self.assertIs(observed_signal, signal)
        self.assertIs(observed_metadata, metadata)
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [0.25, 0.25])
        self.assertTrue(all(row[1]["train_audit"] == "audit.json" for row in calls))

    def test_packed_edf_reader_does_not_retry_auth_or_non_network_failures(self):
        for error in (
            self._network_oserror(1326),
            self._network_oserror(5),
            RuntimeError("corrupt EDF"),
        ):
            with self.subTest(error=repr(error)):
                sleeps = []
                with mock.patch.object(
                    preparer, "read_ceribell8_edf_50hz", side_effect=error
                ) as reader:
                    with self.assertRaises(type(error)) as raised:
                        preparer._read_ceribell8_edf_50hz_with_transient_retry(
                            "record.edf",
                            _attempts=4,
                            _delay_seconds=0.25,
                            _sleep=sleeps.append,
                        )
                self.assertIs(raised.exception, error)
                self.assertEqual(reader.call_count, 1)
                self.assertEqual(sleeps, [])

    def test_packed_edf_reader_transient_retry_is_bounded_and_validates_policy(self):
        error = self._network_oserror(64)
        sleeps = []
        with mock.patch.object(
            preparer, "read_ceribell8_edf_50hz", side_effect=error
        ) as reader:
            with self.assertRaises(OSError) as raised:
                preparer._read_ceribell8_edf_50hz_with_transient_retry(
                    "record.edf",
                    _attempts=3,
                    _delay_seconds=0.5,
                    _sleep=sleeps.append,
                )
        self.assertIs(raised.exception, error)
        self.assertEqual(reader.call_count, 3)
        self.assertEqual(sleeps, [0.5, 0.5])
        for attempts, delay in ((0, 0.0), (True, 0.0), (1, -0.1)):
            with self.subTest(attempts=attempts, delay=delay):
                with self.assertRaises(ValueError):
                    preparer._read_ceribell8_edf_50hz_with_transient_retry(
                        "record.edf",
                        _attempts=attempts,
                        _delay_seconds=delay,
                        _sleep=lambda _seconds: None,
                    )

    def test_fast_metadata_reader_retries_transient_network_loss(self):
        error = self._network_oserror(1231)
        calls = []
        sleeps = []

        def reader(row, **kwargs):
            calls.append((row, kwargs))
            if len(calls) == 1:
                raise error
            return "a" * 64, [1] * 8

        row = {"edf_path": "record.edf"}
        with mock.patch.object(
            preparer, "_read_closed_edf_metadata", side_effect=reader
        ):
            result = preparer._read_closed_edf_metadata_with_transient_retry(
                row,
                train_audit="audit.json",
                edf_root="edf",
                _attempts=2,
                _delay_seconds=0.25,
                _sleep=sleeps.append,
            )
        self.assertEqual(result, ("a" * 64, [1] * 8))
        self.assertEqual(len(calls), 2)
        self.assertEqual(sleeps, [0.25])

    def test_fast_metadata_reader_retries_unc_einval_only_three_times(self):
        ambiguous = OSError(22, "Invalid argument")
        row = {"edf_path": r"\\server\share\record.edf"}
        sleeps = []
        with mock.patch.object(
            preparer,
            "_read_closed_edf_metadata",
            side_effect=[ambiguous, ("a" * 64, [1] * 8)],
        ) as reader:
            result = preparer._read_closed_edf_metadata_with_transient_retry(
                row,
                train_audit="audit.json",
                edf_root=r"\\server\share",
                _attempts=480,
                _delay_seconds=30.0,
                _sleep=sleeps.append,
            )
        self.assertEqual(result, ("a" * 64, [1] * 8))
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(sleeps, [1.0])

        with mock.patch.object(
            preparer, "_read_closed_edf_metadata", side_effect=ambiguous
        ) as reader:
            with self.assertRaises(OSError) as raised:
                preparer._read_closed_edf_metadata_with_transient_retry(
                    row,
                    train_audit="audit.json",
                    edf_root=r"\\server\share",
                    _attempts=480,
                    _delay_seconds=30.0,
                    _sleep=lambda _seconds: None,
                )
        self.assertIs(raised.exception, ambiguous)
        self.assertEqual(reader.call_count, 3)

        local_row = {"edf_path": r"E:\data\record.edf"}
        with mock.patch.object(
            preparer, "_read_closed_edf_metadata", side_effect=ambiguous
        ) as reader:
            with self.assertRaises(OSError):
                preparer._read_closed_edf_metadata_with_transient_retry(
                    local_row,
                    train_audit="audit.json",
                    edf_root=r"E:\data",
                    _sleep=lambda _seconds: None,
                )
        self.assertEqual(reader.call_count, 1)

    def test_resume_boundary_rejects_closed_shard_length_tamper_and_maps_active_orphan(self):
        records = [
            {"duration_seconds": 1.0},
            {"duration_seconds": 1.0},
            {"duration_seconds": 1.0},
        ]
        cfg = PackedSignalBuildConfig(max_shard_bytes=2 * 8 * 50 * 4, min_free_margin_bytes=0)
        # First shard is exactly two records; last active shard is untrusted.
        self.assertEqual(_map_packed_resume_boundaries(records, [3200, 1600], cfg), 2)
        self.assertEqual(_map_packed_resume_boundaries(records, [3200, 0], cfg), 2)
        self.assertEqual(_map_packed_resume_boundaries(records, [3200, 3], cfg), 2)
        with self.assertRaisesRegex(ValueError, "closed shard"):
            _map_packed_resume_boundaries(records, [3196, 1600], cfg)
        with self.assertRaisesRegex(ValueError, "closed shard"):
            _map_packed_resume_boundaries(records, [3, 0], cfg)

    def test_resume_boundary_rejects_missing_orphan_and_extra_closed_shard(self):
        records = [{"duration_seconds": 1.0}, {"duration_seconds": 1.0}]
        cfg = PackedSignalBuildConfig(max_shard_bytes=2 * 8 * 50 * 4, min_free_margin_bytes=0)
        with self.assertRaisesRegex(ValueError, "no unfinished"):
            _map_packed_resume_boundaries(records, [3200, 3200], cfg)
        with self.assertRaisesRegex(ValueError, "closed shard"):
            _map_packed_resume_boundaries(records, [3196, 1600], cfg)

    def test_resume_reverifies_closed_record_signal_bytes(self):
        first = np.arange(8 * 50, dtype=np.float32).reshape(8, 50)
        second = (np.arange(8 * 25, dtype=np.float32) + 1000).reshape(8, 25)
        with tempfile.TemporaryDirectory() as temp:
            shard = Path(temp) / "signals-000.raw"
            shard.write_bytes(
                memoryview(first).cast("B").tobytes()
                + memoryview(second).cast("B").tobytes()
            )
            digest = _verify_packed_record_bytes(
                shard, byte_offset=first.nbytes, signal=second
            )
            self.assertEqual(
                digest,
                hashlib.sha256(memoryview(second).cast("B")).hexdigest(),
            )
            with shard.open("r+b") as stream:
                stream.seek(first.nbytes + 4)
                stream.write(b"\x00\x00\x00\x00")
            with self.assertRaisesRegex(ValueError, "signal bytes"):
                _verify_packed_record_bytes(
                    shard, byte_offset=first.nbytes, signal=second
                )

    def test_resume_snapshot_preserves_complete_official_loader_contract(self):
        base = {
            "candidate_plan_manifest_sha256": "a" * 64,
            "columnar_schema_sha256": "b" * 64,
            "columnar_records_sha256": "c" * 64,
            "columnar_patients_sha256": "d" * 64,
            "columnar_record_code_sha256": "e" * 64,
            "record_union_count": 4282,
        }
        code_hashes = {"preparer": "1" * 64, "core": "2" * 64, "nested_loader": "3" * 64}
        evidence = {
            "schema_version": "packed_signal_resume_v1",
            "completed_closed_records": 2,
            "closed_shards": [{
                "shard_id": 0, "path": "packed/signals-000.raw",
                "sha256": "4" * 64, "size_bytes": 3200, "records": 2,
            }],
            "orphan_path": "packed/orphan_signals-001.raw",
            "orphan_sha256": "5" * 64,
            "orphan_size_bytes": 1600,
            "closed_signal_content_reverified": True,
            "reverification_method": "current_causal_edf_reader_sha256_per_record",
        }
        snapshot = _build_official_packed_source_snapshot(
            base,
            edf_root=Path(r"\\server\tusz"),
            full_record_union_count=4282,
            code_hashes=code_hashes,
            resume_evidence=evidence,
        )
        self.assertEqual(snapshot["smoke_prefix_records"], None)
        self.assertEqual(snapshot["full_record_union_count"], 4282)
        self.assertEqual(snapshot["code_sha256"], code_hashes)
        self.assertEqual(snapshot["resume"], evidence)
        self.assertEqual(
            set(snapshot),
            {
                "candidate_plan_manifest_sha256", "columnar_schema_sha256",
                "columnar_records_sha256", "columnar_patients_sha256",
                "columnar_record_code_sha256", "record_union_count",
                "smoke_prefix_records", "full_record_union_count",
                "train_audit_sha256", "train_durations_sha256", "edf_root",
                "source_split", "code_sha256", "resume",
            },
        )

    def test_closed_edf_fast_metadata_hashes_once_and_uses_authenticated_audit_row(self):
        class FakeReader:
            def __init__(self, _path):
                self._labels = [
                    "FP1", "F7", "T3", "T5", "O1",
                    "FP2", "F8", "T4", "T6", "O2",
                ]

            def getSignalLabels(self):
                return list(self._labels)

            def getNSamples(self):
                return np.full(len(self._labels), 250, dtype=np.int64)

            def getSampleFrequency(self, _index):
                return 250.0

            def getFileDuration(self):
                return 1.0

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            edf_root = root / "edf"
            edf_path = edf_root / "train" / "p0" / "r0.edf"
            edf_path.parent.mkdir(parents=True)
            edf_path.write_bytes(b"synthetic-edf")
            row = {
                "patient_id": "p0", "record_id": "r0.edf",
                "duration_seconds": 1.0,
                "edf_relative_path": "train/p0/r0.edf",
                "edf_path": str(edf_path),
            }
            audit_row = {
                **row,
                "split": "train",
                "source_sampling_rate_hz": 250.0,
            }
            real_sha256 = preparer._sha256
            hashed = []

            def counted_sha256(path):
                hashed.append(Path(path))
                return real_sha256(path)

            with (
                mock.patch.dict(sys.modules, {"pyedflib": SimpleNamespace(EdfReader=FakeReader)}),
                mock.patch.object(preparer, "_sha256", side_effect=counted_sha256),
            ):
                digest, mask = preparer._read_closed_edf_metadata(
                    row,
                    train_audit=root / "audit.json",
                    edf_root=edf_root,
                    _authenticated_audit_row=audit_row,
                )
            self.assertEqual(digest, hashlib.sha256(b"synthetic-edf").hexdigest())
            self.assertEqual(mask, [1] * 8)
            self.assertEqual(hashed, [edf_path])

    def test_fast_resume_skips_closed_signal_recompute_and_marks_non_reverified_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            edf_root = root / "edf"
            arrays = {
                "r0.edf": np.zeros((8, 50), dtype=np.float32),
                "r1.edf": np.ones((8, 50), dtype=np.float32),
                "r2.edf": np.full((8, 50), 2.0, dtype=np.float32),
            }
            union = []
            audit_records = []
            durations = {}
            for index, name in enumerate(arrays):
                relative = f"train/p0/{name}"
                row = {
                    "patient_code": 0, "record_code": index,
                    "patient_id": "p0", "record_id": name,
                    "duration_seconds": 1.0,
                    "edf_relative_path": relative,
                }
                union.append(row)
                audit_records.append({
                    **row, "split": "train", "source_sampling_rate_hz": 250.0,
                })
                durations[f"p0::{name}"] = 1.0
            audit_path = root / "audit.json"
            duration_path = root / "durations.json"
            audit_path.write_text(json.dumps({
                "split": "train", "data_root": str(edf_root),
                "records": audit_records,
            }, sort_keys=True), encoding="utf-8")
            duration_path.write_text(json.dumps(durations, sort_keys=True), encoding="utf-8")
            audit_sha = hashlib.sha256(audit_path.read_bytes()).hexdigest()
            duration_sha = hashlib.sha256(duration_path.read_bytes()).hexdigest()
            output = root / "packed"
            partial = root / "packed.partial-test"
            packed = partial / "packed"
            packed.mkdir(parents=True)
            (packed / "signals-000.raw").write_bytes(
                memoryview(arrays["r0.edf"]).cast("B").tobytes()
                + memoryview(arrays["r1.edf"]).cast("B").tobytes()
            )
            active_raw = memoryview(arrays["r2.edf"]).cast("B").tobytes()[:800]
            (packed / "signals-001.raw").write_bytes(active_raw)
            original = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in packed.glob("signals-*.raw")
            }
            snapshot = {
                "candidate_plan_manifest_sha256": "a" * 64,
                "columnar_schema_sha256": "b" * 64,
                "columnar_records_sha256": "c" * 64,
                "columnar_patients_sha256": "d" * 64,
                "columnar_record_code_sha256": "e" * 64,
                "record_union_count": 3,
            }
            metadata_calls = []
            signal_calls = []

            def metadata_reader(row, **kwargs):
                metadata_calls.append((row["record_id"], kwargs["_authenticated_audit_row"]["record_id"]))
                return hashlib.sha256(row["record_id"].encode()).hexdigest(), [1] * 8

            def signal_reader(path, **_kwargs):
                name = Path(path).name
                signal_calls.append(name)
                if name != "r2.edf":
                    raise AssertionError("fast resume recomputed a closed record")
                return arrays[name], {
                    "lead_mask": [1] * 8,
                    "edf_sha256": hashlib.sha256(name.encode()).hexdigest(),
                }

            cfg = PackedSignalBuildConfig(max_shard_bytes=3200, min_free_margin_bytes=0)
            with (
                mock.patch.object(preparer, "_load_candidate_record_union", return_value=(union, snapshot)),
                mock.patch.object(preparer, "_read_closed_edf_metadata_with_transient_retry", side_effect=metadata_reader),
                mock.patch.object(preparer, "read_ceribell8_edf_50hz", side_effect=signal_reader),
                mock.patch.dict(preparer.FROZEN_SOURCE_SHA256, {"train_audit": audit_sha}),
                mock.patch.object(preparer, "FROZEN_TRAIN_DURATIONS_SHA256", duration_sha),
            ):
                result = resume_packed_signal_shards(
                    root / "candidate", root / "columns", audit_path, duration_path,
                    edf_root, output, partial, config=cfg, fast_resume=True,
                )
            self.assertTrue(result["passed"])
            self.assertEqual(metadata_calls, [("r0.edf", "r0.edf"), ("r1.edf", "r1.edf")])
            self.assertEqual(signal_calls, ["r2.edf"])
            self.assertEqual(
                {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in packed.glob("signals-*.raw")},
                original,
            )
            manifest = json.loads((output / "packed_signal_manifest.json").read_text(encoding="utf-8"))
            evidence = manifest["source_snapshot"]["resume"]
            self.assertFalse(evidence["closed_signal_content_reverified"])
            self.assertEqual(
                evidence["reverification_method"],
                "checkpoint_shard_sha256_plus_single_pass_edf_header_metadata_v1",
            )
            self.assertEqual(
                manifest["resource"]["rss_measurement"],
                "psutil_sampled_process_rss_10ms_official_parent_fast_single_pass",
            )

    def test_resume_end_to_end_reverifies_closed_bytes_preserves_orphan_and_publishes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            edf_root = root / "edf"
            (edf_root / "train" / "p0").mkdir(parents=True)
            arrays = {
                "r0.edf": np.zeros((8, 50), dtype=np.float32),
                "r1.edf": np.ones((8, 50), dtype=np.float32),
                "r2.edf": np.full((8, 50), 2.0, dtype=np.float32),
            }
            union = []
            audit_records = []
            durations = {}
            for index, name in enumerate(arrays):
                relative = f"train/p0/{name}"
                row = {
                    "patient_code": 0,
                    "record_code": index,
                    "patient_id": "p0",
                    "record_id": name,
                    "duration_seconds": 1.0,
                    "edf_relative_path": relative,
                }
                union.append(row)
                audit_records.append({
                    **row,
                    "split": "train",
                })
                durations[f"p0::{name}"] = 1.0
            audit_path = root / "audit.json"
            duration_path = root / "durations.json"
            audit_path.write_text(json.dumps({
                "split": "train",
                "data_root": str(edf_root),
                "records": audit_records,
            }, sort_keys=True), encoding="utf-8")
            duration_path.write_text(
                json.dumps(durations, sort_keys=True), encoding="utf-8"
            )
            audit_sha = hashlib.sha256(audit_path.read_bytes()).hexdigest()
            duration_sha = hashlib.sha256(duration_path.read_bytes()).hexdigest()
            output = root / "packed"
            partial = root / "packed.partial-test"
            packed = partial / "packed"
            packed.mkdir(parents=True)
            (packed / "signals-000.raw").write_bytes(
                memoryview(arrays["r0.edf"]).cast("B").tobytes()
                + memoryview(arrays["r1.edf"]).cast("B").tobytes()
            )
            active_raw = memoryview(arrays["r2.edf"]).cast("B").tobytes()[:800]
            (packed / "signals-001.raw").write_bytes(active_raw)
            original_partial_hashes = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in packed.glob("signals-*.raw")
            }
            snapshot = {
                "candidate_plan_manifest_sha256": "a" * 64,
                "columnar_schema_sha256": "b" * 64,
                "columnar_records_sha256": "c" * 64,
                "columnar_patients_sha256": "d" * 64,
                "columnar_record_code_sha256": "e" * 64,
                "record_union_count": 3,
            }

            fail_continuation = {"enabled": True}
            foreign_attempt = root / "packed.resume-foreign-owner"

            def reader(path, **_kwargs):
                name = Path(path).name
                if fail_continuation["enabled"] and name == "r2.edf":
                    foreign_attempt.mkdir()
                    (foreign_attempt / "owner.txt").write_text(
                        "other process", encoding="utf-8"
                    )
                    raise RuntimeError("injected continuation failure")
                return arrays[name], {
                    "lead_mask": [1] * 8,
                    "edf_sha256": hashlib.sha256(name.encode()).hexdigest(),
                }

            cfg = PackedSignalBuildConfig(
                max_shard_bytes=3200,
                min_free_margin_bytes=0,
            )
            with (
                mock.patch.object(
                    preparer,
                    "_load_candidate_record_union",
                    return_value=(union, snapshot),
                ),
                mock.patch.object(
                    preparer, "read_ceribell8_edf_50hz", side_effect=reader
                ),
                mock.patch.dict(
                    preparer.FROZEN_SOURCE_SHA256,
                    {"train_audit": audit_sha},
                ),
                mock.patch.object(
                    preparer, "FROZEN_TRAIN_DURATIONS_SHA256", duration_sha
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected continuation"):
                    resume_packed_signal_shards(
                        root / "candidate",
                        root / "columns",
                        audit_path,
                        duration_path,
                        edf_root,
                        output,
                        partial,
                        config=cfg,
                    )
                self.assertFalse(output.exists())
                self.assertTrue(partial.is_dir())
                self.assertFalse((packed / "orphan_signals-001.raw").exists())
                self.assertEqual(
                    (foreign_attempt / "owner.txt").read_text(encoding="utf-8"),
                    "other process",
                )
                self.assertFalse(Path(str(foreign_attempt) + ".FAILED").exists())
                self.assertEqual(
                    {
                        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in packed.glob("signals-*.raw")
                    },
                    original_partial_hashes,
                )
                failed_attempts = list(root.glob("packed.resume-*.FAILED"))
                self.assertEqual(len(failed_attempts), 1)
                self.assertTrue((failed_attempts[0] / "FAILED.json").is_file())
                fail_continuation["enabled"] = False
                real_write_fsync = preparer._write_fsync_bytes
                manifest_writes = {"count": 0}

                def tamper_after_final_manifest(path, payload):
                    real_write_fsync(path, payload)
                    if Path(path).name == "packed_signal_manifest.json":
                        manifest_writes["count"] += 1
                        if manifest_writes["count"] == 2:
                            copied_closed = Path(path).parent / "packed" / "signals-000.raw"
                            with copied_closed.open("r+b") as stream:
                                stream.seek(arrays["r0.edf"].nbytes + 4)
                                stream.write(b"\x00\x00\x00\x00")

                with mock.patch.object(
                    preparer,
                    "_write_fsync_bytes",
                    side_effect=tamper_after_final_manifest,
                ):
                    with self.assertRaisesRegex(RuntimeError, "final publication"):
                        resume_packed_signal_shards(
                            root / "candidate",
                            root / "columns",
                            audit_path,
                            duration_path,
                            edf_root,
                            output,
                            partial,
                            config=cfg,
                        )
                self.assertFalse(output.exists())
                self.assertEqual(
                    {
                        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in packed.glob("signals-*.raw")
                    },
                    original_partial_hashes,
                )
                self.assertEqual(len(list(root.glob("packed.resume-*.FAILED"))), 2)

                class FinalPeakMonitor:
                    created = 0

                    def __init__(self):
                        self.index = FinalPeakMonitor.created
                        FinalPeakMonitor.created += 1
                        self._running = False

                    @property
                    def is_running(self):
                        return self._running

                    def __enter__(self):
                        self._running = True
                        return self

                    def __exit__(self, *_exc):
                        self._running = False

                    def report(self):
                        peak = 110 if self.index == 0 else cfg.max_sampled_peak_rss_delta_bytes + 101
                        return {
                            "rss_start_bytes": 100,
                            "rss_end_bytes": 100,
                            "sampled_peak_rss_bytes": peak,
                            "sampled_peak_rss_delta_bytes": peak - 100,
                            "rss_measurement": "synthetic_resume_monitor",
                        }

                failed_before_resource = set(root.glob("packed.resume-*.FAILED"))
                with mock.patch.object(
                    preparer, "_PeakRSSMonitor", FinalPeakMonitor
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "final verification resource gate"
                    ):
                        resume_packed_signal_shards(
                            root / "candidate",
                            root / "columns",
                            audit_path,
                            duration_path,
                            edf_root,
                            output,
                            partial,
                            config=cfg,
                        )
                resource_failed = set(root.glob("packed.resume-*.FAILED")) - failed_before_resource
                self.assertEqual(len(resource_failed), 1)
                failure_payload = json.loads(
                    (next(iter(resource_failed)) / "FAILED.json").read_text(encoding="utf-8")
                )
                self.assertFalse(failure_payload["resource"]["passed"])
                self.assertEqual(
                    failure_payload["resource"]["sampled_peak_rss_bytes"],
                    cfg.max_sampled_peak_rss_delta_bytes + 101,
                )
                result = resume_packed_signal_shards(
                    root / "candidate",
                    root / "columns",
                    audit_path,
                    duration_path,
                    edf_root,
                    output,
                    partial,
                    config=cfg,
                )
            self.assertTrue(result["passed"])
            self.assertTrue(partial.is_dir())
            self.assertEqual(
                {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in packed.glob("signals-*.raw")
                },
                original_partial_hashes,
            )
            manifest_path = output / "packed_signal_manifest.json"
            manifest_raw = manifest_path.read_bytes()
            manifest = json.loads(manifest_raw.decode("utf-8"))
            self.assertEqual(
                manifest_raw,
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(),
            )
            self.assertEqual(manifest["source_snapshot"]["resume"]["completed_closed_records"], 2)
            self.assertTrue(manifest["source_snapshot"]["resume"]["closed_signal_content_reverified"])
            self.assertEqual(
                (output / "packed" / "orphan_signals-001.raw").read_bytes(),
                active_raw,
            )
            self.assertEqual(
                (output / "packed" / "signals-001.raw").read_bytes(),
                memoryview(arrays["r2.edf"]).cast("B").tobytes(),
            )
            self.assertEqual(
                manifest["artifacts_sha256"]["packed/orphan_signals-001.raw"],
                hashlib.sha256(active_raw).hexdigest(),
            )
            self.assertEqual(
                manifest["resource"]["rss_measurement"],
                "psutil_sampled_process_rss_10ms_official_parent_plus_two_phase",
            )

    def test_packed_writer_never_splits_records_and_round_trips(self):
        from optimized_pipeline.convnext1d_confirmation import load_packed_signal_source

        records = self._records()
        signals = {
            "r0": np.arange(8 * 100, dtype=np.float32).reshape(8, 100),
            "r1": np.arange(8 * 150, dtype=np.float32).reshape(8, 150) + 1000,
        }
        masks = {
            "r0": np.ones(8, dtype=np.uint8),
            "r1": np.asarray([1, 1, 0, 1, 1, 1, 1, 1], dtype=np.uint8),
        }

        def reader(row):
            return signals[row["record_id"]], {
                "lead_mask": masks[row["record_id"]].tolist(),
                "edf_sha256": hashlib.sha256(row["record_id"].encode()).hexdigest(),
            }

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "packed"
            result = build_packed_signal_shards_from_records(
                records,
                output,
                reader=reader,
                config=PackedSignalBuildConfig(
                    max_shard_bytes=8 * 150 * 4,
                    min_free_margin_bytes=0,
                ),
                source_snapshot={"fixture": "train_only"},
            )
            self.assertEqual(result["records"], 2)
            manifest_path = output / "packed_signal_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual([row["records"] for row in manifest["shards"]], [1, 1])
            self.assertFalse(manifest["promotable"])
            self.assertEqual(manifest["scope"], "synthetic_packed_signals_test_fixture_v1")
            with self.assertRaisesRegex(ValueError, "scope"):
                load_packed_signal_source(
                    manifest_path,
                    expected_manifest_sha256=result["packed_signal_manifest_sha256"],
                    record_identities=(("p0", "r0"), ("p1", "r1")),
                    record_durations_seconds={"r0": 2.0, "r1": 3.0},
                    expected_record_indices={0, 1},
                    max_open_mmaps=1,
                )
            source = load_packed_signal_source(
                manifest_path,
                expected_manifest_sha256=result["packed_signal_manifest_sha256"],
                record_identities=(("p0", "r0"), ("p1", "r1")),
                record_durations_seconds={"r0": 2.0, "r1": 3.0},
                expected_record_indices={0, 1},
                max_open_mmaps=1,
                scope_mode="synthetic",
            )
            try:
                first = source[("p0", "r0")]
                second = source[("p1", "r1")]
                np.testing.assert_array_equal(first, signals["r0"])
                np.testing.assert_array_equal(second, signals["r1"])
                # A later shard activation cannot invalidate a prior result.
                np.testing.assert_array_equal(first, signals["r0"])
                np.testing.assert_array_equal(source.lead_masks[("p1", "r1")], masks["r1"])
                self.assertLessEqual(source.open_mmap_count, 1)
                second_shard = output / manifest["shards"][1]["path"]
                moved = second_shard.with_suffix(".moved")
                source[("p0", "r0")]
                second_shard.rename(moved)
                try:
                    with self.assertRaisesRegex(RuntimeError, "changed"):
                        source[("p1", "r1")]
                    self.assertEqual(source.open_mmap_count, 0)
                    np.testing.assert_array_equal(source[("p0", "r0")], signals["r0"])
                finally:
                    moved.rename(second_shard)
                from concurrent.futures import ThreadPoolExecutor
                from optimized_pipeline.convnext1d_confirmation import CandidateSequenceDataset
                candidates = [
                    {"patient_id": "p0", "record_id": "r0", "end_sample": 100, "label": 0},
                    {"patient_id": "p1", "record_id": "r1", "end_sample": 150, "label": 1},
                ] * 8
                dataset = CandidateSequenceDataset(source, candidates, 100, channels=8)
                with ThreadPoolExecutor(max_workers=4) as executor:
                    windows = list(executor.map(dataset.__getitem__, range(len(dataset))))
                for index, window in enumerate(windows):
                    expected_record = "r0" if index % 2 == 0 else "r1"
                    np.testing.assert_array_equal(
                        window["signal"].numpy(), signals[expected_record][:, -100:]
                    )
            finally:
                source.close()

    def test_packed_writer_resource_disk_and_failure_are_atomic(self):
        records = self._records()
        valid = np.zeros((8, 100), dtype=np.float32)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, "disk preflight"):
                build_packed_signal_shards_from_records(
                    records,
                    root / "disk_fail",
                    reader=lambda _row: (valid, {"lead_mask": [1] * 8, "edf_sha256": "a" * 64}),
                    config=PackedSignalBuildConfig(min_free_margin_bytes=1 << 62),
                    source_snapshot={"fixture": "train_only"},
                )
            self.assertFalse((root / "disk_fail").exists())

            calls = 0
            def broken(row):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("injected EDF failure")
                return valid, {"lead_mask": [1] * 8, "edf_sha256": "a" * 64}

            with self.assertRaisesRegex(RuntimeError, "injected EDF failure"):
                build_packed_signal_shards_from_records(
                    records,
                    root / "reader_fail",
                    reader=broken,
                    config=PackedSignalBuildConfig(min_free_margin_bytes=0),
                    source_snapshot={"fixture": "train_only"},
                )
            self.assertFalse((root / "reader_fail").exists())
            failed = list(root.glob("reader_fail.partial-*.FAILED"))
            self.assertEqual(len(failed), 1)
            self.assertTrue((failed[0] / "FAILED.json").is_file())
            failure = json.loads((failed[0] / "FAILED.json").read_text(encoding="utf-8"))
            self.assertIsInstance(failure["resource"], dict)
            self.assertIn("sampled_peak_rss_bytes", failure["resource"])

            validator_calls = 0
            signals = {
                "r0": np.zeros((8, 100), dtype=np.float32),
                "r1": np.zeros((8, 150), dtype=np.float32),
            }
            def late_validator():
                nonlocal validator_calls
                validator_calls += 1
                if validator_calls == 2:
                    raise RuntimeError("late source drift")

            with self.assertRaisesRegex(RuntimeError, "late source drift"):
                build_packed_signal_shards_from_records(
                    records,
                    root / "late_drift",
                    reader=lambda row: (
                        signals[row["record_id"]],
                        {"lead_mask": [1] * 8, "edf_sha256": "b" * 64},
                    ),
                    config=PackedSignalBuildConfig(min_free_margin_bytes=0),
                    source_snapshot={"fixture": "train_only"},
                    final_source_validator=late_validator,
                )
            self.assertFalse((root / "late_drift").exists())
            late_failed = list(root.glob("late_drift.partial-*.FAILED"))
            self.assertEqual(len(late_failed), 1)
            late = json.loads((late_failed[0] / "FAILED.json").read_text(encoding="utf-8"))
            self.assertEqual(
                late["resource"]["rss_measurement"],
                "psutil_sampled_process_rss_10ms_two_phase",
            )

    def test_official_wrapper_preflight_failure_retains_failed_and_cli_is_explicit(self):
        with self.assertRaises(TypeError):
            build_packed_signal_shards_from_records(
                self._records(), Path("unused"),
                reader=lambda _row: (np.zeros((8, 100), dtype=np.float32), {}),
                source_snapshot={},
                union_scope="complete_official_union",
            )
        args = preparer._parser().parse_args([
            "--mode", "build-packed-signals",
            "--candidate-plan", "plan",
            "--columnar-store", "columns",
            "--train-audit", "audit.json",
            "--train-durations", "durations.json",
            "--edf-root", "edf",
            "--output-dir", "packed",
            "--max-records", "1",
        ])
        self.assertEqual(args.mode, "build-packed-signals")
        self.assertEqual(args.max_records, 1)
        fast_args = preparer._parser().parse_args([
            "--mode", "build-packed-signals",
            "--candidate-plan", "plan",
            "--columnar-store", "columns",
            "--train-audit", "audit.json",
            "--train-durations", "durations.json",
            "--edf-root", "edf",
            "--output-dir", "packed",
            "--resume-partial", "packed.partial-checkpoint",
            "--fast-resume",
        ])
        self.assertTrue(fast_args.fast_resume)
        self.assertEqual(fast_args.resume_partial, Path("packed.partial-checkpoint"))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audit = root / "audit.json"
            durations = root / "durations.json"
            audit.write_text('{"split":"dev"}', encoding="utf-8")
            durations.write_text("{}", encoding="utf-8")
            output = root / "packed"
            with self.assertRaisesRegex(ValueError, "frozen official train audit"):
                preparer.build_packed_signal_shards(
                    root / "plan", root / "columns", audit, durations,
                    root / "edf", output,
                )
            self.assertFalse(output.exists())
            failed = list(root.glob("packed.partial-*.FAILED"))
            self.assertEqual(len(failed), 1)
            evidence = json.loads((failed[0] / "FAILED.json").read_text(encoding="utf-8"))
            self.assertEqual(evidence["failure_phase"], "official_source_or_disk_preflight")
            self.assertEqual(
                evidence["resource"]["rss_measurement"],
                "psutil_sampled_process_rss_10ms_official_parent_failure",
            )

    def test_official_prefix_wrapper_uses_real_union_and_requires_explicit_nonofficial_load(self):
        from optimized_pipeline.convnext1d_confirmation import load_packed_signal_source

        repo = Path(__file__).resolve().parents[1]
        plan = repo / "output/convnext1d_confirmation/xgb_candidate_plan_diagnostic_v1_seed42"
        columns = repo / "output/convnext1d_confirmation/train_columnar_v1"
        audit = repo / "results/optimized/tusz_v2_0_6_ceribell8_official/tusz_v2_0_6_train_ceribell8_audit.json"
        durations_path = repo / "results/optimized/tusz_v2_0_6_ceribell8_official/tusz_v2_0_6_train_ceribell8_durations.json"
        for required in (plan, columns, audit, durations_path):
            if not required.exists():
                self.skipTest("frozen local train-only fixture is unavailable")
        records = [
            json.loads(line)
            for line in (columns / "records.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        identities = tuple((row["patient_id"], row["record_id"]) for row in records)
        record_durations = {row["record_id"]: row["duration_seconds"] for row in records}
        patients = json.loads((columns / "patients.json").read_text(encoding="utf-8"))
        patient_codes = {row["patient_id"]: row["patient_code"] for row in patients}
        first = records[0]
        samples = int(first["duration_seconds"] * 50)
        fake_signal = np.zeros((8, samples), dtype=np.float32)
        fake_metadata = {"lead_mask": [1] * 8, "edf_sha256": "c" * 64}
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(
            preparer,
            "read_ceribell8_edf_50hz",
            return_value=(fake_signal, fake_metadata),
        ):
            output = Path(temp) / "official_prefix"
            result = preparer.build_packed_signal_shards(
                plan, columns, audit, durations_path,
                Path(r"\\192.168.31.24\home\TUH_EEG\TUSZ\v2.0.6\edf"),
                output,
                max_records=1,
            )
            self.assertEqual(result["scope"], "non_promotable_diagnostic_packed_signals_prefix_smoke_v1")
            self.assertEqual(result["records"], 1)
            self.assertEqual(
                result["resource"]["rss_measurement"],
                "psutil_sampled_process_rss_10ms_official_parent_plus_two_phase",
            )
            manifest_path = output / "packed_signal_manifest.json"
            kwargs = {
                "expected_manifest_sha256": result["packed_signal_manifest_sha256"],
                "record_identities": identities,
                "record_durations_seconds": record_durations,
                "expected_record_indices": {int(first["record_code"])},
                "expected_patient_codes": patient_codes,
                "max_open_mmaps": 1,
            }
            with self.assertRaisesRegex(ValueError, "scope"):
                load_packed_signal_source(manifest_path, **kwargs)
            source = load_packed_signal_source(
                manifest_path, **kwargs, scope_mode="prefix_official"
            )
            try:
                np.testing.assert_array_equal(
                    source[(first["patient_id"], first["record_id"])], fake_signal
                )
            finally:
                source.close()
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["source_snapshot"]["columnar_schema_sha256"] = "0" * 64
            tampered_raw = json.dumps(
                payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            manifest_path.write_bytes(tampered_raw)
            tampered_kwargs = dict(kwargs)
            tampered_kwargs["expected_manifest_sha256"] = hashlib.sha256(
                tampered_raw
            ).hexdigest()
            with self.assertRaisesRegex(ValueError, "official union provenance"):
                load_packed_signal_source(
                    manifest_path,
                    **tampered_kwargs,
                    scope_mode="prefix_official",
                )


class ColumnarConversionTests(unittest.TestCase):
    @staticmethod
    def _hashes(npz, audit, manifest):
        return {
            "train_npz": hashlib.sha256(Path(npz).read_bytes()).hexdigest(),
            "train_audit": hashlib.sha256(Path(audit).read_bytes()).hexdigest(),
            "fold_manifest": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        }

    def _fixture(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        patients = [f"tusz::p{i}" for i in range(5)]
        records = []
        patient_rows = []
        record_rows = []
        starts = []
        for index, patient in enumerate(patients):
            record = f"r{index}.edf"
            records.append(
                {
                    "split": "train",
                    "patient_id": patient,
                    "record_id": record,
                    "edf_relative_path": f"train/p{index}/{record}",
                    "duration_seconds": 4.0,
                    "source_sampling_rate_hz": 250.0,
                    "windows": 4,
                }
            )
            patient_rows.extend([patient] * 4)
            record_rows.extend([record] * 4)
            starts.extend([0.0, 1.0, 2.0, 3.0])
        features = np.arange(20 * 80, dtype=np.float32).reshape(20, 80)
        labels = (np.arange(20) % 3 == 0).astype(np.int8)
        npz = root / "train_windows.npz"
        np.savez_compressed(
            npz,
            features=features,
            labels=labels,
            patient_ids=np.asarray(patient_rows),
            record_ids=np.asarray(record_rows),
            starts_seconds=np.asarray(starts, dtype=np.float64),
            window_seconds=np.asarray(1.0),
            feature_schema_id=np.asarray("ceribell8_robust80_v1"),
        )
        audit = root / "train_audit.json"
        audit.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "dataset": "TUSZ v2.0.6",
                    "split": "train",
                    "retained_windows": 20,
                    "feature_dim": 80,
                    "feature_schema_id": "ceribell8_robust80_v1",
                    "window_seconds": 1.0,
                    "data_root": str(root / "edf"),
                    "channel_order": [f"c{i}" for i in range(8)],
                    "records": records,
                }
            ),
            encoding="utf-8",
        )
        outer_folds = []
        for fold in range(5):
            held = [patients[fold]]
            training = [patient for patient in patients if patient not in held]
            inner_assignment = {
                patient: inner for inner, patient in enumerate(training)
            }
            inner_folds = []
            for inner in range(4):
                inner_held = [patient for patient in training if inner_assignment[patient] == inner]
                inner_folds.append(
                    {
                        "fold": inner,
                        "held_out_patients": inner_held,
                        "training_patients": [patient for patient in training if patient not in inner_held],
                    }
                )
            outer_folds.append(
                {
                    "fold": fold,
                    "held_out_patients": held,
                    "training_patients": training,
                    "inner_assignment": inner_assignment,
                    "inner_folds": inner_folds,
                }
            )
        manifest = root / "patient_fold_manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "outer_folds_count": 5,
                    "inner_folds_count": 4,
                    "outer_assignment": {
                        patient: fold for fold, patient in enumerate(patients)
                    },
                    "outer_folds": outer_folds,
                }
            ),
            encoding="utf-8",
        )
        return npz, audit, manifest, features, labels

    def test_stream_reader_yields_bounded_c_order_blocks(self):
        with tempfile.TemporaryDirectory() as temp:
            npz, _, _, features, _ = self._fixture(Path(temp))
            with NpyZipMemberReader(npz, "features.npy") as reader:
                self.assertEqual(reader.shape, (20, 80))
                blocks = list(reader.iter_rows(7))
            self.assertEqual([block.shape[0] for block in blocks], [7, 7, 6])
            np.testing.assert_array_equal(np.concatenate(blocks), features)

    def test_conversion_is_atomic_aligned_and_train_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            npz, audit, manifest, features, labels = self._fixture(root)
            output = root / "columnar"
            report = convert_train_npz_to_columnar(
                npz, audit, manifest, output, block_rows=7,
                expected_source_sha256=self._hashes(npz, audit, manifest),
                allow_non_frozen_sources=True,
            )
            self.assertEqual(report["rows"], 20)
            self.assertTrue(report["passed"])
            self.assertFalse(report["promotable"])
            self.assertEqual(report["scope"], "non_promotable_synthetic_or_custom")
            validation = validate_columnar_store(output)
            self.assertEqual(validation["rows"], 20)
            stored_features = np.memmap(
                output / "features.f32", dtype=np.float32, mode="r", shape=(20, 80)
            )
            np.testing.assert_array_equal(stored_features, features)
            del stored_features
            np.testing.assert_array_equal(
                np.fromfile(output / "labels.i8", dtype=np.int8), labels
            )
            np.testing.assert_array_equal(
                np.fromfile(output / "outer_fold.i8", dtype=np.int8),
                np.repeat(np.arange(5, dtype=np.int8), 4),
            )
            self.assertFalse(any(output.parent.glob(f"{output.name}.partial-*")))

    def test_prefix_smoke_stops_only_on_record_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            npz, audit, manifest, _, _ = self._fixture(root)
            output = root / "smoke"
            report = convert_train_npz_to_columnar(
                npz, audit, manifest, output, block_rows=5, max_rows=10,
                expected_source_sha256=self._hashes(npz, audit, manifest),
                allow_non_frozen_sources=True,
            )
            self.assertEqual(report["rows"], 8)
            self.assertEqual(report["records"], 2)
            np.testing.assert_array_equal(output_source_indices(output), np.arange(8))

    def test_identity_mismatch_fails_without_publishing_store(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            npz, audit, manifest, _, _ = self._fixture(root)
            payload = json.loads(audit.read_text(encoding="utf-8"))
            payload["records"][0]["record_id"] = "wrong.edf"
            audit.write_text(json.dumps(payload), encoding="utf-8")
            output = root / "bad"
            with self.assertRaisesRegex(ValueError, "identity"):
                convert_train_npz_to_columnar(
                    npz, audit, manifest, output, block_rows=5,
                    expected_source_sha256=self._hashes(npz, audit, manifest),
                    allow_non_frozen_sources=True,
                )
            self.assertFalse(output.exists())

    def test_duplicate_outer_or_incomplete_inner_partition_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            npz, audit, manifest, _, _ = self._fixture(root)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            payload["outer_folds"][1]["fold"] = 0
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outer fold IDs"):
                convert_train_npz_to_columnar(
                    npz, audit, manifest, root / "bad_outer",
                    expected_source_sha256=self._hashes(npz, audit, manifest),
                    allow_non_frozen_sources=True,
                )
            npz, audit, manifest, _, _ = self._fixture(root / "second")
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            payload["outer_folds"][0]["inner_folds"][0]["held_out_patients"] = []
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inner"):
                convert_train_npz_to_columnar(
                    npz, audit, manifest, root / "bad_inner",
                    expected_source_sha256=self._hashes(npz, audit, manifest),
                    allow_non_frozen_sources=True,
                )

    def test_raw_edf_path_must_be_bound_to_verified_train_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            npz, audit, manifest, _, _ = self._fixture(root)
            expected = self._hashes(npz, audit, manifest)["train_audit"]
            inside = root / "edf" / "train" / "p0" / "r0.edf"
            inside.parent.mkdir(parents=True)
            inside.write_bytes(b"placeholder")
            row = bind_train_edf_path(
                inside, audit, expected, allow_non_frozen_audit=True
            )
            self.assertEqual(row["record_id"], "r0.edf")
            outside = root / "outside.edf"
            outside.write_bytes(b"placeholder")
            with self.assertRaisesRegex(ValueError, "train audit"):
                bind_train_edf_path(
                    outside, audit, expected, allow_non_frozen_audit=True
                )

    def test_frozen_source_fingerprint_and_resource_limits_are_enforced(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            npz, audit, manifest, _, _ = self._fixture(root)
            hashes = self._hashes(npz, audit, manifest)
            with self.assertRaisesRegex(ValueError, "non-frozen"):
                convert_train_npz_to_columnar(
                    npz, audit, manifest, root / "implicit_custom",
                    expected_source_sha256=hashes,
                )
            wrong = dict(hashes)
            wrong["fold_manifest"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                convert_train_npz_to_columnar(
                    npz, audit, manifest, root / "wrong_hash",
                    expected_source_sha256=wrong,
                    allow_non_frozen_sources=True,
                )
            with self.assertRaisesRegex(ValueError, "max_block_bytes"):
                convert_train_npz_to_columnar(
                    npz, audit, manifest, root / "oversized_block",
                    block_rows=8, max_block_bytes=8 * 320 - 1,
                    expected_source_sha256=hashes,
                    allow_non_frozen_sources=True,
                )
            with self.assertRaisesRegex(ValueError, "RSS"):
                convert_train_npz_to_columnar(
                    npz, audit, manifest, root / "bad_rss_limit",
                    expected_source_sha256=hashes,
                    allow_non_frozen_sources=True,
                    max_sampled_peak_rss_delta_bytes=0,
                )

    def test_metadata_fingerprint_and_column_mapping_tamper_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            npz, audit, manifest, _, _ = self._fixture(root)
            output = root / "columnar"
            convert_train_npz_to_columnar(
                npz, audit, manifest, output,
                expected_source_sha256=self._hashes(npz, audit, manifest),
                allow_non_frozen_sources=True,
            )
            records = output / "records.jsonl"
            original_records = records.read_text(encoding="utf-8")
            records.write_text(original_records + "{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata file fingerprint"):
                validate_columnar_store(output)
            schema_path = output / "schema.json"
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            rows = [json.loads(line) for line in original_records.splitlines()]
            rows[0]["patient_id"] = "tusz::wrong"
            changed_records = "".join(
                json.dumps(row, sort_keys=True) + "\n" for row in rows
            )
            records.write_bytes(changed_records.encode("utf-8"))
            schema["output_sha256"]["records.jsonl"] = hashlib.sha256(
                changed_records.encode("utf-8")
            ).hexdigest()
            schema_path.write_text(json.dumps(schema), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "range or identity"):
                validate_columnar_store(output)
            schema["resource"]["passed"] = False
            schema_path.write_text(json.dumps(schema), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "resource gate"):
                validate_columnar_store(output)

    def test_validation_phase_sampled_rss_failure_prevents_publish(self):
        class FakeMonitor:
            calls = 0

            def __enter__(self):
                self.phase = FakeMonitor.calls
                FakeMonitor.calls += 1
                return self

            def __exit__(self, *_args):
                return None

            def report(self):
                peak = 100 if self.phase == 0 else 1000
                return {
                    "rss_start_bytes": 100,
                    "rss_end_bytes": peak,
                    "sampled_peak_rss_bytes": peak,
                    "sampled_peak_rss_delta_bytes": peak - 100,
                    "rss_measurement": "test_fake",
                }

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            npz, audit, manifest, _, _ = self._fixture(root)
            output = root / "rss_fail"
            with mock.patch.object(preparer, "_PeakRSSMonitor", FakeMonitor):
                with self.assertRaisesRegex(ValueError, "after validation"):
                    convert_train_npz_to_columnar(
                        npz, audit, manifest, output,
                        expected_source_sha256=self._hashes(npz, audit, manifest),
                        allow_non_frozen_sources=True,
                        max_sampled_peak_rss_delta_bytes=500,
                    )
            self.assertFalse(output.exists())


class CausalResamplerTests(unittest.TestCase):
    def setUp(self):
        self.config = CausalResampleConfig(
            target_rate_hz=50.0, cutoff_hz=22.0, fir_taps=65
        )

    def test_edf_montage_allocates_destination_before_reading_leads_to_bound_peak_memory(self):
        electrodes = sorted({
            electrode
            for pair in preparer.CERIBELL8_ELECTRODE_PAIRS
            for electrode in pair
        })

        class FakeReader:
            def __init__(self):
                self.read_calls = 0

            def getSignalLabels(self):
                return electrodes

            def getSampleFrequency(self, _index):
                return 250.0

            def getNSamples(self):
                return np.full(len(electrodes), 128, dtype=np.int64)

            def getPhysicalDimension(self, _index):
                return "uV"

            def readSignal(self, index):
                self.read_calls += 1
                return np.full(128, index + 1.0, dtype=np.float64)

        reader = FakeReader()
        original_zeros = np.zeros

        def guarded_zeros(shape, *args, **kwargs):
            self.assertEqual(
                reader.read_calls,
                0,
                "destination allocation must precede all lead reads",
            )
            return original_zeros(shape, *args, **kwargs)

        with mock.patch.object(preparer.np, "zeros", side_effect=guarded_zeros):
            source, source_rates, lead_mask, sample_count = (
                preparer._read_ceribell8_source_matrix(
                    reader,
                    allow_missing_leads=False,
                    max_source_samples=1_000,
                )
            )

        # The two four-lead chains share their internal electrodes.  Each of
        # the ten unique source electrodes should be read exactly once.
        self.assertEqual(reader.read_calls, 10)
        self.assertEqual(source.shape, (128, 8))
        self.assertEqual(source.dtype, np.float64)
        self.assertEqual(source_rates, [250.0] * 8)
        self.assertEqual(sample_count, 128)
        np.testing.assert_array_equal(lead_mask, np.ones(8, dtype=np.int8))
        index_by_electrode = {name: index for index, name in enumerate(electrodes)}
        expected = np.column_stack([
            np.full(
                128,
                index_by_electrode[left] - index_by_electrode[right],
                dtype=np.float64,
            )
            for left, right in preparer.CERIBELL8_ELECTRODE_PAIRS
        ])
        np.testing.assert_array_equal(source, expected)

    def test_fast_full_edf_reader_uses_prebound_audit_and_one_content_hash(self):
        labels = [
            "FP1", "F7", "T3", "T5", "O1",
            "FP2", "F8", "T4", "T6", "O2",
        ]

        class FakeReader:
            def __init__(self, _path):
                self.read_calls = 0

            def getSignalLabels(self):
                return labels

            def getSampleFrequency(self, _index):
                return 250.0

            def getNSamples(self):
                return np.full(len(labels), 250, dtype=np.int64)

            def getPhysicalDimension(self, _index):
                return "uV"

            def readSignal(self, index):
                self.read_calls += 1
                return np.full(250, index, dtype=np.float64)

            def getFileDuration(self):
                return 1.0

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "edf"
            path = root / "train" / "p0" / "r0.edf"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"synthetic-edf")
            audit_row = {
                "split": "train", "patient_id": "p0", "record_id": "r0",
                "edf_relative_path": "train/p0/r0.edf",
                "duration_seconds": 1.0, "source_sampling_rate_hz": 250.0,
            }
            real_sha256 = preparer._sha256
            hashes = []

            def counted_sha256(value):
                hashes.append(Path(value))
                return real_sha256(value)

            def fake_resample(_source, _rate, **_kwargs):
                return np.zeros((8, 50), dtype=np.float32), {
                    "lead_mask": [1] * 8,
                }

            with (
                mock.patch.dict(sys.modules, {"pyedflib": SimpleNamespace(EdfReader=FakeReader)}),
                mock.patch.object(preparer, "_sha256", side_effect=counted_sha256),
                mock.patch.object(preparer, "causal_resample_ceribell8", side_effect=fake_resample),
            ):
                signal, metadata = preparer.read_ceribell8_edf_50hz(
                    path,
                    train_audit=Path(temp) / "audit.json",
                    allow_missing_leads=True,
                    _authenticated_audit_row=audit_row,
                    _authenticated_edf_root=root,
                    _single_pass_integrity=True,
                )
            self.assertEqual(signal.shape, (8, 50))
            self.assertEqual(metadata["record_id"], "r0")
            self.assertEqual(hashes, [path])

    def test_all_active_float64_resampler_reuses_input_as_filter_buffer(self):
        signal = np.arange(400 * 8, dtype=np.float64).reshape(400, 8)
        observed = {}

        def fake_lfilter(_taps, _denominator, safe, *, axis):
            observed["safe"] = safe
            observed["axis"] = axis
            return safe

        with mock.patch.object(preparer, "lfilter", side_effect=fake_lfilter):
            output, _ = causal_resample_ceribell8(
                signal,
                250.0,
                lead_mask=np.ones(8, dtype=np.int8),
                config=self.config,
            )

        self.assertIs(observed["safe"], signal)
        self.assertEqual(observed["axis"], 0)
        self.assertEqual(output.shape, (8, 80))

    def test_future_perturbation_cannot_change_past_output(self):
        rng = np.random.default_rng(4)
        signal = rng.normal(size=(1000, 8))
        changed = signal.copy()
        changed[501:] += rng.normal(scale=1000.0, size=changed[501:].shape)
        first, first_meta = causal_resample_ceribell8(signal, 250.0, config=self.config)
        second, second_meta = causal_resample_ceribell8(changed, 250.0, config=self.config)
        safe = np.asarray(first_meta["source_indices"]) <= 500
        np.testing.assert_array_equal(first[:, safe], second[:, safe])
        self.assertEqual(first_meta["source_indices"], second_meta["source_indices"])

    def test_missing_lead_is_safely_zeroed_and_active_nonfinite_is_rejected(self):
        signal = np.ones((500, 8), dtype=np.float64)
        signal[:, 3] = np.nan
        lead_mask = np.ones(8, dtype=np.int8)
        lead_mask[3] = 0
        output, metadata = causal_resample_ceribell8(
            signal, 250.0, lead_mask=lead_mask, config=self.config
        )
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(output.shape, (8, 100))
        np.testing.assert_array_equal(output[3], 0.0)
        self.assertEqual(metadata["lead_mask"], lead_mask.tolist())
        signal[100, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "active EEG"):
            causal_resample_ceribell8(
                signal, 250.0, lead_mask=lead_mask, config=self.config
            )

    def test_each_call_resets_record_filter_state_and_exposes_time_contract(self):
        impulse = np.zeros((250, 8), dtype=np.float64)
        impulse[-1] = 1.0
        causal_resample_ceribell8(impulse, 250.0, config=self.config)
        zeros = np.zeros((250, 8), dtype=np.float64)
        first, metadata = causal_resample_ceribell8(
            zeros, 250.0, config=self.config
        )
        second, _ = causal_resample_ceribell8(zeros, 250.0, config=self.config)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first, 0.0)
        source_indices = np.asarray(metadata["source_indices"])
        timestamps = np.asarray(metadata["timestamps_seconds"])
        self.assertTrue(np.all(source_indices / 250.0 <= timestamps))
        self.assertFalse(metadata["group_delay_compensated"])
        self.assertEqual(metadata["valid_from_output_sample"], 13)


class XGBStageTests(unittest.TestCase):
    def _columnar_fixture(self, root: Path):
        fixture = ColumnarConversionTests()
        npz, audit, manifest, _, _ = fixture._fixture(root)
        store = root / "columnar"
        hashes = fixture._hashes(npz, audit, manifest)
        convert_train_npz_to_columnar(
            npz,
            audit,
            manifest,
            store,
            expected_source_sha256=hashes,
            allow_non_frozen_sources=True,
        )
        return store, manifest, hashes["fold_manifest"]

    def _formal_nested_fixture(self, root: Path):
        store, manifest, manifest_sha = self._columnar_fixture(root)
        schema_path = store / "schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        schema.update(
            {
                "scope": "complete_official_train",
                "promotable": True,
                "source_binding": "frozen_official_train",
                "source_total_rows": schema["rows"],
            }
        )
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        return store, manifest, manifest_sha, dict(schema["source_sha256"])

    @staticmethod
    def _fake_nested_stage_tools(
        calls, *, fail_at=None, mutate_source=None, mutate_prior_artifact_at=None
    ):
        def executor(columnar_store, fold_manifest, output_dir, **kwargs):
            coordinate = (
                kwargs["outer_fold"], kwargs["stage"], kwargs.get("inner_fold")
            )
            calls.append(coordinate)
            if fail_at is not None and len(calls) == fail_at:
                raise RuntimeError("injected nested stage failure")
            output = Path(output_dir)
            output.mkdir(parents=True, exist_ok=False)
            (output / "model.json").write_bytes(
                f"model:{coordinate}".encode("ascii")
            )
            (output / "scores.f32").write_bytes(np.float32(0.5).tobytes())
            (output / "fit_source_row_index.i64").write_bytes(
                np.int64(0).tobytes()
            )
            (output / "score_source_row_index.i64").write_bytes(
                np.int64(1).tobytes()
            )
            audit = {
                "format_version": 1,
                "scope": "formal_frozen_train_stage_v1",
                "promotable": True,
                "build_mode": "formal_v1",
                "formal_config_id": preparer.FORMAL_XGB_STAGE_CONFIG_ID,
                "partition": {
                    "outer_fold": kwargs["outer_fold"],
                    "stage": kwargs["stage"],
                    "inner_fold": kwargs.get("inner_fold"),
                    "fit_patients": ["fit"],
                    "scored_patients": ["scored"],
                },
                "fit": {"patients": 1, "records": 1, "rows": 1},
                "scored": {"patients": 1, "records": 1, "rows": 1},
                "resource": {
                    "passed": True,
                    "rss_start_bytes": 100,
                    "rss_end_bytes": 110,
                    "sampled_peak_rss_bytes": 120,
                    "sampled_peak_rss_delta_bytes": 20,
                    "max_sampled_peak_rss_delta_bytes": 512 * 1024 * 1024,
                    "rss_measurement": (
                        "psutil_sampled_process_rss_10ms_train_and_all_verification"
                    ),
                },
                "elapsed_seconds": 0.01,
            }
            (output / "training_audit.json").write_bytes(
                preparer._canonical_json_bytes(audit)
            )
            if mutate_source is not None:
                mutate_source(Path(columnar_store), len(calls))
            if mutate_prior_artifact_at == len(calls):
                prior = output.parent / "outer0_inner0" / "model.json"
                prior.write_bytes(prior.read_bytes() + b"late-tamper")
            return {
                "passed": True,
                "output": str(output),
                "scope": "formal_frozen_train_stage_v1",
                "promotable": True,
                "outer_fold": kwargs["outer_fold"],
                "stage": kwargs["stage"],
                "inner_fold": kwargs.get("inner_fold"),
                "fit_rows": 1,
                "scored_rows": 1,
                "resource": audit["resource"],
            }

        def verifier(stage_dir, *_args, **_kwargs):
            root = Path(stage_dir)
            return {
                "passed": True,
                "scope": "formal_frozen_train_stage_v1",
                "promotable": True,
                "model_sha256": hashlib.sha256(
                    (root / "model.json").read_bytes()
                ).hexdigest(),
                "scores_sha256": hashlib.sha256(
                    (root / "scores.f32").read_bytes()
                ).hexdigest(),
                "training_audit_sha256": hashlib.sha256(
                    (root / "training_audit.json").read_bytes()
                ).hexdigest(),
            }

        return executor, verifier

    def test_nested_orchestrator_calls_exact_25_order_and_rejects_rerun(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, manifest_sha, source_hashes = self._formal_nested_fixture(root)
            calls = []
            executor, verifier = self._fake_nested_stage_tools(calls)
            output = root / "nested"
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ):
                result = run_xgb_nested_build(
                    store,
                    manifest,
                    output,
                    stage_executor=executor,
                    stage_verifier=verifier,
                )
                expected = [
                    (outer, "inner_oof", inner)
                    for outer in range(5)
                    for inner in range(4)
                ]
                expected = [
                    coordinate
                    for outer in range(5)
                    for coordinate in (
                        [(outer, "inner_oof", inner) for inner in range(4)]
                        + [(outer, "outer_final", None)]
                    )
                ]
                self.assertEqual(calls, expected)
                self.assertEqual(result["stages"], 25)
                self.assertFalse(result["promotable"])
                verified = verify_xgb_nested_artifact(
                    output,
                    store,
                    manifest,
                    require_formal=False,
                    stage_verifier=verifier,
                )
                self.assertTrue(verified["passed"])
                with self.assertRaisesRegex(ValueError, "already exists"):
                    run_xgb_nested_build(
                        store,
                        manifest,
                        output,
                        stage_executor=executor,
                        stage_verifier=verifier,
                    )

    def test_nested_verifier_rejects_missing_duplicate_and_tampered_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, _, source_hashes = self._formal_nested_fixture(root)
            calls = []
            executor, verifier = self._fake_nested_stage_tools(calls)
            output = root / "nested"
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ):
                run_xgb_nested_build(
                    store, manifest, output, stage_executor=executor, stage_verifier=verifier
                )
                manifest_path = output / "nested_stage_manifest_v1.json"
                original = manifest_path.read_bytes()
                payload = json.loads(original.decode("utf-8"))
                payload["stages"] = payload["stages"][:-1]
                manifest_path.write_bytes(preparer._canonical_json_bytes(payload))
                with self.assertRaisesRegex(ValueError, "25|complete"):
                    verify_xgb_nested_artifact(
                        output, store, manifest, require_formal=False, stage_verifier=verifier
                    )
                payload = json.loads(original.decode("utf-8"))
                payload["stages"][-1] = dict(payload["stages"][0])
                manifest_path.write_bytes(preparer._canonical_json_bytes(payload))
                with self.assertRaisesRegex(ValueError, "duplicate|complete|order"):
                    verify_xgb_nested_artifact(
                        output, store, manifest, require_formal=False, stage_verifier=verifier
                    )
                manifest_path.write_bytes(original)
                payload = json.loads(original.decode("utf-8"))
                payload["resource"]["sampled_peak_rss_delta_bytes"] = 512 * 1024 * 1024 + 1
                payload["resource"]["passed"] = True
                manifest_path.write_bytes(preparer._canonical_json_bytes(payload))
                with self.assertRaisesRegex(ValueError, "nested.*resource"):
                    verify_xgb_nested_artifact(
                        output, store, manifest, require_formal=False, stage_verifier=verifier
                    )
                manifest_path.write_bytes(original)
                payload = json.loads(original.decode("utf-8"))
                stage_entry = payload["stages"][0]
                stage_audit_path = output / stage_entry["path"] / "training_audit.json"
                stage_audit_original = stage_audit_path.read_bytes()
                stage_audit = json.loads(stage_audit_original.decode("utf-8"))
                stage_audit["resource"]["sampled_peak_rss_delta_bytes"] = (
                    512 * 1024 * 1024 + 1
                )
                stage_audit["resource"]["passed"] = True
                stage_audit_path.write_bytes(preparer._canonical_json_bytes(stage_audit))
                changed_audit_sha = hashlib.sha256(stage_audit_path.read_bytes()).hexdigest()
                stage_entry["artifacts_sha256"]["training_audit.json"] = changed_audit_sha
                payload["all_artifacts_sha256"][
                    f"{stage_entry['path']}/training_audit.json"
                ] = changed_audit_sha
                manifest_path.write_bytes(preparer._canonical_json_bytes(payload))
                with self.assertRaisesRegex(ValueError, "stage resource"):
                    verify_xgb_nested_artifact(
                        output, store, manifest, require_formal=False, stage_verifier=verifier
                    )
                stage_audit_path.write_bytes(stage_audit_original)
                manifest_path.write_bytes(original)
                model = output / stage_entry["path"] / "model.json"
                model.write_bytes(model.read_bytes() + b"tamper")
                with self.assertRaisesRegex(ValueError, "artifact fingerprint"):
                    verify_xgb_nested_artifact(
                        output, store, manifest, require_formal=False, stage_verifier=verifier
                    )

    def test_nested_failure_or_source_drift_retains_failed_staging(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, _, source_hashes = self._formal_nested_fixture(root)
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ):
                calls = []
                executor, verifier = self._fake_nested_stage_tools(calls, fail_at=3)
                failed_output = root / "stage_failure"
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    run_xgb_nested_build(
                        store,
                        manifest,
                        failed_output,
                        stage_executor=executor,
                        stage_verifier=verifier,
                    )
                self.assertFalse(failed_output.exists())
                failed_dirs = list(root.glob("stage_failure.FAILED-*"))
                self.assertEqual(len(failed_dirs), 1)
                failed_evidence = json.loads(
                    (failed_dirs[0] / "FAILED.json").read_text(encoding="utf-8")
                )
                parent_resource = failed_evidence["parent_resource"]
                self.assertEqual(
                    set(parent_resource),
                    {
                        "rss_start_bytes",
                        "rss_end_bytes",
                        "sampled_peak_rss_bytes",
                        "sampled_peak_rss_delta_bytes",
                        "max_sampled_peak_rss_delta_bytes",
                        "rss_measurement",
                        "passed",
                    },
                )
                self.assertEqual(
                    parent_resource["sampled_peak_rss_delta_bytes"],
                    max(
                        0,
                        parent_resource["sampled_peak_rss_bytes"]
                        - parent_resource["rss_start_bytes"],
                    ),
                )

                def drift(columnar_store, call_number):
                    if call_number == 1:
                        path = columnar_store / "labels.i8"
                        path.write_bytes(path.read_bytes() + b"\0")

                calls = []
                executor, verifier = self._fake_nested_stage_tools(
                    calls, mutate_source=drift
                )
                drift_output = root / "source_drift"
                with self.assertRaisesRegex(ValueError, "source.*changed"):
                    run_xgb_nested_build(
                        store,
                        manifest,
                        drift_output,
                        stage_executor=executor,
                        stage_verifier=verifier,
                    )
                self.assertFalse(drift_output.exists())
                self.assertEqual(len(list(root.glob("source_drift.FAILED-*"))), 1)
                labels_path = store / "labels.i8"
                labels_path.write_bytes(labels_path.read_bytes()[:-1])

                labels_path.write_bytes(labels_path.read_bytes() + b"\0")
                invalid_input_output = root / "invalid_initial_source"
                with self.assertRaisesRegex(ValueError, "size mismatch|fingerprint"):
                    run_xgb_nested_build(
                        store,
                        manifest,
                        invalid_input_output,
                        stage_executor=executor,
                        stage_verifier=verifier,
                    )
                self.assertFalse(invalid_input_output.exists())
                self.assertEqual(
                    len(list(root.glob("invalid_initial_source.FAILED-*"))), 1
                )
                labels_path.write_bytes(labels_path.read_bytes()[:-1])

                calls = []
                executor, verifier = self._fake_nested_stage_tools(
                    calls, mutate_prior_artifact_at=2
                )
                tamper_output = root / "artifact_drift"
                with self.assertRaisesRegex(ValueError, "artifact fingerprint"):
                    run_xgb_nested_build(
                        store,
                        manifest,
                        tamper_output,
                        stage_executor=executor,
                        stage_verifier=verifier,
                    )
                self.assertFalse(tamper_output.exists())
                self.assertEqual(len(list(root.glob("artifact_drift.FAILED-*"))), 1)

                calls = []
                executor, verifier = self._fake_nested_stage_tools(calls)

                def reject_nested(*_args, **_kwargs):
                    raise RuntimeError("injected nested verifier failure")

                verify_output = root / "nested_verify_failure"
                with self.assertRaisesRegex(RuntimeError, "nested verifier"):
                    run_xgb_nested_build(
                        store,
                        manifest,
                        verify_output,
                        stage_executor=executor,
                        stage_verifier=verifier,
                        nested_verifier=reject_nested,
                    )
                self.assertFalse(verify_output.exists())
                self.assertEqual(
                    len(list(root.glob("nested_verify_failure.FAILED-*"))), 1
                )

    def test_nested_rejects_frozen_config_and_cli_parameter_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, _, source_hashes = self._formal_nested_fixture(root)
            calls = []
            executor, verifier = self._fake_nested_stage_tools(calls)
            drifted = XGBStageConfig(
                **{**FORMAL_XGB_STAGE_CONFIG_V1.__dict__, "num_boost_round": 299}
            )
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ):
                with self.assertRaisesRegex(ValueError, "frozen nested config"):
                    run_xgb_nested_build(
                        store,
                        manifest,
                        root / "drifted",
                        config=drifted,
                        stage_executor=executor,
                        stage_verifier=verifier,
                    )
            argv = [
                "preparer",
                "--mode", "xgb-nested-build",
                "--columnar-store", str(store),
                "--fold-manifest", str(manifest),
                "--output-dir", str(root / "cli-drift"),
                "--num-boost-round", "299",
            ]
            with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(
                ValueError, "does not accept XGBoost parameter overrides"
            ):
                preparer.main()

    def test_default_formal_path_runs_two_bundle_verifiers_and_retains_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, _, source_hashes = self._formal_nested_fixture(root)
            stage_calls = []
            executor, verifier = self._fake_nested_stage_tools(stage_calls)
            bundle_calls = []

            def bundle_verifier(nested_dir, *_args, **_kwargs):
                bundle_calls.append(len(bundle_calls) + 1)
                return {
                    "passed": True,
                    "scope": "formal_frozen_nested_stages_v1",
                    "promotable": True,
                    "stages": 25,
                    "nested_stage_manifest_sha256": hashlib.sha256(
                        (Path(nested_dir) / "nested_stage_manifest_v1.json").read_bytes()
                    ).hexdigest(),
                }

            class StablePeakMonitor:
                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def report(self):
                    return {
                        "rss_start_bytes": 100,
                        "rss_end_bytes": 110,
                        "sampled_peak_rss_bytes": 120,
                        "sampled_peak_rss_delta_bytes": 20,
                        "rss_measurement": "psutil_sampled_process_rss_10ms",
                    }

            class RisingPeakMonitor:
                reports = iter(
                    (
                        (100, 110, 120),
                        (100, 115, 125),
                        (100, 120, 150),
                    )
                )

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def report(self):
                    start, end, peak = next(self.reports)
                    return {
                        "rss_start_bytes": start,
                        "rss_end_bytes": end,
                        "sampled_peak_rss_bytes": peak,
                        "sampled_peak_rss_delta_bytes": peak - start,
                        "rss_measurement": "psutil_sampled_process_rss_10ms",
                    }

            patches = (
                mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20),
                mock.patch.object(preparer, "FROZEN_SOURCE_SHA256", source_hashes),
                mock.patch.object(preparer, "_run_formal_stage_subprocess", executor),
                mock.patch.object(preparer, "verify_xgb_stage_artifact", verifier),
                mock.patch.object(preparer, "verify_xgb_nested_artifact", bundle_verifier),
                mock.patch.object(preparer, "_PeakRSSMonitor", StablePeakMonitor),
            )
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
                output = root / "formal_default"
                result = run_xgb_nested_build(store, manifest, output)
                self.assertTrue(result["promotable"])
                self.assertEqual(bundle_calls, [1, 2])
                audit = json.loads(
                    (output / "nested_stage_manifest_v1.json").read_text(encoding="utf-8")
                )
                self.assertIn(
                    "build_elapsed_before_bundle_verification_seconds", audit
                )
                self.assertNotIn("total_elapsed_seconds", audit)
                self.assertGreaterEqual(
                    result["elapsed_seconds"],
                    audit["build_elapsed_before_bundle_verification_seconds"],
                )
                self.assertEqual(
                    audit["stage_execution_backend"],
                    "sequential_isolated_subprocess",
                )
                self.assertEqual(audit["memory_accounting"]["stages_concurrent"], 1)
                self.assertEqual(
                    audit["memory_accounting"]["max_child_sampled_peak_rss_delta_bytes"],
                    20,
                )
                self.assertEqual(
                    audit["memory_accounting"]["max_child_sampled_peak_rss_bytes"],
                    120,
                )

            stage_calls.clear()
            bundle_calls.clear()

            def fail_second_bundle(nested_dir, *_args, **_kwargs):
                bundle_calls.append(len(bundle_calls) + 1)
                return {
                    "passed": True,
                    "scope": "formal_frozen_nested_stages_v1",
                    "promotable": True,
                    "stages": 25,
                    "nested_stage_manifest_sha256": (
                        "0" * 64
                        if len(bundle_calls) == 2
                        else hashlib.sha256(
                            (Path(nested_dir) / "nested_stage_manifest_v1.json").read_bytes()
                        ).hexdigest()
                    ),
                }

            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ), mock.patch.object(preparer, "_run_formal_stage_subprocess", executor), mock.patch.object(
                preparer, "verify_xgb_stage_artifact", verifier
            ), mock.patch.object(
                preparer, "verify_xgb_nested_artifact", fail_second_bundle
            ), mock.patch.object(
                preparer, "_PeakRSSMonitor", RisingPeakMonitor
            ):
                failed_output = root / "formal_second_verify_failure"
                with self.assertRaisesRegex(ValueError, "manifest fingerprint"):
                    run_xgb_nested_build(store, manifest, failed_output)
                self.assertEqual(bundle_calls, [1, 2])
                self.assertFalse(failed_output.exists())
                self.assertEqual(
                    len(list(root.glob("formal_second_verify_failure.FAILED-*"))), 1
                )
                failure_dir = next(
                    root.glob("formal_second_verify_failure.FAILED-*")
                )
                failure = json.loads(
                    (failure_dir / "FAILED.json").read_text(encoding="utf-8")
                )
                self.assertEqual(
                    failure["parent_resource"]["sampled_peak_rss_bytes"], 150
                )
                self.assertEqual(
                    failure["parent_resource"]["sampled_peak_rss_delta_bytes"], 50
                )

    def test_isolated_child_protocol_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = root / "store"
            store.mkdir()
            manifest = root / "manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            output = root / "stage"
            base_kwargs = {
                "outer_fold": 1,
                "stage": "inner_oof",
                "inner_fold": 2,
                "config": FORMAL_XGB_STAGE_CONFIG_V1,
                "expected_manifest_sha256": preparer.FROZEN_SOURCE_SHA256[
                    "fold_manifest"
                ],
                "allow_non_frozen_sources": False,
                "build_mode": "formal_v1",
            }
            valid_result = {
                "passed": True,
                "output": str(output.resolve()),
                "scope": "formal_frozen_train_stage_v1",
                "promotable": True,
                "outer_fold": 1,
                "stage": "inner_oof",
                "inner_fold": 2,
                "resource": {
                    "rss_start_bytes": 100,
                    "rss_end_bytes": 110,
                    "sampled_peak_rss_bytes": 120,
                    "sampled_peak_rss_delta_bytes": 20,
                    "max_sampled_peak_rss_delta_bytes": 512 * 1024 * 1024,
                    "rss_measurement": (
                        "psutil_sampled_process_rss_10ms_train_and_all_verification"
                    ),
                    "passed": True,
                },
            }
            process = mock.Mock(returncode=0)
            valid_stdout = json.dumps(valid_result, indent=2, sort_keys=True) + "\n"
            process.communicate.return_value = (valid_stdout, "")
            with mock.patch.object(
                preparer.subprocess, "Popen", return_value=process
            ) as popen:
                result = preparer._run_formal_stage_subprocess(
                    store, manifest, output, **base_kwargs
                )
                self.assertTrue(result["passed"])
                command = popen.call_args.args[0]
                self.assertEqual(command[0], sys.executable)
                self.assertEqual(command[1], str(Path(preparer.__file__).resolve()))
                self.assertFalse(popen.call_args.kwargs["shell"])
            process = mock.Mock(returncode=0)
            process.communicate.return_value = ("not-json", "")
            with mock.patch.object(preparer.subprocess, "Popen", return_value=process):
                with self.assertRaisesRegex(ValueError, "protocol"):
                    preparer._run_formal_stage_subprocess(
                        store, manifest, output, **base_kwargs
                    )
            process = mock.Mock(returncode=0)
            process.communicate.return_value = (valid_stdout, " \n")
            with mock.patch.object(preparer.subprocess, "Popen", return_value=process):
                with self.assertRaisesRegex(ValueError, "stderr"):
                    preparer._run_formal_stage_subprocess(
                        store, manifest, output, **base_kwargs
                    )
            process = mock.Mock(returncode=7)
            process.communicate.return_value = ("", "child failed")
            with mock.patch.object(preparer.subprocess, "Popen", return_value=process):
                with self.assertRaisesRegex(RuntimeError, "exit 7"):
                    preparer._run_formal_stage_subprocess(
                        store, manifest, output, **base_kwargs
                    )
            process = mock.Mock(returncode=None)
            process.communicate.side_effect = [
                preparer.subprocess.TimeoutExpired("child", 600),
                preparer.subprocess.TimeoutExpired("child", 5),
            ]
            process.stdout = mock.Mock()
            process.stderr = mock.Mock()
            with mock.patch.object(
                preparer.subprocess,
                "Popen",
                return_value=process,
            ), mock.patch.object(preparer, "_terminate_process_tree") as terminate:
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    preparer._run_formal_stage_subprocess(
                        store, manifest, output, **base_kwargs
                    )
                self.assertEqual(terminate.call_count, 2)
                process.stdout.close.assert_called_once_with()
                process.stderr.close.assert_called_once_with()

    def test_nested_rejects_child_stdout_resource_audit_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, _, source_hashes = self._formal_nested_fixture(root)
            calls = []
            base_executor, verifier = self._fake_nested_stage_tools(calls)

            def mismatched_executor(*args, **kwargs):
                result = dict(base_executor(*args, **kwargs))
                result["resource"] = dict(result["resource"])
                result["resource"].update(
                    {
                        "rss_start_bytes": 200,
                        "rss_end_bytes": 210,
                        "sampled_peak_rss_bytes": 220,
                    }
                )
                return result

            output = root / "resource_mismatch"
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ):
                with self.assertRaisesRegex(ValueError, "child.*resource"):
                    run_xgb_nested_build(
                        store,
                        manifest,
                        output,
                        stage_executor=mismatched_executor,
                        stage_verifier=verifier,
                    )
                self.assertFalse(output.exists())
                self.assertEqual(len(list(root.glob("resource_mismatch.FAILED-*"))), 1)

    def test_stage_partition_is_exact_and_rejects_wrong_inner_or_contamination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, _, manifest, _, _ = ColumnarConversionTests()._fixture(root)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            partition = resolve_xgb_stage_partition(
                payload, outer_fold=2, stage="inner_oof", inner_fold=0
            )
            self.assertEqual(partition["scored_patients"], ["tusz::p0"])
            self.assertEqual(
                partition["fit_patients"],
                ["tusz::p1", "tusz::p3", "tusz::p4"],
            )
            with self.assertRaisesRegex(ValueError, "inner"):
                resolve_xgb_stage_partition(
                    payload, outer_fold=2, stage="inner_oof", inner_fold=4
                )
            payload["outer_folds"][2]["inner_folds"][0][
                "training_patients"
            ].append("tusz::p0")
            with self.assertRaisesRegex(ValueError, "overlap|partition"):
                resolve_xgb_stage_partition(
                    payload, outer_fold=2, stage="inner_oof", inner_fold=0
                )

    def test_stage_scores_exact_axis_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, manifest_sha = self._columnar_fixture(root)
            config = XGBStageConfig(
                num_boost_round=3,
                max_depth=2,
                max_rows_per_patient=2,
                train_block_rows=3,
                score_block_rows=3,
                nthread=1,
                seed=19,
            )
            reports = []
            for name in ("stage_a", "stage_b"):
                reports.append(
                    run_xgb_stage(
                        store,
                        manifest,
                        root / name,
                        outer_fold=2,
                        stage="inner_oof",
                        inner_fold=0,
                        config=config,
                        expected_manifest_sha256=manifest_sha,
                        allow_non_frozen_sources=True,
                    )
                )
            self.assertEqual(reports[0]["fit_rows"], 6)
            self.assertEqual(reports[0]["scored_rows"], 4)
            self.assertFalse(reports[0]["promotable"])
            first = np.fromfile(root / "stage_a" / "scores.f32", dtype="<f4")
            second = np.fromfile(root / "stage_b" / "scores.f32", dtype="<f4")
            self.assertEqual(first.shape, (4,))
            self.assertTrue(np.isfinite(first).all())
            self.assertTrue(np.logical_and(first >= 0, first <= 1).all())
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(
                np.fromfile(root / "stage_a" / "score_source_row_index.i64", dtype="<i8"),
                np.arange(4, dtype=np.int64),
            )
            self.assertEqual(
                (root / "stage_a" / "model.json").read_bytes(),
                (root / "stage_b" / "model.json").read_bytes(),
            )
            audit = json.loads(
                (root / "stage_a" / "training_audit.json").read_text(encoding="utf-8")
            )
            self.assertEqual(audit["scope"], "non_promotable_resource_smoke")
            self.assertFalse(audit["promotable"])
            self.assertEqual(audit["fit"]["patients"], 3)
            self.assertEqual(audit["scored"]["patients"], 1)
            for counts in audit["fit"]["per_patient_sample_counts"].values():
                self.assertEqual(counts, {"total": 2, "negative": 1, "positive": 1})
            self.assertTrue(audit["score_coverage_passed"])

    def test_stage_resource_failure_does_not_publish(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, manifest_sha = self._columnar_fixture(root)
            output = root / "resource_fail"
            with self.assertRaisesRegex(ValueError, "resource"):
                run_xgb_stage(
                    store,
                    manifest,
                    output,
                    outer_fold=2,
                    stage="outer_final",
                    config=XGBStageConfig(
                        num_boost_round=1,
                        max_rows_per_patient=2,
                        max_sampled_peak_rss_delta_bytes=1,
                    ),
                    expected_manifest_sha256=manifest_sha,
                    allow_non_frozen_sources=True,
                )
            self.assertFalse(output.exists())

    def test_stage_scoring_exception_releases_windows_handles_and_staging(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, manifest_sha = self._columnar_fixture(root)
            output = root / "injected_failure"
            with mock.patch.object(
                preparer, "_read_feature_rows", side_effect=RuntimeError("injected score failure")
            ):
                with self.assertRaisesRegex(RuntimeError, "injected score failure"):
                    run_xgb_stage(
                        store,
                        manifest,
                        output,
                        outer_fold=2,
                        stage="inner_oof",
                        inner_fold=0,
                        config=XGBStageConfig(
                            num_boost_round=1,
                            max_rows_per_patient=2,
                            train_block_rows=3,
                            score_block_rows=3,
                        ),
                        expected_manifest_sha256=manifest_sha,
                        allow_non_frozen_sources=True,
                    )
            self.assertFalse(output.exists())
            self.assertFalse(any(root.glob("injected_failure.partial-*")))

    def test_stage_rejects_single_class_fit_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, manifest_sha = self._columnar_fixture(root)
            labels_path = store / "labels.i8"
            labels_path.write_bytes(bytes(labels_path.stat().st_size))
            schema_path = store / "schema.json"
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            schema["output_sha256"]["labels.i8"] = hashlib.sha256(
                labels_path.read_bytes()
            ).hexdigest()
            schema_path.write_text(json.dumps(schema), encoding="utf-8")
            output = root / "single_class"
            with self.assertRaisesRegex(ValueError, "both classes"):
                run_xgb_stage(
                    store,
                    manifest,
                    output,
                    outer_fold=2,
                    stage="inner_oof",
                    inner_fold=0,
                    config=XGBStageConfig(num_boost_round=1, max_rows_per_patient=2),
                    expected_manifest_sha256=manifest_sha,
                    allow_non_frozen_sources=True,
                )
            self.assertFalse(output.exists())

    def test_formal_stage_rejects_config_drift_and_non_promotable_store(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, manifest_sha = self._columnar_fixture(root)
            drifted = XGBStageConfig(
                **{
                    **FORMAL_XGB_STAGE_CONFIG_V1.__dict__,
                    "num_boost_round": 299,
                }
            )
            with self.assertRaisesRegex(ValueError, "frozen formal config"):
                run_xgb_stage(
                    store,
                    manifest,
                    root / "drifted",
                    outer_fold=2,
                    stage="inner_oof",
                    inner_fold=0,
                    config=drifted,
                    expected_manifest_sha256=manifest_sha,
                    allow_non_frozen_sources=True,
                    build_mode="formal_v1",
                )
            with self.assertRaisesRegex(ValueError, "complete official|promotable"):
                run_xgb_stage(
                    store,
                    manifest,
                    root / "prefix_formal",
                    outer_fold=2,
                    stage="inner_oof",
                    inner_fold=0,
                    config=FORMAL_XGB_STAGE_CONFIG_V1,
                    expected_manifest_sha256=manifest_sha,
                    allow_non_frozen_sources=True,
                    build_mode="formal_v1",
                )

    def test_independent_stage_artifact_verifier_rejects_hash_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, manifest, manifest_sha = self._columnar_fixture(root)
            output = root / "verified_smoke"
            run_xgb_stage(
                store,
                manifest,
                output,
                outer_fold=2,
                stage="inner_oof",
                inner_fold=0,
                config=XGBStageConfig(num_boost_round=1, max_rows_per_patient=2),
                expected_manifest_sha256=manifest_sha,
                allow_non_frozen_sources=True,
            )
            verified = verify_xgb_stage_artifact(
                output,
                store,
                manifest,
                require_formal=False,
                expected_manifest_sha256=manifest_sha,
                allow_non_frozen_sources=True,
            )
            self.assertTrue(verified["passed"])
            audit_path = output / "training_audit.json"
            original_audit = audit_path.read_bytes()
            score_axis_path = output / "score_source_row_index.i64"
            scores_path = output / "scores.f32"
            original_score_axis = score_axis_path.read_bytes()
            original_scores = scores_path.read_bytes()
            score_axis_path.write_bytes(original_score_axis[:-8])
            scores_path.write_bytes(original_scores[:-4])
            audit = json.loads(original_audit.decode("utf-8"))
            audit["scored"]["rows"] -= 1
            audit["stage_audit_mapping"]["scored_rows"] -= 1
            score_axis_sha = hashlib.sha256(score_axis_path.read_bytes()).hexdigest()
            scores_sha = hashlib.sha256(scores_path.read_bytes()).hexdigest()
            audit["score_axis_sha256"] = score_axis_sha
            audit["artifacts_sha256"]["score_source_row_index.i64"] = score_axis_sha
            audit["artifacts_sha256"]["scores.f32"] = scores_sha
            audit["stage_audit_mapping"]["score_axis_sha256"] = score_axis_sha
            audit["stage_audit_mapping"]["score_axis_artifact_sha256"] = score_axis_sha
            audit["stage_audit_mapping"]["scores_artifact_sha256"] = scores_sha
            audit_path.write_bytes(preparer._canonical_json_bytes(audit))
            with self.assertRaisesRegex(ValueError, "full held record set"):
                verify_xgb_stage_artifact(
                    output,
                    store,
                    manifest,
                    require_formal=False,
                    expected_manifest_sha256=manifest_sha,
                    allow_non_frozen_sources=True,
                )
            score_axis_path.write_bytes(original_score_axis)
            scores_path.write_bytes(original_scores)
            audit_path.write_bytes(original_audit)

            fit_axis_path = output / "fit_source_row_index.i64"
            original_fit_axis = fit_axis_path.read_bytes()
            fit_axis = np.frombuffer(original_fit_axis, dtype="<i8").copy()
            labels = np.fromfile(store / "labels.i8", dtype=np.int8)
            patient_codes = np.fromfile(store / "patient_code.u16", dtype="<u2")
            replacement = None
            replace_at = None
            for position, row_index in enumerate(fit_axis):
                candidates = np.flatnonzero(
                    np.logical_and(
                        patient_codes == patient_codes[row_index],
                        labels == labels[row_index],
                    )
                )
                missing = [value for value in candidates if value not in set(fit_axis)]
                if missing:
                    replace_at, replacement = position, missing[0]
                    break
            self.assertIsNotNone(replacement)
            fit_axis[replace_at] = replacement
            fit_axis.sort()
            fit_axis_path.write_bytes(fit_axis.astype("<i8").tobytes())
            audit = json.loads(original_audit.decode("utf-8"))
            fit_axis_sha = hashlib.sha256(fit_axis_path.read_bytes()).hexdigest()
            audit["artifacts_sha256"]["fit_source_row_index.i64"] = fit_axis_sha
            audit["stage_audit_mapping"]["fit_axis_artifact_sha256"] = fit_axis_sha
            audit_path.write_bytes(preparer._canonical_json_bytes(audit))
            with self.assertRaisesRegex(ValueError, "deterministic manifest sampling"):
                verify_xgb_stage_artifact(
                    output,
                    store,
                    manifest,
                    require_formal=False,
                    expected_manifest_sha256=manifest_sha,
                    allow_non_frozen_sources=True,
                )
            fit_axis_path.write_bytes(original_fit_axis)
            audit_path.write_bytes(original_audit)
            model = output / "model.json"
            model.write_bytes(model.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "model|artifact"):
                verify_xgb_stage_artifact(
                    output,
                    store,
                    manifest,
                    require_formal=False,
                    expected_manifest_sha256=manifest_sha,
                    allow_non_frozen_sources=True,
                )


class XGBCandidatePlanTests(unittest.TestCase):
    def test_candidate_summary_uses_one_canonical_float_reduction(self):
        values = [
            80581.92537746154, 69813.93980068329, 34025.052311548665,
            15547.950825698656, 95721.30726346505, 33659.455174668125,
            9274.585245268947, 9671.638586630024, 84749.43678725162,
            60372.60353296307, 80712.82752030974, 72973.17893965001,
            53622.80960924198, 97311.5764248213, 37853.438342300964,
            55204.06357528206, 82940.46659589482, 61851.97561790485,
            86170.69016937082, 57735.21494832405,
        ]
        durations = {f"r{index:02d}": value for index, value in enumerate(values)}
        reversed_durations = dict(reversed(tuple(durations.items())))
        grouped_hours = sum(
            sum(values[index::5]) / 3600.0 for index in range(5)
        )
        canonical_hours = sum(values) / 3600.0
        self.assertNotEqual(grouped_hours, canonical_hours)

        expected = preparer._candidate_summary(17, durations)
        self.assertEqual(expected, preparer._candidate_summary(17, reversed_durations))
        self.assertEqual(expected["hours"], canonical_hours)
        self.assertEqual(expected["candidates_per_hour"], 17 / canonical_hours)
        self.assertEqual(
            expected["estimated_record_shard_bytes_8ch_50hz_f32"],
            int(sum(values) * 50 * 8 * 4),
        )

    def test_candidate_metric_bytes_are_identical_across_python_hash_seeds(self):
        module_dir = str(Path(preparer.__file__).resolve().parent)
        script = (
            "import hashlib,json,sys,numpy as np;"
            f"sys.path.insert(0,{module_dir!r});"
            "import prepare_tusz_convnext1d_nested_store as p;"
            "items={(f'r{i}',1000.0+i*0.1) for i in range(300)};"
            "durations={key:value for key,value in items};"
            "events=[p.Interval(f'r{i}',1.0,2.0) for i in range(0,300,7)];"
            "metrics,_=p._metric_bundle("
            "np.array([0],dtype=np.int8),np.array([0.0],dtype=np.float32),"
            "np.array([0],dtype=np.uint8),np.array(['r0']),"
            "np.array([0.0]),durations,events,p.AlarmConfig(),"
            "window_seconds=1.0,early_detection_tolerance_seconds=30.0);"
            "print(hashlib.sha256(p._canonical_json_bytes(metrics)).hexdigest())"
        )
        hashes = []
        for seed in ("1", "937"):
            environment = dict(os.environ, PYTHONHASHSEED=seed)
            completed = subprocess.run(
                [sys.executable, "-c", script],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=environment,
            )
            self.assertEqual(completed.stderr, "")
            hashes.append(completed.stdout.strip())
        self.assertEqual(hashes[0], hashes[1])

    def test_candidate_child_selection_bytes_ignore_parent_hash_seed(self):
        module_dir = str(Path(preparer.__file__).resolve().parent)
        inner = (
            "import hashlib,sys,numpy as np;"
            f"sys.path.insert(0,{module_dir!r});"
            "import prepare_tusz_convnext1d_nested_store as p;"
            "records=np.repeat(np.arange(40,dtype=np.uint16),3);"
            "starts=np.tile(np.array([0.,1.,2.]),40);"
            "labels=np.tile(np.array([1,0,0],dtype=np.int8),40);"
            "scores=np.tile(np.array([.9,.1,.1],dtype=np.float32),40);"
            "durations={str(i):3.1+i*0.001 for i in range(40)};"
            "events=[p.Interval(str(i),.1,1.1) for i in range(40)];"
            "cfg=p.CandidatePlanConfig(seizure_thresholds=(.5,),vote_options=((1,1),),"
            "minimum_alarm_seconds=(0.,),merge_gap_seconds=(0.,),refractory_seconds=(0.,),"
            "minimum_event_sensitivity=0.,maximum_alarm_duty_cycle=1.);"
            "_,e=p.freeze_xgb_alarm_config_diagnostic(labels=labels,scores=scores,"
            "record_ids=records,starts_seconds=starts,record_durations=durations,"
            "true_events=events,config=cfg);"
            "print(hashlib.sha256(p._canonical_json_bytes(e)).hexdigest())"
        )
        parent = (
            "import subprocess,sys;"
            f"sys.path.insert(0,{module_dir!r});"
            "import prepare_tusz_convnext1d_nested_store as p;"
            f"r=subprocess.run([sys.executable,'-c',{inner!r}],env=p._candidate_child_environment(),"
            "check=True,capture_output=True,text=True,encoding='utf-8');"
            "print(r.stdout.strip())"
        )
        hashes = []
        for seed in ("1", "937"):
            completed = subprocess.run(
                [sys.executable, "-c", parent],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=dict(os.environ, PYTHONHASHSEED=seed),
            )
            self.assertEqual(completed.stderr, "")
            hashes.append(completed.stdout.strip())
        self.assertEqual(hashes[0], hashes[1])

    @staticmethod
    def _events(path: Path, *, split="train", rows=None):
        fields = (
            "split", "patient_token", "patient_id", "record_id",
            "event_ordinal", "start_seconds", "stop_seconds",
            "duration_seconds", "record_coverage", "event_class",
        )
        if rows is None:
            rows = [
                (split, "p0", "tusz::p0", "r0.edf", 1, 0.5, 1.5, 1.0, 0.25, "short"),
                (split, "p0", "tusz::p0", "r0.edf", 2, 1.5, 2.5, 1.0, 0.25, "regular"),
            ]
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)

    def test_candidate_rule_is_exact_threshold_without_future_or_topk(self):
        scores = np.asarray([0.2, 0.7, 0.5, 0.9], dtype=np.float32)
        bitmap = candidate_bitmap_from_threshold(scores, 0.5)
        np.testing.assert_array_equal(bitmap, np.asarray([0, 1, 1, 1], dtype=np.uint8))
        changed = scores.copy()
        changed[3] = 0.0
        np.testing.assert_array_equal(
            candidate_bitmap_from_threshold(changed, 0.5)[:3], bitmap[:3]
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            candidate_bitmap_from_threshold(np.asarray([np.nan]), 0.5)
        with self.assertRaisesRegex(ValueError, "threshold"):
            candidate_bitmap_from_threshold(scores, 1.1)

    def test_event_truth_is_train_only_exact_hash_and_overlap_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.csv"
            self._events(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            loaded = load_overlap_only_train_events(
                path,
                expected_sha256=digest,
                allowed_patients={"tusz::p0"},
                record_durations={"r0.edf": 4.0},
                allow_non_frozen_sources=True,
            )
            self.assertEqual(len(loaded), 1)
            self.assertEqual((loaded[0].start_seconds, loaded[0].end_seconds), (0.5, 2.5))
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_overlap_only_train_events(
                    path,
                    expected_sha256=digest,
                    allowed_patients={"tusz::p0"},
                    record_durations={"r0.edf": 4.0},
                    allow_non_frozen_sources=True,
                )

    def test_event_parser_uses_the_same_bytes_it_authenticated(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.csv"
            self._events(path)
            authenticated = path.read_bytes()
            digest = hashlib.sha256(authenticated).hexdigest()
            malicious_path = Path(temp) / "malicious.csv"
            self._events(
                malicious_path,
                rows=[
                    ("train", "p0", "tusz::p0", "r0.edf", 1,
                     2.5, 3.5, 1.0, .25, "short")
                ],
            )
            malicious = malicious_path.read_bytes()

            def authenticated_read(_self):
                path.write_bytes(malicious)
                return authenticated

            with mock.patch.object(Path, "read_bytes", autospec=True, side_effect=authenticated_read), mock.patch.object(
                preparer, "_file_state", return_value=(1, 2, 3, 4)
            ), mock.patch.object(preparer, "_sha256", return_value=digest):
                loaded = load_overlap_only_train_events(
                    path,
                    expected_sha256=digest,
                    allowed_patients={"tusz::p0"},
                    record_durations={"r0.edf": 4.0},
                    allow_non_frozen_sources=True,
                )
            self.assertEqual(loaded[0].start_seconds, .5)

    def test_event_truth_rejects_nontrain_unknown_and_invalid_intervals(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.csv"
            self._events(path, split="dev")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "train"):
                load_overlap_only_train_events(
                    path, expected_sha256=digest,
                    allowed_patients={"tusz::p0"}, record_durations={"r0.edf": 4.0},
                    allow_non_frozen_sources=True,
                )
            self._events(path, rows=[
                ("train", "p9", "tusz::p9", "unknown.edf", 1, 1.0, 2.0, 1.0, .25, "short")
            ])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "universe"):
                load_overlap_only_train_events(
                    path, expected_sha256=digest,
                    allowed_patients={"tusz::p0"}, record_durations={"r0.edf": 4.0},
                    allow_non_frozen_sources=True,
                )
            self._events(path, rows=[
                ("train", "p0", "tusz::p0", "r0.edf", 1, 3.0, 2.0, -1.0, .25, "short")
            ])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "interval"):
                load_overlap_only_train_events(
                    path, expected_sha256=digest,
                    allowed_patients={"tusz::p0"}, record_durations={"r0.edf": 4.0},
                    allow_non_frozen_sources=True,
                )
            self._events(path, rows=[
                ("train", "p1", "tusz::p1", "r0.edf", 1, 1.0, 2.0, 1.0, .25, "short")
            ])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "universe"):
                load_overlap_only_train_events(
                    path,
                    expected_sha256=digest,
                    allowed_patients={"tusz::p0", "tusz::p1"},
                    record_durations={"r0.edf": 4.0},
                    record_patient_ids={"r0.edf": "tusz::p0"},
                    allow_non_frozen_sources=True,
                )

    def test_inner_stage_axis_order_or_coverage_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audit = {
                "scope": "formal_frozen_train_stage_v1",
                "promotable": True,
                "partition": {"outer_fold": 1, "stage": "inner_oof", "inner_fold": 2},
            }
            (root / "training_audit.json").write_bytes(preparer._canonical_json_bytes(audit))
            np.asarray([0, 2], dtype="<i8").tofile(root / "score_source_row_index.i64")
            np.asarray([.2, .8], dtype="<f4").tofile(root / "scores.f32")
            entry = {
                "outer_fold": 1, "stage": "inner_oof", "inner_fold": 2,
                "artifacts_sha256": {
                    name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                    for name in ("training_audit.json", "score_source_row_index.i64", "scores.f32")
                },
            }
            with self.assertRaisesRegex(ValueError, "axis"):
                preparer._read_verified_stage_scores(
                    root, entry, np.asarray([0, 1], dtype=np.int64)
                )

    def test_direct_oof_memmaps_are_exact_and_close_on_selector_exception(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stage_tests = XGBStageTests()
            store, manifest_path, _manifest_sha = stage_tests._columnar_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            patients, records, record_code_by_id = preparer._load_candidate_record_universe(
                store
            )
            rows = 20
            labels = np.memmap(store / "labels.i8", dtype="|i1", mode="r", shape=(rows,))
            patient_codes = np.memmap(
                store / "patient_code.u16", dtype="<u2", mode="r", shape=(rows,)
            )
            record_codes = np.memmap(
                store / "record_code.u16", dtype="<u2", mode="r", shape=(rows,)
            )
            starts = np.memmap(
                store / "starts.f64", dtype="<f8", mode="r", shape=(rows,)
            )
            global_scores = np.memmap(root / "global.f32", dtype="<f4", mode="w+", shape=(rows,))
            global_candidates = np.memmap(root / "global.u8", dtype="|u1", mode="w+", shape=(rows,))
            global_thresholds = np.memmap(root / "threshold.f32", dtype="<f4", mode="w+", shape=(rows,))
            entries = {
                (0, "inner_oof", inner): {
                    "path": f"inner{inner}", "outer_fold": 0,
                    "stage": "inner_oof", "inner_fold": inner,
                }
                for inner in range(4)
            }
            entries[(0, "outer_final", None)] = {
                "path": "final", "outer_fold": 0,
                "stage": "outer_final", "inner_fold": None,
            }

            def stage_scores(_path, _entry, expected_axis):
                axis = np.asarray(expected_axis, dtype=np.int64)
                scores = ((axis % 10) / 10.0).astype(np.float32)
                return axis, scores, "token"

            try:
                with mock.patch.object(
                    preparer, "_read_verified_stage_scores", side_effect=stage_scores
                ), mock.patch.object(
                    preparer, "freeze_xgb_alarm_config_diagnostic",
                    side_effect=RuntimeError("selector failed"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "selector failed"):
                        preparer._candidate_outer_entry(
                            outer_fold=0, staging=root, store=store,
                            nested=root, manifest=manifest,
                            nested_entries=entries, patients=patients,
                            records=records, record_code_by_id=record_code_by_id,
                            durations_actual={
                                row["record_id"]: row["duration_seconds"]
                                for row in records
                            },
                            events_actual=[], labels=labels,
                            patient_codes=patient_codes, record_codes=record_codes,
                            starts=starts, global_scores=global_scores,
                            global_candidates=global_candidates,
                            global_thresholds=global_thresholds,
                            config=CandidatePlanConfig(), diagnostic_mode=True,
                        )
            finally:
                for mapping in (
                    labels, patient_codes, record_codes, starts, global_scores,
                    global_candidates, global_thresholds,
                ):
                    preparer._close_memmap(mapping)
            oof_axis = preparer._record_axis(
                preparer._record_rows_for_patients(
                    records, set(manifest["outer_folds"][0]["training_patients"])
                )
            )
            np.testing.assert_array_equal(
                np.fromfile(root / "outer0" / "oof_scores.f32", dtype="<f4"),
                ((oof_axis % 10) / 10.0).astype(np.float32),
            )
            score_path = root / "outer0" / "oof_scores.f32"
            moved = root / "outer0" / "oof_scores.closed.f32"
            score_path.rename(moved)
            moved.rename(score_path)

    def test_duration_hash_drift_and_short_record_alarm_clipping(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            durations = root / "durations.json"
            durations.write_text(json.dumps({"tusz::p0::r0": .5}), encoding="utf-8")
            digest = hashlib.sha256(durations.read_bytes()).hexdigest()
            records = [{"patient_id": "tusz::p0", "record_id": "r0", "duration_seconds": .5}]
            loaded = preparer._load_bound_train_durations(
                durations, records, expected_sha256=digest, allow_non_frozen_sources=True
            )
            self.assertEqual(loaded, {"r0": .5})
            durations.write_bytes(durations.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                preparer._load_bound_train_durations(
                    durations, records, expected_sha256=digest, allow_non_frozen_sources=True
                )
            metrics, alarms = preparer._metric_bundle(
                np.asarray([1], dtype=np.int8),
                np.asarray([.9], dtype=np.float32),
                np.asarray([1], dtype=np.uint8),
                np.asarray(["r0"]),
                np.asarray([0.0]),
                {"r0": .5},
                [preparer.Interval("r0", 0.1, .4)],
                preparer.AlarmConfig(
                    seizure_threshold=.5, vote_window=1, votes_required=1,
                    min_alarm_seconds=0.0, merge_gap_seconds=0.0,
                    refractory_seconds=0.0,
                ),
                window_seconds=1.0,
                early_detection_tolerance_seconds=0.0,
            )
            self.assertEqual(alarms[0].end_seconds, .5)
            self.assertEqual(metrics["event"]["events"], 1)

    def test_custom_two_second_window_is_used_for_alarm_reconstruction(self):
        metrics, alarms = preparer._metric_bundle(
            np.asarray([1, 0], dtype=np.int8),
            np.asarray([.9, .1], dtype=np.float32),
            np.asarray([1, 0], dtype=np.uint8),
            np.asarray(["r0", "r0"]),
            np.asarray([0.0, 2.0]),
            {"r0": 4.0},
            [preparer.Interval("r0", 0.0, 1.5)],
            preparer.AlarmConfig(
                seizure_threshold=.5, vote_window=1, votes_required=1,
                min_alarm_seconds=0.0, merge_gap_seconds=0.0,
                refractory_seconds=0.0,
            ),
            window_seconds=2.0,
            early_detection_tolerance_seconds=0.0,
        )
        self.assertEqual(alarms, [preparer.Interval("r0", 0.0, 2.0)])
        self.assertEqual(metrics["event"]["detected_events"], 1)

    def test_candidate_resource_limit_requires_strict_integer(self):
        with self.assertRaisesRegex(ValueError, "resource"):
            CandidatePlanConfig(max_sampled_peak_rss_delta_bytes=60.5)

    def test_diagnostic_tie_break_and_constraint_gap_are_deterministic(self):
        def metric(sensitivity, false_per_hour, duty):
            return SimpleNamespace(
                event_sensitivity=sensitivity,
                false_alarms_per_hour=false_per_hour,
                alarm_duty_cycle=duty,
                to_dict=lambda: {
                    "event_sensitivity": sensitivity,
                    "false_alarms_per_hour": false_per_hour,
                    "alarm_duty_cycle": duty,
                },
            )

        first = preparer.AlarmConfig(
            seizure_threshold=.1, vote_window=1, votes_required=1,
            min_alarm_seconds=1, merge_gap_seconds=0, refractory_seconds=0,
        )
        second = preparer.AlarmConfig(
            seizure_threshold=.2, vote_window=1, votes_required=1,
            min_alarm_seconds=1, merge_gap_seconds=0, refractory_seconds=0,
        )
        high_duty = preparer.AlarmConfig(
            seizure_threshold=.3, vote_window=1, votes_required=1,
            min_alarm_seconds=1, merge_gap_seconds=0, refractory_seconds=0,
        )
        selected, evidence = select_diagnostic_alarm_config_from_candidates(
            [(second, metric(.75, 1.0, .08)), (first, metric(.75, 1.0, .08)),
             (high_duty, metric(.82, .5, .12))],
            formal_selection=None,
            minimum_event_sensitivity=.8,
            maximum_alarm_duty_cycle=.1,
        )
        self.assertEqual(selected, first)
        self.assertFalse(evidence["formal_constraints_feasible"])
        self.assertAlmostEqual(evidence["best_duty_feasible_sensitivity"], .75)
        self.assertAlmostEqual(evidence["gap_to_target_sensitivity"], .05)
        self.assertEqual(
            evidence["minimum_duty_at_target_sensitivity"]["alarm_config"],
            preparer.asdict(high_duty),
        )

    def test_diagnostic_uses_shared_formal_choice_and_rejects_empty_duty_set(self):
        metric = SimpleNamespace(
            event_sensitivity=.9, false_alarms_per_hour=2.0,
            alarm_duty_cycle=.09,
            to_dict=lambda: {"event_sensitivity": .9},
        )
        formal = preparer.AlarmConfig(seizure_threshold=.2)
        other = preparer.AlarmConfig(seizure_threshold=.1)
        selected, evidence = select_diagnostic_alarm_config_from_candidates(
            [(other, metric), (formal, metric)],
            formal_selection=(formal, metric),
            minimum_event_sensitivity=.8,
            maximum_alarm_duty_cycle=.1,
        )
        self.assertEqual(selected, formal)
        self.assertEqual(evidence["selected_by"], "shared_formal_selector")
        with self.assertRaisesRegex(ValueError, "duty-feasible"):
            select_diagnostic_alarm_config_from_candidates(
                [(formal, SimpleNamespace(
                    event_sensitivity=.9, false_alarms_per_hour=1.0,
                    alarm_duty_cycle=.2, to_dict=lambda: {},
                ))],
                formal_selection=None,
                minimum_event_sensitivity=.8,
                maximum_alarm_duty_cycle=.1,
            )

    def test_diagnostic_and_formal_verifier_scopes_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate = root / "candidate"
            candidate.mkdir()
            manifest = candidate / preparer.CANDIDATE_PLAN_MANIFEST_NAME
            base = {
                "format_version": 1,
                "format_id": preparer.CANDIDATE_PLAN_FORMAT_ID,
                "candidate_child_pythonhashseed": (
                    preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                ),
                "config": preparer._candidate_config_payload(
                    preparer.FROZEN_CANDIDATE_PLAN_CONFIG_V1
                ),
            }
            diagnostic = {
                **base,
                "scope": "non_promotable_constraint_diagnostic_v1",
                "promotable": False,
            }
            manifest.write_bytes(preparer._canonical_json_bytes(diagnostic))
            dummy = root / "unused"
            with self.assertRaisesRegex(ValueError, "formal candidate plan scope"):
                preparer.verify_xgb_candidate_plan_artifact(
                    candidate, dummy, dummy, dummy, dummy, dummy,
                )
            formal = {
                **base,
                "scope": "formal_frozen_xgb_candidate_plan_v1",
                "promotable": True,
            }
            manifest.write_bytes(preparer._canonical_json_bytes(formal))
            with self.assertRaisesRegex(ValueError, "diagnostic candidate plan scope"):
                preparer.verify_xgb_candidate_plan_artifact(
                    candidate, dummy, dummy, dummy, dummy, dummy,
                    verification_mode="diagnostic",
                )

    def test_diagnostic_public_builder_locks_frozen_nonpromotable_mode(self):
        paths = [Path(f"p{index}") for index in range(6)]
        expected = {"passed": True, "promotable": False}
        with mock.patch.object(
            preparer, "build_xgb_candidate_plan", return_value=expected
        ) as core:
            result = build_xgb_candidate_plan_diagnostic(*paths)
        self.assertEqual(result, expected)
        core.assert_called_once_with(
            *paths,
            config=preparer.FROZEN_CANDIDATE_PLAN_CONFIG_V1,
            expected_nested_manifest_sha256=preparer.FROZEN_NESTED_STAGE_MANIFEST_SHA256,
            expected_durations_sha256=preparer.FROZEN_TRAIN_DURATIONS_SHA256,
            expected_events_sha256=preparer.FROZEN_TRAIN_EVENTS_SHA256,
            allow_non_frozen_sources=False,
            nested_verifier=None,
            diagnostic_mode=True,
            official_process_isolation=True,
        )

    def test_diagnostic_verifier_wrapper_cannot_grant_formal_promotion(self):
        paths = [Path(f"p{index}") for index in range(6)]
        expected = {
            "passed": True,
            "scope": "non_promotable_constraint_diagnostic_v1",
            "promotable": False,
        }
        with mock.patch.object(
            preparer, "verify_xgb_candidate_plan_artifact", return_value=expected
        ) as core:
            result = verify_xgb_candidate_plan_diagnostic_artifact(*paths)
        self.assertEqual(result, expected)
        kwargs = core.call_args.kwargs
        self.assertEqual(kwargs["verification_mode"], "diagnostic")
        self.assertTrue(kwargs["require_formal"])
        self.assertIsNone(kwargs["nested_verifier"])
        self.assertEqual(
            kwargs["expected_config"], preparer.FROZEN_CANDIDATE_PLAN_CONFIG_V1
        )

    def test_diagnostic_grid_uses_exact_shared_formal_choice_when_feasible(self):
        config = CandidatePlanConfig(
            seizure_thresholds=(.4, .8), vote_options=((1, 1), (3, 2)),
            minimum_alarm_seconds=(0.0, 1.0), merge_gap_seconds=(0.0, 1.0),
            refractory_seconds=(0.0, 2.0), minimum_event_sensitivity=.5,
            maximum_alarm_duty_cycle=1.0,
        )
        kwargs = {
            "labels": np.asarray([0, 1, 0, 0], dtype=np.int8),
            "scores": np.asarray([.7, .9, .1, .2], dtype=np.float32),
            "record_ids": np.asarray(["r0"] * 4),
            "starts_seconds": np.arange(4, dtype=np.float64),
            "record_durations": {"r0": 4.0},
            "true_events": [preparer.Interval("r0", 1.0, 2.0)],
            "config": config,
        }
        formal, formal_evidence = freeze_xgb_alarm_config(**kwargs)
        diagnostic, evidence = freeze_xgb_alarm_config_diagnostic(**kwargs)
        shared, shared_metrics = shared_select_seizure_only_alarm_config(
            kwargs["labels"], kwargs["scores"], kwargs["record_ids"],
            kwargs["starts_seconds"], config.window_seconds,
            kwargs["record_durations"],
            minimum_event_sensitivity=config.minimum_event_sensitivity,
            maximum_alarm_duty_cycle=config.maximum_alarm_duty_cycle,
            early_detection_tolerance_seconds=config.early_detection_tolerance_seconds,
            seizure_thresholds=config.seizure_thresholds,
            vote_options=config.vote_options,
            minimum_alarm_seconds=config.minimum_alarm_seconds,
            merge_gap_seconds=config.merge_gap_seconds,
            refractory_seconds=config.refractory_seconds,
            true_events=kwargs["true_events"],
        )
        self.assertEqual(formal, shared)
        self.assertEqual(
            formal_evidence["selection_event_metrics"], shared_metrics.to_dict()
        )
        self.assertEqual(diagnostic, formal)
        self.assertTrue(evidence["formal_constraints_feasible"])
        self.assertEqual(evidence["selected_by"], "shared_formal_selector")

    def test_compact_numeric_record_segments_scale_without_unicode_axis(self):
        for rows in (50_000, 100_000):
            record_size = 1_000
            record_codes = np.repeat(
                np.arange(rows // record_size, dtype=np.uint16), record_size
            )
            starts = np.tile(
                np.arange(record_size, dtype=np.float64), rows // record_size
            )
            segments = preparer._prepare_compact_alarm_segments(
                record_codes, starts, 1.0
            )
            self.assertEqual(sum(axis.size for _, axis in segments), rows)
            self.assertEqual(len(segments), rows // record_size)
            self.assertTrue(all(isinstance(token, str) for token, _ in segments))
            self.assertEqual(record_codes.dtype, np.uint16)
            labels = np.zeros(rows, dtype=np.int8)
            scores = np.zeros(rows, dtype=np.float32)
            labels[0] = 1
            scores[0] = .9
            durations = {
                str(code): float(record_size) for code in range(rows // record_size)
            }
            events = [preparer.Interval("0", 0.0, 1.0)]
            config = CandidatePlanConfig(
                seizure_thresholds=(.5,), vote_options=((1, 1),),
                minimum_alarm_seconds=(1.0,), merge_gap_seconds=(0.0,),
                refractory_seconds=(0.0,), minimum_event_sensitivity=1.0,
                maximum_alarm_duty_cycle=1.0,
            )
            compact_config, compact_evidence = freeze_xgb_alarm_config(
                labels=labels, scores=scores, record_ids=record_codes,
                starts_seconds=starts, record_durations=durations,
                true_events=events, config=config,
            )
            shared_config, shared_metrics = shared_select_seizure_only_alarm_config(
                labels, scores, record_codes.astype(str), starts, 1.0, durations,
                minimum_event_sensitivity=1.0,
                maximum_alarm_duty_cycle=1.0,
                early_detection_tolerance_seconds=30.0,
                seizure_thresholds=(.5,), vote_options=((1, 1),),
                minimum_alarm_seconds=(1.0,), merge_gap_seconds=(0.0,),
                refractory_seconds=(0.0,), true_events=events,
            )
            self.assertEqual(compact_config, shared_config)
            self.assertEqual(
                compact_evidence["selection_event_metrics"],
                shared_metrics.to_dict(),
            )

    def test_diagnostic_artifact_full_build_verify_and_selection_attack(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (store, manifest_path, nested, durations, events, source_hashes,
             _old_nested_sha, durations_sha, events_sha,
             _nested_verifier) = self._candidate_sources(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            records = [
                json.loads(line)
                for line in (store / "records.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
                if line
            ]
            labels = np.fromfile(store / "labels.i8", dtype="|i1")
            nested_manifest_path = nested / preparer.NESTED_STAGE_MANIFEST_NAME
            nested_payload = json.loads(
                nested_manifest_path.read_text(encoding="utf-8")
            )
            for entry in nested_payload["stages"]:
                partition = resolve_xgb_stage_partition(
                    manifest,
                    outer_fold=entry["outer_fold"],
                    stage=entry["stage"],
                    inner_fold=entry.get("inner_fold"),
                )
                axis = preparer._record_axis(
                    preparer._record_rows_for_patients(
                        records, set(partition["scored_patients"])
                    )
                )
                stage_dir = nested / entry["path"]
                np.asarray(axis, dtype="<i8").tofile(
                    stage_dir / "score_source_row_index.i64"
                )
                np.where(labels[axis] == 1, .3, .1).astype("<f4").tofile(
                    stage_dir / "scores.f32"
                )
                entry["artifacts_sha256"] = {
                    name: hashlib.sha256((stage_dir / name).read_bytes()).hexdigest()
                    for name in entry["artifacts_sha256"]
                }
            nested_manifest_path.write_bytes(
                preparer._canonical_json_bytes(nested_payload)
            )
            nested_sha = hashlib.sha256(nested_manifest_path.read_bytes()).hexdigest()

            def formal_nested_verifier(nested_dir, *_args, **kwargs):
                self.assertTrue(kwargs["require_formal"])
                return {
                    "passed": True,
                    "scope": "formal_frozen_nested_stages_v1",
                    "promotable": True,
                    "stages": 25,
                    "nested_stage_manifest_sha256": hashlib.sha256(
                        (Path(nested_dir) / preparer.NESTED_STAGE_MANIFEST_NAME).read_bytes()
                    ).hexdigest(),
                }

            class FixedRSS:
                def __enter__(self): return self
                def __exit__(self, *_args): return None
                def report(self):
                    return {
                        "rss_start_bytes": 100,
                        "rss_end_bytes": 110,
                        "sampled_peak_rss_bytes": 120,
                        "sampled_peak_rss_delta_bytes": 20,
                        "rss_measurement": "test",
                    }

            output = root / "diagnostic"
            patches = (
                mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20),
                mock.patch.object(preparer, "FROZEN_SOURCE_SHA256", source_hashes),
                mock.patch.object(
                    preparer, "FROZEN_NESTED_STAGE_MANIFEST_SHA256", nested_sha
                ),
                mock.patch.object(
                    preparer, "FROZEN_TRAIN_DURATIONS_SHA256", durations_sha
                ),
                mock.patch.object(
                    preparer, "FROZEN_TRAIN_EVENTS_SHA256", events_sha
                ),
                mock.patch.object(
                    preparer, "verify_xgb_nested_artifact",
                    side_effect=formal_nested_verifier,
                ),
                mock.patch.object(
                    preparer, "_run_candidate_outer_subprocess",
                    side_effect=lambda contract, token, *, outer_fold: (
                        preparer.run_candidate_outer_child(
                            contract, token, outer_fold=outer_fold
                        )
                    ),
                ),
                mock.patch.object(
                    preparer, "_run_candidate_verifier_subprocess",
                    side_effect=lambda contract, token, candidate, **kwargs: (
                        preparer.run_candidate_partition_verifier_child(
                            contract,
                            token,
                            candidate,
                            **kwargs,
                        )
                    ),
                ),
                mock.patch.object(preparer, "_PeakRSSMonitor", FixedRSS),
                mock.patch.dict(
                    os.environ,
                    {"PYTHONHASHSEED": preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED},
                ),
            )
            for patcher in patches:
                patcher.start()
            try:
                result = build_xgb_candidate_plan_diagnostic(
                    store, nested, manifest_path, durations, events, output
                )
                self.assertTrue(result["passed"])
                self.assertFalse(result["promotable"])
                self.assertEqual(
                    result["scope"], "non_promotable_constraint_diagnostic_v1"
                )
                verified = verify_xgb_candidate_plan_diagnostic_artifact(
                    output, store, nested, manifest_path, durations, events
                )
                self.assertTrue(verified["passed"])
                payload_path = output / preparer.CANDIDATE_PLAN_MANIFEST_NAME
                original_payload = payload_path.read_bytes()
                payload = json.loads(original_payload.decode("utf-8"))
                self.assertEqual(
                    payload["outer_execution_backend"],
                    "sequential_isolated_subprocess",
                )
                self.assertEqual(
                    payload["memory_accounting"]["children_concurrent"], 1
                )
                self.assertEqual(len(payload["outer_folds"]), 5)
                self.assertEqual(
                    payload["candidate_child_pythonhashseed"],
                    preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED,
                )
                self.assertEqual(
                    payload["config"]["candidate_child_pythonhashseed"],
                    preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED,
                )
                self.assertEqual(
                    payload["source_snapshot"]["candidate_child_pythonhashseed"],
                    preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED,
                )
                self.assertTrue(all(
                    entry["candidate_child_pythonhashseed"]
                    == preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                    for entry in payload["outer_folds"]
                ))
                self.assertTrue(all(
                    item["candidate_child_pythonhashseed"]
                    == preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                    for item in payload["verification_evidence"]["outer"]
                ))
                self.assertEqual(
                    payload["verification_evidence"]["pooled"][
                        "candidate_child_pythonhashseed"
                    ],
                    preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED,
                )
                self.assertTrue(all(
                    entry["resource"]["allocator_baseline_before_outer_bytes"]
                    == entry["resource"]["rss_start_bytes"]
                    and entry["resource"]["allocator_baseline_after_gc_bytes"]
                    == entry["resource"]["rss_end_bytes"]
                    for entry in payload["outer_folds"]
                ))
                self.assertEqual(
                    payload["verification_evidence"]["pooled"]["resource"][
                        "rss_measurement"
                    ],
                    "psutil_sampled_process_rss_10ms_candidate_pooled_verification_isolated_child",
                )
                self.assertTrue(all(
                    entry["selection_evidence"]["selected_by"]
                    == "best_duty_feasible_diagnostic"
                    for entry in payload["outer_folds"]
                ))
                self.assertTrue(all(
                    entry["selection_evidence"]["gap_to_target_sensitivity"] >= 0.0
                    for entry in payload["outer_folds"]
                ))
                current_manifest_sha = hashlib.sha256(original_payload).hexdigest()
                pooled_outer_evidence = [
                    {
                        "passed": True,
                        "scope": payload["scope"],
                        "promotable": payload["promotable"],
                        "outer_fold": fold,
                        "candidate_child_pythonhashseed": (
                            preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                        ),
                        "candidate_plan_manifest_sha256": current_manifest_sha,
                        "outer_artifacts_sha256": payload["outer_folds"][fold][
                            "artifacts_sha256"
                        ],
                    }
                    for fold in range(5)
                ]
                pooled_verified = preparer.verify_xgb_candidate_plan_artifact(
                    output, store, nested, manifest_path, durations, events,
                    require_formal=True,
                    expected_nested_manifest_sha256=nested_sha,
                    expected_durations_sha256=durations_sha,
                    expected_events_sha256=events_sha,
                    require_verification_resource=True,
                    expected_config=preparer.FROZEN_CANDIDATE_PLAN_CONFIG_V1,
                    verification_mode="diagnostic",
                    verification_partition="pooled",
                    verified_outer_evidence=pooled_outer_evidence,
                )
                self.assertTrue(pooled_verified["passed"])
                attacked_evidence = json.loads(json.dumps(pooled_outer_evidence))
                attacked_evidence[2]["outer_artifacts_sha256"]["scores.f32"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "outer evidence"):
                    preparer.verify_xgb_candidate_plan_artifact(
                        output, store, nested, manifest_path, durations, events,
                        require_formal=True,
                        expected_nested_manifest_sha256=nested_sha,
                        expected_durations_sha256=durations_sha,
                        expected_events_sha256=events_sha,
                        require_verification_resource=True,
                        expected_config=preparer.FROZEN_CANDIDATE_PLAN_CONFIG_V1,
                        verification_mode="diagnostic",
                        verification_partition="pooled",
                        verified_outer_evidence=attacked_evidence,
                    )
                with self.assertRaisesRegex(ValueError, "formal candidate plan scope"):
                    preparer.verify_xgb_candidate_plan_artifact(
                        output, store, nested, manifest_path, durations, events
                    )
                payload["outer_folds"][0]["selection_evidence"][
                    "gap_to_target_sensitivity"
                ] += .01
                payload_path.write_bytes(preparer._canonical_json_bytes(payload))
                with self.assertRaisesRegex(ValueError, "AlarmConfig"):
                    verify_xgb_candidate_plan_diagnostic_artifact(
                        output, store, nested, manifest_path, durations, events
                    )
                payload_path.write_bytes(original_payload)
                self.assertFalse(any(root.glob("diagnostic.partial-*")))
                self.assertFalse(any(root.glob("diagnostic.FAILED-*")))

                wrong_seed_output = root / "diagnostic_wrong_child_seed"

                def fail_outer_before_contract(_contract, _token, *, outer_fold):
                    error = RuntimeError(
                        "candidate child PYTHONHASHSEED must equal frozen protocol "
                        "value 42; observed '1'"
                    )
                    error.candidate_outer_attempt = {
                        "outer_fold": outer_fold,
                        "expected_candidate_child_pythonhashseed": "42",
                        "observed_candidate_child_pythonhashseed": None,
                        "resource_status": "unavailable_due_nonzero_exit",
                        "resource": None,
                    }
                    raise error

                with mock.patch.object(
                    preparer,
                    "_run_candidate_outer_subprocess",
                    side_effect=fail_outer_before_contract,
                ):
                    with self.assertRaisesRegex(RuntimeError, "observed '1'"):
                        build_xgb_candidate_plan_diagnostic(
                            store, nested, manifest_path, durations, events,
                            wrong_seed_output,
                        )
                self.assertFalse(wrong_seed_output.exists())
                wrong_seed_failed = list(root.glob(
                    "diagnostic_wrong_child_seed.FAILED-*"
                ))
                self.assertEqual(len(wrong_seed_failed), 1)
                wrong_seed_failure = json.loads(
                    (wrong_seed_failed[0] / "FAILED.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(
                    wrong_seed_failure["expected_candidate_child_pythonhashseed"],
                    "42",
                )
                self.assertIsNone(
                    wrong_seed_failure["observed_candidate_child_pythonhashseed"]
                )
                self.assertEqual(len(wrong_seed_failure["outer_resources"]), 1)
                failed_attempt = wrong_seed_failure["outer_resources"][0]
                self.assertEqual(failed_attempt["status"], "failed")
                self.assertEqual(
                    failed_attempt["expected_candidate_child_pythonhashseed"], "42"
                )
                self.assertIsNone(
                    failed_attempt["observed_candidate_child_pythonhashseed"]
                )
                self.assertEqual(
                    failed_attempt["resource_status"],
                    "unavailable_due_nonzero_exit",
                )

                partial_output = root / "diagnostic_partial_verifier_failure"
                real_verifier_child = preparer.run_candidate_partition_verifier_child

                def fail_initial_outer3(contract, token, candidate, **kwargs):
                    if (
                        kwargs["verifier_kind"] == "outer"
                        and kwargs["outer_fold"] == 3
                        and not kwargs["require_verification_resource"]
                    ):
                        raise RuntimeError("injected initial outer3 timeout")
                    return real_verifier_child(contract, token, candidate, **kwargs)

                with mock.patch.object(
                    preparer,
                    "_run_candidate_verifier_subprocess",
                    side_effect=fail_initial_outer3,
                ):
                    with self.assertRaisesRegex(RuntimeError, "outer3 timeout"):
                        build_xgb_candidate_plan_diagnostic(
                            store, nested, manifest_path, durations, events,
                            partial_output,
                        )
                self.assertFalse(partial_output.exists())
                partial_failed = list(root.glob(
                    "diagnostic_partial_verifier_failure.FAILED-*"
                ))
                self.assertEqual(len(partial_failed), 1)
                partial_failure = json.loads(
                    (partial_failed[0] / "FAILED.json").read_text(encoding="utf-8")
                )
                attempts = partial_failure["verifier_resources"]
                self.assertEqual(
                    [
                        (item["phase"], item["verifier_kind"], item["outer_fold"])
                        for item in attempts
                    ],
                    [("initial", "outer", fold) for fold in range(4)],
                )
                self.assertEqual(
                    [item["status"] for item in attempts],
                    ["completed", "completed", "completed", "failed"],
                )
                self.assertEqual(attempts[3]["resource_status"], "unavailable")

                rename_output = root / "diagnostic_publish_rename_failure"
                real_replace = preparer.os.replace

                def fail_only_publish(source, target):
                    if Path(target) == rename_output:
                        raise PermissionError("injected publish rename failure")
                    return real_replace(source, target)

                with mock.patch.object(
                    preparer.os, "replace", side_effect=fail_only_publish
                ):
                    with self.assertRaisesRegex(PermissionError, "rename failure"):
                        build_xgb_candidate_plan_diagnostic(
                            store, nested, manifest_path, durations, events,
                            rename_output,
                        )
                self.assertFalse(rename_output.exists())
                rename_failed = list(root.glob(
                    "diagnostic_publish_rename_failure.FAILED-*"
                ))
                self.assertEqual(len(rename_failed), 1)
                rename_failure = json.loads(
                    (rename_failed[0] / "FAILED.json").read_text(encoding="utf-8")
                )
                self.assertEqual(
                    rename_failure["retained_contract_sha256"],
                    rename_failure["contract_token"],
                )
                self.assertTrue(
                    (rename_failed[0] / preparer.CANDIDATE_CHILD_CONTRACT_NAME).is_file()
                )

                cleanup_output = root / "diagnostic_contract_cleanup_failure"
                real_unlink = Path.unlink

                def fail_only_contract_cleanup(path, *args, **kwargs):
                    if path.name.endswith(preparer.CANDIDATE_CHILD_CONTRACT_NAME):
                        raise PermissionError("injected contract cleanup failure")
                    return real_unlink(path, *args, **kwargs)

                with mock.patch.object(Path, "unlink", new=fail_only_contract_cleanup):
                    cleanup_result = build_xgb_candidate_plan_diagnostic(
                        store, nested, manifest_path, durations, events,
                        cleanup_output,
                    )
                self.assertTrue(cleanup_output.is_dir())
                self.assertFalse(cleanup_result["contract_cleanup_passed"])
                self.assertFalse(any(root.glob(
                    "diagnostic_contract_cleanup_failure.FAILED-*"
                )))
                remaining_contracts = [
                    path for path in root.iterdir()
                    if path.name.startswith("diagnostic_contract_cleanup_failure.partial-")
                    and path.name.endswith(preparer.CANDIDATE_CHILD_CONTRACT_NAME)
                ]
                self.assertEqual(len(remaining_contracts), 1)
                real_unlink(remaining_contracts[0])

                no_post_hash_output = root / "diagnostic_no_post_commit_hash"
                real_sha256 = preparer._sha256
                real_resolve = Path.resolve
                committed = {"value": False}

                def reject_post_commit_hash(path):
                    if Path(path).parent == no_post_hash_output:
                        raise PermissionError("post-commit hash must not be attempted")
                    return real_sha256(path)

                def track_commit(source, target):
                    result = real_replace(source, target)
                    if Path(target) == no_post_hash_output:
                        committed["value"] = True
                    return result

                def reject_post_commit_resolve(path, *args, **kwargs):
                    if committed["value"] and path == no_post_hash_output:
                        raise PermissionError("post-commit resolve must not be attempted")
                    return real_resolve(path, *args, **kwargs)

                with mock.patch.object(
                    preparer, "_sha256", side_effect=reject_post_commit_hash
                ), mock.patch.object(
                    preparer.os, "replace", side_effect=track_commit
                ), mock.patch.object(
                    Path, "resolve", new=reject_post_commit_resolve
                ):
                    no_post_hash_result = build_xgb_candidate_plan_diagnostic(
                        store, nested, manifest_path, durations, events,
                        no_post_hash_output,
                    )
                self.assertTrue(no_post_hash_output.is_dir())
                self.assertTrue(no_post_hash_result["passed"])
            finally:
                for patcher in reversed(patches):
                    patcher.stop()

    def test_official_event_hash_is_frozen(self):
        self.assertEqual(
            FROZEN_TRAIN_EVENTS_SHA256,
            "658c74269e23ba72be3459c7bec8d3befc1d7d4550c60b0bc45f2be1ecd67795",
        )

    def test_alarm_config_is_frozen_from_inner_oof_only(self):
        config = CandidatePlanConfig(
            seizure_thresholds=(0.4, 0.8),
            vote_options=((1, 1),),
            minimum_alarm_seconds=(0.0,),
            merge_gap_seconds=(0.0,),
            refractory_seconds=(0.0,),
            minimum_event_sensitivity=0.5,
            maximum_alarm_duty_cycle=1.0,
        )
        selected, evidence = freeze_xgb_alarm_config(
            labels=np.asarray([0, 1, 0, 0], dtype=np.int8),
            scores=np.asarray([0.7, 0.9, 0.1, 0.2], dtype=np.float32),
            record_ids=np.asarray(["r0"] * 4),
            starts_seconds=np.arange(4, dtype=np.float64),
            record_durations={"r0": 4.0},
            true_events=[preparer.Interval("r0", 1.0, 2.0)],
            config=config,
        )
        self.assertEqual(selected.seizure_threshold, 0.8)
        self.assertEqual(evidence["selection_source"], "four_inner_oof_only")
        self.assertEqual(evidence["event_truth_merge"], "overlap_only_gap_seconds_0")
        self.assertEqual(evidence["rows"], 4)

    def test_duration_strata_ignore_other_events_and_keep_all_records(self):
        events = [
            preparer.Interval("r0", 0.0, 5.0),
            preparer.Interval("r1", 0.0, 20.0),
            preparer.Interval("r2", 0.0, 45.0),
            preparer.Interval("r3", 0.0, 70.0),
        ]
        metrics = duration_stratified_event_metrics(
            events,
            [preparer.Interval("r0", 1.0, 2.0)],
            {"r0": 100.0, "r1": 100.0, "r2": 100.0, "r3": 100.0, "r4": 100.0},
            early_detection_tolerance_seconds=30.0,
        )
        self.assertEqual(set(metrics), {"le_10", "10_30", "30_60", "gt_60"})
        self.assertEqual(metrics["le_10"]["events"], 1)
        self.assertEqual(metrics["le_10"]["detected_events"], 1)
        self.assertEqual(metrics["10_30"]["events"], 1)
        self.assertEqual(metrics["10_30"]["ignored_alarms"], 1)

    @staticmethod
    def _candidate_sources(root: Path):
        stage_tests = XGBStageTests()
        store, manifest, manifest_sha, source_hashes = stage_tests._formal_nested_fixture(root)
        calls = []
        executor, stage_verifier = stage_tests._fake_nested_stage_tools(calls)
        nested = root / "nested"
        with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
            preparer, "FROZEN_SOURCE_SHA256", source_hashes
        ):
            run_xgb_nested_build(
                store,
                manifest,
                nested,
                stage_executor=executor,
                stage_verifier=stage_verifier,
            )
        records = [
            json.loads(line)
            for line in (store / "records.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        durations = root / "durations.json"
        durations.write_text(
            json.dumps(
                {
                    f"{row['patient_id']}::{row['record_id']}": row["duration_seconds"]
                    for row in records
                }
            ),
            encoding="utf-8",
        )
        events = root / "events.csv"
        fields = (
            "split", "patient_token", "patient_id", "record_id",
            "event_ordinal", "start_seconds", "stop_seconds",
            "duration_seconds", "record_coverage", "event_class",
        )
        with events.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for row in records:
                patient = row["patient_id"]
                writer.writerow(
                    ("train", patient.split("::", 1)[1], patient, row["record_id"],
                     1, 1.0, 2.0, 1.0, .25, "short")
                )

        def nested_verifier(nested_dir, *_args, **_kwargs):
            result = verify_xgb_nested_artifact(
                nested_dir,
                store,
                manifest,
                require_formal=False,
                stage_verifier=stage_verifier,
            )
            return result

        return (
            store, manifest, nested, durations, events, source_hashes,
            hashlib.sha256((nested / "nested_stage_manifest_v1.json").read_bytes()).hexdigest(),
            hashlib.sha256(durations.read_bytes()).hexdigest(),
            hashlib.sha256(events.read_bytes()).hexdigest(),
            nested_verifier,
        )

    @staticmethod
    def _fake_outer_entry(**kwargs):
        fold = kwargs["outer_fold"]
        root = kwargs["staging"] / f"outer{fold}"
        root.mkdir()
        manifest = kwargs["manifest"]
        records = kwargs["records"]
        held = set(manifest["outer_folds"][fold]["held_out_patients"])
        train = set(manifest["outer_folds"][fold]["training_patients"])
        held_axis = preparer._record_axis(preparer._record_rows_for_patients(records, held))
        oof_axis = preparer._record_axis(preparer._record_rows_for_patients(records, train))
        oof_inner = np.full(oof_axis.size, -1, dtype=np.int8)
        for inner_fold in range(4):
            partition = resolve_xgb_stage_partition(
                manifest, outer_fold=fold, stage="inner_oof", inner_fold=inner_fold
            )
            inner_axis = preparer._record_axis(
                preparer._record_rows_for_patients(
                    records, set(partition["scored_patients"])
                )
            )
            positions = np.searchsorted(oof_axis, inner_axis)
            oof_inner[positions] = inner_fold
        scores = np.full(held_axis.size, .5, dtype=np.float32)
        labels = np.asarray(kwargs["labels"][held_axis], dtype=np.int8)
        bitmap = np.ones(held_axis.size, dtype=np.uint8)
        values = {
            "timeline_source_row_index.i64": (held_axis, "<i8"),
            "scores.f32": (scores, "<f4"),
            "labels.i8": (labels, "|i1"),
            "candidate_bitmap.u8": (bitmap, "|u1"),
            "stage_provenance.u8": (np.full(held_axis.size, 4), "|u1"),
            "candidate_source_row_index.i64": (held_axis, "<i8"),
            "oof_source_row_index.i64": (oof_axis, "<i8"),
            "oof_scores.f32": (np.full(oof_axis.size, .5), "<f4"),
            "oof_inner_fold.i8": (oof_inner, "|i1"),
        }
        for name, (array, dtype) in values.items():
            np.asarray(array, dtype=dtype).tofile(root / name)
        (root / "alarms.json").write_bytes(preparer._canonical_json_bytes([]))
        (root / "outer_metrics.json").write_bytes(
            preparer._canonical_json_bytes({"per_patient": []})
        )
        artifacts = {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in preparer._CANDIDATE_OUTER_ARTIFACTS
        }
        kwargs["global_scores"][held_axis] = scores
        kwargs["global_candidates"][held_axis] = bitmap
        kwargs["global_thresholds"][held_axis] = .5
        hours = sum(
            float(row["duration_seconds"])
            for row in records if row["patient_id"] in held
        ) / 3600.0
        return {
            "outer_fold": fold,
            "path": f"outer{fold}",
            "alarm_config": preparer.asdict(preparer.AlarmConfig(seizure_threshold=.5)),
            "selection_evidence": {},
            "inner_audit_tokens": {str(value): "token" for value in range(4)},
            "outer_final_audit_token": "token",
            "timeline_rows": int(held_axis.size),
            "oof_rows": int(oof_axis.size),
            "patients": len(held),
            "records": len([row for row in records if row["patient_id"] in held]),
            "hours": hours,
            "candidates": int(held_axis.size),
            "candidates_per_hour": held_axis.size / hours,
            "candidate_positive_labels": int(labels.sum()),
            "candidate_negative_labels": int((labels == 0).sum()),
            "timeline_axis_sha256": artifacts["timeline_source_row_index.i64"],
            "candidate_axis_sha256": artifacts["candidate_source_row_index.i64"],
            "artifacts_sha256": artifacts,
        }, []

    def test_candidate_builder_is_atomic_nonpromotable_and_covers_five_held_folds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (store, manifest, nested, durations, events, source_hashes,
             nested_sha, durations_sha, events_sha, nested_verifier) = self._candidate_sources(root)
            output = root / "candidate"

            def fake_plan_verifier(candidate_dir, *_args, **_kwargs):
                manifest_path = Path(candidate_dir) / preparer.CANDIDATE_PLAN_MANIFEST_NAME
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                return {
                    "passed": True,
                    "scope": payload["scope"],
                    "promotable": payload["promotable"],
                    "outer_folds": 5,
                    "candidate_plan_manifest_sha256": hashlib.sha256(
                        manifest_path.read_bytes()
                    ).hexdigest(),
                }

            class FixedRSS:
                def __enter__(self): return self
                def __exit__(self, *_args): return None
                def report(self):
                    return {
                        "rss_start_bytes": 100,
                        "rss_end_bytes": 110,
                        "sampled_peak_rss_bytes": 120,
                        "sampled_peak_rss_delta_bytes": 20,
                        "rss_measurement": "test",
                    }

            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ), mock.patch.object(
                preparer, "_candidate_outer_entry", side_effect=self._fake_outer_entry
            ), mock.patch.object(
                preparer,
                "verify_xgb_candidate_plan_artifact",
                side_effect=fake_plan_verifier,
            ), mock.patch.object(
                preparer, "_PeakRSSMonitor", FixedRSS
            ):
                result = build_xgb_candidate_plan(
                    store, nested, manifest, durations, events, output,
                    expected_nested_manifest_sha256=nested_sha,
                    expected_durations_sha256=durations_sha,
                    expected_events_sha256=events_sha,
                    allow_non_frozen_sources=True,
                    nested_verifier=nested_verifier,
                )
            self.assertTrue(result["passed"])
            self.assertFalse(result["promotable"])
            payload = json.loads(
                (output / preparer.CANDIDATE_PLAN_MANIFEST_NAME).read_text(encoding="utf-8")
            )
            self.assertEqual([row["outer_fold"] for row in payload["outer_folds"]], list(range(5)))
            self.assertTrue(all(
                row["resource"]["rss_measurement"]
                == "psutil_sampled_process_rss_10ms_candidate_outer"
                for row in payload["outer_folds"]
            ))
            self.assertTrue(all(
                row["resource"]["allocator_baseline_after_gc_bytes"] >= 0
                for row in payload["outer_folds"]
            ))
            axes = [
                np.fromfile(output / f"outer{fold}" / "timeline_source_row_index.i64", dtype="<i8")
                for fold in range(5)
            ]
            np.testing.assert_array_equal(np.sort(np.concatenate(axes)), np.arange(20))
            self.assertFalse(any(root.glob("candidate.partial-*")))

            def fake_stage_scores(_stage_dir, _entry, expected_axis):
                return (
                    np.asarray(expected_axis, dtype=np.int64),
                    np.full(len(expected_axis), .5, dtype=np.float32),
                    "token",
                )

            def fake_freeze(**_kwargs):
                return preparer.AlarmConfig(seizure_threshold=.5), {}

            def fake_outer_metrics(**_kwargs):
                return {"per_patient": []}, []

            verifier_patches = (
                mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20),
                mock.patch.object(preparer, "FROZEN_SOURCE_SHA256", source_hashes),
                mock.patch.object(
                    preparer, "_read_verified_stage_scores", side_effect=fake_stage_scores
                ),
                mock.patch.object(
                    preparer, "freeze_xgb_alarm_config", side_effect=fake_freeze
                ),
                mock.patch.object(
                    preparer,
                    "_outer_metric_bundle_with_patients",
                    side_effect=fake_outer_metrics,
                ),
            )
            for patcher in verifier_patches:
                patcher.start()
            try:
                verified = preparer.verify_xgb_candidate_plan_artifact(
                    output, store, nested, manifest, durations, events,
                    require_formal=False,
                    expected_nested_manifest_sha256=nested_sha,
                    expected_durations_sha256=durations_sha,
                    expected_events_sha256=events_sha,
                    nested_verifier=nested_verifier,
                )
                self.assertTrue(verified["passed"])
                plan_manifest = output / preparer.CANDIDATE_PLAN_MANIFEST_NAME
                plan = json.loads(plan_manifest.read_text(encoding="utf-8"))
                original_scope = plan["scope"]
                plan["scope"] = "misleading_scope"
                plan_manifest.write_bytes(preparer._canonical_json_bytes(plan))
                with self.assertRaisesRegex(ValueError, "scope"):
                    preparer.verify_xgb_candidate_plan_artifact(
                        output, store, nested, manifest, durations, events,
                        require_formal=False,
                        expected_nested_manifest_sha256=nested_sha,
                        expected_durations_sha256=durations_sha,
                        expected_events_sha256=events_sha,
                        nested_verifier=nested_verifier,
                    )
                plan["scope"] = original_scope
                plan["outer_folds"][0]["path"] = "outer1"
                plan_manifest.write_bytes(preparer._canonical_json_bytes(plan))
                with self.assertRaisesRegex(ValueError, "path"):
                    preparer.verify_xgb_candidate_plan_artifact(
                        output, store, nested, manifest, durations, events,
                        require_formal=False,
                        expected_nested_manifest_sha256=nested_sha,
                        expected_durations_sha256=durations_sha,
                        expected_events_sha256=events_sha,
                        nested_verifier=nested_verifier,
                    )
                plan["outer_folds"][0]["path"] = "outer0"
                metric_path = output / "outer0" / "outer_metrics.json"
                original_metric = metric_path.read_bytes()
                metric_path.write_bytes(
                    preparer._canonical_json_bytes({"per_patient": [], "tampered": True})
                )
                metric_sha = hashlib.sha256(metric_path.read_bytes()).hexdigest()
                plan["outer_folds"][0]["artifacts_sha256"]["outer_metrics.json"] = metric_sha
                plan["artifacts_sha256"]["outer0/outer_metrics.json"] = metric_sha
                plan_manifest.write_bytes(preparer._canonical_json_bytes(plan))
                with self.assertRaisesRegex(ValueError, "metrics"):
                    preparer.verify_xgb_candidate_plan_artifact(
                        output, store, nested, manifest, durations, events,
                        require_formal=False,
                        expected_nested_manifest_sha256=nested_sha,
                        expected_durations_sha256=durations_sha,
                        expected_events_sha256=events_sha,
                        nested_verifier=nested_verifier,
                    )
                metric_path.write_bytes(original_metric)
                metric_sha = hashlib.sha256(original_metric).hexdigest()
                plan["outer_folds"][0]["artifacts_sha256"]["outer_metrics.json"] = metric_sha
                plan["artifacts_sha256"]["outer0/outer_metrics.json"] = metric_sha
                np.full(20, .2, dtype="<f4").tofile(output / "held_scores.f32")
                np.full(20, .1, dtype="<f4").tofile(output / "held_thresholds.f32")
                np.ones(20, dtype="|u1").tofile(output / "held_candidate_bitmap.u8")
                for name in (
                    "held_scores.f32", "held_thresholds.f32", "held_candidate_bitmap.u8"
                ):
                    plan["artifacts_sha256"][name] = hashlib.sha256(
                        (output / name).read_bytes()
                    ).hexdigest()
                plan_manifest.write_bytes(preparer._canonical_json_bytes(plan))
                with self.assertRaisesRegex(ValueError, "pooled timeline"):
                    preparer.verify_xgb_candidate_plan_artifact(
                        output, store, nested, manifest, durations, events,
                        require_formal=False,
                        expected_nested_manifest_sha256=nested_sha,
                        expected_durations_sha256=durations_sha,
                        expected_events_sha256=events_sha,
                        nested_verifier=nested_verifier,
                    )
            finally:
                for patcher in reversed(verifier_patches):
                    patcher.stop()
            with self.assertRaisesRegex(ValueError, "already exists"):
                build_xgb_candidate_plan(
                    store, nested, manifest, durations, events, output,
                    expected_nested_manifest_sha256=nested_sha,
                    expected_durations_sha256=durations_sha,
                    expected_events_sha256=events_sha,
                    allow_non_frozen_sources=True,
                    nested_verifier=nested_verifier,
                )

    def test_candidate_resource_failure_retains_failed_and_does_not_publish(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (store, manifest, nested, durations, events, source_hashes,
             nested_sha, durations_sha, events_sha, nested_verifier) = self._candidate_sources(root)

            class HighRSS:
                def __enter__(self): return self
                def __exit__(self, *_args): return None
                def report(self):
                    return {
                        "rss_start_bytes": 100,
                        "rss_end_bytes": 100,
                        "sampled_peak_rss_bytes": 600 * 1024 * 1024,
                        "sampled_peak_rss_delta_bytes": 600 * 1024 * 1024 - 100,
                        "rss_measurement": "ignored",
                    }

            output = root / "resource_fail"
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ), mock.patch.object(
                preparer, "_candidate_outer_entry", side_effect=self._fake_outer_entry
            ), mock.patch.object(preparer, "_PeakRSSMonitor", HighRSS):
                with self.assertRaisesRegex(ValueError, "resource"):
                    build_xgb_candidate_plan(
                        store, nested, manifest, durations, events, output,
                        expected_nested_manifest_sha256=nested_sha,
                        expected_durations_sha256=durations_sha,
                        expected_events_sha256=events_sha,
                        allow_non_frozen_sources=True,
                        nested_verifier=nested_verifier,
                    )
            self.assertFalse(output.exists())
            failed = list(root.glob("resource_fail.FAILED-*"))
            self.assertEqual(len(failed), 1)
            evidence = json.loads((failed[0] / "FAILED.json").read_text(encoding="utf-8"))
            self.assertFalse(evidence["passed"])
            self.assertFalse(evidence["resource"]["passed"])
            self.assertEqual(len(evidence["outer_resources"]), 1)
            self.assertFalse(evidence["outer_resources"][0]["resource"]["passed"])
            self.assertEqual(
                evidence["outer_resources"][0]["resource"][
                    "allocator_baseline_before_outer_bytes"
                ],
                evidence["outer_resources"][0]["resource"]["rss_start_bytes"],
            )

    def test_candidate_top_resource_includes_outer_absolute_peak(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (store, manifest, nested, durations, events, source_hashes,
             nested_sha, durations_sha, events_sha,
             nested_verifier) = self._candidate_sources(root)
            peaks = iter([120, 150, 200, 250, 300, 400, 390, 350])

            class SequenceRSS:
                def __init__(self): self.peak = next(peaks)
                def __enter__(self): return self
                def __exit__(self, *_args): return None
                def report(self):
                    return {
                        "rss_start_bytes": 100, "rss_end_bytes": 110,
                        "sampled_peak_rss_bytes": self.peak,
                        "sampled_peak_rss_delta_bytes": self.peak - 100,
                        "rss_measurement": "test",
                    }

            def fake_verifier(candidate_dir, *_args, **_kwargs):
                path = Path(candidate_dir) / preparer.CANDIDATE_PLAN_MANIFEST_NAME
                payload = json.loads(path.read_text(encoding="utf-8"))
                return {
                    "passed": True, "scope": payload["scope"],
                    "promotable": payload["promotable"], "outer_folds": 5,
                    "candidate_plan_manifest_sha256": hashlib.sha256(
                        path.read_bytes()
                    ).hexdigest(),
                }

            output = root / "outer_peak"
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ), mock.patch.object(
                preparer, "_candidate_outer_entry", side_effect=self._fake_outer_entry
            ), mock.patch.object(
                preparer, "verify_xgb_candidate_plan_artifact", side_effect=fake_verifier
            ), mock.patch.object(preparer, "_PeakRSSMonitor", SequenceRSS):
                build_xgb_candidate_plan(
                    store, nested, manifest, durations, events, output,
                    expected_nested_manifest_sha256=nested_sha,
                    expected_durations_sha256=durations_sha,
                    expected_events_sha256=events_sha,
                    allow_non_frozen_sources=True,
                    nested_verifier=nested_verifier,
                )
            payload = json.loads(
                (output / preparer.CANDIDATE_PLAN_MANIFEST_NAME).read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(payload["resource"]["sampled_peak_rss_bytes"], 400)
            self.assertEqual(payload["resource"]["sampled_peak_rss_delta_bytes"], 300)

    def test_candidate_failed_outer_always_records_peak_and_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (store, manifest, nested, durations, events, source_hashes,
             nested_sha, durations_sha, events_sha,
             nested_verifier) = self._candidate_sources(root)
            peaks = iter([120, 220])

            class SequenceRSS:
                def __init__(self): self.peak = next(peaks)
                def __enter__(self): return self
                def __exit__(self, *_args): return None
                def report(self):
                    return {
                        "rss_start_bytes": 100, "rss_end_bytes": 110,
                        "sampled_peak_rss_bytes": self.peak,
                        "sampled_peak_rss_delta_bytes": self.peak - 100,
                        "rss_measurement": "test",
                    }

            output = root / "outer_error"
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ), mock.patch.object(
                preparer, "_candidate_outer_entry",
                side_effect=RuntimeError("injected outer failure"),
            ), mock.patch.object(preparer, "_PeakRSSMonitor", SequenceRSS):
                with self.assertRaisesRegex(RuntimeError, "injected outer failure"):
                    build_xgb_candidate_plan(
                        store, nested, manifest, durations, events, output,
                        expected_nested_manifest_sha256=nested_sha,
                        expected_durations_sha256=durations_sha,
                        expected_events_sha256=events_sha,
                        allow_non_frozen_sources=True,
                        nested_verifier=nested_verifier,
                    )
            failed = next(root.glob("outer_error.FAILED-*"))
            evidence = json.loads((failed / "FAILED.json").read_text(encoding="utf-8"))
            self.assertEqual(evidence["outer_resources"][0]["outer_fold"], 0)
            self.assertEqual(evidence["outer_resources"][0]["status"], "failed")
            self.assertEqual(
                evidence["outer_resources"][0]["resource"]["sampled_peak_rss_bytes"],
                220,
            )
            self.assertEqual(evidence["resource"]["sampled_peak_rss_bytes"], 220)

    def test_candidate_source_verification_failure_also_retains_failed_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (store, manifest, nested, durations, events, source_hashes,
             _nested_sha, durations_sha, events_sha, nested_verifier) = self._candidate_sources(root)
            output = root / "source_fail"
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ):
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    build_xgb_candidate_plan(
                        store, nested, manifest, durations, events, output,
                        expected_nested_manifest_sha256="0" * 64,
                        expected_durations_sha256=durations_sha,
                        expected_events_sha256=events_sha,
                        allow_non_frozen_sources=True,
                        nested_verifier=nested_verifier,
                    )
            self.assertFalse(output.exists())
            failed = list(root.glob("source_fail.FAILED-*"))
            self.assertEqual(len(failed), 1)
            evidence = json.loads((failed[0] / "FAILED.json").read_text(encoding="utf-8"))
            self.assertEqual(evidence["completed_outer_folds"], 0)
            self.assertIsNotNone(evidence["resource"])

    def test_candidate_failed_evidence_includes_first_and_exact_verifier_peaks(self):
        for failure_call, peaks, expected_peak in (
            (1, [120] * 6 + [180], 180),
            (2, [120] * 6 + [160, 240], 240),
        ):
            with self.subTest(failure_call=failure_call), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (store, manifest, nested, durations, events, source_hashes,
                 nested_sha, durations_sha, events_sha, nested_verifier) = self._candidate_sources(root)

                class SequenceRSS:
                    remaining = iter(peaks)
                    def __init__(self): self.peak = next(self.remaining)
                    def __enter__(self): return self
                    def __exit__(self, *_args): return None
                    def report(self):
                        return {
                            "rss_start_bytes": 100,
                            "rss_end_bytes": 110,
                            "sampled_peak_rss_bytes": self.peak,
                            "sampled_peak_rss_delta_bytes": self.peak - 100,
                            "rss_measurement": "test",
                        }

                calls = {"count": 0}

                def failing_verifier(candidate_dir, *_args, **_kwargs):
                    calls["count"] += 1
                    if calls["count"] == failure_call:
                        raise RuntimeError(f"injected verifier {failure_call}")
                    manifest_file = Path(candidate_dir) / preparer.CANDIDATE_PLAN_MANIFEST_NAME
                    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
                    return {
                        "passed": True,
                        "scope": payload["scope"],
                        "promotable": payload["promotable"],
                        "outer_folds": 5,
                        "candidate_plan_manifest_sha256": hashlib.sha256(
                            manifest_file.read_bytes()
                        ).hexdigest(),
                    }

                output = root / f"verifier_fail_{failure_call}"
                with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                    preparer, "FROZEN_SOURCE_SHA256", source_hashes
                ), mock.patch.object(
                    preparer, "_candidate_outer_entry", side_effect=self._fake_outer_entry
                ), mock.patch.object(
                    preparer, "verify_xgb_candidate_plan_artifact", side_effect=failing_verifier
                ), mock.patch.object(preparer, "_PeakRSSMonitor", SequenceRSS):
                    with self.assertRaisesRegex(RuntimeError, "injected verifier"):
                        build_xgb_candidate_plan(
                            store, nested, manifest, durations, events, output,
                            expected_nested_manifest_sha256=nested_sha,
                            expected_durations_sha256=durations_sha,
                            expected_events_sha256=events_sha,
                            allow_non_frozen_sources=True,
                            nested_verifier=nested_verifier,
                        )
                self.assertFalse(output.exists())
                failed = list(root.glob(f"verifier_fail_{failure_call}.FAILED-*"))
                self.assertEqual(len(failed), 1)
                evidence = json.loads((failed[0] / "FAILED.json").read_text(encoding="utf-8"))
                self.assertEqual(evidence["resource"]["sampled_peak_rss_bytes"], expected_peak)

    def test_candidate_manifest_tamper_after_exact_verifier_is_not_published(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (store, manifest, nested, durations, events, source_hashes,
             nested_sha, durations_sha, events_sha, nested_verifier) = self._candidate_sources(root)

            class FixedRSS:
                def __enter__(self): return self
                def __exit__(self, *_args): return None
                def report(self):
                    return {
                        "rss_start_bytes": 100, "rss_end_bytes": 110,
                        "sampled_peak_rss_bytes": 120,
                        "sampled_peak_rss_delta_bytes": 20,
                        "rss_measurement": "test",
                    }

            def fake_verifier(candidate_dir, *_args, **_kwargs):
                manifest_file = Path(candidate_dir) / preparer.CANDIDATE_PLAN_MANIFEST_NAME
                payload = json.loads(manifest_file.read_text(encoding="utf-8"))
                return {
                    "passed": True, "scope": payload["scope"],
                    "promotable": payload["promotable"], "outer_folds": 5,
                    "candidate_plan_manifest_sha256": hashlib.sha256(
                        manifest_file.read_bytes()
                    ).hexdigest(),
                }

            original_assert = preparer._assert_candidate_sources_unchanged
            calls = {"count": 0}

            def tamper_after_exact(*args, **kwargs):
                result = original_assert(*args, **kwargs)
                calls["count"] += 1
                if calls["count"] == 2:
                    staging = next(root.glob("manifest_tamper.partial-*"))
                    path = staging / preparer.CANDIDATE_PLAN_MANIFEST_NAME
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    payload["post_verify_tamper"] = True
                    path.write_bytes(preparer._canonical_json_bytes(payload))
                return result

            output = root / "manifest_tamper"
            with mock.patch.object(preparer, "FROZEN_TRAIN_ROWS", 20), mock.patch.object(
                preparer, "FROZEN_SOURCE_SHA256", source_hashes
            ), mock.patch.object(
                preparer, "_candidate_outer_entry", side_effect=self._fake_outer_entry
            ), mock.patch.object(
                preparer, "verify_xgb_candidate_plan_artifact", side_effect=fake_verifier
            ), mock.patch.object(
                preparer, "_assert_candidate_sources_unchanged", side_effect=tamper_after_exact
            ), mock.patch.object(preparer, "_PeakRSSMonitor", FixedRSS):
                with self.assertRaisesRegex(ValueError, "manifest changed"):
                    build_xgb_candidate_plan(
                        store, nested, manifest, durations, events, output,
                        expected_nested_manifest_sha256=nested_sha,
                        expected_durations_sha256=durations_sha,
                        expected_events_sha256=events_sha,
                        allow_non_frozen_sources=True,
                        nested_verifier=nested_verifier,
                    )
            self.assertFalse(output.exists())
            self.assertEqual(len(list(root.glob("manifest_tamper.FAILED-*"))), 1)

    def test_candidate_custom_resource_limit_and_scope_path_are_strict(self):
        report = {
            "rss_start_bytes": 100, "rss_end_bytes": 110,
            "sampled_peak_rss_bytes": 150, "sampled_peak_rss_delta_bytes": 50,
        }
        evidence = preparer._candidate_resource_report(report, "custom", 60)
        self.assertTrue(evidence["passed"])
        preparer._validate_candidate_resource_evidence(
            evidence, expected_limit_bytes=60, measurement="custom", context="test"
        )
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            preparer._validate_candidate_resource_evidence(
                evidence, expected_limit_bytes=61, measurement="custom", context="test"
            )

    def test_candidate_isolated_child_modes_are_explicit_cli_contracts(self):
        outer = preparer._parser().parse_args([
            "--mode", "xgb-candidate-outer-child",
            "--candidate-contract", "contract.json",
            "--contract-token", "a" * 64,
            "--outer-fold", "3",
        ])
        self.assertEqual(outer.mode, "xgb-candidate-outer-child")
        self.assertEqual(outer.outer_fold, 3)
        verifier = preparer._parser().parse_args([
            "--mode", "xgb-candidate-verifier-child",
            "--candidate-contract", "contract.json",
            "--contract-token", "b" * 64,
            "--candidate-dir", "candidate",
            "--candidate-require-verification-resource", "1",
        ])
        self.assertEqual(verifier.mode, "xgb-candidate-verifier-child")
        self.assertEqual(verifier.candidate_require_verification_resource, 1)

    def test_candidate_outer_subprocess_requires_canonical_stdout_and_no_stderr(self):
        resource = preparer._candidate_resource_report(
            {
                "rss_start_bytes": 100,
                "rss_end_bytes": 110,
                "sampled_peak_rss_bytes": 120,
                "sampled_peak_rss_delta_bytes": 20,
            },
            "psutil_sampled_process_rss_10ms_candidate_outer_isolated_child",
            preparer.FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes,
        )
        token = "c" * 64
        result = {
            "passed": True,
            "scope": "non_promotable_constraint_diagnostic_outer_child_v1",
            "promotable": False,
            "outer_fold": 2,
            "contract_token": token,
            "candidate_child_pythonhashseed": "42",
            "staging": str(Path("candidate").resolve()),
            "entry": {"outer_fold": 2},
            "resource": resource,
        }
        process = mock.Mock()
        process.returncode = 0
        process.communicate.return_value = (
            json.dumps(result, indent=2, sort_keys=True) + "\n", ""
        )
        with mock.patch.object(preparer.subprocess, "Popen", return_value=process) as popen:
            actual = preparer._run_candidate_outer_subprocess(
                Path("contract.json"), token, outer_fold=2
            )
        self.assertEqual(actual, result)
        command = popen.call_args.args[0]
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(Path(command[1]), Path(preparer.__file__).resolve())
        self.assertFalse(popen.call_args.kwargs["shell"])
        self.assertEqual(popen.call_args.kwargs["env"]["PYTHONHASHSEED"], "42")
        inherited_key = next(
            key for key in os.environ if key.upper() != "PYTHONHASHSEED"
        )
        self.assertEqual(
            popen.call_args.kwargs["env"][inherited_key], os.environ[inherited_key]
        )
        spoofed = dict(result, candidate_child_pythonhashseed="937")
        process.communicate.return_value = (
            json.dumps(spoofed, indent=2, sort_keys=True) + "\n", ""
        )
        with mock.patch.object(preparer.subprocess, "Popen", return_value=process):
            with self.assertRaisesRegex(ValueError, "evidence mismatch"):
                preparer._run_candidate_outer_subprocess(
                    Path("contract.json"), token, outer_fold=2
                )
        process.communicate.return_value = (
            json.dumps(result, indent=2, sort_keys=True) + "\n", "leak"
        )
        with mock.patch.object(preparer.subprocess, "Popen", return_value=process):
            with self.assertRaisesRegex(ValueError, "emitted stderr"):
                preparer._run_candidate_outer_subprocess(
                    Path("contract.json"), token, outer_fold=2
                )
        for scalar in ([], 1):
            process.communicate.return_value = (
                json.dumps(scalar, indent=2, sort_keys=True) + "\n", ""
            )
            with self.subTest(scalar=scalar), mock.patch.object(
                preparer.subprocess, "Popen", return_value=process
            ):
                with self.assertRaisesRegex(ValueError, "JSON object"):
                    preparer._run_candidate_outer_subprocess(
                        Path("contract.json"), token, outer_fold=2
                    )
        process.returncode = 7
        process.communicate.return_value = ("", "wrong seed")
        with mock.patch.object(preparer.subprocess, "Popen", return_value=process):
            with self.assertRaisesRegex(RuntimeError, "exit 7") as caught:
                preparer._run_candidate_outer_subprocess(
                    Path("contract.json"), token, outer_fold=2
                )
        failed_attempt = caught.exception.candidate_outer_attempt
        self.assertEqual(
            failed_attempt["expected_candidate_child_pythonhashseed"], "42"
        )
        self.assertIsNone(
            failed_attempt["observed_candidate_child_pythonhashseed"]
        )
        self.assertEqual(
            failed_attempt["resource_status"], "unavailable_due_nonzero_exit"
        )

    def test_candidate_outer_failed_resource_requires_exact_seed_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            failed_path = Path(temp) / "outer0.FAILED.json"
            token = "9" * 64
            resource = preparer._candidate_resource_report(
                {
                    "rss_start_bytes": 100,
                    "rss_end_bytes": 110,
                    "sampled_peak_rss_bytes": 120,
                    "sampled_peak_rss_delta_bytes": 20,
                },
                "psutil_sampled_process_rss_10ms_candidate_outer_isolated_child",
                preparer.FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes,
            )
            payload = {
                "passed": False,
                "scope": "non_promotable_constraint_diagnostic_outer_child_v1",
                "outer_fold": 0,
                "contract_token": token,
                "candidate_child_pythonhashseed": "42",
                "error_type": "RuntimeError",
                "error": "injected",
                "resource": resource,
            }
            failed_path.write_bytes(preparer._canonical_json_bytes(payload))
            status, observed_resource, observed_seed = (
                preparer._candidate_outer_failed_attempt_evidence(
                    failed_path, token, 0
                )
            )
            self.assertEqual(status, "measured_failed_child")
            self.assertEqual(observed_resource, resource)
            self.assertEqual(observed_seed, "42")
            payload["candidate_child_pythonhashseed"] = "1"
            failed_path.write_bytes(preparer._canonical_json_bytes(payload))
            status, observed_resource, observed_seed = (
                preparer._candidate_outer_failed_attempt_evidence(
                    failed_path, token, 0
                )
            )
            self.assertEqual(status, "invalid_failed_child_resource_evidence")
            self.assertIsNone(observed_resource)
            self.assertIsNone(observed_seed)

    def test_candidate_outer_children_are_exactly_five_strictly_sequential(self):
        calls = []
        active = {"count": 0, "maximum": 0}

        def executor(contract, token, *, outer_fold):
            self.assertEqual(contract, Path("contract.json"))
            self.assertEqual(token, "d" * 64)
            active["count"] += 1
            active["maximum"] = max(active["maximum"], active["count"])
            calls.append(outer_fold)
            active["count"] -= 1
            return {"outer_fold": outer_fold}

        results = list(preparer._iter_candidate_outer_children_sequential(
            Path("contract.json"), "d" * 64, executor=executor
        ))
        self.assertEqual(calls, [0, 1, 2, 3, 4])
        self.assertEqual([item["outer_fold"] for item in results], calls)
        self.assertEqual(active["maximum"], 1)

    def test_candidate_child_entry_rejects_wrong_hash_seed_before_data_read(self):
        with mock.patch.dict(os.environ, {"PYTHONHASHSEED": "1"}, clear=False):
            with self.assertRaisesRegex(ValueError, "observed '1'"):
                preparer.run_candidate_outer_child(
                    Path("must_not_be_read.json"), "d" * 64, outer_fold=0
                )
            with self.assertRaisesRegex(ValueError, "observed '1'"):
                preparer.run_candidate_partition_verifier_child(
                    Path("must_not_be_read.json"), "d" * 64, Path("candidate"),
                    verifier_kind="outer", outer_fold=0,
                    require_verification_resource=False,
                )

    def test_candidate_partition_verifier_order_is_exact_five_plus_one_twice(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            contract = root / "contract.json"
            contract.write_text("{}", encoding="utf-8")
            calls = []
            active = {"count": 0, "maximum": 0}

            def executor(_contract, _token, _candidate, **kwargs):
                active["count"] += 1
                active["maximum"] = max(active["maximum"], active["count"])
                kind = kwargs["verifier_kind"]
                fold = kwargs.get("outer_fold")
                phase = "final" if kwargs["require_verification_resource"] else "initial"
                calls.append((phase, kind, fold))
                active["count"] -= 1
                result = {
                    "passed": True,
                    "scope": "non_promotable_constraint_diagnostic_v1",
                    "promotable": False,
                    "candidate_child_pythonhashseed": (
                        preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                    ),
                    "resource": {"sampled_peak_rss_bytes": 1},
                }
                if kind == "outer":
                    result.update({
                        "outer_fold": fold,
                        "candidate_plan_manifest_sha256": "a" * 64,
                        "outer_artifacts_sha256": {},
                    })
                else:
                    self.assertTrue(Path(kwargs["outer_evidence_path"]).is_file())
                    result.update({"outer_folds": 5})
                return result

            for final in (False, True):
                attempts = []
                preparer._run_candidate_partition_verification_round(
                    contract,
                    "b" * 64,
                    root / "candidate",
                    require_verification_resource=final,
                    executor=executor,
                    attempt_records=attempts,
                )
                self.assertEqual(len(attempts), 6)
                self.assertTrue(all(
                    item["status"] == "completed"
                    and item["resource_status"] == "verified"
                    for item in attempts
                ))
        expected_one = [("initial", "outer", fold) for fold in range(5)] + [
            ("initial", "pooled", None)
        ]
        expected_two = [("final", "outer", fold) for fold in range(5)] + [
            ("final", "pooled", None)
        ]
        self.assertEqual(calls, expected_one + expected_two)
        self.assertEqual(active["maximum"], 1)

    def test_candidate_partition_evidence_token_and_fold_order_are_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            contract = Path(temp) / "contract.json"
            contract.write_text("{}", encoding="utf-8")
            evidence = [
                {"outer_fold": fold, "passed": True} for fold in range(5)
            ]
            path, token = preparer._write_candidate_outer_verification_evidence(
                contract, "c" * 64, "initial", evidence
            )
            loaded = preparer._load_candidate_outer_verification_evidence(
                path, token, "c" * 64, "initial"
            )
            self.assertEqual(loaded, evidence)
            with self.assertRaisesRegex(ValueError, "invalid or drifted"):
                preparer._load_candidate_outer_verification_evidence(
                    path, "0" * 64, "c" * 64, "initial"
                )
            attacked = json.loads(path.read_text(encoding="utf-8"))
            attacked["outer_evidence"][3]["outer_fold"] = 2
            path.write_bytes(preparer._canonical_json_bytes(attacked))
            with self.assertRaisesRegex(ValueError, "invalid or drifted"):
                preparer._load_candidate_outer_verification_evidence(
                    path, hashlib.sha256(path.read_bytes()).hexdigest(),
                    "c" * 64, "initial",
                )

    def test_candidate_partition_rejects_forged_failed_child_resource(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate = root / "candidate"
            candidate.mkdir()
            contract = root / "contract.json"
            contract.write_text("{}", encoding="utf-8")
            token = "7" * 64

            def executor(_contract, _token, candidate_dir, **kwargs):
                failed = Path(candidate_dir) / "verifier_initial_outer0.FAILED.json"
                failed.write_bytes(preparer._canonical_json_bytes({
                    "passed": False,
                    "scope": "non_promotable_constraint_diagnostic_verifier_child_v1",
                    "phase": "initial",
                    "verifier_kind": "outer",
                    "outer_fold": 0,
                    "contract_token": token,
                    "resource": {"sampled_peak_rss_bytes": 1},
                }))
                raise RuntimeError("injected forged failed resource")

            attempts = []
            with self.assertRaisesRegex(RuntimeError, "forged"):
                preparer._run_candidate_partition_verification_round(
                    contract, token, candidate,
                    require_verification_resource=False,
                    executor=executor,
                    attempt_records=attempts,
                )
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]["status"], "failed")
            self.assertEqual(
                attempts[0]["resource_status"],
                "invalid_failed_child_resource_evidence",
            )
            self.assertIsNone(attempts[0]["resource"])

    def test_candidate_partition_preserves_valid_overlimit_failed_resource(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate = root / "candidate"
            candidate.mkdir()
            contract = root / "contract.json"
            contract.write_text("{}", encoding="utf-8")
            token = "8" * 64
            limit = (
                preparer.FROZEN_CANDIDATE_PLAN_CONFIG_V1
                .max_sampled_peak_rss_delta_bytes
            )
            resource = preparer._candidate_resource_report(
                {
                    "rss_start_bytes": 100,
                    "rss_end_bytes": 110,
                    "sampled_peak_rss_bytes": 100 + limit + 1,
                    "sampled_peak_rss_delta_bytes": limit + 1,
                },
                "psutil_sampled_process_rss_10ms_candidate_outer_verification_isolated_child",
                limit,
            )
            self.assertFalse(resource["passed"])

            def executor(_contract, _token, candidate_dir, **kwargs):
                failed = Path(candidate_dir) / "verifier_initial_outer0.FAILED.json"
                failed.write_bytes(preparer._canonical_json_bytes({
                    "passed": False,
                    "scope": "non_promotable_constraint_diagnostic_verifier_child_v1",
                    "phase": "initial",
                    "verifier_kind": "outer",
                    "outer_fold": 0,
                    "contract_token": token,
                    "candidate_child_pythonhashseed": (
                        preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                    ),
                    "resource": resource,
                }))
                raise RuntimeError("injected valid overlimit resource")

            attempts = []
            with self.assertRaisesRegex(RuntimeError, "overlimit"):
                preparer._run_candidate_partition_verification_round(
                    contract, token, candidate,
                    require_verification_resource=False,
                    executor=executor,
                    attempt_records=attempts,
                )
            self.assertEqual(attempts[0]["resource_status"], "measured_failed_child")
            self.assertEqual(attempts[0]["resource"], resource)

    def test_legacy_full_verifier_child_is_formally_disabled(self):
        with self.assertRaisesRegex(ValueError, "legacy full"):
            preparer.run_candidate_verifier_child(
                Path("contract.json"), "a" * 64, Path("candidate"),
                require_verification_resource=False,
            )

    def test_candidate_outer_timeout_terminates_process_tree(self):
        process = mock.Mock()
        process.communicate.side_effect = preparer.subprocess.TimeoutExpired(
            cmd=["child"], timeout=1
        )
        with mock.patch.object(
            preparer.subprocess, "Popen", return_value=process
        ), mock.patch.object(preparer, "_terminate_process_tree") as terminate:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                preparer._run_candidate_outer_subprocess(
                    Path("contract.json"), "e" * 64, outer_fold=0
                )
        terminate.assert_called_once_with(process)

    def test_candidate_partition_verifier_timeout_terminates_process_tree(self):
        process = mock.Mock()
        process.communicate.side_effect = preparer.subprocess.TimeoutExpired(
            cmd=["child"], timeout=1
        )
        with mock.patch.object(
            preparer.subprocess, "Popen", return_value=process
        ), mock.patch.object(preparer, "_terminate_process_tree") as terminate:
            with self.assertRaisesRegex(RuntimeError, "timed out") as caught:
                preparer._run_candidate_verifier_subprocess(
                    Path("contract.json"), "e" * 64, Path("candidate"),
                    verifier_kind="outer", outer_fold=0,
                    require_verification_resource=False,
                )
        terminate.assert_called_once_with(process)
        self.assertEqual(
            caught.exception.candidate_verifier_attempt["resource_status"],
            "unavailable_due_timeout",
        )

    def test_candidate_verifier_contract_failure_is_measured_and_persisted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate = root / "candidate"
            candidate.mkdir()
            contract = root / "contract.json"
            contract.write_text("{}", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {"PYTHONHASHSEED": preparer.FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED},
                clear=False,
            ):
                with self.assertRaises(ValueError):
                    preparer.run_candidate_partition_verifier_child(
                        contract,
                        "a" * 64,
                        candidate,
                        verifier_kind="outer",
                        outer_fold=0,
                        require_verification_resource=False,
                    )
            failed = candidate / "verifier_initial_outer0.FAILED.json"
            payload = json.loads(failed.read_text(encoding="utf-8"))
            self.assertEqual(payload["verifier_kind"], "outer")
            self.assertEqual(payload["outer_fold"], 0)
            self.assertEqual(
                payload["resource"]["rss_measurement"],
                "psutil_sampled_process_rss_10ms_candidate_outer_verification_isolated_child",
            )

    def test_candidate_verifier_subprocess_requires_bound_canonical_protocol(self):
        resource = preparer._candidate_resource_report(
            {
                "rss_start_bytes": 100,
                "rss_end_bytes": 110,
                "sampled_peak_rss_bytes": 120,
                "sampled_peak_rss_delta_bytes": 20,
            },
            "psutil_sampled_process_rss_10ms_candidate_outer_verification_isolated_child",
            preparer.FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes,
        )
        token = "f" * 64
        candidate = Path("candidate").resolve()
        result = {
            "passed": True,
            "scope": "non_promotable_constraint_diagnostic_v1",
            "promotable": False,
            "outer_fold": 2,
            "verifier_kind": "outer",
            "phase": "initial",
            "outer_evidence_token": None,
            "outer_artifacts_sha256": {},
            "candidate_plan_manifest_sha256": "1" * 64,
            "candidate_dir": str(candidate),
            "contract_token": token,
            "candidate_child_pythonhashseed": "42",
            "resource": resource,
        }
        process = mock.Mock(returncode=0)
        process.returncode = 0
        process.communicate.return_value = (
            json.dumps(result, indent=2, sort_keys=True) + "\n", ""
        )
        with mock.patch.object(preparer.subprocess, "Popen", return_value=process) as popen:
            actual = preparer._run_candidate_verifier_subprocess(
                Path("contract.json"), token, candidate,
                verifier_kind="outer", outer_fold=2,
                require_verification_resource=False,
            )
        self.assertEqual(actual, result)
        self.assertEqual(popen.call_args.kwargs["env"]["PYTHONHASHSEED"], "42")
        inherited_key = next(
            key for key in os.environ if key.upper() != "PYTHONHASHSEED"
        )
        self.assertEqual(
            popen.call_args.kwargs["env"][inherited_key], os.environ[inherited_key]
        )
        spoofed = dict(result, candidate_child_pythonhashseed="1")
        process.communicate.return_value = (
            json.dumps(spoofed, indent=2, sort_keys=True) + "\n", ""
        )
        with mock.patch.object(preparer.subprocess, "Popen", return_value=process):
            with self.assertRaisesRegex(ValueError, "evidence mismatch"):
                preparer._run_candidate_verifier_subprocess(
                    Path("contract.json"), token, candidate,
                    verifier_kind="outer", outer_fold=2,
                    require_verification_resource=False,
                )
        drifted = dict(result, contract_token="0" * 64)
        process.communicate.return_value = (
            json.dumps(drifted, indent=2, sort_keys=True) + "\n", ""
        )
        with mock.patch.object(preparer.subprocess, "Popen", return_value=process):
            with self.assertRaisesRegex(ValueError, "evidence mismatch"):
                preparer._run_candidate_verifier_subprocess(
                    Path("contract.json"), token, candidate,
                    verifier_kind="outer", outer_fold=2,
                    require_verification_resource=False,
                )
        for scalar in ([], 1):
            process.communicate.return_value = (
                json.dumps(scalar, indent=2, sort_keys=True) + "\n", ""
            )
            with self.subTest(scalar=scalar), mock.patch.object(
                preparer.subprocess, "Popen", return_value=process
            ):
                with self.assertRaisesRegex(ValueError, "JSON object") as caught:
                    preparer._run_candidate_verifier_subprocess(
                        Path("contract.json"), token, candidate,
                        verifier_kind="outer", outer_fold=2,
                        require_verification_resource=False,
                    )
                self.assertEqual(
                    caught.exception.candidate_verifier_attempt["resource_status"],
                    "unavailable_due_protocol_rejection",
                )

    def test_official_diagnostic_api_rejects_manual_in_process_backend(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, "official isolated subprocess"):
                build_xgb_candidate_plan(
                    root / "store", root / "nested", root / "manifest.json",
                    root / "durations.json", root / "events.csv", root / "output",
                    diagnostic_mode=True,
                    official_process_isolation=False,
                )

    def test_failed_child_evidence_uses_only_exact_paths_and_binds_token(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            token = "9" * 64
            payload = {
                "passed": False,
                "contract_token": token,
                "resource": {"sampled_peak_rss_bytes": 123},
            }
            (root / "outer2.FAILED.json").write_bytes(
                preparer._canonical_json_bytes(payload)
            )
            (root / "outer2.FAILED.json.rogue").write_text("{}", encoding="utf-8")
            evidence = preparer._candidate_failed_child_evidence(root, token)
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["path"], "outer2.FAILED.json")
        self.assertTrue(evidence[0]["canonical"])
        self.assertTrue(evidence[0]["contract_token_matches"])


if __name__ == "__main__":
    unittest.main()
