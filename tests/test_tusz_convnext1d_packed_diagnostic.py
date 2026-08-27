from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from Seizure_Detection.benchmark_tusz_convnext1d_packed_diagnostic import (
    PackedDiagnosticError,
    PackedDiagnosticConfig,
    _Sampler,
    deterministic_candidate_sample,
    _convnext_source_path,
    _official_loader,
    _official_model,
    run_packed_resource_diagnostic,
    slice_causal_context,
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")), "utf-8")


def _flat(path: Path, values: object, dtype: str) -> None:
    np.asarray(values, dtype=dtype).tofile(path)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            channels=8,
            sample_rate_hz=50,
            history_seconds=60,
            local_seconds=(2, 5),
            width=4,
            depths=(1,),
            kernel_size=5,
            expansion=1,
            dropout=0.0,
        )
        self.conv = torch.nn.Conv1d(8, 4, 5, padding=0)
        self.head = torch.nn.Linear(4, 1)

    def forward(self, signal, lead_mask, valid_mask):
        masked = signal * lead_mask[:, :, None] * valid_mask[:, None, :]
        # Causal left padding; only the final representation is classified.
        hidden = self.conv(torch.nn.functional.pad(masked, (4, 0)))
        return torch.sigmoid(self.head(hidden[:, :, -1])).squeeze(-1)


class PackedDiagnosticCliImportTests(unittest.TestCase):
    def test_official_loader_falls_back_to_script_local_package_root(self):
        missing = ModuleNotFoundError(
            "No module named 'Seizure_Detection'", name="Seizure_Detection"
        )
        sentinel = SimpleNamespace(load_packed_signal_source=mock.Mock(return_value="loaded"))
        with mock.patch(
            "Seizure_Detection.benchmark_tusz_convnext1d_packed_diagnostic.importlib.import_module",
            side_effect=[missing, sentinel],
        ) as importer:
            result = _official_loader(Path("manifest.json"), scope_mode="synthetic")
        self.assertEqual(result, "loaded")
        self.assertEqual(
            [call.args[0] for call in importer.call_args_list],
            [
                "Seizure_Detection.optimized_pipeline.convnext1d_confirmation",
                "optimized_pipeline.convnext1d_confirmation",
            ],
        )

    def test_source_path_comes_from_the_same_imported_core_module(self):
        sentinel = SimpleNamespace(__file__=r"E:\pkg\convnext1d_confirmation.py")
        with mock.patch(
            "Seizure_Detection.benchmark_tusz_convnext1d_packed_diagnostic._official_core_module",
            return_value=sentinel,
        ) as importer:
            path = _convnext_source_path()
        self.assertEqual(path, Path(sentinel.__file__))
        importer.assert_called_once_with()


class FakePackedSource:
    def __init__(self, signals, masks):
        self.signals = signals
        self.lead_masks = masks
        self.open_mmap_count = 0
        self.max_open_mmap_count = 0
        self.closed = False
        self.slice_calls = []

    def __getitem__(self, identity):
        raise AssertionError("whole-record __getitem__ is forbidden in resource smoke")

    def record_samples(self, identity):
        if self.closed:
            raise RuntimeError("closed")
        return int(self.signals[identity].shape[1])

    def read_slice(self, identity, start, stop):
        if self.closed:
            raise RuntimeError("closed")
        self.slice_calls.append((identity, int(start), int(stop)))
        self.open_mmap_count = 1
        self.max_open_mmap_count = max(self.max_open_mmap_count, self.open_mmap_count)
        return np.array(self.signals[identity][:, start:stop], dtype="<f4", copy=True)

    def close(self):
        self.open_mmap_count = 0
        self.closed = True


def _fixture(root: Path) -> dict[str, object]:
    candidate = root / "candidate"
    columnar = root / "columnar"
    packed = root / "packed"
    candidate.mkdir()
    columnar.mkdir()
    packed.mkdir()
    rows = 20
    record_codes = np.arange(rows, dtype="<u2")
    patient_codes = np.arange(rows, dtype="<u2")
    outer = (np.arange(rows) % 5).astype("i1")
    starts = np.zeros(rows, dtype="<f8")
    labels = (np.arange(rows) % 2).astype("i1")
    for name, values, dtype in (
        ("record_code.u16", record_codes, "<u2"),
        ("patient_code.u16", patient_codes, "<u2"),
        ("outer_fold.i8", outer, "i1"),
        ("starts.f64", starts, "<f8"),
        ("labels.i8", labels, "i1"),
    ):
        _flat(columnar / name, values, dtype)
    (columnar / "features.f32").write_bytes(b"poison")
    records = []
    with (columnar / "records.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for code in range(rows):
            row = {
                "record_code": code,
                "record_id": f"r{code}",
                "patient_code": code,
                "patient_id": f"p{code}",
                "outer_fold": code % 5,
                "row_start": code,
                "row_stop": code + 1,
                "windows": 1,
                "duration_seconds": 70.0,
            }
            records.append(row)
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    hashes = {
        name: _sha(columnar / name)
        for name in (
            "features.f32", "record_code.u16", "patient_code.u16", "outer_fold.i8",
            "starts.f64", "labels.i8", "records.jsonl",
        )
    }
    schema = {
        "scope": "complete_official_train",
        "promotable": True,
        "rows": rows,
        "records": rows,
        "feature_dim": 80,
        "window_seconds": 1.0,
        "output_sha256": hashes,
    }
    _json(columnar / "schema.json", schema)

    artifacts = {}
    outer_entries = []
    source_files = {
        "schema.json": {"sha256": _sha(columnar / "schema.json")},
        **{name: {"sha256": digest} for name, digest in hashes.items() if name != "features.f32"},
        "train_durations": {"sha256": hashlib.sha256(b"durations").hexdigest()},
        "train_events": {"sha256": hashlib.sha256(b"events").hexdigest()},
    }
    for fold in range(5):
        directory = candidate / f"outer{fold}"
        directory.mkdir()
        held = np.flatnonzero(outer == fold).astype("<i8")
        oof = np.flatnonzero(outer != fold).astype("<i8")
        oof_scores = np.asarray([0.6 if i % 2 == 0 else 0.1 for i in range(oof.size)], "<f4")
        held_axis = held[held != 3].copy()
        held_scores = np.full(held_axis.size, 0.7, dtype="<f4")
        payload = {
            "candidate_source_row_index.i64": (held_axis, "<i8"),
            "scores.f32": (held_scores, "<f4"),
            "oof_source_row_index.i64": (oof, "<i8"),
            "oof_scores.f32": (oof_scores, "<f4"),
            "oof_inner_fold.i8": ((np.arange(oof.size) % 4).astype("i1"), "i1"),
        }
        local = {}
        for name, (values, dtype) in payload.items():
            _flat(directory / name, values, dtype)
            local[name] = _sha(directory / name)
            artifacts[f"outer{fold}/{name}"] = local[name]
        outer_entries.append(
            {
                "outer_fold": fold,
                "path": f"outer{fold}",
                "candidates": int(held_axis.size),
                "oof_rows": int(oof.size),
                "alarm_config": {"seizure_threshold": 0.5},
                "artifacts_sha256": local,
            }
        )
    candidate_manifest = {
        "format_id": "tusz_xgb_candidate_plan_v1",
        "scope": "non_promotable_constraint_diagnostic_v1",
        "promotable": False,
        "source_snapshot": {"rows": rows, "files": source_files},
        "outer_folds": outer_entries,
        "artifacts_sha256": artifacts,
    }
    _json(candidate / "candidate_plan_manifest_v1.json", candidate_manifest)

    packed_codes = np.asarray([code for code in range(rows) if code != 3], dtype="<u2")
    np.save(packed / "record_code.npy", packed_codes, allow_pickle=False)
    descriptor = {
        "path": "record_code.npy",
        "sha256": _sha(packed / "record_code.npy"),
        "size_bytes": (packed / "record_code.npy").stat().st_size,
        "dtype": packed_codes.dtype.str,
        "shape": list(packed_codes.shape),
    }
    shard = packed / "signals-000.raw"
    shard.write_bytes(b"probe")
    packed_manifest = {
        "schema_version": "packed_signal_shards_v1",
        "scope": "non_promotable_diagnostic_packed_signals_v1",
        "promotable": False,
        "sample_rate_hz": 50,
        "channels": 8,
        "record_count": int(packed_codes.size),
        "index_columns": {"record_code": descriptor},
        "shards": [{"path": shard.name, "sha256": _sha(shard)}],
        "artifacts_sha256": {
            "record_code.npy": descriptor["sha256"],
            shard.name: _sha(shard),
        },
    }
    _json(packed / "packed_signal_manifest.json", packed_manifest)
    signals = {
        (row["patient_id"], row["record_id"]): np.full((8, 3500), row["record_code"], dtype="<f4")
        for row in records if row["record_code"] in set(packed_codes.astype(int))
    }
    masks = {identity: np.ones(8, dtype="u1") for identity in signals}
    if masks:
        masks[next(iter(masks))][3] = 0
    sources = []
    events = []

    def loader(manifest_path, **kwargs):
        if _sha(Path(manifest_path)) != kwargs["expected_manifest_sha256"]:
            raise PackedDiagnosticError("loader manifest hash mismatch")
        identities = kwargs["record_identities"]
        durations = kwargs["record_durations_seconds"]
        if len(identities) != rows or identities != [
            (f"p{code}", f"r{code}") for code in range(rows)
        ]:
            raise PackedDiagnosticError("loader did not receive the full record_code axis")
        if set(durations) != {f"r{code}" for code in range(rows)}:
            raise PackedDiagnosticError("loader did not receive full record durations")
        if kwargs["expected_record_indices"] != set(packed_codes.astype(int)):
            raise PackedDiagnosticError("loader packed union mismatch")
        events.append("auth")
        source = FakePackedSource(signals, masks)
        sources.append(source)
        return source

    rename_calls = []

    def rename_probe(path: Path):
        events.append("rename")
        rename_calls.append(path)
        moved = path.with_suffix(".probe")
        path.rename(moved)
        moved.rename(path)
        return True

    return {
        "candidate": candidate,
        "candidate_sha": _sha(candidate / "candidate_plan_manifest_v1.json"),
        "columnar": columnar,
        "packed": packed,
        "packed_sha": _sha(packed / "packed_signal_manifest.json"),
        "loader": loader,
        "sources": sources,
        "rename_probe": rename_probe,
        "rename_calls": rename_calls,
        "events": events,
    }


class PackedDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.fixture = _fixture(self.root)
        self.output = self.root / "resource.json"

    def tearDown(self):
        self.temp.cleanup()

    def _run(self, **kwargs):
        config = kwargs.pop(
            "config",
            PackedDiagnosticConfig(
                outer_fold=2,
                train_candidates=4,
                held_candidates=3,
                batch_size=2,
                max_sampled_peak_rss_delta_bytes=512 * 1024 * 1024,
            ),
        )
        packed_loader = kwargs.pop("packed_loader", self.fixture["loader"])
        model_factory = kwargs.pop("model_factory", TinyModel)
        rename_probe = kwargs.pop("rename_probe", self.fixture["rename_probe"])
        return run_packed_resource_diagnostic(
            self.fixture["candidate"],
            self.fixture["columnar"],
            self.fixture["packed"] / "packed_signal_manifest.json",
            self.output,
            expected_candidate_manifest_sha256=self.fixture["candidate_sha"],
            expected_packed_manifest_sha256=self.fixture["packed_sha"],
            config=config,
            packed_loader=packed_loader,
            model_factory=model_factory,
            rename_probe=rename_probe,
            **kwargs,
        )

    def test_causal_slice_never_reads_future_and_respects_record_start(self):
        signal = np.arange(8 * 100, dtype="<f4").reshape(8, 100)
        first, valid = slice_causal_context(signal, end_sample=40, history_samples=60)
        changed = signal.copy()
        changed[:, 40:] = 1e9
        second, second_valid = slice_causal_context(changed, end_sample=40, history_samples=60)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(valid, second_valid)
        self.assertTrue(np.all(first[:, :20] == 0))
        self.assertTrue(np.all(valid[:20] == 0))

    def test_candidate_selection_is_deterministic_and_packed_only(self):
        rows = np.arange(100, dtype=np.int64)
        records = np.arange(100, dtype=np.int64)
        packed = {code for code in range(100) if code % 3}
        first = deterministic_candidate_sample(rows, records, packed, limit=10, seed=42)
        second = deterministic_candidate_sample(rows[::-1], records[::-1], packed, limit=10, seed=42)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(all(int(row) in packed for row in first))

    def test_resource_smoke_is_nonpromotable_and_has_no_clinical_metrics_or_checkpoint(self):
        result = self._run()
        self.assertEqual(result["scope"], "non_promotable_packed_resource_diagnostic_v1")
        self.assertFalse(result["promotable"])
        self.assertEqual(result["acceptance_conclusion"], "controlled_reject")
        self.assertTrue(result["incomplete_oof_universe"])
        self.assertEqual(
            result["purpose"], "resource_only_backward_no_optimizer_no_checkpoint"
        )
        self.assertNotIn("event_metrics", result)
        self.assertNotIn("window_metrics", result)
        self.assertNotIn("checkpoint", result)
        self.assertGreater(result["resource"]["parameters"], 0)
        self.assertGreater(result["resource"]["parameter_bytes"], 0)
        self.assertGreater(result["resource"]["activation_upper_bound_bytes"], 0)
        self.assertGreater(result["held_inference"]["candidates_per_second"], 0)
        self.assertTrue(self.output.exists())

    def test_missing_lead_mask_is_preserved(self):
        result = self._run()
        self.assertGreaterEqual(result["lead_mask_audit"]["masked_leads"], 1)

    def test_source_and_packed_hashes_are_fail_closed(self):
        with self.assertRaisesRegex(PackedDiagnosticError, "candidate manifest SHA"):
            run_packed_resource_diagnostic(
                self.fixture["candidate"], self.fixture["columnar"],
                self.fixture["packed"] / "packed_signal_manifest.json", self.output,
                expected_candidate_manifest_sha256="0" * 64,
                expected_packed_manifest_sha256=self.fixture["packed_sha"],
                packed_loader=self.fixture["loader"], model_factory=TinyModel,
            )
        with self.assertRaisesRegex(PackedDiagnosticError, "packed manifest SHA"):
            run_packed_resource_diagnostic(
                self.fixture["candidate"], self.fixture["columnar"],
                self.fixture["packed"] / "packed_signal_manifest.json", self.output,
                expected_candidate_manifest_sha256=self.fixture["candidate_sha"],
                expected_packed_manifest_sha256="0" * 64,
                packed_loader=self.fixture["loader"], model_factory=TinyModel,
            )

    def test_resource_limit_failure_does_not_publish(self):
        samples = iter((0, 1024 * 1024 * 1024))
        with self.assertRaisesRegex(PackedDiagnosticError, "resource gate"):
            self._run(rss_probe=lambda: next(samples))
        self.assertFalse(self.output.exists())

    def test_close_zero_mmap_and_windows_rename_probe(self):
        result = self._run()
        self.assertEqual(result["packed_backend"]["open_mmaps_after_close"], 0)
        self.assertTrue(result["packed_backend"]["windows_rename_probe_passed"])
        self.assertEqual(len(self.fixture["rename_calls"]), 1)

    def test_no_replace_atomic_publication(self):
        def competitor():
            self.output.write_text("competitor", "utf-8")

        with self.assertRaisesRegex(PackedDiagnosticError, "concurrent"):
            self._run(before_publish_hook=competitor)
        self.assertEqual(self.output.read_text("utf-8"), "competitor")

    def test_loader_receives_full_record_code_axis_and_is_reauthenticated(self):
        calls = []

        def strict_loader(manifest_path, **kwargs):
            identities = kwargs["record_identities"]
            durations = kwargs["record_durations_seconds"]
            expected = kwargs["expected_record_indices"]
            self.assertEqual(len(identities), 20)
            self.assertEqual(identities[0], ("p0", "r0"))
            self.assertEqual(identities[19], ("p19", "r19"))
            self.assertEqual(len(durations), 20)
            self.assertEqual(durations["r3"], 70.0)
            self.assertEqual(max(expected), 19)
            calls.append(kwargs)
            return self.fixture["loader"](manifest_path, **kwargs)

        result = self._run(packed_loader=strict_loader)
        self.assertEqual(len(calls), 2)
        self.assertGreaterEqual(result["source_authentication"]["initial_packed_auth_seconds"], 0)
        self.assertGreaterEqual(result["source_authentication"]["final_packed_auth_seconds"], 0)
        self.assertEqual(len(self.fixture["sources"]), 2)
        self.assertTrue(all(source.closed for source in self.fixture["sources"]))

    def test_rss_sampling_starts_before_initial_auth_and_covers_final_auth(self):
        samples = []
        loader_observations = []

        def probe():
            samples.append(len(samples) + 1)
            return samples[-1]

        def observed_loader(manifest_path, **kwargs):
            loader_observations.append(len(samples))
            return self.fixture["loader"](manifest_path, **kwargs)

        self._run(rss_probe=probe, packed_loader=observed_loader)
        self.assertEqual(len(loader_observations), 2)
        self.assertGreaterEqual(loader_observations[0], 1)
        self.assertGreater(loader_observations[1], loader_observations[0])

    def test_official_model_uses_formal_default_architecture(self):
        model = _official_model()
        self.assertEqual(model.config.width, 24)
        self.assertEqual(model.config.depths, (2, 2, 2))
        self.assertEqual(model.config.expansion, 4)

    def test_every_resource_limit_is_fail_closed(self):
        cases = (
            ("parameters", {"max_parameters": 1}),
            ("activation", {"max_activation_upper_bound_bytes": 1}),
            ("throughput", {"min_candidates_per_second": 1e30}),
            ("open mmap", {"max_open_mmaps": 5}),
        )
        for name, override in cases:
            with self.subTest(name=name):
                config = PackedDiagnosticConfig(
                    outer_fold=2,
                    train_candidates=4,
                    held_candidates=3,
                    batch_size=2,
                    **override,
                )
                with self.assertRaisesRegex(PackedDiagnosticError, name):
                    self._run(config=config)
                self.assertFalse(self.output.exists())

    def test_auxiliary_and_backend_mmaps_are_closed_before_rename(self):
        def rename_probe(path: Path):
            self.assertTrue(all(source.open_mmap_count == 0 for source in self.fixture["sources"]))
            return self.fixture["rename_probe"](path)

        result = self._run(rename_probe=rename_probe)
        self.assertEqual(result["packed_backend"]["aux_open_mmaps_after_close"], 0)
        self.assertEqual(result["packed_backend"]["open_mmaps_after_close"], 0)

    def test_output_rename_failure_cleans_owner_staging(self):
        with mock.patch(
            "Seizure_Detection.benchmark_tusz_convnext1d_packed_diagnostic.os.rename",
            side_effect=OSError("injected publish failure"),
        ):
            with self.assertRaisesRegex(PackedDiagnosticError, "publication failed"):
                self._run(rename_probe=lambda _path: True)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob("resource.json.building-*")), [])

    def test_dataset_uses_only_official_bounded_slice_api(self):
        self._run()
        source = self.fixture["sources"][0]
        self.assertGreater(len(source.slice_calls), 0)
        for identity, start, stop in source.slice_calls:
            self.assertGreater(stop, start)
            self.assertLessEqual(stop - start, 3000)
            self.assertLessEqual(stop, source.signals[identity].shape[1])
        self.assertTrue(all(stop == 50 for _, _, stop in source.slice_calls))

    def test_packed_union_must_equal_all_outer_held_candidate_union(self):
        packed_path = self.fixture["packed"] / "record_code.npy"
        codes = np.load(packed_path, allow_pickle=False)
        np.save(packed_path, codes[codes != 2], allow_pickle=False)
        manifest_path = self.fixture["packed"] / "packed_signal_manifest.json"
        manifest = json.loads(manifest_path.read_text("utf-8"))
        descriptor = manifest["index_columns"]["record_code"]
        descriptor["sha256"] = _sha(packed_path)
        descriptor["size_bytes"] = packed_path.stat().st_size
        descriptor["shape"] = [int(codes.size - 1)]
        manifest["record_count"] = int(codes.size - 1)
        manifest["artifacts_sha256"]["record_code.npy"] = descriptor["sha256"]
        _json(manifest_path, manifest)
        self.fixture["packed_sha"] = _sha(manifest_path)
        with self.assertRaisesRegex(PackedDiagnosticError, "held candidate union"):
            self._run()
        self.assertFalse(self.output.exists())

    def test_sampler_peak_is_locked_and_monotonic_under_concurrency(self):
        sampler = _Sampler(lambda: 0)
        self.assertTrue(hasattr(sampler, "_lock"))
        barrier = threading.Barrier(8)
        local = threading.local()

        def probe():
            barrier.wait(timeout=2)
            return local.value

        sampler.probe = probe

        def worker(value):
            local.value = value
            sampler.sample()

        threads = [threading.Thread(target=worker, args=(value,)) for value in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=3)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(sampler.peak, 7)

    def test_rename_probe_precedes_final_authentication(self):
        self._run()
        self.assertEqual(self.fixture["events"], ["auth", "rename", "auth"])

    def test_seed_controls_model_hash_and_restores_global_rng_state(self):
        torch_before = torch.random.get_rng_state().clone()
        numpy_before = np.random.get_state()
        python_before = random.getstate()

        def run_seed(seed):
            result = self._run(
                config=PackedDiagnosticConfig(
                    outer_fold=2,
                    train_candidates=4,
                    held_candidates=3,
                    batch_size=2,
                    seed=seed,
                )
            )
            self.output.unlink()
            return result["model"]["initial_model_sha256"]

        first = run_seed(42)
        second = run_seed(42)
        third = run_seed(43)
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertTrue(torch.equal(torch_before, torch.random.get_rng_state()))
        self.assertEqual(numpy_before[0], np.random.get_state()[0])
        np.testing.assert_array_equal(numpy_before[1], np.random.get_state()[1])
        self.assertEqual(python_before, random.getstate())

    def test_reproducibility_and_timing_evidence_is_complete(self):
        result = self._run()
        model = result["model"]
        self.assertEqual(
            set(model["model_config"]),
            {
                "channels", "sample_rate_hz", "history_seconds", "local_seconds",
                "width", "depths", "kernel_size", "expansion", "dropout",
            },
        )
        self.assertEqual(model["initial_model_sha256"], model["final_model_sha256"])
        code = result["code_provenance"]
        self.assertEqual(len(code["benchmark_script_sha256"]), 64)
        self.assertEqual(len(code["convnext1d_source_sha256"]), 64)
        self.assertTrue(code["torch_version"])
        self.assertGreaterEqual(result["timing"]["backward_seconds"], 0)
        self.assertGreaterEqual(result["timing"]["total_measured_seconds"], 0)
        resource = result["resource"]
        self.assertEqual(
            resource["sampled_peak_rss_delta_bytes"],
            max(0, resource["sampled_peak_rss_bytes"] - resource["rss_start_bytes"]),
        )

    def test_staging_write_failure_cleans_owner_file(self):
        with mock.patch(
            "Seizure_Detection.benchmark_tusz_convnext1d_packed_diagnostic.os.fsync",
            side_effect=OSError("injected write failure"),
        ):
            with self.assertRaisesRegex(PackedDiagnosticError, "publication failed"):
                self._run()
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob("resource.json.building-*")), [])


if __name__ == "__main__":
    unittest.main()
