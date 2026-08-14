import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import runpy
import subprocess
import sys
import tempfile
import threading

import numpy as np

import pytest

from Seizure_Detection import benchmark_tusz_nested_oof_v16 as benchmark_cli
from Seizure_Detection import train_tusz_nested_oof_v16 as formal_cli
from Seizure_Detection.optimized_pipeline import nested_oof_v16
from Seizure_Detection.optimized_pipeline.nested_oof_v16 import NestedV16Config
from tests.test_tusz_nested_oof_v16 import (
    recording_model_factories,
    synthetic_outer_timeline,
)


def test_formal_and_benchmark_help_expose_only_train_inputs():
    for module in (formal_cli, benchmark_cli):
        parser = module.build_parser()
        help_text = parser.format_help().lower()
        assert "dev" not in help_text
        assert "eval" not in help_text
        assert "historical" not in help_text
        assert "--train-data" in help_text
        assert "--train-durations" in help_text
        assert "--train-events-csv" in help_text


@pytest.mark.parametrize(
    "script_name",
    ("benchmark_tusz_nested_oof_v16.py", "train_tusz_nested_oof_v16.py"),
)
def test_v16_cli_direct_script_help_uses_package_imports(script_name):
    script = Path(__file__).parents[1] / "Seizure_Detection" / script_name

    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    help_text = result.stdout.lower()
    assert "--train-data" in help_text
    assert "dev" not in help_text
    assert "eval" not in help_text


@pytest.mark.parametrize(
    "mode", ("__prepare_outer_folds__", "__run_outer_fold__")
)
def test_v16_private_worker_modes_have_direct_script_help(mode):
    script = Path(__file__).parents[1] / "Seizure_Detection" / "train_tusz_nested_oof_v16.py"

    result = subprocess.run(
        [sys.executable, str(script), mode, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    help_text = result.stdout.lower()
    assert "--outer-fold-staging" in help_text
    assert "--expected-input-token" in help_text
    assert ("--outer-fold outer_fold" in help_text) is (
        mode == "__run_outer_fold__"
    )
    assert "dev" not in help_text
    assert "eval" not in help_text


def test_public_help_does_not_expose_private_worker_modes():
    help_text = formal_cli.build_parser().format_help()
    assert "__prepare_outer_folds__" not in help_text
    assert "__run_outer_fold__" not in help_text


def test_formal_script_mode_deferred_factories_share_package_pipeline_types():
    script = Path(__file__).parents[1] / "Seizure_Detection" / "train_tusz_nested_oof_v16.py"

    scope = runpy.run_path(str(script), run_name="v16_cli_script_import")

    assert scope["WindowBatch"] is nested_oof_v16.WindowBatch
    assert scope["_real_model_factories"]() is not None


def test_formal_cli_rejects_nonempty_output_without_deleting_user_file(tmp_path):
    output = tmp_path / "result"
    output.mkdir()
    owned = output / "owned.txt"
    owned.write_text("user", encoding="utf-8")

    with pytest.raises(ValueError, match="not empty"):
        formal_cli.validate_output_directory(output)

    assert owned.read_text(encoding="utf-8") == "user"


def test_benchmark_parser_has_no_formal_output_directory():
    destinations = {action.dest for action in benchmark_cli.build_parser()._actions}
    assert "outer_fold" in destinations
    assert "benchmark_output" in destinations
    assert "output_dir" not in destinations


def _synthetic_combined(accepted):
    checks = {"nested_gate": accepted, "all": accepted}
    held = {fold: [f"patient-{fold}"] for fold in range(5)}
    audits = {
        fold: [{
            "component": "v11_outer_final",
            "training_patients": [f"patient-{other}" for other in range(5) if other != fold],
            "scored_patients": held[fold],
        }]
        for fold in range(5)
    }
    return {
        "acceptance_checks": checks,
        "stable_selection": {
            "continuous": {"name": "identity"},
            "tier30": {
                "model_candidate": "baseline_sampler",
                "threshold": 0.84,
                "window_seconds": 90,
                "k_seconds": 90,
            },
        },
        "source_indices": np.arange(5),
        "outer_fold": np.arange(5),
        "patient_ids": np.array([f"patient-{value}" for value in range(5)]),
        "record_ids": np.array([f"record-{value}" for value in range(5)]),
        "starts_seconds": np.zeros(5),
        "continuous_prediction": np.zeros(5),
        "tier10_probability": np.zeros(5),
        "tier30_probability": np.zeros(5),
        "tier90_probability": np.zeros(5),
        "folds": [{"outer_fold": fold, "isolation_pass": True} for fold in range(5)],
        "fit_audits": {fold: _complete_task5_audits_for_fold(fold) for fold in range(5)},
        "isolation_pass": True,
        "per_patient_metrics": [],
        "continuous": {"mae": 0.0, "bias": 0.0},
        "tier10": {"sensitivity": 1.0, "false_per_hour": 0.0},
        "tier30": {"sensitivity": 1.0, "false_per_hour": 0.0},
        "tier90": {"sensitivity": None, "false_per_hour": 0.0},
    }


def _synthetic_args(tmp_path):
    input_root = tmp_path.parent / f"{tmp_path.name}-inputs"
    input_root.mkdir(exist_ok=True)
    paths = []
    for name in ("train.npz", "durations.json", "events.csv"):
        path = input_root / name
        path.write_bytes(name.encode("ascii"))
        paths.append(str(path))
    return argparse.Namespace(
        train_data=paths[0],
        train_durations=paths[1],
        train_events_csv=paths[2],
        output_dir=str(tmp_path),
        random_state=42,
        n_estimators=1,
        max_depth=1,
        inference_chunk_rows=16,
        _registered_formal_output_directory=str(tmp_path),
    )


def _patch_isolated_nested(monkeypatch, outcome, manifest=None):
    """Adapt legacy formal-run fixtures to the isolated OOF boundary."""
    manifest = {"outer_folds": []} if manifest is None else manifest

    def isolated(args, unused_monitor):
        input_token = formal_cli._worker_input_token(args)
        manifest_token = formal_cli._manifest_token(manifest)
        staging = Path(args.output_dir).resolve() / ".outer-fold-staging"
        transactions = {
            "prepare": {
                "format_version": 1,
                "input_token": input_token,
                "manifest_token": manifest_token,
                "resource": {"peak_rss_bytes": 0, "sample_count": 0},
                "payload": {
                    "path": str((staging / "prepare.json").resolve()),
                    "size_bytes": 1,
                    "sha256": "1" * 64,
                },
            },
            "folds": [
                {
                    "format_version": 1,
                    "outer_fold": fold,
                    "identity": {
                        "input_token": input_token,
                        "manifest_token": manifest_token,
                    },
                    "resource": {"peak_rss_bytes": 0, "sample_count": 0},
                    "payloads": {
                        "npz": {
                            "path": str((staging / f"fold_{fold}.npz").resolve()),
                            "size_bytes": 1,
                            "sha256": "2" * 64,
                        },
                        "json": {
                            "path": str((staging / f"fold_{fold}.json").resolve()),
                            "size_bytes": 1,
                            "sha256": "3" * 64,
                        },
                    },
                }
                for fold in range(5)
            ],
        }
        combined = outcome() if callable(outcome) else outcome
        if isinstance(combined, dict):
            combined = copy.deepcopy(combined)
            combined["isolated_worker_transactions"] = transactions
        return combined, {
            "manifest": manifest,
            "manifest_token": manifest_token,
        }

    monkeypatch.setattr(formal_cli, "_run_isolated_nested_oof", isolated)


class _FakeModel:
    def save_model(self, path):
        Path(path).write_bytes(b"fake-model")


def test_rejected_nested_run_writes_all_diagnostics_before_returning(tmp_path, monkeypatch):
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda args: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(False))
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())

    assert formal_cli.run(_synthetic_args(tmp_path)) == 1

    expected = {
        "patient_fold_manifest.json",
        "nested_oof_continuous_predictions.npz",
        "nested_oof_tier_probabilities.npz",
        "nested_oof_selection.json",
        "nested_oof_metrics.json",
        "per_fold_metrics.csv",
        "per_patient_metrics.csv",
        "continuous_calibration.json",
        "frozen_protocol.json",
        "run_manifest.json",
    }
    assert expected <= {path.name for path in tmp_path.iterdir()}
    assert not list(tmp_path.glob("*.ubj"))
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((tmp_path / "frozen_protocol.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rejected_on_nested_train_oof"
    assert manifest["accepted"] is False
    assert protocol["status"] == manifest["status"]
    assert protocol["access_audit"] == {
        "dev_loaded": False,
        "eval_loaded": False,
        "historical_metrics_loaded": False,
    }


def test_accepted_nested_run_fits_and_saves_models_only_after_all_gates(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda args: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(
        monkeypatch, lambda: calls.append("nested") or _synthetic_combined(True)
    )
    monkeypatch.setattr(
        formal_cli,
        "fit_final_models",
        lambda *args, **kwargs: calls.append("fit") or {
            "tier10_classifier.ubj": _FakeModel(),
            "tier30_classifier.ubj": _FakeModel(),
            "tier90_classifier.ubj": _FakeModel(),
            "direct_burden_regressor.ubj": _FakeModel(),
        },
    )
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())

    assert formal_cli.run(_synthetic_args(tmp_path)) == 0
    assert calls == ["nested", "fit"]
    assert len(list(tmp_path.glob("*.ubj"))) == 4
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "accepted_on_nested_train_oof"
    assert manifest["accepted"] is True


def _base_frozen_protocol(tmp_path):
    groups = {}
    group_names = {
        "inputs": formal_cli._INPUT_NAMES,
        "fold_manifest": {"patient_fold_manifest.json"},
        "environment": {"environment_versions.json"},
        "outputs": formal_cli._OUTPUT_NAMES,
        "models": set(),
    }
    for group, names in group_names.items():
        groups[group] = {}
        for name in names:
            path = (
                tmp_path / group / name
                if group == "inputs"
                else tmp_path / name
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            if name in {
                "nested_oof_continuous_predictions.npz",
                "nested_oof_tier_probabilities.npz",
            }:
                identity = {
                    "source_indices": np.arange(5, dtype=np.int64),
                    "outer_fold": np.arange(5, dtype=np.int64),
                    "patient_ids": np.asarray([f"patient-{fold}" for fold in range(5)]),
                    "record_ids": np.asarray([f"record-{fold}" for fold in range(5)]),
                    "starts_seconds": np.zeros(5, dtype=np.float64),
                }
                prediction = (
                    {"continuous_prediction": np.zeros(5, dtype=np.float32)}
                    if name.startswith("nested_oof_continuous")
                    else {
                        "tier10_probability": np.zeros(5, dtype=np.float32),
                        "tier30_probability": np.zeros(5, dtype=np.float32),
                        "tier90_probability": np.zeros(5, dtype=np.float32),
                    }
                )
                np.savez_compressed(path, **identity, **prediction)
            else:
                path.write_bytes(name.encode("ascii"))
            groups[group][name] = formal_cli.stream_fingerprint(path)
    root = Path(formal_cli.__file__).resolve().parent
    groups["source"] = {
        relative: formal_cli.stream_fingerprint(root / relative)
        for relative in formal_cli._SOURCE_DEPENDENCIES
    }
    protocol = {
        "format_version": 1,
        "accepted": False,
        "groups": groups,
        "runtime_seconds": 1.0,
        "peak_rss_bytes": 123,
        "candidate_protocol": formal_cli._candidate_protocol(),
        "fit_isolation_audits": [
            {
                "outer_fold": fold,
                "isolation_pass": True,
                "held_patients": [f"held-{fold}"],
                "fit_audits": [{
                    "component": "v11_outer_final",
                    "training_patients": [f"held-{other}" for other in range(5) if other != fold],
                    "scored_patients": [f"held-{fold}"],
                }],
            }
            for fold in range(5)
        ],
        "access_audit": {"dev_loaded": False, "eval_loaded": False, "historical_metrics_loaded": False},
    }
    protocol["artifact_paths"] = {
        group: {name: item["path"] for name, item in values.items()}
        for group, values in groups.items()
    }
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    return protocol


@pytest.mark.parametrize("group", ["source", "inputs", "fold_manifest", "environment", "outputs", "models"])
def test_frozen_protocol_rejects_each_tampered_group(tmp_path, group):
    protocol = _frozen_protocol(tmp_path)
    assert formal_cli.verify_frozen_protocol(protocol) is True
    if group == "models":
        model = tmp_path / "unexpected.ubj"
        model.write_bytes(b"unexpected")
        protocol["groups"]["models"][model.name] = formal_cli.stream_fingerprint(model)
        protocol["freeze_token"] = formal_cli.freeze_token(protocol)
        assert formal_cli.verify_frozen_protocol(protocol) is False
        return
    item = next(iter(protocol["groups"][group].values()))
    if group == "source":
        copied = tmp_path / "tampered-source-copy.py"
        copied.write_bytes(b"tampered")
        item.update(formal_cli.stream_fingerprint(copied))
        protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    else:
        Path(item["path"]).write_bytes(b"tampered")
    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_frozen_protocol_rejects_payload_token_and_access_audit_tamper(tmp_path):
    protocol = _frozen_protocol(tmp_path)
    changed = copy.deepcopy(protocol)
    changed["groups"]["environment"]["environment_versions.json"]["sha256"] = "0" * 64
    assert formal_cli.verify_frozen_protocol(changed) is False
    changed = copy.deepcopy(protocol)
    changed["freeze_token"] = "0" * 64
    assert formal_cli.verify_frozen_protocol(changed) is False
    changed = copy.deepcopy(protocol)
    changed["access_audit"]["dev_loaded"] = True
    changed["freeze_token"] = formal_cli.freeze_token(changed)
    assert formal_cli.verify_frozen_protocol(changed) is False


def test_stream_fingerprint_hashes_more_than_four_mib_without_path_read_bytes(tmp_path, monkeypatch):
    path = tmp_path / "large.bin"
    content = b"0123456789abcdef" * (300 * 1024)
    path.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(AssertionError("read_bytes forbidden")))

    fingerprint = formal_cli.stream_fingerprint(path)

    assert fingerprint["size_bytes"] > 4 * 1024 * 1024
    assert fingerprint["sha256"] == expected


class _ProbabilityModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.full(features.shape[0], self.value)

    def predict_proba(self, features):
        positive = np.full(features.shape[0], self.value)
        return np.column_stack((1.0 - positive, positive))


def test_fit_final_models_calls_baseline_factory_once_and_episode_replaces_only_tier30(monkeypatch):
    calls = []
    baseline = {name: _ProbabilityModel(value) for name, value in (("tier10", 0.8), ("tier30", 0.5), ("tier90", 0.2))}
    episode = {name: _ProbabilityModel(value) for name, value in (("tier10", 0.7), ("tier30", 0.6), ("tier90", 0.1))}

    class _Calibrator:
        def fit(self, probability, labels):
            return self

        def transform(self, probability):
            return np.asarray(probability)

    factories = formal_cli.ModelFactories(
        fit_v11_oof=lambda batch, labels, fold_ids, config: (np.full(batch.size, 0.4), []),
        fit_v11_final=lambda batch, labels, config: _ProbabilityModel(0.4),
        score_v11=lambda model, batch, config: model.predict(batch.features),
        make_calibrator=_Calibrator,
        fit_continuous=lambda features, target, patient_ids, config: _ProbabilityModel(0.25),
        fit_tier=lambda features, target, patient_ids, sampler, config: calls.append(sampler) or (baseline if sampler == "baseline_sampler" else episode),
    )
    monkeypatch.setattr(formal_cli, "_real_model_factories", lambda: factories)
    monkeypatch.setattr(formal_cli, "_final_training_arrays", lambda inputs, combined, config: {
        "continuous_features": np.zeros((8, 13)),
        "tier_features": np.zeros((8, 13)),
        "target": np.array([0.2, 0.4, 0.2, 0.4, 0.5, 0.7, 0.9, 1.0]),
        "patient_ids": np.array(["p"] * 8),
        "tier30_episode_indices": np.array([1, 2, 3, 4]),
    })
    combined = {
        "stable_selection": {
            "continuous": {"name": "intercept_only"},
            "tier30": {"model_candidate": "episode_hard_negative_sampler"},
        },
        "continuous_prediction": np.array([0.1, 0.2, 0.1, 0.3, 0.4, 0.6, 0.8, 0.9]),
    }

    models = formal_cli.fit_final_models(combined, {"batch": object()}, formal_cli.NestedV16Config())

    assert calls == ["baseline_sampler", "episode_hard_negative_sampler"]
    assert models["tier10_classifier.ubj"] is baseline["tier10"]
    assert models["tier30_classifier.ubj"] is episode["tier30"]
    assert models["tier90_classifier.ubj"] is baseline["tier90"]
    assert models["direct_burden_regressor.ubj"].value == 0.25
    assert combined["final_calibration"] == {"name": "intercept_only", "delta": pytest.approx(0.1125)}


def test_final_training_arrays_mines_episode_from_cross_fitted_baseline(monkeypatch):
    from Seizure_Detection.optimized_pipeline.contracts import WindowBatch

    batch = WindowBatch(
        features=np.zeros((8, 2)), labels=np.array([0, 1] * 4),
        patient_ids=np.array([f"p{i // 2}" for i in range(8)]),
        record_ids=np.array([f"r{i // 2}" for i in range(8)]),
        starts_seconds=np.array([0, 1] * 4, dtype=float),
        window_seconds=1.0, feature_schema_id="synthetic",
    )
    calls = []
    factories = formal_cli.ModelFactories(
        fit_v11_oof=lambda batch, labels, fold_ids, config: (np.full(batch.size, 0.4), []),
        fit_v11_final=lambda *args: None,
        score_v11=lambda *args: None,
        make_calibrator=lambda: type("C", (), {"fit": lambda self, x, y: self, "transform": lambda self, x: x})(),
        fit_continuous=lambda *args: None,
        fit_tier=lambda features, target, patients, sampler, config: calls.append(sampler) or {
            name: _ProbabilityModel(value) for name, value in (("tier10", 0.8), ("tier30", 0.5), ("tier90", 0.2))
        },
    )
    monkeypatch.setattr(formal_cli, "_real_model_factories", lambda: factories)
    monkeypatch.setattr(formal_cli, "row_fold_ids", lambda patients, assignment: np.array([0, 0, 1, 1, 2, 2, 3, 3]))
    monkeypatch.setattr(formal_cli, "_full_train_targets_and_features", lambda *args: {
        "continuous_features": np.zeros((8, 13)), "tier_features": np.zeros((8, 13)),
        "target": np.linspace(0.0, 0.7, 8), "raw_probability": np.full(8, 0.4),
    }, raising=False)
    monkeypatch.setattr(formal_cli, "fit_candidate_tier_probabilities", lambda *args: calls.append("cross_fitted_baseline") or (np.column_stack((np.full(8, 0.8), np.full(8, 0.6), np.full(8, 0.2))), []))
    monkeypatch.setattr(formal_cli, "episode_hard_negative_indices", lambda *args, **kwargs: (np.array([1, 2]), {}))

    arrays = formal_cli._final_training_arrays(
        {"batch": batch, "events": [], "durations": {}, "fold_manifest": {"outer_assignment": {}}},
        {"stable_selection": {"tier30": {"model_candidate": "episode_hard_negative_sampler"}}},
        formal_cli.NestedV16Config(),
    )

    assert calls == ["cross_fitted_baseline"]
    assert arrays["tier30_episode_indices"].tolist() == [1, 2]


def _benchmark_args(tmp_path):
    return argparse.Namespace(
        train_data="unused-train.npz",
        train_durations="unused-durations.json",
        train_events_csv="unused-events.csv",
        outer_fold=2,
        benchmark_output=str(tmp_path / "benchmark.json"),
        random_state=42,
        n_estimators=1,
        max_depth=1,
        inference_chunk_rows=16,
    )


def test_benchmark_runs_exactly_one_outer_fold_and_never_combines_or_fits_final(tmp_path, monkeypatch):
    calls = []
    inputs = {"batch": object(), "events": [], "durations": {}, "fold_manifest": {"outer_folds": [{}, {}, {}, {}, {}]}}
    monkeypatch.setattr(benchmark_cli, "validate_train_inputs", lambda args: inputs)
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: type("P", (), {"Process": lambda self=None: type("Process", (), {"memory_info": lambda self: type("M", (), {"rss": 123})()})()})())
    monkeypatch.setattr(benchmark_cli, "run_outer_fold", lambda *args: calls.append(args[4]) or type("R", (), {"outer_source_indices": np.array([1, 2]), "fit_audits": [{"component": "v11", "model_fits": 3}]})())
    monkeypatch.setattr(benchmark_cli, "combine_outer_fold_results", lambda *args: (_ for _ in ()).throw(AssertionError("benchmark must not combine gates")), raising=False)
    monkeypatch.setattr(benchmark_cli, "fit_final_models", lambda *args: (_ for _ in ()).throw(AssertionError("benchmark must not fit final")), raising=False)

    assert benchmark_cli.run(_benchmark_args(tmp_path)) == 0

    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert calls == [2]
    assert report["status"] == "resource_benchmark_only"
    assert report["outer_fold"] == 2
    assert report["rows_scored"] == 2
    assert report["models_fitted"] == 3
    assert report["peak_rss_bytes"] == 123
    assert report["dev_loaded"] is False
    assert report["eval_loaded"] is False


def test_benchmark_rejects_missing_psutil_before_validation_or_training(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: (_ for _ in ()).throw(RuntimeError("psutil required")))
    monkeypatch.setattr(benchmark_cli, "validate_train_inputs", lambda args: calls.append("validate"))
    monkeypatch.setattr(benchmark_cli, "run_outer_fold", lambda *args: calls.append("train"))

    with pytest.raises(RuntimeError, match="psutil required"):
        benchmark_cli.run(_benchmark_args(tmp_path))

    assert calls == []
    assert not (tmp_path / "benchmark.json").exists()


def test_benchmark_rejects_existing_output_without_overwrite(tmp_path):
    args = _benchmark_args(tmp_path)
    output = Path(args.benchmark_output)
    output.write_text("owned", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        benchmark_cli.validate_benchmark_output(output)
    assert output.read_text(encoding="utf-8") == "owned"


def test_source_dependency_closure_includes_dynamic_and_transitive_training_modules():
    root = Path(formal_cli.__file__).resolve().parent
    relatives = {path.relative_to(root).as_posix() for path in formal_cli.source_dependency_paths()}
    assert {
        "train_tusz_nested_oof_v16.py",
        "benchmark_tusz_nested_oof_v16.py",
        "optimized_pipeline/__init__.py",
        "optimized_pipeline/features.py",
        "optimized_pipeline/nested_oof_v16.py",
        "optimized_pipeline/nested_validation.py",
        "optimized_pipeline/continuous_calibration.py",
        "optimized_pipeline/tier_evidence.py",
        "train_tusz_oof_hard_negatives.py",
        "train_tusz_direct_burden_regression.py",
        "train_tusz_tiered_burden_heads.py",
        "train_tusz_tiered_burden_persistence.py",
        "optimized_pipeline/enhanced_features.py",
        "optimized_pipeline/modeling.py",
        "optimized_pipeline/postprocessing.py",
        "optimized_pipeline/metrics.py",
        "optimized_pipeline/selection.py",
    } <= relatives


@pytest.mark.parametrize("field", ["runtime_seconds", "peak_rss_bytes", "candidate_protocol", "fit_isolation_audits"])
def test_frozen_protocol_rejects_missing_required_execution_contract_even_with_new_token(tmp_path, field):
    protocol = _frozen_protocol(tmp_path)
    protocol.update({
        "runtime_seconds": 1.0,
        "peak_rss_bytes": 123,
        "candidate_protocol": formal_cli._candidate_protocol(),
        "fit_isolation_audits": [{"outer_fold": 0, "fit_patients": ["p1"], "held_patients": ["p2"]}],
    })
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    del protocol[field]
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_benchmark_counts_actual_factory_fits_and_records_resource_samples(tmp_path, monkeypatch):
    class Calibrator:
        def fit(self, *unused):
            return self

    base = formal_cli.ModelFactories(
        fit_v11_oof=lambda *args: object(),
        fit_v11_final=lambda *args: object(),
        score_v11=lambda *args: None,
        make_calibrator=lambda: Calibrator(),
        fit_continuous=lambda *args: object(),
        fit_tier=lambda *args: {"tier10": object(), "tier30": object(), "tier90": object()},
    )
    inputs = {"batch": object(), "events": [], "durations": {}, "fold_manifest": {}}
    monkeypatch.setattr(benchmark_cli, "validate_train_inputs", lambda args: inputs)
    monkeypatch.setattr(benchmark_cli, "_real_model_factories", lambda: base)
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: type("P", (), {
        "Process": lambda self=None: type("Process", (), {"memory_info": lambda self: type("M", (), {"rss": 321})()})()
    })())

    def exercise(*args):
        factories = args[-1]
        factories.fit_v11_oof(None, None, np.array([0, 0, 1, 1]), None)
        factories.fit_v11_final(None, None, None)
        factories.make_calibrator().fit(None, None)
        factories.fit_continuous(None, None, None, None)
        factories.fit_tier(None, None, None, None, None)
        return type("R", (), {"outer_source_indices": np.arange(7), "fit_audits": []})()

    monkeypatch.setattr(benchmark_cli, "run_outer_fold", exercise)
    assert benchmark_cli.run(_benchmark_args(tmp_path)) == 0
    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert report["models_fitted"] == 8
    assert report["model_fit_details"] == {"calibrator": 1, "continuous": 1, "tier": 3, "v11_final": 1, "v11_oof": 2}
    assert report["resource_sample_count"] >= 3
    assert {"before_validation", "before_outer_fold", "after_outer_fold"} <= set(report["resource_boundaries"])
    assert report["temporary_sample_count"] >= 3
    assert report["temporary_bytes"] == max(sample["bytes"] for sample in report["temporary_samples"])


def test_counting_calibrator_returns_underlying_fitted_calibrator():
    class Calibrator:
        def fit(self, *unused):
            return self

    sampler = type("Sampler", (), {"sample": lambda self, boundary: 0})()
    counter = {"calibrator": 0}
    wrapped = benchmark_cli._CountingCalibrator(Calibrator(), counter, sampler)

    fitted = wrapped.fit(None, None)

    assert type(fitted) is Calibrator
    assert counter["calibrator"] == 1
    json.dumps({"calibrator": vars(fitted)})


def test_benchmark_fit_audit_summary_is_json_safe_and_compact():
    audits = [
        {"component": "v11_inner_oof", "model": object(), "fit_source_indices": list(range(1000))},
        {"component": "v11_inner_oof", "model": object(), "fit_source_indices": list(range(1000))},
        {"component": "tier_outer_final", "model": object(), "fit_source_indices": list(range(1000))},
    ]

    summary = benchmark_cli._fit_audit_summary(audits)

    assert summary == {
        "audit_count": 3,
        "component_counts": {
            "tier_outer_final": 1,
            "v11_inner_oof": 2,
        },
        "components": ["tier_outer_final", "v11_inner_oof"],
    }
    json.dumps(summary, allow_nan=False)


def test_accepted_run_writes_verifiable_complete_protocol(tmp_path, monkeypatch):
    train_files = []
    for name in ("train.npz", "durations.json", "events.csv"):
        path = tmp_path / name
        path.write_bytes(name.encode("ascii"))
        train_files.append(path)
    output = tmp_path / "formal"
    args = _synthetic_args(output)
    args.train_data, args.train_durations, args.train_events_csv = map(str, train_files)
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(True))
    monkeypatch.setattr(formal_cli, "fit_final_models", lambda *args, **kwargs: {
        name: _FakeModel() for name in (
            "tier10_classifier.ubj", "tier30_classifier.ubj", "tier90_classifier.ubj", "direct_burden_regressor.ubj"
        )
    })
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())

    assert formal_cli.run(args) == 0
    protocol = json.loads((output / "frozen_protocol.json").read_text(encoding="utf-8"))
    assert set(protocol["groups"]) == {"source", "inputs", "fold_manifest", "environment", "outputs", "models"}
    assert len(protocol["groups"]["models"]) == 4
    assert protocol["command"]
    assert formal_cli.verify_frozen_protocol(protocol) is True


def test_accepted_run_writes_final_delta_after_retraining(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(True))

    def fit(combined, inputs, config):
        combined["final_calibration"] = {"name": "intercept_only", "delta": -0.125}
        return {name: _FakeModel() for name in (
            "tier10_classifier.ubj", "tier30_classifier.ubj", "tier90_classifier.ubj", "direct_burden_regressor.ubj"
        )}

    monkeypatch.setattr(formal_cli, "fit_final_models", fit)
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())
    assert formal_cli.run(args) == 0
    calibration = json.loads((tmp_path / "continuous_calibration.json").read_text(encoding="utf-8"))
    assert calibration == {"name": "intercept_only", "delta": -0.125}


def test_formal_run_rejects_input_changed_during_training_before_final_fit(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})

    def nested(*unused):
        Path(args.train_data).write_bytes(b"changed-during-training")
        return _synthetic_combined(True)

    _patch_isolated_nested(monkeypatch, nested)
    monkeypatch.setattr(formal_cli, "fit_final_models", lambda *args: (_ for _ in ()).throw(AssertionError("must reject before final fit")))
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())
    assert formal_cli.run(args) == 1
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rejected_on_frozen_protocol_drift"
    assert "changed during isolated nested OOF" in manifest["reason"]
    assert not list(tmp_path.glob("*.ubj"))


def test_patient_fold_statistics_use_reference_notifications_not_raw_event_count(monkeypatch):
    from Seizure_Detection.optimized_pipeline.burden import Notification
    from Seizure_Detection.optimized_pipeline.contracts import WindowBatch

    batch = WindowBatch(
        features=np.zeros((4, 2)), labels=np.array([0, 1, 0, 1]),
        patient_ids=np.array(["p1", "p1", "p2", "p2"]),
        record_ids=np.array(["r1", "r1", "r2", "r2"]),
        starts_seconds=np.array([0.0, 1.0, 0.0, 1.0]),
        window_seconds=1.0, feature_schema_id="synthetic",
    )
    references = {
        "tier10": [Notification("r1", 1.0, "tier10", 0.1), Notification("r2", 1.0, "tier10", 0.1)],
        "tier30": [Notification("r1", 1.0, "tier30", 0.3)],
        "tier90": [],
    }
    monkeypatch.setattr(formal_cli, "_reference_notifications", lambda *args: references)
    monkeypatch.setattr(formal_cli, "_training_target", lambda *args: np.zeros(4))

    statistics = formal_cli._patient_fold_statistics(
        batch, {"r1": 2.0, "r2": 2.0}, [], formal_cli.NestedV16Config()
    )

    assert statistics == {
        "p1": {"tier30": 1, "tier10": 1, "seconds": 2.0, "records": 1},
        "p2": {"tier30": 0, "tier10": 1, "seconds": 2.0, "records": 1},
    }


@pytest.mark.parametrize("drift_group", ["inputs", "source"])
def test_final_fit_drift_rejects_without_publishing_models(tmp_path, monkeypatch, drift_group):
    args = _synthetic_args(tmp_path)
    source = tmp_path.parent / f"{tmp_path.name}-source.py"
    source.write_text("approved = True\n", encoding="utf-8")
    monkeypatch.setattr(formal_cli, "source_dependency_paths", lambda: (source,))
    monkeypatch.setattr(
        formal_cli,
        "validate_train_inputs",
        lambda value: {"fold_manifest": {"outer_folds": []}},
    )
    _patch_isolated_nested(monkeypatch, _synthetic_combined(True))

    def drifting_fit(*unused):
        changed = Path(args.train_data) if drift_group == "inputs" else source
        changed.write_text("changed during final fit", encoding="utf-8")
        return {
            name: _FakeModel()
            for name in (
                "tier10_classifier.ubj",
                "tier30_classifier.ubj",
                "tier90_classifier.ubj",
                "direct_burden_regressor.ubj",
            )
        }

    monkeypatch.setattr(formal_cli, "fit_final_models", drifting_fit)
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())

    assert formal_cli.run(args) == 1
    assert not list(tmp_path.glob("*.ubj"))
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rejected_on_frozen_protocol_drift"
    assert drift_group in manifest["reason"]
    assert manifest["access_audit"]["dev_loaded"] is False


def test_model_save_drift_rejects_without_publishing_models(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)
    source = tmp_path.parent / f"{tmp_path.name}-source.py"
    source.write_text("approved = True\n", encoding="utf-8")
    monkeypatch.setattr(formal_cli, "source_dependency_paths", lambda: (source,))
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(True))

    class DriftingModel(_FakeModel):
        def save_model(self, path):
            super().save_model(path)
            source.write_text("changed during model save", encoding="utf-8")

    monkeypatch.setattr(formal_cli, "fit_final_models", lambda *args: {
        name: DriftingModel() for name in (
            "tier10_classifier.ubj", "tier30_classifier.ubj", "tier90_classifier.ubj", "direct_burden_regressor.ubj"
        )
    })
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())

    assert formal_cli.run(args) == 1
    assert not list(tmp_path.glob("*.ubj"))
    assert json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))["status"] == "rejected_on_frozen_protocol_drift"


def test_input_validation_failure_writes_minimal_rejection_manifest(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)
    monkeypatch.setattr(
        formal_cli,
        "_run_isolated_nested_oof",
        lambda *unused: (_ for _ in ()).throw(
            formal_cli.WorkerInputValidationError("identity mismatch")
        ),
    )
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())

    assert formal_cli.run(args) == 1

    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rejected_on_input_validation"
    assert manifest["accepted"] is False
    assert "identity mismatch" in manifest["reason"]
    assert manifest["command"]
    assert manifest["access_audit"] == {
        "dev_loaded": False,
        "eval_loaded": False,
        "historical_metrics_loaded": False,
    }
    assert not list(tmp_path.glob("*.ubj"))


def test_prepare_worker_validation_failure_is_structured_for_parent(
    tmp_path, monkeypatch
):
    manifest = {"outer_folds_count": 5, "outer_folds": []}
    args = _worker_args(tmp_path, manifest)
    monkeypatch.setattr(
        formal_cli,
        "validate_train_inputs",
        lambda value: (_ for _ in ()).throw(ValueError("identity mismatch")),
    )
    monkeypatch.setattr(
        formal_cli, "require_resource_monitor", formal_cli.NullResourceMonitor
    )

    assert formal_cli._run_prepare_worker_entry(args) == 2

    failure = formal_cli._load_worker_failure(
        Path(args.outer_fold_staging), "prepare", args.expected_input_token
    )
    assert failure == {
        "format_version": 1,
        "stage": "prepare",
        "category": "input_validation",
        "error_type": "ValueError",
        "message": "identity mismatch",
        "input_token": args.expected_input_token,
    }


@pytest.mark.parametrize("drift_group", ["inputs", "source"])
def test_deleted_approved_file_is_structured_drift_rejection(tmp_path, monkeypatch, drift_group):
    args = _synthetic_args(tmp_path)
    source = tmp_path.parent / f"{tmp_path.name}-approved.py"
    source.write_text("approved = True\n", encoding="utf-8")
    monkeypatch.setattr(formal_cli, "source_dependency_paths", lambda: (source,))
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})

    def nested(*unused):
        (Path(args.train_data) if drift_group == "inputs" else source).unlink()
        return _synthetic_combined(True)

    _patch_isolated_nested(monkeypatch, nested)
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())
    assert formal_cli.run(args) == 1
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rejected_on_frozen_protocol_drift"
    assert drift_group in manifest["reason"]
    assert manifest["access_audit"]["dev_loaded"] is False
    assert not list(tmp_path.glob("*.ubj"))


def test_hash_time_mutation_is_structured_drift_rejection(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(True))
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())
    real = formal_cli.stream_fingerprint
    baseline_complete = {"value": False}

    def mutate_while_hashing(path, *args, **kwargs):
        if baseline_complete["value"]:
            raise ValueError(f"file changed while hashing: {path}")
        return real(path, *args, **kwargs)

    isolated = formal_cli._run_isolated_nested_oof
    monkeypatch.setattr(
        formal_cli,
        "_run_isolated_nested_oof",
        lambda *values: (
            lambda result: baseline_complete.update(value=True) or result
        )(isolated(*values)),
    )
    monkeypatch.setattr(formal_cli, "stream_fingerprint", mutate_while_hashing)
    assert formal_cli.run(args) == 1
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rejected_on_frozen_protocol_drift"
    assert "hashing" in manifest["reason"]
    assert not list(tmp_path.glob("*.ubj"))


@pytest.mark.parametrize("failed_replace", [2, 3, 4])
def test_model_publication_replace_failure_rolls_back_transaction(tmp_path, monkeypatch, failed_replace):
    args = _synthetic_args(tmp_path)
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(True))
    monkeypatch.setattr(formal_cli, "fit_final_models", lambda *unused: {
        name: _FakeModel() for name in (
            "tier10_classifier.ubj", "tier30_classifier.ubj", "tier90_classifier.ubj", "direct_burden_regressor.ubj"
        )
    })
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())
    real_replace = Path.replace
    calls = {"count": 0}

    def failing_replace(self, target):
        if self.parent.name == ".model-staging":
            calls["count"] += 1
            if calls["count"] == failed_replace:
                raise OSError(f"replace {failed_replace} failed")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", failing_replace)
    assert formal_cli.run(args) == 1
    assert not list(tmp_path.glob("*.ubj"))
    assert not (tmp_path / ".model-staging").exists()
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rejected_on_model_publication"
    assert f"replace {failed_replace} failed" in manifest["reason"]
    assert manifest["access_audit"]["eval_loaded"] is False


def test_formal_monitor_covers_validation_nested_and_rejected_terminal(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)
    events = []

    class Monitor(formal_cli.NullResourceMonitor):
        def start(self):
            events.append("start")
            self.sample("monitor_start")

        def stop(self):
            events.append("stop")
            self.sample("monitor_stop")

    monitor = Monitor()
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: monitor)
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: events.append("validate") or {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(
        monkeypatch, lambda: events.append("nested") or _synthetic_combined(False)
    )
    assert formal_cli.run(args) == 1
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert events == ["start", "nested", "stop"]
    assert manifest["resource_samples"]["boundaries"][0] == "monitor_start"
    assert manifest["resource_samples"]["boundaries"][-1] == "monitor_stop"
    assert manifest["runtime_seconds"] >= 0.0


def _strict_protocol(tmp_path):
    return _complete_frozen_protocol(tmp_path)


def _replace_fold_zero_with_real_audits(protocol, result):
    """Keep the strict five-fold fixture on the same patient universe as Task 5."""
    held = list(result.outer_held_patients)
    all_patients = sorted({
        patient
        for audit in result.fit_audits
        for field in ("training_patients", "scored_patients", "selection_patients")
        for patient in audit.get(field, [])
    } | set(held))
    remaining = [patient for patient in all_patients if patient not in held]
    assert held and len(remaining) >= 4
    replacement_held = [held] + [[patient] for patient in remaining[:3]] + [remaining[3:]]
    protocol["fit_isolation_audits"] = [
        {
            "outer_fold": fold,
            "isolation_pass": True,
            "held_patients": fold_held,
            "fit_audits": (
                result.fit_audits
                if fold == 0
                else [{
                    "component": "v11_outer_final",
                    "training_patients": sorted(set(all_patients) - set(fold_held)),
                    "scored_patients": fold_held,
                }]
            ),
        }
        for fold, fold_held in enumerate(replacement_held)
    ]
    return protocol


@pytest.mark.parametrize("mutation", ["empty", "missing_fold", "false_isolation", "bad_audit", "bad_candidate", "missing_source"])
def test_frozen_protocol_strict_schema_rejects_retokened_mutations(tmp_path, mutation):
    protocol = _strict_protocol(tmp_path)
    assert formal_cli.verify_frozen_protocol(protocol) is True
    if mutation == "empty":
        protocol["fit_isolation_audits"] = []
    elif mutation == "missing_fold":
        protocol["fit_isolation_audits"].pop()
    elif mutation == "false_isolation":
        protocol["fit_isolation_audits"][2]["isolation_pass"] = False
    elif mutation == "bad_audit":
        protocol["fit_isolation_audits"][0]["fit_audits"][0].pop("component")
    elif mutation == "bad_candidate":
        protocol["candidate_protocol"]["tier30_joint_candidate_table"][0]["threshold"] = 0.81
    else:
        protocol["groups"]["source"].pop("optimized_pipeline/features.py")
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_benchmark_binds_python_temp_root_measures_peak_and_restores_environment(tmp_path, monkeypatch):
    args = _benchmark_args(tmp_path)
    before = {name: os.environ.get(name) for name in ("TMP", "TEMP", "TMPDIR")}
    old_cache = tempfile.tempdir
    observed = {}
    inputs = {"batch": object(), "events": [], "durations": {}, "fold_manifest": {}}
    monkeypatch.setattr(benchmark_cli, "validate_train_inputs", lambda value: inputs)
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: type("P", (), {
        "Process": lambda self=None: type("Process", (), {"memory_info": lambda self: type("M", (), {"rss": 321})()})()
    })())

    def runner(*unused):
        observed["root"] = Path(tempfile.gettempdir()).resolve()
        temporary = tempfile.NamedTemporaryFile(delete=False)
        temporary.write(b"x" * 4096)
        temporary.close()
        return type("R", (), {"outer_source_indices": np.arange(3), "fit_audits": []})()

    monkeypatch.setattr(benchmark_cli, "run_outer_fold", runner)
    assert benchmark_cli.run(args) == 0
    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert Path(report["temporary_root"]).resolve() == observed["root"]
    assert report["temporary_before_bytes"] == 0
    assert report["temporary_peak_bytes"] >= 4096
    assert report["temporary_after_bytes"] == 0
    assert report["temporary_sample_count"] >= 3
    assert {name: os.environ.get(name) for name in before} == before
    assert tempfile.tempdir == old_cache


def test_non_protocol_model_program_error_propagates_but_cleans_staging(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(True))
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())

    class BrokenModel(_FakeModel):
        def save_model(self, path):
            super().save_model(path)
            raise AssertionError("model implementation bug")

    monkeypatch.setattr(formal_cli, "fit_final_models", lambda *unused: {
        name: BrokenModel() for name in (
            "tier10_classifier.ubj", "tier30_classifier.ubj", "tier90_classifier.ubj", "direct_burden_regressor.ubj"
        )
    })
    with pytest.raises(AssertionError, match="implementation bug"):
        formal_cli.run(args)
    assert not list(tmp_path.glob("*.ubj"))
    assert not (tmp_path / ".model-staging").exists()


def test_benchmark_periodic_temp_sampling_captures_transient_file(tmp_path, monkeypatch):
    args = _benchmark_args(tmp_path)
    inputs = {"batch": object(), "events": [], "durations": {}, "fold_manifest": {}}
    monkeypatch.setattr(benchmark_cli, "validate_train_inputs", lambda value: inputs)
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: type("P", (), {
        "Process": lambda self=None: type("Process", (), {"memory_info": lambda self: type("M", (), {"rss": 321})()})()
    })())

    def runner(*unused):
        path = Path(tempfile.gettempdir()) / "transient.bin"
        path.write_bytes(b"x" * 8192)
        import time as time_module
        time_module.sleep(0.04)
        path.unlink()
        return type("R", (), {"outer_source_indices": np.arange(1), "fit_audits": []})()

    monkeypatch.setattr(benchmark_cli, "run_outer_fold", runner)
    assert benchmark_cli.run(args) == 0
    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert report["temporary_peak_bytes"] >= 8192
    assert report["temporary_after_bytes"] == 0
    assert report["temporary_sample_count"] > 3


@pytest.mark.parametrize("mutation", [
    "empty_training", "missing_scored", "reused_held", "one_input", "one_output",
    "one_model", "rejected_with_model", "source_copy_path",
])
def test_protocol_exact_sets_paths_and_isolation_reject_retokened_mutation(tmp_path, mutation):
    protocol = _strict_protocol(tmp_path)
    protocol["accepted"] = True
    protocol["status"] = "accepted_on_nested_train_oof"
    model_names = {
        "tier10_classifier.ubj", "tier30_classifier.ubj",
        "tier90_classifier.ubj", "direct_burden_regressor.ubj",
    }
    for name in model_names:
        path = tmp_path / name
        path.write_bytes(name.encode("ascii"))
        protocol["groups"]["models"][name] = formal_cli.stream_fingerprint(path)
    protocol["artifact_paths"] = {
        group: {name: item["path"] for name, item in values.items()}
        for group, values in protocol["groups"].items()
    }
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    if mutation == "empty_training":
        protocol["fit_isolation_audits"][0]["fit_audits"][0]["training_patients"] = []
    elif mutation == "missing_scored":
        del protocol["fit_isolation_audits"][0]["fit_audits"][0]["scored_patients"]
    elif mutation == "reused_held":
        protocol["fit_isolation_audits"][1]["held_patients"] = protocol["fit_isolation_audits"][0]["held_patients"]
    elif mutation == "one_input":
        protocol["groups"]["inputs"] = {"train_data": protocol["groups"]["inputs"]["train_data"]}
    elif mutation == "one_output":
        protocol["groups"]["outputs"] = {"nested_oof_metrics.json": protocol["groups"]["outputs"]["nested_oof_metrics.json"]}
    elif mutation == "one_model":
        protocol["groups"]["models"] = {next(iter(model_names)): next(iter(protocol["groups"]["models"].values()))}
    elif mutation == "rejected_with_model":
        protocol["accepted"] = False
    else:
        name = "optimized_pipeline/features.py"
        source = Path(protocol["groups"]["source"][name]["path"])
        copied = tmp_path / "same-content-features.py"
        shutil.copyfile(source, copied)
        protocol["groups"]["source"][name] = formal_cli.stream_fingerprint(copied)
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_benchmark_temp_tree_skips_file_disappearing_before_stat(tmp_path, monkeypatch):
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    first.write_bytes(b"a" * 3)
    second.write_bytes(b"b" * 5)
    real_stat = Path.stat

    def racing_stat(self, *args, **kwargs):
        if self == first:
            raise FileNotFoundError(str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", racing_stat)
    assert benchmark_cli._temporary_tree_bytes(tmp_path) == 5


def test_benchmark_temp_sampler_thread_error_prevents_success_json(tmp_path, monkeypatch):
    args = _benchmark_args(tmp_path)
    inputs = {"batch": object(), "events": [], "durations": {}, "fold_manifest": {}}
    monkeypatch.setattr(benchmark_cli, "validate_train_inputs", lambda value: inputs)
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: type("P", (), {
        "Process": lambda self=None: type("Process", (), {"memory_info": lambda self: type("M", (), {"rss": 1})()})()
    })())
    calls = {"count": 0}

    def broken_tree(root):
        calls["count"] += 1
        if calls["count"] > 1:
            raise RuntimeError("temp sampler failed")
        return 0

    monkeypatch.setattr(benchmark_cli, "_temporary_tree_bytes", broken_tree)
    monkeypatch.setattr(benchmark_cli, "run_outer_fold", lambda *unused: (__import__("time").sleep(0.03)) or type(
        "R", (), {"outer_source_indices": np.arange(1), "fit_audits": []}
    )())
    with pytest.raises(BaseException) as raised:
        benchmark_cli.run(args)
    assert any("temp sampler failed" in str(error) for error in raised.value.exceptions)
    assert not (tmp_path / "benchmark.json").exists()


def test_benchmark_factory_boundary_captures_sub_interval_temp_file(tmp_path, monkeypatch):
    args = _benchmark_args(tmp_path)
    inputs = {"batch": object(), "events": [], "durations": {}, "fold_manifest": {}}
    monkeypatch.setattr(benchmark_cli, "validate_train_inputs", lambda value: inputs)
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: type("P", (), {
        "Process": lambda self=None: type("Process", (), {"memory_info": lambda self: type("M", (), {"rss": 1})()})()
    })())
    base = formal_cli.ModelFactories(
        fit_v11_oof=lambda *args: None, fit_v11_final=lambda *args: None,
        score_v11=lambda *args: None, make_calibrator=lambda: object(),
        fit_continuous=lambda *args: (Path(tempfile.gettempdir()) / "boundary.bin").write_bytes(b"x" * 4096),
        fit_tier=lambda *args: {"tier10": object(), "tier30": object(), "tier90": object()},
    )
    monkeypatch.setattr(benchmark_cli, "_real_model_factories", lambda: base)

    def runner(*args):
        args[-1].fit_continuous(None, None, None, None)
        (Path(tempfile.gettempdir()) / "boundary.bin").unlink()
        return type("R", (), {"outer_source_indices": np.arange(1), "fit_audits": []})()

    monkeypatch.setattr(benchmark_cli, "run_outer_fold", runner)
    assert benchmark_cli.run(args) == 0
    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert report["temporary_peak_bytes"] >= 4096
    assert report["temporary_sampling"]["interval_ms"] == 10
    assert report["temporary_sampling"]["health"] == "ok"
    assert report["temporary_sampling"]["errors"] == []
    assert "10 ms" in report["temporary_sampling"]["resolution_warning"]
    assert report["temporary_sampling"]["conservative_margin_policy"]


def test_formal_periodic_samples_do_not_grow_boundary_list():
    process = type("Process", (), {"memory_info": lambda self: type("M", (), {"rss": 10})()})()
    psutil = type("Psutil", (), {"Process": lambda self=None: process})()
    monitor = formal_cli._PsutilResourceMonitor(psutil)
    for _ in range(1000):
        monitor.sample(None)
    monitor.sample("before_nested_oof")
    monitor.sample("before_nested_oof")
    assert monitor.boundaries == ["before_nested_oof"]
    assert monitor.sample_count == 1002


@pytest.mark.parametrize("failure", ["fold_manifest", "diagnostics"])
def test_formal_stops_monitor_on_post_validation_write_failure(tmp_path, monkeypatch, failure):
    args = _synthetic_args(tmp_path)
    monitor = formal_cli.NullResourceMonitor()
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: monitor)
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(False))
    if failure == "fold_manifest":
        real_write = formal_cli._write_json
        monkeypatch.setattr(formal_cli, "_write_json", lambda path, value: (_ for _ in ()).throw(OSError("fold write failed")) if path.name == "patient_fold_manifest.json" else real_write(path, value))
    else:
        monkeypatch.setattr(formal_cli, "_write_diagnostics", lambda *unused: (_ for _ in ()).throw(OSError("diagnostics failed")))
    if failure == "fold_manifest":
        result = formal_cli.run(args)
        assert monitor._running is False
        assert result == 1
        terminal = json.loads(
            (tmp_path / "run_manifest.json").read_text(encoding="utf-8")
        )
        assert terminal["status"] == "rejected_on_nested_train_oof_error"
        assert "fold write failed" in terminal["reason"]
    else:
        with pytest.raises(OSError, match="diagnostics failed"):
            formal_cli.run(args)
        assert monitor._running is False


def test_formal_resource_sampler_health_error_cannot_accept(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)

    class Unhealthy(formal_cli.NullResourceMonitor):
        def stop(self):
            super().stop()
            raise RuntimeError("rss sampler failed")

    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: Unhealthy())
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(True))
    monkeypatch.setattr(formal_cli, "fit_final_models", lambda *unused: {
        name: _FakeModel() for name in (
            "tier10_classifier.ubj", "tier30_classifier.ubj", "tier90_classifier.ubj", "direct_burden_regressor.ubj"
        )
    })
    with pytest.raises(RuntimeError, match="rss sampler failed"):
        formal_cli.run(args)
    assert not list(tmp_path.glob("*.ubj"))


def test_protocol_rejects_real_task5_nonformal_two_inner_fold_audit(tmp_path):
    batch, events, durations, manifest = synthetic_outer_timeline()
    batch = formal_cli.WindowBatch(
        features=batch.features,
        labels=batch.labels,
        patient_ids=batch.patient_ids,
        record_ids=batch.record_ids,
        starts_seconds=batch.starts_seconds,
        window_seconds=batch.window_seconds,
        feature_schema_id=batch.feature_schema_id,
    )
    recorded = recording_model_factories()
    factories = nested_oof_v16.ModelFactories(
        fit_v11_oof=recorded.fit_v11_oof,
        fit_v11_final=recorded.fit_v11_final,
        score_v11=recorded.score_v11,
        make_calibrator=recorded.make_calibrator,
        fit_continuous=recorded.fit_continuous,
        fit_tier=recorded.fit_tier,
    )
    result = nested_oof_v16.run_outer_fold(
        batch, events, durations, manifest, 0,
        NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
        factories,
    )
    protocol = _replace_fold_zero_with_real_audits(_strict_protocol(tmp_path), result)
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)

    assert formal_cli.verify_frozen_protocol(protocol) is False

    tampered = copy.deepcopy(protocol)
    inner = next(
        audit for audit in tampered["fit_isolation_audits"][0]["fit_audits"]
        if audit["component"] == "v11_inner_oof"
    )
    inner["training_patients"] = list(inner["scored_patients"])
    tampered["freeze_token"] = formal_cli.freeze_token(tampered)
    assert formal_cli.verify_frozen_protocol(tampered) is False


@pytest.mark.parametrize("accepted", [0, 1, "false", None])
def test_protocol_accepted_requires_literal_bool(tmp_path, accepted):
    protocol = _strict_protocol(tmp_path)
    protocol["accepted"] = accepted
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False


@pytest.mark.parametrize("held", [("held-0",), ["held-0", "held-0"], [1]])
def test_protocol_held_patients_requires_unique_nonempty_string_list(tmp_path, held):
    protocol = _strict_protocol(tmp_path)
    protocol["fit_isolation_audits"][0]["held_patients"] = held
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_resource_sampler_atomic_peak_under_controlled_interleaving(monkeypatch):
    values = {"low": 10, "high": 100}
    process = type("Process", (), {
        "memory_info": lambda self: type(
            "M", (), {"rss": values[threading.current_thread().name]}
        )()
    })()
    psutil = type("Psutil", (), {"Process": lambda self=None: process})()
    sampler = benchmark_cli.ResourceSampler(psutil)
    low_entered = threading.Event()
    high_finished = threading.Event()

    def interleaved_max(left, right):
        if threading.current_thread().name == "low":
            low_entered.set()
            high_finished.wait(0.1)
        else:
            high_finished.set()
        return left if left >= right else right

    monkeypatch.setattr(benchmark_cli, "max", interleaved_max, raising=False)
    low = threading.Thread(target=sampler.sample, args=("low",), name="low")
    high = threading.Thread(target=sampler.sample, args=("high",), name="high")
    low.start()
    assert low_entered.wait(1.0)
    high.start()
    low.join(1.0)
    high.join(1.0)
    assert not low.is_alive() and not high.is_alive()
    assert sampler.peak_rss_bytes == 100
    assert sampler.sample_count == 2
    assert set(sampler.boundaries) == {"low", "high"}


@pytest.mark.parametrize("sampler_kind", ["resource", "temporary"])
def test_sampler_stop_rejects_join_timeout(tmp_path, sampler_kind):
    class StuckThread:
        def join(self, timeout=None):
            return None

        def is_alive(self):
            return True

    if sampler_kind == "resource":
        process = type("Process", (), {"memory_info": lambda self: type("M", (), {"rss": 1})()})()
        sampler = benchmark_cli.ResourceSampler(type("P", (), {"Process": lambda self=None: process})())
    else:
        sampler = benchmark_cli.TemporaryDirectorySampler(tmp_path)
    sampler._thread = StuckThread()
    with pytest.raises(RuntimeError, match="did not stop"):
        sampler.stop()


def test_bind_temporary_root_restores_environment_on_validation_failure(tmp_path, monkeypatch):
    names = ("TMP", "TEMP", "TMPDIR")
    before = {name: os.environ.get(name) for name in names}
    old_cache = tempfile.tempdir
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "wrong"))

    with pytest.raises(RuntimeError, match="did not bind"):
        benchmark_cli._bind_temporary_root(tmp_path)

    assert {name: os.environ.get(name) for name in names} == before
    assert tempfile.tempdir == old_cache


def test_formal_preserves_primary_and_monitor_stop_errors_and_cleans_models(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)

    class Unhealthy(formal_cli.NullResourceMonitor):
        def stop(self):
            super().stop()
            raise RuntimeError("monitor stop failed")

    class MalformedCombined:
        def get(self, *unused):
            raise ValueError("malformed combined")

    monitor = Unhealthy()
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: monitor)
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})

    def malformed_nested(*unused):
        staging = tmp_path / ".model-staging"
        staging.mkdir()
        (staging / "partial.ubj").write_bytes(b"partial")
        return MalformedCombined()

    _patch_isolated_nested(monkeypatch, malformed_nested)
    staging = tmp_path / ".model-staging"

    with pytest.raises(BaseException) as raised:
        formal_cli.run(args)

    messages = []
    pending = [raised.value]
    while pending:
        error = pending.pop()
        messages.append(str(error))
        pending.extend(getattr(error, "exceptions", ()))
        if error.__context__ is not None:
            pending.append(error.__context__)
    assert any("malformed combined" in message for message in messages)
    assert any("monitor stop failed" in message for message in messages)
    assert monitor._running is False
    assert not staging.exists()
    assert not list(tmp_path.glob("*.ubj"))
    manifest = tmp_path / "run_manifest.json"
    assert not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")).get("accepted") is not True


def test_formal_finally_preserves_program_and_monitor_stop_errors(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)
    class Unhealthy(formal_cli.NullResourceMonitor):
        def stop(self):
            super().stop()
            raise RuntimeError("final stop failed")
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: Unhealthy())
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    _patch_isolated_nested(monkeypatch, _synthetic_combined(True))
    monkeypatch.setattr(formal_cli, "fit_final_models", lambda *unused: (_ for _ in ()).throw(AssertionError("final model bug")))
    with pytest.raises(BaseException) as raised:
        formal_cli.run(args)
    errors = list(getattr(raised.value, "exceptions", ()))
    assert errors and "final model bug" in str(errors[0])
    assert any("final stop failed" in str(error) for error in errors[1:])


def _complete_task5_audits_for_fold(fold):
    held = [f"patient-{fold}"]
    outer_training = [f"patient-{value}" for value in range(5) if value != fold]
    held_records = [f"record-{fold}"]
    outer_training_records = [f"record-{value}" for value in range(5) if value != fold]
    audits = []
    for inner_fold, scored_patient in enumerate(outer_training):
        scored = [scored_patient]
        training = [patient for patient in outer_training if patient != scored_patient]
        scored_records = [f"record-{scored_patient.split('-')[-1]}"]
        training_records = [
            record for record in outer_training_records if record not in scored_records
        ]
        for component in (
            "v11_inner_oof", "platt_inner_cross_fitted",
            "continuous_inner_oof",
        ):
            audits.append({
                "component": component,
                "fold": inner_fold,
                "training_patients": training,
                "scored_patients": scored,
                "training_records": training_records,
                "scored_records": scored_records,
                "source_provenance": {
                    "training": formal_cli._source_identity_summary(
                        [int(patient.split("-")[-1]) for patient in training]
                    ),
                    "scored": formal_cli._source_identity_summary(
                        [int(scored_patient.split("-")[-1])]
                    ),
                },
                "fit_source_indices": [int(patient.split("-")[-1]) for patient in training],
                "scored_source_indices": [int(scored_patient.split("-")[-1])],
            })
        for sampler in ("baseline_sampler", "episode_hard_negative_sampler"):
            audits.append({
                "component": "tier_inner_oof",
                "fold": inner_fold,
                "sampler_candidate": sampler,
                "training_patients": training,
                "scored_patients": scored,
                "training_records": training_records,
                "scored_records": scored_records,
                "source_provenance": {
                    "training": formal_cli._source_identity_summary(
                        [int(patient.split("-")[-1]) for patient in training]
                    ),
                    "scored": formal_cli._source_identity_summary(
                        [int(scored_patient.split("-")[-1])]
                    ),
                },
                "fit_source_indices": [int(patient.split("-")[-1]) for patient in training],
                "scored_source_indices": [int(scored_patient.split("-")[-1])],
            })
    for component in (
        "v11_outer_final", "platt_outer_final", "continuous_outer_final",
        "tier_outer_final",
    ):
        audits.append({
            "component": component,
            "fold": fold,
            "training_patients": outer_training,
            "scored_patients": held,
            "training_records": outer_training_records,
            "scored_records": held_records,
            "source_provenance": {
                "training": formal_cli._source_identity_summary(
                    [int(patient.split("-")[-1]) for patient in outer_training]
                ),
                "scored": formal_cli._source_identity_summary([fold]),
            },
            "fit_source_indices": [int(patient.split("-")[-1]) for patient in outer_training],
            "scored_source_indices": [fold],
        })
    audits.append({
        "component": "episode_hard_negative_mining",
        "training_patients": outer_training,
        "training_records": outer_training_records,
        "source_provenance": {
            "training": formal_cli._source_identity_summary(
                [int(patient.split("-")[-1]) for patient in outer_training]
            ),
        },
        "selected_source_indices": [int(patient.split("-")[-1]) for patient in outer_training],
    })
    for sampler in ("baseline_sampler", "episode_hard_negative_sampler"):
        audits.append({
            "component": "tier_inner_selection",
            "sampler_candidate": sampler,
            "evaluated_tier30_grid_count": 27,
            "candidate_count": 27,
            "bootstrap_count": 27,
        })
    audits.append({
        "component": "tier_inner_joint_selection",
        "candidate_count": 54,
        "selection_patients": outer_training,
    })
    audits.append({
        "component": "outer_evaluation_duration_provenance",
        "records": [{"record_id": held_records[0], "patient_id": held[0], "duration_seconds": 1.0, "points": 1}],
        "patients": [{"patient_id": held[0], "record_ids": held_records, "duration_seconds": 1.0, "points": 1}],
        "fold_totals": {"seconds": 1.0, "records": 1, "patients": 1, "points": 1},
    })
    return audits


def _complete_frozen_protocol(tmp_path, accepted=False):
    protocol = _base_frozen_protocol(tmp_path)
    manifest_path = Path(
        protocol["groups"]["fold_manifest"]["patient_fold_manifest.json"]["path"]
    )
    manifest_payload = {
        "outer_folds_count": 5,
        "inner_folds_count": 4,
        "outer_folds": [
            {"fold": fold, "held_out_patients": [f"patient-{fold}"]}
            for fold in range(5)
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, sort_keys=True), encoding="utf-8"
    )
    protocol["groups"]["fold_manifest"]["patient_fold_manifest.json"] = (
        formal_cli.stream_fingerprint(manifest_path)
    )
    protocol["artifact_paths"]["fold_manifest"]["patient_fold_manifest.json"] = str(
        manifest_path.resolve()
    )
    protocol.update({
        "status": (
            "accepted_on_nested_train_oof" if accepted
            else "rejected_on_nested_train_oof"
        ),
        "accepted": accepted,
        "checks": ({"nested_gate": True, "all": True} if accepted else {"nested_gate": False, "all": False}),
        "random_state": 42,
        "formal_output_directory": str(tmp_path.resolve()),
        "model_parameters": {
            "n_estimators": 300,
            "max_depth": 3,
            "inference_chunk_rows": 25000,
        },
        "command": [
            str(Path(formal_cli.sys.executable).resolve()), "-m",
            "Seizure_Detection.train_tusz_nested_oof_v16",
            "--train-data", protocol["groups"]["inputs"]["train_data"]["path"],
            "--train-durations", protocol["groups"]["inputs"]["train_durations"]["path"],
            "--train-events-csv", protocol["groups"]["inputs"]["train_events_csv"]["path"],
            "--output-dir", str(tmp_path.resolve()), "--random-state", "42",
            "--n-estimators", "300", "--max-depth", "3",
            "--inference-chunk-rows", "25000",
        ],
        "fit_isolation_audits": [
            {
                "outer_fold": fold,
                "isolation_pass": True,
                "held_patients": [f"patient-{fold}"],
                "held_records": [f"record-{fold}"],
                "fit_audits": _complete_task5_audits_for_fold(fold),
            }
            for fold in range(5)
        ],
    })
    input_token = formal_cli.freeze_token({"inputs": protocol["groups"]["inputs"]})
    manifest_token = formal_cli._manifest_token(manifest_payload)
    staging = tmp_path / ".outer-fold-staging"
    protocol["isolated_worker_execution"] = {
        "format_version": 1,
        "mode": "sequential_process_isolation",
        "prepare": {
            "format_version": 1,
            "input_token": input_token,
            "manifest_token": manifest_token,
            "resource": {
                "peak_rss_bytes": 234567890,
                "sample_count": 200,
            },
            "payload": {
                "path": str((staging / "prepare.json").resolve()),
                "size_bytes": 100,
                "sha256": "1" * 64,
            },
        },
        "folds": [
            {
                "format_version": 1,
                "outer_fold": fold,
                "identity": {
                    "input_token": input_token,
                    "manifest_token": manifest_token,
                },
                "resource": {
                    "peak_rss_bytes": 123456789,
                    "sample_count": 100,
                },
                "payloads": {
                    "npz": {
                        "path": str((staging / f"fold_{fold}.npz").resolve()),
                        "size_bytes": 100,
                        "sha256": "2" * 64,
                    },
                    "json": {
                        "path": str((staging / f"fold_{fold}.json").resolve()),
                        "size_bytes": 100,
                        "sha256": "3" * 64,
                    },
                },
            }
            for fold in range(5)
        ],
    }
    protocol["peak_rss_bytes"] = 234567890
    if accepted:
        for name in formal_cli._MODEL_NAMES:
            path = tmp_path / "models" / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(name.encode("ascii"))
            protocol["groups"]["models"][name] = formal_cli.stream_fingerprint(path)
        protocol["artifact_paths"]["models"] = {
            name: item["path"] for name, item in protocol["groups"]["models"].items()
        }
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    return protocol


@pytest.mark.parametrize("mutation", ["input", "manifest", "fold"])
def test_protocol_binds_isolated_worker_tokens_and_exact_fold_identity(
    tmp_path, mutation
):
    protocol = _complete_frozen_protocol(tmp_path)
    assert formal_cli.verify_frozen_protocol(protocol) is True
    execution = protocol["isolated_worker_execution"]
    if mutation == "input":
        execution["folds"][0]["identity"]["input_token"] = "f" * 64
    elif mutation == "manifest":
        execution["prepare"]["manifest_token"] = "e" * 64
    else:
        execution["folds"][4]["outer_fold"] = 3
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)

    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_protocol_peak_rss_must_cover_parent_and_every_worker(tmp_path):
    protocol = _complete_frozen_protocol(tmp_path)
    protocol["peak_rss_bytes"] = 234567890
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is True

    protocol["peak_rss_bytes"] = 234567889
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_production_shaped_combined_derives_held_identity_without_optional_field():
    combined = _synthetic_combined(False)
    assert "outer_held_patients" not in combined

    rows = formal_cli._per_fold_fit_isolation_audits(combined)

    assert [row["held_patients"] for row in rows] == [
        [f"patient-{fold}"] for fold in range(5)
    ]
    assert [row["held_records"] for row in rows] == [
        [f"record-{fold}"] for fold in range(5)
    ]


@pytest.mark.parametrize("keys", ["extra", "duplicate_normalized"])
def test_optional_held_identity_requires_exact_normalized_fold_keys(keys):
    combined = _synthetic_combined(False)
    combined["outer_held_patients"] = {fold: [f"patient-{fold}"] for fold in range(5)}
    if keys == "extra":
        combined["outer_held_patients"][5] = ["patient-0"]
    else:
        combined["outer_held_patients"]["0"] = ["patient-0"]

    with pytest.raises(ValueError, match="held patient.*keys"):
        formal_cli._per_fold_fit_isolation_audits(combined)


def test_optional_held_identity_mismatch_fails_closed():
    combined = _synthetic_combined(False)
    combined["outer_held_patients"] = {fold: [f"patient-{fold}"] for fold in range(5)}
    combined["outer_held_patients"][0] = ["patient-1"]

    with pytest.raises(ValueError, match="held patient"):
        formal_cli._per_fold_fit_isolation_audits(combined)


def test_audit_multiplicity_is_exactly_29_and_matches_real_task5_result():
    expected = Counter({
        "v11_inner_oof": 4,
        "platt_inner_cross_fitted": 4,
        "v11_outer_final": 1,
        "platt_outer_final": 1,
        "continuous_inner_oof": 4,
        "continuous_outer_final": 1,
        "tier_inner_oof": 8,
        "episode_hard_negative_mining": 1,
        "tier_inner_selection": 2,
        "tier_inner_joint_selection": 1,
        "tier_outer_final": 1,
        "outer_evaluation_duration_provenance": 1,
    })
    batch, events, durations, _ = synthetic_outer_timeline(
        patient_count=10, rows_per_patient=240
    )
    batch = formal_cli.WindowBatch(
        features=batch.features,
        labels=batch.labels,
        patient_ids=batch.patient_ids,
        record_ids=batch.record_ids,
        starts_seconds=batch.starts_seconds,
        window_seconds=batch.window_seconds,
        feature_schema_id=batch.feature_schema_id,
    )
    statistics = {
        f"p{patient}": {
            "tier30": int(patient % 2 == 0),
            "tier10": int(patient % 2 == 0),
            "seconds": 240.0,
            "records": 1,
        }
        for patient in range(10)
    }
    manifest = formal_cli.build_nested_fold_manifest(
        statistics, outer_folds=5, inner_folds=4
    )
    recorded = recording_model_factories()
    factories = nested_oof_v16.ModelFactories(
        fit_v11_oof=recorded.fit_v11_oof,
        fit_v11_final=recorded.fit_v11_final,
        score_v11=recorded.score_v11,
        make_calibrator=recorded.make_calibrator,
        fit_continuous=recorded.fit_continuous,
        fit_tier=recorded.fit_tier,
    )
    result = nested_oof_v16.run_outer_fold(
        batch, events, durations, manifest, 0,
        NestedV16Config(outer_folds=5, inner_folds=4, n_estimators=1),
        factories,
    )
    observed = Counter(row["component"] for row in result.fit_audits)

    assert sum(expected.values()) == 29
    assert sum(formal_cli._AUDIT_MULTIPLICITY.values()) == 29
    assert len(result.fit_audits) == 29
    assert observed == expected


def _production_shaped_outer_result_for_transport():
    batch, events, durations, _ = synthetic_outer_timeline(
        patient_count=10, rows_per_patient=240
    )
    batch = formal_cli.WindowBatch(
        features=batch.features,
        labels=batch.labels,
        patient_ids=batch.patient_ids,
        record_ids=batch.record_ids,
        starts_seconds=batch.starts_seconds,
        window_seconds=batch.window_seconds,
        feature_schema_id=batch.feature_schema_id,
    )
    statistics = {
        f"p{patient}": {
            "tier30": int(patient % 2 == 0),
            "tier10": int(patient % 2 == 0),
            "seconds": 240.0,
            "records": 1,
        }
        for patient in range(10)
    }
    manifest = formal_cli.build_nested_fold_manifest(
        statistics, outer_folds=5, inner_folds=4
    )
    recorded = recording_model_factories()
    factories = nested_oof_v16.ModelFactories(
        fit_v11_oof=recorded.fit_v11_oof,
        fit_v11_final=recorded.fit_v11_final,
        score_v11=recorded.score_v11,
        make_calibrator=recorded.make_calibrator,
        fit_continuous=recorded.fit_continuous,
        fit_tier=recorded.fit_tier,
    )
    result = nested_oof_v16.run_outer_fold(
        batch,
        events,
        durations,
        manifest,
        0,
        NestedV16Config(outer_folds=5, inner_folds=4, n_estimators=1),
        factories,
    )
    return batch, manifest, result


def test_compact_outer_fold_result_preserves_real_audits_without_raw_row_lists():
    """Regression: retaining raw per-fit index lists makes RAM accumulate across folds."""
    batch, manifest, result = _production_shaped_outer_result_for_transport()

    compact = formal_cli.compact_outer_fold_result(result, batch, manifest)

    assert compact["outer_fold"] == 0
    assert len(compact["fit_audits"]) == 29
    assert Counter(row["component"] for row in compact["fit_audits"]) == Counter(
        row["component"] for row in result.fit_audits
    )
    forbidden = {
        "fit_indices",
        "scored_indices",
        "fit_source_indices",
        "scored_source_indices",
    }
    for audit in compact["fit_audits"]:
        assert forbidden.isdisjoint(audit)
    provenance_rows = [
        row for row in compact["fit_audits"] if "source_provenance" in row
    ]
    assert provenance_rows
    for row in provenance_rows:
        for summary in row["source_provenance"].values():
            assert isinstance(summary["count"], int) and summary["count"] > 0
            assert len(summary["sha256"]) == 64
    episode = next(
        row
        for row in compact["fit_audits"]
        if row["component"] == "episode_hard_negative_mining"
    )
    assert 0 < len(episode["selected_source_indices"]) <= 1500 * len(
        episode["training_patients"]
    )
    for patient_row in compact["per_patient_metrics"]:
        assert "source_indices" not in patient_row
        assert patient_row["source_provenance"]["count"] == patient_row["points"]
    assert np.array_equal(compact["outer_source_indices"], result.outer_source_indices)
    assert np.array_equal(compact["continuous_prediction"], result.continuous_prediction)


def test_episode_audit_limit_is_per_patient_not_per_outer_fold():
    """Regression: the sampler freezes 1500 rows per patient, not per fold."""
    batch, manifest, result = _production_shaped_outer_result_for_transport()
    compact = formal_cli.compact_outer_fold_result(result, batch, manifest)
    held = set(result.outer_held_patients)
    outer_training = set(batch.patient_ids.astype(str)) - held
    held_records = set(
        batch.record_ids[np.isin(batch.patient_ids.astype(str), sorted(held))].astype(str)
    )
    registry = {
        "source_indices": np.arange(batch.size, dtype=np.int64),
        "patient_ids": batch.patient_ids.astype(str),
        "record_ids": batch.record_ids.astype(str),
    }
    episode = next(
        row
        for row in compact["fit_audits"]
        if row["component"] == "episode_hard_negative_mining"
    )
    assert len(episode["selected_source_indices"]) == 1920

    assert formal_cli._validate_fit_audit_schema(
        {"fit_audits": compact["fit_audits"]},
        held,
        held_records,
        outer_training,
        registry,
    ) is True


def test_episode_audit_rejects_more_than_1500_selected_rows_for_one_patient():
    """Regression: changing the fold-wide cap must retain the per-patient cap."""
    source_indices = np.arange(1501, dtype=np.int64)
    registry = {
        "source_indices": source_indices,
        "patient_ids": np.full(1501, "p0"),
        "record_ids": np.full(1501, "r0"),
    }
    audit = {
        "training_patients": ["p0"],
        "training_records": ["r0"],
        "selected_source_indices": source_indices.tolist(),
        "source_provenance": {
            "training": formal_cli._source_identity_summary(source_indices.tolist())
        },
    }

    assert formal_cli._validate_episode_source_provenance(
        audit, {"p0"}, registry
    ) is False


def test_outer_fold_transaction_round_trip_and_payload_tamper_fail_closed(tmp_path):
    """Regression: a partial or replaced fold payload must never enter formal combine."""
    batch, manifest, result = _production_shaped_outer_result_for_transport()
    compact = formal_cli.compact_outer_fold_result(result, batch, manifest)
    identity = {"input_token": "a" * 64, "manifest_token": "b" * 64}

    marker = formal_cli._write_outer_fold_transaction(
        tmp_path, 0, compact, identity
    )
    loaded = formal_cli._load_outer_fold_transaction(
        tmp_path, 0, identity
    )

    assert marker["outer_fold"] == 0
    assert loaded["outer_fold"] == 0
    assert len(loaded["fit_audits"]) == 29
    assert np.array_equal(
        loaded["tier30_probability"], compact["tier30_probability"]
    )
    payload = tmp_path / "fold_0.json"
    payload.write_bytes(payload.read_bytes() + b" ")
    with pytest.raises(ValueError, match="fingerprint|transaction"):
        formal_cli._load_outer_fold_transaction(tmp_path, 0, identity)


def _worker_args(tmp_path, manifest, fold=0):
    output = tmp_path / "formal-output"
    staging = output / ".outer-fold-staging"
    output.mkdir()
    train = tmp_path / "train.npz"
    durations = tmp_path / "durations.json"
    events = tmp_path / "events.csv"
    train.write_bytes(b"train")
    durations.write_bytes(b"durations")
    events.write_bytes(b"events")
    input_paths = {
        "train_data": str(train),
        "train_durations": str(durations),
        "train_events_csv": str(events),
    }
    input_token = formal_cli.freeze_token(
        {"inputs": formal_cli._fingerprint_group(input_paths)}
    )
    manifest_token = formal_cli.freeze_token({"manifest": manifest})
    return argparse.Namespace(
        **input_paths,
        output_dir=str(output),
        outer_fold_staging=str(staging),
        outer_fold=fold,
        expected_input_token=input_token,
        expected_manifest_token=manifest_token,
        random_state=42,
        n_estimators=1,
        max_depth=3,
        inference_chunk_rows=25000,
        _registered_formal_output_directory=output,
    )


def test_prepare_worker_writes_signed_manifest_transaction(tmp_path, monkeypatch):
    batch, manifest, _result = _production_shaped_outer_result_for_transport()
    args = _worker_args(tmp_path, manifest)
    inputs = {
        "batch": batch,
        "durations": {},
        "events": [],
        "fold_manifest": manifest,
    }
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: inputs)
    monkeypatch.setattr(
        formal_cli, "require_resource_monitor", formal_cli.NullResourceMonitor
    )

    assert formal_cli._run_prepare_worker(args) == 0

    prepared = formal_cli._load_prepare_transaction(
        Path(args.outer_fold_staging), args.expected_input_token
    )
    assert prepared["manifest"] == manifest
    assert prepared["manifest_token"] == args.expected_manifest_token
    assert prepared["access_audit"] == {
        "dev_loaded": False,
        "eval_loaded": False,
        "historical_metrics_loaded": False,
    }


def test_outer_fold_worker_writes_only_requested_fold_transaction(
    tmp_path, monkeypatch
):
    batch, manifest, result = _production_shaped_outer_result_for_transport()
    args = _worker_args(tmp_path, manifest, fold=0)
    inputs = {
        "batch": batch,
        "durations": {f"r{value}": 240.0 for value in range(10)},
        "events": [],
        "fold_manifest": manifest,
    }
    calls = []
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: inputs)
    monkeypatch.setattr(
        formal_cli, "require_resource_monitor", formal_cli.NullResourceMonitor
    )
    monkeypatch.setattr(
        formal_cli,
        "_run_one_outer_fold",
        lambda loaded, config, fold: calls.append(fold) or result,
    )

    assert formal_cli._run_outer_fold_worker(args) == 0

    identity = {
        "input_token": args.expected_input_token,
        "manifest_token": args.expected_manifest_token,
    }
    loaded = formal_cli._load_outer_fold_transaction(
        Path(args.outer_fold_staging), 0, identity
    )
    assert calls == [0]
    assert loaded["outer_fold"] == 0
    assert not (Path(args.outer_fold_staging) / "fold_1.complete.json").exists()


def test_outer_fold_worker_transaction_records_worker_resource_peak(
    tmp_path, monkeypatch
):
    batch, manifest, result = _production_shaped_outer_result_for_transport()
    args = _worker_args(tmp_path, manifest, fold=0)
    inputs = {
        "batch": batch,
        "durations": {f"r{value}": 240.0 for value in range(10)},
        "events": [],
        "fold_manifest": manifest,
    }

    class Monitor(formal_cli.NullResourceMonitor):
        def sample(self, boundary):
            super().sample(boundary)
            self.peak_rss_bytes = max(self.peak_rss_bytes, 123456789)
            return self.peak_rss_bytes

    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: inputs)
    monkeypatch.setattr(formal_cli, "require_resource_monitor", Monitor)
    monkeypatch.setattr(
        formal_cli, "_run_one_outer_fold", lambda loaded, config, fold: result
    )

    assert formal_cli._run_outer_fold_worker(args) == 0

    marker = json.loads(
        (Path(args.outer_fold_staging) / "fold_0.complete.json").read_text(
            encoding="utf-8"
        )
    )
    assert marker["resource"] == {
        "peak_rss_bytes": 123456789,
        "sample_count": 3,
    }


def test_private_worker_allows_only_registered_ram_benchmark_root(tmp_path):
    unused_batch, manifest, unused_result = (
        _production_shaped_outer_result_for_transport()
    )
    args = _worker_args(tmp_path, manifest, fold=0)
    benchmark = tmp_path / "registered-benchmark"
    benchmark.mkdir()
    args.output_dir = str(benchmark)
    args.outer_fold_staging = str(benchmark / ".outer-fold-staging")
    args.worker_output_kind = "ram_benchmark"
    args._registered_benchmark_output_directory = benchmark

    assert formal_cli._validated_worker_staging(
        args, require_fold=True
    ) == (benchmark / ".outer-fold-staging").resolve()

    args.output_dir = str(tmp_path / "different-benchmark")
    with pytest.raises(ValueError, match="registered formal output"):
        formal_cli._validated_worker_staging(args, require_fold=True)


def test_isolated_outer01_benchmark_runs_strict_sequence_and_writes_gate(
    tmp_path, monkeypatch
):
    output = tmp_path / "isolated-benchmark"
    inputs = []
    for name in ("train.npz", "durations.json", "events.csv"):
        path = tmp_path / name
        path.write_bytes(name.encode("ascii"))
        inputs.append(str(path))
    args = argparse.Namespace(
        train_data=inputs[0],
        train_durations=inputs[1],
        train_events_csv=inputs[2],
        benchmark_output_dir=str(output),
        random_state=42,
        n_estimators=1,
        max_depth=3,
        inference_chunk_rows=25000,
        _registered_benchmark_output_directory=output,
    )
    manifest = {"outer_folds_count": 5, "outer_folds": []}
    input_token = formal_cli._worker_input_token(args)
    manifest_token = formal_cli._manifest_token(manifest)
    observed = []

    monkeypatch.setattr(
        benchmark_cli,
        "_system_ram_snapshot",
        lambda unused_psutil: {
            "total_bytes": 16 * 2**30,
            "available_bytes": 8 * 2**30,
            "percent": 50.0,
        },
    )
    monkeypatch.setattr(benchmark_cli, "_active_v16_processes", lambda unused: [])
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: object())

    def execute(command, unused_psutil):
        mode = command[2]
        fold = None if mode == "__prepare_outer_folds__" else int(
            command[command.index("--outer-fold") + 1]
        )
        observed.append("prepare" if fold is None else fold)
        return {
            "returncode": 0,
            "stdout": "",
            "stderr": "",
            "peak_rss_bytes": (1 + (fold or 0)) * 2**30,
            "minimum_available_bytes": 3 * 2**30,
            "sample_count": 10,
        }

    monkeypatch.setattr(benchmark_cli, "_run_monitored_worker", execute)
    monkeypatch.setattr(
        formal_cli,
        "_load_prepare_transaction",
        lambda staging, token: {
            "manifest": manifest,
            "manifest_token": manifest_token,
        },
    )
    monkeypatch.setattr(
        formal_cli,
        "_load_outer_fold_transaction",
        lambda staging, fold, identity: {
            "outer_fold": fold,
            "outer_source_indices": np.arange(2),
            "fit_audits": [
                {"component": "resource_count", "model_fits": 42},
                *[
                    {"component": f"audit_{index}"}
                    for index in range(28)
                ],
            ],
        },
    )
    monkeypatch.setattr(
        benchmark_cli,
        "_completion_marker",
        lambda staging, kind, fold=None: {
            "fingerprint": {
                "path": str(staging / f"{kind}-{fold}.json"),
                "size_bytes": 1,
                "sha256": str(fold if fold is not None else 9) * 64,
            },
            "marker": {
                "resource": {
                    "peak_rss_bytes": (
                        3 * 2**30 if fold == 1 else 512 * 2**20
                    ),
                    "sample_count": 11,
                }
            },
        },
    )
    monkeypatch.setattr(formal_cli, "_cleanup_outer_fold_staging", lambda root: None)

    assert benchmark_cli.run_isolated_outer01(args) == 0

    assert observed == ["prepare", 0, 1]
    report = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
    assert report["status"] == "isolated_outer01_ram_gate_passed"
    assert report["gates"]["all"] is True
    assert report["access_audit"] == {
        "dev_loaded": False,
        "eval_loaded": False,
        "historical_metrics_loaded": False,
    }
    assert [row["outer_fold"] for row in report["folds"]] == [0, 1]
    assert report["models_fitted"] == 84
    assert report["resource"]["worker_peak_rss_bytes"] == 3 * 2**30


def test_isolated_outer01_low_ram_fails_before_output_or_worker(tmp_path, monkeypatch):
    output = tmp_path / "isolated-benchmark"
    args = argparse.Namespace(
        train_data=str(tmp_path / "train.npz"),
        train_durations=str(tmp_path / "durations.json"),
        train_events_csv=str(tmp_path / "events.csv"),
        benchmark_output_dir=str(output),
        random_state=42,
        n_estimators=1,
        max_depth=3,
        inference_chunk_rows=25000,
        _registered_benchmark_output_directory=output,
    )
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: object())
    monkeypatch.setattr(benchmark_cli, "_active_v16_processes", lambda unused: [])
    monkeypatch.setattr(
        benchmark_cli,
        "_system_ram_snapshot",
        lambda unused: {
            "total_bytes": 16 * 2**30,
            "available_bytes": 6 * 2**30,
            "percent": 62.5,
        },
    )
    monkeypatch.setattr(
        benchmark_cli,
        "_run_monitored_worker",
        lambda *unused: pytest.fail("low-RAM gate launched a worker"),
    )

    with pytest.raises(RuntimeError, match="7.0 GiB"):
        benchmark_cli.run_isolated_outer01(args)
    assert not output.exists()


@pytest.mark.parametrize(
    ("peak", "floor", "message"),
    [
        (9 * 2**30 + 1, 2 * 2**30, "9.0 GiB"),
        (2 * 2**30, 1 * 2**30 - 1, "1.0 GiB"),
    ],
)
def test_completed_worker_resource_evidence_stops_next_fold(peak, floor, message):
    worker = {
        "peak_rss_bytes": peak,
        "minimum_available_bytes": floor,
    }
    with pytest.raises(RuntimeError, match=message):
        benchmark_cli._enforce_worker_resource_gate(worker, "outer fold 0")


def test_isolated_outer01_stops_before_fold1_after_fold0_failure(
    tmp_path, monkeypatch
):
    output = tmp_path / "isolated-benchmark"
    paths = []
    for name in ("train.npz", "durations.json", "events.csv"):
        path = tmp_path / name
        path.write_bytes(name.encode("ascii"))
        paths.append(str(path))
    args = argparse.Namespace(
        train_data=paths[0],
        train_durations=paths[1],
        train_events_csv=paths[2],
        benchmark_output_dir=str(output),
        random_state=42,
        n_estimators=1,
        max_depth=3,
        inference_chunk_rows=25000,
        _registered_benchmark_output_directory=output,
    )
    manifest = {"outer_folds_count": 5, "outer_folds": []}
    observed = []
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: object())
    monkeypatch.setattr(benchmark_cli, "_active_v16_processes", lambda unused: [])
    monkeypatch.setattr(
        benchmark_cli,
        "_system_ram_snapshot",
        lambda unused: {
            "total_bytes": 16 * 2**30,
            "available_bytes": 8 * 2**30,
            "percent": 50.0,
        },
    )
    monkeypatch.setattr(
        formal_cli,
        "_load_prepare_transaction",
        lambda staging, token: {
            "manifest": manifest,
            "manifest_token": formal_cli._manifest_token(manifest),
        },
    )
    monkeypatch.setattr(
        benchmark_cli,
        "_completion_marker",
        lambda staging, kind, fold=None: {
            "fingerprint": {
                "path": str(staging / f"{kind}-{fold}.json"),
                "size_bytes": 1,
                "sha256": "4" * 64,
            },
            "marker": {
                "resource": {
                    "peak_rss_bytes": 2**30,
                    "sample_count": 2,
                }
            },
        },
    )

    def execute(command, unused_psutil):
        mode = command[2]
        fold = None if mode == "__prepare_outer_folds__" else int(
            command[command.index("--outer-fold") + 1]
        )
        observed.append("prepare" if fold is None else fold)
        return {
            "returncode": 0 if fold is None else 99,
            "stdout": "",
            "stderr": "RAM guard triggered",
            "peak_rss_bytes": 2**30,
            "minimum_available_bytes": 2**30,
            "sample_count": 2,
            "ram_guard_triggered": fold is not None,
        }

    monkeypatch.setattr(benchmark_cli, "_run_monitored_worker", execute)
    with pytest.raises(RuntimeError, match="fold 0.*RAM guard"):
        benchmark_cli.run_isolated_outer01(args)
    assert observed == ["prepare", 0]


@pytest.mark.parametrize("mutation", ["seed", "fold", "staging"])
def test_outer_fold_worker_rejects_nonfrozen_configuration(
    tmp_path, monkeypatch, mutation
):
    batch, manifest, _result = _production_shaped_outer_result_for_transport()
    args = _worker_args(tmp_path, manifest)
    if mutation == "seed":
        args.random_state = 7
    elif mutation == "fold":
        args.outer_fold = 5
    else:
        args.outer_fold_staging = str(tmp_path / "escaped")
    monkeypatch.setattr(
        formal_cli,
        "validate_train_inputs",
        lambda value: pytest.fail("invalid worker configuration loaded train data"),
    )

    with pytest.raises(ValueError, match="random_state|fold|staging"):
        formal_cli._run_outer_fold_worker(args)


def test_compact_outer_fold_combine_matches_in_process_five_fold_results():
    """Regression: process transport must not change any OOF metric or row score."""
    batch, events, durations, _ = synthetic_outer_timeline(
        patient_count=10, rows_per_patient=240
    )
    batch = formal_cli.WindowBatch(
        features=batch.features,
        labels=batch.labels,
        patient_ids=batch.patient_ids,
        record_ids=batch.record_ids,
        starts_seconds=batch.starts_seconds,
        window_seconds=batch.window_seconds,
        feature_schema_id=batch.feature_schema_id,
    )
    statistics = {
        f"p{patient}": {
            "tier30": int(patient % 2 == 0),
            "tier10": int(patient % 2 == 0),
            "seconds": 240.0,
            "records": 1,
        }
        for patient in range(10)
    }
    manifest = formal_cli.build_nested_fold_manifest(
        statistics, outer_folds=5, inner_folds=4
    )
    recorded = recording_model_factories()
    factories = nested_oof_v16.ModelFactories(
        fit_v11_oof=recorded.fit_v11_oof,
        fit_v11_final=recorded.fit_v11_final,
        score_v11=recorded.score_v11,
        make_calibrator=recorded.make_calibrator,
        fit_continuous=recorded.fit_continuous,
        fit_tier=recorded.fit_tier,
    )
    config = NestedV16Config(outer_folds=5, inner_folds=4, n_estimators=1)
    results = [
        nested_oof_v16.run_outer_fold(
            batch, events, durations, manifest, fold, config, factories
        )
        for fold in range(5)
    ]
    expected = nested_oof_v16.combine_outer_fold_results(results, manifest)
    compact = [
        formal_cli.compact_outer_fold_result(result, batch, manifest)
        for result in results
    ]

    observed = formal_cli.combine_compact_outer_fold_results(compact, manifest)

    for field in (
        "source_indices",
        "outer_fold",
        "patient_ids",
        "record_ids",
        "starts_seconds",
        "continuous_prediction",
        "tier10_probability",
        "tier30_probability",
        "tier90_probability",
        "score_count",
    ):
        assert np.array_equal(observed[field], expected[field])
    for field in (
        "continuous",
        "tier10",
        "tier30",
        "tier90",
        "folds",
        "stable_selection",
        "acceptance_checks",
    ):
        assert observed[field] == expected[field]
    assert all(len(rows) == 29 for rows in observed["fit_audits"].values())
    assert all(
        "fit_source_indices" not in audit
        for rows in observed["fit_audits"].values()
        for audit in rows
    )


def test_isolated_orchestrator_prepares_then_runs_five_folds_in_order(
    tmp_path, monkeypatch
):
    """Regression: all five folds in one process retain native allocations."""
    batch, events, durations, _ = synthetic_outer_timeline(
        patient_count=10, rows_per_patient=240
    )
    batch = formal_cli.WindowBatch(
        features=batch.features,
        labels=batch.labels,
        patient_ids=batch.patient_ids,
        record_ids=batch.record_ids,
        starts_seconds=batch.starts_seconds,
        window_seconds=batch.window_seconds,
        feature_schema_id=batch.feature_schema_id,
    )
    statistics = {
        f"p{patient}": {
            "tier30": int(patient % 2 == 0),
            "tier10": int(patient % 2 == 0),
            "seconds": 240.0,
            "records": 1,
        }
        for patient in range(10)
    }
    manifest = formal_cli.build_nested_fold_manifest(
        statistics, outer_folds=5, inner_folds=4
    )
    args = _worker_args(tmp_path, manifest)
    recorded = recording_model_factories()
    factories = nested_oof_v16.ModelFactories(
        fit_v11_oof=recorded.fit_v11_oof,
        fit_v11_final=recorded.fit_v11_final,
        score_v11=recorded.score_v11,
        make_calibrator=recorded.make_calibrator,
        fit_continuous=recorded.fit_continuous,
        fit_tier=recorded.fit_tier,
    )
    config = NestedV16Config(outer_folds=5, inner_folds=4, n_estimators=1)
    compact = {
        fold: formal_cli.compact_outer_fold_result(
            nested_oof_v16.run_outer_fold(
                batch, events, durations, manifest, fold, config, factories
            ),
            batch,
            manifest,
        )
        for fold in range(5)
    }
    observed_commands = []

    def execute(command):
        mode = command[2]
        observed_commands.append(mode if mode == "__prepare_outer_folds__" else int(command[command.index("--outer-fold") + 1]))
        staging = Path(args.outer_fold_staging)
        if mode == "__prepare_outer_folds__":
            formal_cli._write_prepare_transaction(
                staging,
                manifest,
                args.expected_input_token,
                formal_cli.NullResourceMonitor(),
            )
        else:
            fold = int(command[command.index("--outer-fold") + 1])
            formal_cli._write_outer_fold_transaction(
                staging,
                fold,
                compact[fold],
                {
                    "input_token": args.expected_input_token,
                    "manifest_token": args.expected_manifest_token,
                },
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(formal_cli, "_execute_worker_command", execute)
    monkeypatch.setattr(
        formal_cli,
        "validate_train_inputs",
        lambda value: pytest.fail("parent loaded full training arrays during fold orchestration"),
    )

    combined, prepared = formal_cli._run_isolated_nested_oof(
        args, formal_cli.NullResourceMonitor()
    )

    assert observed_commands == ["__prepare_outer_folds__", 0, 1, 2, 3, 4]
    assert prepared["manifest_token"] == args.expected_manifest_token
    assert np.all(combined["score_count"] == 1)
    assert set(combined["outer_fold"].tolist()) == set(range(5))


def test_isolated_orchestrator_stops_after_first_failed_fold(tmp_path, monkeypatch):
    manifest = {"outer_folds_count": 5, "outer_folds": []}
    args = _worker_args(tmp_path, manifest)
    observed = []

    def execute(command):
        mode = command[2]
        if mode == "__prepare_outer_folds__":
            observed.append("prepare")
            formal_cli._write_prepare_transaction(
                Path(args.outer_fold_staging),
                manifest,
                args.expected_input_token,
                formal_cli.NullResourceMonitor(),
            )
            return subprocess.CompletedProcess(command, 0, "", "")
        fold = int(command[command.index("--outer-fold") + 1])
        observed.append(fold)
        return subprocess.CompletedProcess(command, 23, "", "fold failed")

    monkeypatch.setattr(formal_cli, "_execute_worker_command", execute)

    with pytest.raises(RuntimeError, match="outer fold 0 worker failed"):
        formal_cli._run_isolated_nested_oof(
            args, formal_cli.NullResourceMonitor()
        )

    assert observed == ["prepare", 0]


def test_formal_run_uses_isolated_oof_without_parent_input_load(
    tmp_path, monkeypatch
):
    """Regression: formal parent must not retain train arrays while workers run."""
    args = _synthetic_args(tmp_path)
    manifest = {
        "outer_folds_count": 5,
        "outer_folds": [
            {"fold": fold, "held_out_patients": [f"patient-{fold}"]}
            for fold in range(5)
        ],
    }
    combined = _synthetic_combined(False)
    events = []
    monkeypatch.setattr(
        formal_cli, "require_resource_monitor", formal_cli.NullResourceMonitor
    )
    monkeypatch.setattr(
        formal_cli,
        "validate_train_inputs",
        lambda value: pytest.fail("formal parent loaded full train arrays before workers"),
    )
    _patch_isolated_nested(
        monkeypatch, lambda: events.append("isolated") or combined, manifest
    )

    assert formal_cli.run(args) == 1

    assert events == ["isolated"]
    persisted = json.loads(
        (tmp_path / "patient_fold_manifest.json").read_text(encoding="utf-8")
    )
    assert persisted == manifest
    terminal = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert terminal["status"] == "rejected_on_nested_train_oof"


def test_formal_worker_failure_writes_rejected_terminal_without_models(
    tmp_path, monkeypatch
):
    args = _synthetic_args(tmp_path)
    monkeypatch.setattr(
        formal_cli, "require_resource_monitor", formal_cli.NullResourceMonitor
    )
    monkeypatch.setattr(
        formal_cli,
        "_run_isolated_nested_oof",
        lambda value, monitor: (_ for _ in ()).throw(
            RuntimeError("outer fold 2 worker failed with exit code 9")
        ),
    )

    assert formal_cli.run(args) == 1

    terminal = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert terminal["status"] == "rejected_on_nested_train_oof_error"
    assert "outer fold 2 worker failed" in terminal["reason"]
    assert not list(tmp_path.glob("*.ubj"))


def test_retokened_source_summary_tamper_is_recomputed_from_frozen_registry(tmp_path):
    protocol = _complete_frozen_protocol(tmp_path)
    assert formal_cli.verify_frozen_protocol(protocol) is True
    audit = next(
        row for row in protocol["fit_isolation_audits"][0]["fit_audits"]
        if row["component"] == "v11_outer_final"
    )
    audit["source_provenance"]["training"] = {
        "count": 4,
        "sha256": "0" * 64,
    }
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)

    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_identity_npz_tamper_rejected_after_refingerprint_repath_and_retoken(tmp_path):
    protocol = _complete_frozen_protocol(tmp_path)
    assert formal_cli.verify_frozen_protocol(protocol) is True
    name = "nested_oof_continuous_predictions.npz"
    path = Path(protocol["groups"]["outputs"][name]["path"])
    with np.load(path, allow_pickle=False) as frozen:
        payload = {key: frozen[key] for key in frozen.files}
    payload["source_indices"] = payload["source_indices"] + 100
    np.savez_compressed(path, **payload)
    protocol["groups"]["outputs"][name] = formal_cli.stream_fingerprint(path)
    protocol["artifact_paths"]["outputs"][name] = str(path.resolve())
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)

    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_frozen_oof_loader_uses_one_hashed_snapshot_across_aba_path_replacement(
    tmp_path, monkeypatch
):
    protocol = _complete_frozen_protocol(tmp_path)
    name = "nested_oof_continuous_predictions.npz"
    expected = protocol["groups"]["outputs"][name]
    path = Path(expected["path"])
    benign = path.read_bytes()
    with np.load(path, allow_pickle=False) as frozen:
        payload = {key: frozen[key] for key in frozen.files}
    payload["source_indices"] = payload["source_indices"] + 100
    malicious_path = tmp_path / "malicious.npz"
    np.savez_compressed(malicious_path, **payload)
    malicious = malicious_path.read_bytes()
    calls = 0

    def aba_fingerprint(value, chunk_bytes=4 * 1024 * 1024):
        nonlocal calls
        calls += 1
        path.write_bytes(malicious if calls == 1 else benign)
        return expected

    monkeypatch.setattr(formal_cli, "stream_fingerprint", aba_fingerprint)

    registry = formal_cli._load_frozen_oof_npz(expected, ("continuous_prediction",))

    assert np.array_equal(registry["source_indices"], np.arange(5, dtype=np.int64))


def test_frozen_oof_npz_object_array_and_uncompressed_limit_fail_closed(tmp_path, monkeypatch):
    protocol = _complete_frozen_protocol(tmp_path)
    name = "nested_oof_continuous_predictions.npz"
    path = Path(protocol["groups"]["outputs"][name]["path"])
    with np.load(path, allow_pickle=False) as frozen:
        payload = {key: frozen[key] for key in frozen.files}
    payload["patient_ids"] = np.asarray([object() for _ in range(5)], dtype=object)
    np.savez_compressed(path, **payload)
    protocol["groups"]["outputs"][name] = formal_cli.stream_fingerprint(path)
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False

    protocol = _complete_frozen_protocol(tmp_path / "limited")
    monkeypatch.setattr(formal_cli, "_MAX_FROZEN_NPZ_UNCOMPRESSED_BYTES", 1)
    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_diagnostics_freeze_identity_in_both_oof_tiers(tmp_path):
    combined = _synthetic_combined(False)
    formal_cli._write_diagnostics(
        tmp_path, combined, "rejected_on_nested_train_oof", False
    )

    identities = []
    for name in (
        "nested_oof_continuous_predictions.npz",
        "nested_oof_tier_probabilities.npz",
    ):
        with np.load(tmp_path / name, allow_pickle=False) as frozen:
            assert set(formal_cli._FROZEN_IDENTITY_FIELDS).issubset(frozen.files)
            identities.append(tuple(frozen[field] for field in formal_cli._FROZEN_IDENTITY_FIELDS))
    assert all(
        np.array_equal(identities[0][index], identities[1][index])
        for index in range(len(formal_cli._FROZEN_IDENTITY_FIELDS))
    )


def _frozen_protocol(tmp_path):
    return _complete_frozen_protocol(tmp_path)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_component", "duplicate_component", "wrong_inner_fold",
        "missing_tier_sampler", "duplicate_selection_sampler",
        "wrong_joint_count", "empty_training_records", "record_overlap",
        "missing_source_provenance",
    ],
)
def test_protocol_requires_exact_real_task5_component_multiplicity_and_provenance(tmp_path, mutation):
    protocol = _complete_frozen_protocol(tmp_path)
    assert formal_cli.verify_frozen_protocol(protocol) is True
    audits = protocol["fit_isolation_audits"][0]["fit_audits"]
    if mutation == "missing_component":
        audits.pop(next(index for index, row in enumerate(audits) if row["component"] == "continuous_outer_final"))
    elif mutation == "duplicate_component":
        audits.append(copy.deepcopy(next(row for row in audits if row["component"] == "v11_outer_final")))
    elif mutation == "wrong_inner_fold":
        next(row for row in audits if row["component"] == "v11_inner_oof")["fold"] = 4
    elif mutation == "missing_tier_sampler":
        audits.pop(next(index for index, row in enumerate(audits) if row["component"] == "tier_inner_oof" and row["sampler_candidate"] == "episode_hard_negative_sampler"))
    elif mutation == "duplicate_selection_sampler":
        selections = [row for row in audits if row["component"] == "tier_inner_selection"]
        selections[1]["sampler_candidate"] = selections[0]["sampler_candidate"]
    elif mutation == "wrong_joint_count":
        next(row for row in audits if row["component"] == "tier_inner_joint_selection")["candidate_count"] = 53
    elif mutation == "empty_training_records":
        next(row for row in audits if row["component"] == "continuous_outer_final")["training_records"] = []
    elif mutation == "record_overlap":
        next(row for row in audits if row["component"] == "tier_outer_final")["training_records"] = ["record-0"]
    else:
        next(row for row in audits if row["component"] == "platt_outer_final").pop("source_provenance")
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False


@pytest.mark.parametrize(
    "accepted,status,checks,models_expected",
    [
        (True, "rejected_on_nested_train_oof", {"gate": True, "all": True}, 4),
        (True, "accepted_on_nested_train_oof", {}, 4),
        (True, "accepted_on_nested_train_oof", {"gate": 1, "all": True}, 4),
        (False, "accepted_on_nested_train_oof", {"gate": False, "all": False}, 0),
        (False, "rejected_on_nested_train_oof", {"gate": True, "all": True}, 0),
    ],
)
def test_protocol_binds_status_checks_and_models(tmp_path, accepted, status, checks, models_expected):
    protocol = _complete_frozen_protocol(tmp_path, accepted=accepted)
    protocol["status"] = status
    protocol["checks"] = checks
    assert len(protocol["groups"]["models"]) == models_expected
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_protocol_binds_registered_output_to_all_formal_artifacts(tmp_path):
    protocol = _complete_frozen_protocol(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    source = Path(protocol["groups"]["outputs"]["nested_oof_metrics.json"]["path"])
    moved = other / source.name
    moved.write_bytes(source.read_bytes())
    protocol["groups"]["outputs"][source.name] = formal_cli.stream_fingerprint(moved)
    protocol["artifact_paths"]["outputs"][source.name] = str(moved.resolve())
    protocol["freeze_token"] = formal_cli.freeze_token(protocol)
    assert formal_cli.verify_frozen_protocol(protocol) is False


def test_formal_configuration_requires_seed42_and_exact_registered_output(tmp_path):
    registered = tmp_path / "registered"
    formal_cli.validate_formal_configuration(42, registered, registered)
    with pytest.raises(ValueError, match="random_state must be 42"):
        formal_cli.validate_formal_configuration(41, registered, registered)
    with pytest.raises(ValueError, match="pre-registered formal output"):
        formal_cli.validate_formal_configuration(42, tmp_path / "other", registered)


def test_benchmark_configuration_requires_seed42():
    benchmark_cli.validate_benchmark_configuration(42)
    with pytest.raises(ValueError, match="random_state must be 42"):
        benchmark_cli.validate_benchmark_configuration(7)


def test_success_run_manifest_is_byte_identical_to_frozen_protocol(tmp_path, monkeypatch):
    args = _synthetic_args(tmp_path)
    monkeypatch.setattr(formal_cli, "registered_formal_output_directory", lambda: tmp_path.resolve())
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda value: {"fold_manifest": {"outer_folds": []}})
    combined = _synthetic_combined(False)
    combined["patient_ids"] = np.asarray([f"patient-{value}" for value in range(5)])
    combined["record_ids"] = np.asarray([f"record-{value}" for value in range(5)])
    combined["source_indices"] = np.arange(5)
    combined["outer_held_patients"] = {fold: [f"patient-{fold}"] for fold in range(5)}
    combined["fit_audits"] = {fold: _complete_task5_audits_for_fold(fold) for fold in range(5)}
    _patch_isolated_nested(monkeypatch, combined)
    monkeypatch.setattr(formal_cli, "require_resource_monitor", lambda: formal_cli.NullResourceMonitor())
    assert formal_cli.run(args) == 1
    frozen = (tmp_path / "frozen_protocol.json").read_bytes()
    manifest = (tmp_path / "run_manifest.json").read_bytes()
    assert manifest == frozen
    assert json.loads(manifest)["freeze_token"] == json.loads(frozen)["freeze_token"]


def test_benchmark_validation_failure_stops_resource_sampler(tmp_path, monkeypatch):
    args = _benchmark_args(tmp_path)
    events = []
    class Sampler:
        peak_rss_bytes = 0
        sample_count = 0
        boundaries = []
        def start(self): events.append("start")
        def sample(self, boundary): events.append(boundary)
        def stop(self): events.append("stop")
    sampler = Sampler()
    monkeypatch.setattr(benchmark_cli, "ResourceSampler", lambda psutil: sampler)
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: object())
    monkeypatch.setattr(benchmark_cli, "validate_train_inputs", lambda value: (_ for _ in ()).throw(ValueError("validation failed")))
    with pytest.raises(ValueError, match="validation failed"):
        benchmark_cli.run(args)
    assert events[-1] == "stop"
    assert not Path(args.benchmark_output).exists()


@pytest.mark.parametrize("stop_failure", ["temporary", "resource"])
def test_benchmark_preserves_outer_and_sampler_stop_failures(tmp_path, monkeypatch, stop_failure):
    args = _benchmark_args(tmp_path)
    inputs = {"batch": object(), "events": [], "durations": {}, "fold_manifest": {}}
    monkeypatch.setattr(benchmark_cli, "validate_train_inputs", lambda value: inputs)
    monkeypatch.setattr(benchmark_cli, "require_psutil", lambda: type("P", (), {
        "Process": lambda self=None: type("Process", (), {"memory_info": lambda self: type("M", (), {"rss": 1})()})()
    })())
    monkeypatch.setattr(benchmark_cli, "run_outer_fold", lambda *unused: (_ for _ in ()).throw(ValueError("outer failed")))
    if stop_failure == "temporary":
        monkeypatch.setattr(benchmark_cli.TemporaryDirectorySampler, "stop", lambda self: (_ for _ in ()).throw(RuntimeError("temporary stop failed")))
    else:
        monkeypatch.setattr(benchmark_cli.ResourceSampler, "stop", lambda self: (_ for _ in ()).throw(RuntimeError("resource stop failed")))
    with pytest.raises(BaseException) as raised:
        benchmark_cli.run(args)
    errors = list(getattr(raised.value, "exceptions", ()))
    assert errors and "outer failed" in str(errors[0])
    assert any(f"{stop_failure} stop failed" in str(error) for error in errors[1:])
    assert not Path(args.benchmark_output).exists()
