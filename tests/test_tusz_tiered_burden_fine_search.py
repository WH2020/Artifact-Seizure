import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

import train_tusz_tiered_burden_fine_search as fine_search
import train_tusz_tiered_burden_persistence as persistence


_default_configurations = fine_search._default_configurations
select_fine_joint_working_point = fine_search.select_fine_joint_working_point


def _row(threshold, persistence, sensitivity, false_rate):
    return {
        "threshold": threshold,
        "persistence_seconds": persistence,
        "reference_sensitivity": sensitivity,
        "false_escalations_per_hour": false_rate,
    }


def _feasible_tables():
    return {
        "tier10": [_row(0.82, 1, 0.250746, 1.3221)],
        "tier30": [_row(0.82, 75, 0.066852, 0.6380)],
        "tier90": [_row(0.85, 1, 0.10, 0.0)],
    }


def test_main_entry_point_is_exposed():
    assert callable(fine_search.main)


def test_cli_has_required_v15_inputs_v14_defaults_and_no_eval_field():
    required = [
        "--v11-dir", "v11", "--v12-dir", "v12", "--v13-dir", "v13",
        "--train-oof", "train.npz", "--train-durations", "train.json",
        "--train-events-csv", "train.csv", "--dev-data", "dev.npz",
        "--dev-durations", "dev.json", "--dev-events-csv", "dev.csv",
        "--output-dir", "output",
    ]

    with patch.object(sys, "argv", ["program", *required]):
        args = fine_search._parse_args()

    assert vars(args) == {
        "v11_dir": "v11",
        "v12_dir": "v12",
        "v13_dir": "v13",
        "train_oof": "train.npz",
        "train_durations": "train.json",
        "train_events_csv": "train.csv",
        "dev_data": "dev.npz",
        "dev_durations": "dev.json",
        "dev_events_csv": "dev.csv",
        "output_dir": "output",
        "random_state": 42,
        "maximum_rows_per_patient": 1000,
        "n_estimators": 300,
        "max_depth": 3,
        "inference_chunk_rows": 25000,
    }


def test_v13_lineage_mismatch_rejects_the_selected_upstream_artifacts(tmp_path):
    v11 = tmp_path / "v11"
    v12 = tmp_path / "v12"
    v11.mkdir()
    v12.mkdir()
    train_oof = tmp_path / "train.npz"
    paths = {
        "train_oof": train_oof,
        "v11_model": v11 / "burden_model.ubj",
        "v11_frozen_protocol": v11 / "frozen_protocol.json",
        "v12_regressor": v12 / "direct_burden_regressor.ubj",
        "v12_frozen_protocol": v12 / "frozen_protocol.json",
    }
    for name, path in paths.items():
        path.write_bytes(name.encode("ascii"))
    protocol = {
        "train_input_fingerprints": {
            name: persistence.heads._fingerprint(path) for name, path in paths.items()
        }
    }
    (v11 / "burden_model.ubj").write_bytes(b"mutated-v11-model")

    with pytest.raises(ValueError, match="v13 lineage mismatch: v11_model"):
        fine_search._validate_v13_lineage(protocol, {}, train_oof, v11, v12)


@pytest.mark.parametrize("mutated_name", ["source", "artifact"])
def test_freeze_verification_detects_source_and_artifact_mutation(
    tmp_path, mutated_name
):
    files = {
        name: tmp_path / f"{name}.bin"
        for name in ("source", "train_input", "dependency", "artifact")
    }
    for name, path in files.items():
        path.write_bytes(name.encode("ascii"))
    configuration = {"schema": "ordered_probability_tier_fine_search_v1"}
    values = {
        "configuration": configuration,
        "configuration_sha256": hashlib.sha256(
            json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "source": persistence.heads._fingerprint(files["source"]),
        "train_input_fingerprints": {
            "train": persistence.heads._fingerprint(files["train_input"])
        },
        "source_dependencies": {
            "dependency": persistence.heads._fingerprint(files["dependency"])
        },
        "frozen_artifacts": {
            "artifact": persistence.heads._fingerprint(files["artifact"])
        },
    }
    token = hashlib.sha256(
        json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    protocol = {**values, "freeze_token": token}

    assert fine_search.verify_frozen_fingerprints(protocol)
    files[mutated_name].write_bytes(b"mutated")

    with pytest.raises(ValueError, match="frozen fingerprint changed"):
        fine_search.verify_frozen_fingerprints(protocol)


def test_train_rejection_manifest_never_fingerprints_dev_paths(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    train = tmp_path / "train.npz"
    train.write_bytes(b"train")
    dev_paths = {
        tmp_path / "dev.npz",
        tmp_path / "dev.json",
        tmp_path / "dev.csv",
    }
    for path in dev_paths:
        path.write_bytes(b"forbidden-before-freeze")
    args = type(
        "Args",
        (),
        {
            "dev_data": str(tmp_path / "dev.npz"),
            "dev_durations": str(tmp_path / "dev.json"),
            "dev_events_csv": str(tmp_path / "dev.csv"),
        },
    )()
    protocol = {
        "train_input_fingerprints": {
            "train_oof": persistence.heads._fingerprint(train)
        }
    }
    real_fingerprint = persistence.heads._fingerprint

    def reject_dev_fingerprint(path):
        resolved = Path(path).resolve()
        if resolved in {path.resolve() for path in dev_paths}:
            raise AssertionError(f"dev path fingerprinted before freeze: {resolved}")
        return real_fingerprint(resolved)

    with patch.object(
        persistence.heads, "_fingerprint", side_effect=reject_dev_fingerprint
    ):
        manifest = fine_search._write_manifest(
            output,
            "rejected_on_train_oof; dev and eval not loaded",
            args,
            0.0,
            protocol,
            False,
            "no feasible point",
        )

    assert set(manifest["inputs"]) == {"train_oof"}
    assert manifest["status"] == "rejected_on_train_oof; dev and eval not loaded"
    assert manifest["data_access_audit"]["dev_loaded_once_after_freeze"] is False


def test_run_rejects_on_train_oof_and_never_opens_dev(tmp_path):
    output = tmp_path / "output"
    v11 = tmp_path / "v11"
    v12 = tmp_path / "v12"
    v13 = tmp_path / "v13"
    for directory in (v11, v12, v13):
        directory.mkdir()
    paths = {
        "train_oof": tmp_path / "train.npz",
        "train_durations": tmp_path / "train.json",
        "train_events": tmp_path / "train.csv",
        "v11_model": v11 / "burden_model.ubj",
        "v11_protocol": v11 / "frozen_protocol.json",
        "v12_model": v12 / "direct_burden_regressor.ubj",
        "v12_protocol": v12 / "frozen_protocol.json",
        "v13_protocol": v13 / "frozen_protocol.json",
        "v13_oof": v13 / "train_oof_tier_probabilities.npz",
    }
    for name, path in paths.items():
        path.write_bytes(name.encode("ascii"))
    dev_paths = {
        tmp_path / "dev.npz",
        tmp_path / "dev.json",
        tmp_path / "dev.csv",
    }
    for path in dev_paths:
        path.write_bytes(b"must-not-be-read")
    args = SimpleNamespace(
        v11_dir=str(v11),
        v12_dir=str(v12),
        v13_dir=str(v13),
        train_oof=str(paths["train_oof"]),
        train_durations=str(paths["train_durations"]),
        train_events_csv=str(paths["train_events"]),
        dev_data=str(tmp_path / "dev.npz"),
        dev_durations=str(tmp_path / "dev.json"),
        dev_events_csv=str(tmp_path / "dev.csv"),
        output_dir=str(output),
        random_state=42,
        maximum_rows_per_patient=1000,
        n_estimators=300,
        max_depth=3,
        inference_chunk_rows=25000,
    )
    v13_oof = {
        "patient_ids": np.asarray(["train-patient"]),
        "record_ids": np.asarray(["train-record"]),
        "starts_seconds": np.asarray([0.0]),
        "oof_fold": np.asarray([0]),
        "target_burden": np.asarray([0.0], dtype=np.float32),
    }
    ordered = np.zeros((1, 3), dtype=np.float32)
    v13_protocol = {"freeze_token": "upstream-v13-token"}
    real_fingerprint = persistence.heads._fingerprint

    def reject_dev_fingerprint(path):
        resolved = Path(path).resolve()
        if resolved in {candidate.resolve() for candidate in dev_paths}:
            raise AssertionError(f"dev path fingerprinted before freeze: {resolved}")
        return real_fingerprint(resolved)

    with (
        patch.object(fine_search, "_parse_args", return_value=args),
        patch.object(
            fine_search,
            "_load_v13_oof",
            return_value=(
                v13_protocol,
                paths["v13_protocol"],
                paths["v13_oof"],
                v13_oof,
                ordered,
            ),
        ),
        patch.object(fine_search, "_validate_v13_lineage", return_value=True),
        patch.object(
            persistence.heads,
            "_validated_split_event_file",
            return_value=paths["train_events"],
        ),
        patch.object(
            persistence.heads,
            "_duration_identity",
            return_value=({"train-record": 3600.0}, "duration-token"),
        ),
        patch.object(persistence.heads, "_load_event_table", return_value=[]),
        patch.object(persistence.heads, "merge_event_rows", return_value=[]),
        patch.object(persistence.heads, "_validate_event_rows", return_value=True),
        patch.object(
            persistence,
            "persistent_threshold_metric_table",
            return_value=[_row(0.82, 1, 0.0, 0.0)],
        ),
        patch.object(
            fine_search, "select_fine_joint_working_point", return_value=None
        ),
        patch.object(
            persistence.WindowBatch,
            "from_npz",
            side_effect=AssertionError("dev was opened after train rejection"),
        ),
        patch.object(
            persistence.heads, "_fingerprint", side_effect=reject_dev_fingerprint
        ),
        pytest.raises(RuntimeError, match="no fine-search ordered tier configuration"),
    ):
        fine_search.main()

    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "frozen_protocol.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "rejected_on_train_oof; dev and eval not loaded"
    assert manifest["data_access_audit"]["dev_loaded_once_after_freeze"] is False
    assert (output / "train_oof_fine_search_selection.json").is_file()
    assert (output / "train_oof_fine_tier_probabilities.npz").is_file()
    assert fine_search.verify_frozen_fingerprints(protocol)


def test_run_freezes_models_before_loading_dev_exactly_once(tmp_path):
    output = tmp_path / "output"
    v11 = tmp_path / "v11"
    v12 = tmp_path / "v12"
    v13 = tmp_path / "v13"
    for directory in (v11, v12, v13):
        directory.mkdir()
    train_oof_path = tmp_path / "train.npz"
    train_durations_path = tmp_path / "train.json"
    train_events_path = tmp_path / "train.csv"
    dev_data_path = tmp_path / "dev.npz"
    dev_durations_path = tmp_path / "dev.json"
    dev_events_path = tmp_path / "dev.csv"
    upstream_paths = (
        train_oof_path,
        train_durations_path,
        train_events_path,
        dev_data_path,
        dev_durations_path,
        dev_events_path,
        v11 / "burden_model.ubj",
        v11 / "frozen_protocol.json",
        v12 / "direct_burden_regressor.ubj",
        v12 / "frozen_protocol.json",
        v13 / "frozen_protocol.json",
        v13 / "train_oof_tier_probabilities.npz",
    )
    for index, path in enumerate(upstream_paths):
        path.write_bytes(f"input-{index}".encode("ascii"))
    args = SimpleNamespace(
        v11_dir=str(v11),
        v12_dir=str(v12),
        v13_dir=str(v13),
        train_oof=str(train_oof_path),
        train_durations=str(train_durations_path),
        train_events_csv=str(train_events_path),
        dev_data=str(dev_data_path),
        dev_durations=str(dev_durations_path),
        dev_events_csv=str(dev_events_path),
        output_dir=str(output),
        random_state=42,
        maximum_rows_per_patient=1000,
        n_estimators=300,
        max_depth=3,
        inference_chunk_rows=25000,
    )
    v13_oof = {
        "patient_ids": np.asarray(["train-patient"]),
        "record_ids": np.asarray(["train-record"]),
        "starts_seconds": np.asarray([0.0]),
        "oof_fold": np.asarray([0]),
        "target_burden": np.asarray([0.0], dtype=np.float32),
    }
    train_oof = {
        **{key: value.copy() for key, value in v13_oof.items() if key != "target_burden"},
        "selected_oof_probability": np.asarray([0.1], dtype=np.float32),
    }
    ordered = np.zeros((1, 3), dtype=np.float32)
    selection = {
        "tiers": {
            "tier10": _row(0.82, 1, 0.25, 1.5),
            "tier30": _row(0.82, 75, 0.061, 0.65),
            "tier90": _row(0.85, 1, 0.0, 0.0),
        }
    }
    dev_batch = SimpleNamespace(
        patient_ids=np.asarray(["dev-patient"]),
        record_ids=np.asarray(["dev-record"]),
        starts_seconds=np.asarray([0.0]),
    )
    dev_open_count = 0

    class SavedModel:
        def __init__(self, name):
            self.name = name

        def save_model(self, path):
            Path(path).write_bytes(self.name.encode("ascii"))

    class Calibrator:
        @staticmethod
        def transform(values):
            return np.asarray(values, dtype=np.float32)

    def open_dev_after_freeze(path):
        nonlocal dev_open_count
        dev_open_count += 1
        assert Path(path).resolve() == dev_data_path.resolve()
        protocol_path = output / "frozen_protocol.json"
        assert protocol_path.is_file()
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        assert fine_search.verify_frozen_fingerprints(protocol)
        for name in ("tier10", "tier30", "tier90"):
            assert (output / f"{name}_classifier.ubj").is_file()
        return dev_batch

    def split_event_path(path, split):
        return train_events_path if split == "train" else dev_events_path

    def duration_identity(path):
        if Path(path).resolve() == train_durations_path.resolve():
            return {"train-record": 3600.0}, "train-duration-token"
        return {"dev-record": 3600.0}, "dev-duration-token"

    accepted_tiers = {
        "tier10": _row(0.82, 1, 0.25, 1.5),
        "tier30": _row(0.82, 75, 0.061, 0.65),
        "tier90": _row(0.85, 1, 0.0, 0.0),
    }
    patches = [
        patch.object(fine_search, "_parse_args", return_value=args),
        patch.object(
            fine_search,
            "_load_v13_oof",
            return_value=(
                {"freeze_token": "upstream-v13-token"},
                v13 / "frozen_protocol.json",
                v13 / "train_oof_tier_probabilities.npz",
                v13_oof,
                ordered,
            ),
        ),
        patch.object(fine_search, "_validate_v13_lineage", return_value=True),
        patch.object(
            persistence.heads,
            "_validated_split_event_file",
            side_effect=split_event_path,
        ),
        patch.object(
            persistence.heads, "_duration_identity", side_effect=duration_identity
        ),
        patch.object(persistence.heads, "_load_event_table", return_value=[]),
        patch.object(persistence.heads, "merge_event_rows", return_value=[]),
        patch.object(persistence.heads, "_validate_event_rows", return_value=True),
        patch.object(
            persistence,
            "persistent_threshold_metric_table",
            return_value=[_row(0.82, 1, 0.25, 1.0)],
        ),
        patch.object(
            fine_search,
            "select_fine_joint_working_point",
            return_value=selection,
        ),
        patch.object(
            persistence.heads, "_validated_train_oof", return_value=train_oof
        ),
        patch.object(
            persistence.heads,
            "causal_probability_history_features",
            side_effect=lambda patient_ids, *_: np.zeros(
                (len(patient_ids), 13), dtype=np.float32
            ),
        ),
        patch.object(
            persistence.heads,
            "trailing_burden_target",
            side_effect=lambda patient_ids, *_: np.zeros(
                len(patient_ids), dtype=np.float32
            ),
        ),
        patch.object(
            persistence.heads,
            "_fit_final_heads",
            return_value=(
                {name: SavedModel(name) for name in ("tier10", "tier30", "tier90")},
                {name: {"training_rows": 1} for name in ("tier10", "tier30", "tier90")},
            ),
        ),
        patch.object(
            persistence.heads,
            "_load_v11_classifier",
            return_value=(object(), Calibrator()),
        ),
        patch.object(persistence.heads, "_load_v12_regressor", return_value=object()),
        patch.object(
            persistence.heads,
            "_load_tier_models",
            return_value={name: object() for name in ("tier10", "tier30", "tier90")},
        ),
        patch.object(
            persistence.WindowBatch, "from_npz", side_effect=open_dev_after_freeze
        ),
        patch.object(
            persistence.heads,
            "_load_durations",
            return_value={"dev-record": 3600.0},
        ),
        patch.object(
            persistence.heads,
            "_batch_identity",
            return_value=({"dev-patient"}, {"dev-record"}, {"dev-record": 3600.0}),
        ),
        patch.object(
            persistence.heads, "assert_disjoint_split_patients", return_value=True
        ),
        patch.object(
            persistence.heads,
            "score_full_timeline",
            return_value=np.asarray([0.1], dtype=np.float32),
        ),
        patch.object(
            persistence.heads,
            "predict_direct_burden",
            return_value=np.asarray([0.0], dtype=np.float32),
        ),
        patch.object(
            persistence.heads,
            "_positive_probability",
            return_value=np.asarray([0.9], dtype=np.float32),
        ),
        patch.object(
            persistence.heads,
            "_continuous_metrics",
            return_value={"mae": 0.060, "bias": -0.015},
        ),
        patch.object(fine_search, "_fine_tier_metrics", return_value=accepted_tiers),
    ]
    with ExitStack() as stack:
        for current_patch in patches:
            stack.enter_context(current_patch)
        assert fine_search.main() is None

    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert dev_open_count == 1
    assert manifest["status"] == (
        "accepted_on_iterative_development_benchmark; eval not loaded"
    )
    assert manifest["data_access_audit"]["dev_loaded_once_after_freeze"] is True
    assert (output / "dev_tiered_burden_fine_search_predictions.npz").is_file()
    assert (output / "metrics.json").is_file()


def test_v15_dev_acceptance_delegates_to_the_unchanged_six_v14_v12_checks():
    metrics = {
        "continuous_burden": {"mae": 0.060, "bias": -0.015},
        "tiers": {
            "tier10": {
                "reference_sensitivity": 0.25,
                "false_escalations_per_hour": 1.5,
            },
            "tier30": {
                "reference_sensitivity": 0.061,
                "false_escalations_per_hour": 0.65,
            },
        },
    }

    checks = fine_search._dev_acceptance_checks(metrics)

    assert checks == persistence.heads.benchmark_acceptance_checks(metrics)
    assert len(checks) == 6
    assert all(checks.values())


def test_nonempty_output_directory_reuse_is_rejected_before_protocol_work(tmp_path):
    output = tmp_path / "existing-output"
    output.mkdir()
    (output / "prior-run.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="output directory is not empty"):
        fine_search._prepare_output_directory(output)


def test_default_configurations_match_the_preregistered_v15_grid():
    configurations = _default_configurations()
    tier10_thresholds = [
        0.760, 0.765, 0.770, 0.775, 0.780, 0.785, 0.790,
        0.795, 0.800, 0.805, 0.810, 0.815, 0.820,
    ]
    tier10_persistence = [1, 2, 3, 5, 8, 10, 15, 20]
    tier30_thresholds = [0.80, 0.81, 0.82, 0.83, 0.84, 0.85]
    tier30_persistence = [45, 50, 55, 60, 65, 70, 75, 80, 85, 90]

    assert configurations == {
        "tier10": [
            (threshold, persistence)
            for threshold in tier10_thresholds
            for persistence in tier10_persistence
        ],
        "tier30": [
            (threshold, persistence)
            for threshold in tier30_thresholds
            for persistence in tier30_persistence
        ],
        "tier90": [(0.85, 1), (0.90, 1), (0.95, 1), (1.00, 1)],
    }


def test_selection_requires_exactly_three_metric_tables():
    tables = _feasible_tables()
    del tables["tier90"]

    with pytest.raises(ValueError, match="metric tables must cover"):
        select_fine_joint_working_point(tables)


def test_selection_rejects_an_extra_metric_table():
    tables = _feasible_tables()
    tables["diagnostic"] = []

    with pytest.raises(ValueError, match="metric tables must cover"):
        select_fine_joint_working_point(tables)


@pytest.mark.parametrize(
    ("tier", "sensitivity", "false_rate"),
    [
        ("tier10", 0.0, 0.0),
        ("tier10", 0.249999, 1.0),
        ("tier10", 0.30, 1.500001),
        ("tier30", 0.0, 0.0),
        ("tier30", 0.060999, 0.5),
        ("tier30", 0.08, 0.650001),
    ],
)
def test_selection_rejects_zero_sensitivity_and_gate_violations(
    tier, sensitivity, false_rate
):
    tables = _feasible_tables()
    original = tables[tier][0]
    tables[tier] = [
        _row(
            original["threshold"],
            original["persistence_seconds"],
            sensitivity,
            false_rate,
        )
    ]

    assert select_fine_joint_working_point(tables) is None


def test_selection_accepts_gate_boundaries():
    tables = _feasible_tables()
    tables["tier10"] = [_row(0.82, 1, 0.25, 1.5)]
    tables["tier30"] = [_row(0.82, 75, 0.061, 0.65)]

    assert select_fine_joint_working_point(tables) is not None


def test_selection_rejects_tier30_threshold_above_tier90():
    tables = _feasible_tables()
    tables["tier30"] = [_row(0.86, 75, 0.08, 0.5)]
    tables["tier90"] = [_row(0.85, 1, 0.10, 0.0)]

    assert select_fine_joint_working_point(tables) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("threshold", float("nan")),
        ("threshold", float("inf")),
        ("threshold", 0.0),
        ("threshold", 1.01),
        ("persistence_seconds", float("nan")),
        ("persistence_seconds", float("inf")),
        ("persistence_seconds", 0),
        ("persistence_seconds", -1),
        ("persistence_seconds", 1.5),
        ("reference_sensitivity", float("nan")),
        ("reference_sensitivity", float("inf")),
        ("reference_sensitivity", -0.01),
        ("reference_sensitivity", 1.01),
        ("false_escalations_per_hour", float("nan")),
        ("false_escalations_per_hour", float("inf")),
        ("false_escalations_per_hour", -0.01),
    ],
)
def test_selection_rejects_non_finite_or_out_of_range_metric_values(field, value):
    tables = _feasible_tables()
    tables["tier10"][0][field] = value

    with pytest.raises(ValueError, match=field):
        select_fine_joint_working_point(tables)


@pytest.mark.parametrize("tier", ["tier10", "tier30", "tier90"])
def test_selection_validates_every_row_in_every_tier(tier):
    tables = _feasible_tables()
    invalid_row = dict(tables[tier][0])
    invalid_row["false_escalations_per_hour"] = float("nan")
    tables[tier].append(invalid_row)

    with pytest.raises(ValueError, match="false_escalations_per_hour"):
        select_fine_joint_working_point(tables)


def test_known_feasible_combination_is_selected_with_threshold_order_enforced():
    tables = _feasible_tables()
    tables["tier10"].append(_row(0.83, 1, 0.50, 0.1))
    tables["tier30"].append(_row(0.81, 75, 0.20, 0.1))

    selected = select_fine_joint_working_point(tables)

    assert selected is not None
    assert {
        tier: (
            selected["tiers"][tier]["threshold"],
            selected["tiers"][tier]["persistence_seconds"],
        )
        for tier in ("tier10", "tier30", "tier90")
    } == {
        "tier10": (0.82, 1),
        "tier30": (0.82, 75),
        "tier90": (0.85, 1),
    }
