"""Convert raw CHB-MIT EDF records into the optimized WindowBatch format."""

import argparse
import gc
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

import numpy as np

try:
    from .optimized_pipeline.contracts import WindowBatch
    from .optimized_pipeline.features import (
        CERIBELL_FEATURE_SCHEMA_ID,
        FEATURE_SCHEMA_ID,
        extract_ceribell_features,
        extract_robust_features,
    )
except ImportError:
    from optimized_pipeline.contracts import WindowBatch
    from optimized_pipeline.features import (
        CERIBELL_FEATURE_SCHEMA_ID,
        FEATURE_SCHEMA_ID,
        extract_ceribell_features,
        extract_robust_features,
    )


TARGET_CHANNELS = ("F7-T7", "T7-P7", "F8-T8", "T8-P8")
TARGET_ELECTRODE_PAIRS = (("F7", "T7"), ("T7", "P7"), ("F8", "T8"), ("T8", "P8"))
CERIBELL_CHANNELS = (
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
)
CERIBELL_ELECTRODE_PAIRS = tuple(
    tuple(channel.split("-", maxsplit=1)) for channel in CERIBELL_CHANNELS
)
MONTAGE_CHOICES = ("temporal4", "ceribell8")
CASE_TO_SUBJECT = {"chb21": "chb01"}
FEATURE_BLOCK_WINDOWS = 4096
FILE_BLOCK_RE = re.compile(
    r"(?ms)^File Name:\s*(?P<name>\S+\.edf)\s*$"
    r"(?P<body>.*?)(?=^File Name:|\Z)"
)
START_RE = re.compile(r"(?m)^Seizure(?: \d+)? Start Time:\s*(\d+)\s+seconds\s*$")
END_RE = re.compile(r"(?m)^Seizure(?: \d+)? End Time:\s*(\d+)\s+seconds\s*$")
COUNT_RE = re.compile(r"(?m)^Number of Seizures in File:\s*(\d+)\s*$")


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, help="Directory containing chbXX folders")
    parser.add_argument("--output", required=True, help="Output WindowBatch NPZ")
    parser.add_argument("--durations-output", required=True, help="Output record-duration JSON")
    parser.add_argument("--patients", nargs="*", help="Patients to process; default is every chbXX folder")
    parser.add_argument("--records", nargs="*", help="Optional EDF basenames to process")
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--audit-output", help="Optional conversion audit JSON")
    parser.add_argument("--verify-checksums", action="store_true")
    parser.add_argument("--staging-dir", help="Directory for temporary feature memmaps")
    parser.add_argument(
        "--resume-staging",
        action="store_true",
        help=(
            "Reuse validated per-record feature memmaps from --staging-dir; "
            "disabled by default"
        ),
    )
    parser.add_argument(
        "--montage",
        choices=MONTAGE_CHOICES,
        default="temporal4",
        help="Output montage; temporal4 preserves the historical four-channel format",
    )
    return parser.parse_args()


def parse_summary(path):
    text = Path(path).read_text(encoding="utf-8", errors="strict")
    result = {}
    for match in FILE_BLOCK_RE.finditer(text):
        starts = [float(value) for value in START_RE.findall(match.group("body"))]
        ends = [float(value) for value in END_RE.findall(match.group("body"))]
        if len(starts) != len(ends):
            raise ValueError(f"mismatched seizure starts and ends in {match.group('name')}")
        counts = COUNT_RE.findall(match.group("body"))
        if len(counts) != 1 or int(counts[0]) != len(starts):
            raise ValueError(
                f"declared seizure count does not match intervals in {match.group('name')}"
            )
        if any(start < 0 or end <= start for start, end in zip(starts, ends)):
            raise ValueError(f"invalid seizure interval in {match.group('name')}")
        result[match.group("name")] = tuple(zip(starts, ends))
    return result


def _normalize_channel(label):
    normalized = str(label).strip().upper()
    normalized = normalized.removeprefix("EEG ").removesuffix("-REF")
    return re.sub(r"\s*-\s*", "-", normalized)


def _physical_scale_to_uv(dimension):
    key = str(dimension).strip().replace("μ", "µ")
    scales = {"uV": 1.0, "µV": 1.0, "mV": 1000.0, "V": 1_000_000.0}
    if key not in scales:
        raise ValueError(f"unsupported EDF physical dimension: {dimension!r}")
    return scales[key]


def _montage_config(montage):
    if montage == "temporal4":
        return TARGET_CHANNELS, TARGET_ELECTRODE_PAIRS, 40, FEATURE_SCHEMA_ID, extract_robust_features
    if montage == "ceribell8":
        return (
            CERIBELL_CHANNELS,
            CERIBELL_ELECTRODE_PAIRS,
            80,
            CERIBELL_FEATURE_SCHEMA_ID,
            extract_ceribell_features,
        )
    raise ValueError(f"unsupported montage: {montage!r}")


def _label_index(labels, candidate):
    try:
        return labels.index(candidate)
    except ValueError:
        return None


def _o1_aliases(electrode):
    return ("O1", "01") if electrode == "O1" else (electrode,)


def _corrections_for_sources(target, source_labels):
    corrections = []
    for source_label in source_labels:
        components = source_label.split("-")
        if "01" in components:
            corrections.append(
                {
                    "source_label": source_label,
                    "correction": "01->O1",
                    "target_channel": target,
                }
            )
    return corrections


def _ceribell_signal_spec(labels, target, left, right, path):
    direct_candidates = [(target,)]
    for right_alias in _o1_aliases(right):
        candidate = f"{left}-{right_alias}"
        if candidate != target:
            direct_candidates.append((candidate,))

    for (source_label,) in direct_candidates:
        source_index = _label_index(labels, source_label)
        if source_index is not None:
            return (source_index, None), {
                "channel": target,
                "source_type": "direct",
                "construction": "direct_bipolar",
                "source_channels": [source_label],
                "corrections": _corrections_for_sources(target, (source_label,)),
            }

    construction_candidates = []
    for right_alias in _o1_aliases(right):
        construction_candidates.append(
            ("common_cs2_reference_subtraction", f"{left}-CS2", f"{right_alias}-CS2")
        )
    for right_alias in _o1_aliases(right):
        construction_candidates.append(
            ("single_electrode_reference_subtraction", left, right_alias)
        )
    for construction, left_label, right_label in construction_candidates:
        left_index = _label_index(labels, left_label)
        right_index = _label_index(labels, right_label)
        if left_index is not None and right_index is not None:
            source_labels = (left_label, right_label)
            return (left_index, right_index), {
                "channel": target,
                "source_type": "constructed",
                "construction": construction,
                "source_channels": list(source_labels),
                "corrections": _corrections_for_sources(target, source_labels),
            }
    raise ValueError(f"{path} cannot construct target channel {target}")


def _selected_signal_specs(reader, path, montage="temporal4", include_channel_audit=False):
    labels = [_normalize_channel(label) for label in reader.getSignalLabels()]
    target_channels, electrode_pairs, _, _, _ = _montage_config(montage)
    signal_specs = []
    channel_audit = []
    for target, (left, right) in zip(target_channels, electrode_pairs):
        if montage == "ceribell8":
            signal_spec, source_audit = _ceribell_signal_spec(
                labels, target, left, right, path
            )
        elif target in labels:
            signal_spec = (labels.index(target), None)
            source_audit = {
                "channel": target,
                "source_type": "direct",
                "construction": "direct_bipolar",
                "source_channels": [target],
                "corrections": [],
            }
        else:
            left_candidates = [
                index for index, label in enumerate(labels) if label in (left, f"{left}-CS2")
            ]
            right_candidates = [
                index for index, label in enumerate(labels) if label in (right, f"{right}-CS2")
            ]
            if not left_candidates or not right_candidates:
                raise ValueError(f"{path} cannot construct target channel {target}")
            signal_spec = (left_candidates[0], right_candidates[0])
            source_audit = {
                "channel": target,
                "source_type": "constructed",
                "construction": "legacy_reference_subtraction",
                "source_channels": [labels[signal_spec[0]], labels[signal_spec[1]]],
                "corrections": [],
            }
        signal_specs.append(signal_spec)
        channel_audit.append(source_audit)
    used_indices = [index for spec in signal_specs for index in spec if index is not None]
    rates = [float(reader.getSampleFrequency(index)) for index in used_indices]
    if len(set(rates)) != 1:
        raise ValueError(f"{path} selected channels have different sampling rates")
    scales = [
        (
            _physical_scale_to_uv(reader.getPhysicalDimension(left_index)),
            _physical_scale_to_uv(reader.getPhysicalDimension(right_index))
            if right_index is not None
            else None,
        )
        for left_index, right_index in signal_specs
    ]
    result = (signal_specs, scales, rates[0])
    return result + (channel_audit,) if include_channel_audit else result


def _record_metadata(path, montage="temporal4", include_channel_audit=False):
    try:
        import pyedflib
    except ImportError as error:
        raise RuntimeError("pyedflib is required to convert CHB-MIT EDF files") from error

    reader = pyedflib.EdfReader(str(path))
    try:
        signal_specs, scales, sampling_rate, channel_audit = _selected_signal_specs(
            reader, path, montage=montage, include_channel_audit=True
        )
        duration = float(reader.getFileDuration())
        sample_counts = [int(reader.getNSamples()[index]) for spec in signal_specs for index in spec if index is not None]
    finally:
        reader.close()
    if len(set(sample_counts)) != 1:
        raise ValueError(f"{path} selected channels have different sample counts")
    result = (signal_specs, scales, sampling_rate, duration, sample_counts[0])
    return result + (channel_audit,) if include_channel_audit else result


def _extract_record_features(
    path, staging_path, window_seconds, montage="temporal4", include_channel_audit=False
):
    try:
        import pyedflib
    except ImportError as error:
        raise RuntimeError("pyedflib is required to convert CHB-MIT EDF files") from error

    signal_specs, scales, sampling_rate, duration, sample_count, channel_audit = _record_metadata(
        path, montage=montage, include_channel_audit=True
    )
    _, _, feature_dim, _, feature_extractor = _montage_config(montage)
    window_samples = int(round(sampling_rate * window_seconds))
    window_count = sample_count // window_samples
    feature_map = np.memmap(
        staging_path, dtype=np.float32, mode="w+", shape=(window_count, feature_dim)
    )
    reader = pyedflib.EdfReader(str(path))
    try:
        for window_start in range(0, window_count, FEATURE_BLOCK_WINDOWS):
            block_windows = min(FEATURE_BLOCK_WINDOWS, window_count - window_start)
            sample_start = window_start * window_samples
            sample_size = block_windows * window_samples
            channels = []
            for (left_index, right_index), (left_scale, right_scale) in zip(signal_specs, scales):
                signal = np.asarray(
                    reader.readSignal(left_index, sample_start, sample_size), dtype=np.float64
                ) * left_scale
                if right_index is not None:
                    signal -= np.asarray(
                        reader.readSignal(right_index, sample_start, sample_size), dtype=np.float64
                    ) * right_scale
                channels.append(signal)
            data = np.column_stack(channels)
            block_features = feature_extractor(data, sampling_rate, window_seconds).astype(
                np.float32, copy=False
            )
            if block_features.shape != (block_windows, feature_dim):
                raise ValueError(
                    f"{path} produced feature shape {block_features.shape}; "
                    f"expected {(block_windows, feature_dim)}"
                )
            feature_map[window_start : window_start + block_windows] = block_features
    finally:
        reader.close()
    feature_map.flush()
    result = (feature_map, sampling_rate, duration)
    return result + (channel_audit,) if include_channel_audit else result


def _load_valid_staging_features(path, staging_path, window_seconds, montage="temporal4"):
    """Return a validated staging memmap and fresh EDF metadata, or None."""
    if not staging_path.is_file():
        return None

    signal_specs, scales, sampling_rate, duration, sample_count, channel_audit = _record_metadata(
        path, montage=montage, include_channel_audit=True
    )
    del signal_specs, scales
    _, _, feature_dim, _, _ = _montage_config(montage)
    window_samples = int(round(sampling_rate * window_seconds))
    if window_samples <= 0:
        raise ValueError("window_seconds produces a non-positive window size")
    window_count = sample_count // window_samples
    expected_shape = (window_count, feature_dim)
    expected_bytes = int(np.prod(expected_shape)) * np.dtype(np.float32).itemsize
    if staging_path.stat().st_size != expected_bytes:
        return None

    feature_map = np.memmap(
        staging_path, dtype=np.float32, mode="r", shape=expected_shape
    )
    valid = True
    for start in range(0, window_count, FEATURE_BLOCK_WINDOWS):
        block = feature_map[start : start + FEATURE_BLOCK_WINDOWS]
        if not np.isfinite(block).all() or not np.any(block != 0.0, axis=1).all():
            valid = False
            break
    if not valid:
        del feature_map
        return None
    return feature_map, sampling_rate, duration, channel_audit


def _load_official_records(data_root):
    records_path = data_root / "RECORDS"
    if not records_path.is_file():
        raise ValueError(f"missing official RECORDS file: {records_path}")
    return tuple(
        PurePosixPath(line.strip()).as_posix()
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def _load_official_seizure_records(data_root):
    path = data_root / "RECORDS-WITH-SEIZURES"
    if not path.is_file():
        raise ValueError(f"missing RECORDS-WITH-SEIZURES file: {path}")
    return {
        PurePosixPath(line.strip()).as_posix()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _manifest_target(data_root, relative_path):
    return data_root.joinpath(*PurePosixPath(relative_path).parts)


def _verify_official_checksums(data_root):
    checksum_path = data_root / "SHA256SUMS.txt"
    if not checksum_path.is_file():
        raise ValueError(f"missing checksum manifest: {checksum_path}")
    checked = 0
    missing = []
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        relative = PurePosixPath(relative.strip()).as_posix()
        target = _manifest_target(data_root, relative)
        if not target.is_file():
            missing.append(relative)
            continue
        digest = hashlib.sha256()
        with target.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest().lower() != expected.lower():
            raise ValueError(f"checksum mismatch: {target}")
        checked += 1
    return checked, tuple(sorted(missing))


def _window_labels(window_count, intervals, window_seconds):
    starts = np.arange(window_count, dtype=float) * window_seconds
    ends = starts + window_seconds
    labels = np.zeros(window_count, dtype=np.int8)
    for seizure_start, seizure_end in intervals:
        if seizure_end > window_count * window_seconds + window_seconds:
            raise ValueError("seizure interval exceeds the retained record duration")
        overlap = np.maximum(
            0.0,
            np.minimum(ends, seizure_end) - np.maximum(starts, seizure_start),
        )
        labels[overlap >= 0.5 * window_seconds] = 1
    return starts, labels


def convert_chbmit(
    data_root,
    output,
    durations_output,
    patients=None,
    records=None,
    window_seconds=1.0,
    audit_output=None,
    verify_checksums=False,
    staging_dir=None,
    montage="temporal4",
    resume_staging=False,
):
    data_root = Path(data_root).resolve()
    channel_order, _, feature_dim, feature_schema_id, _ = _montage_config(montage)
    official_records = _load_official_records(data_root)
    official_seizure_records = _load_official_seizure_records(data_root)
    if verify_checksums:
        verified_files, checksum_missing_files = _verify_official_checksums(data_root)
    else:
        verified_files, checksum_missing_files = 0, ()
    patient_names = patients or sorted(path.name for path in data_root.glob("chb[0-9][0-9]") if path.is_dir())
    selected_records = set(records or ())
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(staging_dir) if staging_dir else output.parent / ".chbmit_staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    feature_paths = []
    feature_shapes = []
    label_parts = []
    patient_parts = []
    record_parts = []
    start_parts = []
    durations = {}
    record_audits = []
    missing_official_records = []
    unlisted_summary_records = []
    seizure_record_mismatches = []
    summary_missing_records = []

    for patient in patient_names:
        patient_dir = data_root / patient
        summaries = tuple(patient_dir.glob("*-summary.txt"))
        if len(summaries) != 1:
            raise ValueError(f"{patient_dir} must contain exactly one summary file")
        annotations = parse_summary(summaries[0])
        official_patient_records = [
            _manifest_target(data_root, relative)
            for relative in official_records
            if PurePosixPath(relative).parts[0] == patient
        ]
        missing_official_records.extend(
            str(path.relative_to(data_root))
            for path in official_patient_records
            if not path.is_file()
        )
        official_patient_names = {path.name for path in official_patient_records}
        for annotation_name, intervals in annotations.items():
            if annotation_name not in official_patient_names:
                summary_missing_records.append(
                    {
                        "case": patient,
                        "edf_name": annotation_name,
                        "truth_events": len(intervals),
                    }
                )
                if intervals:
                    raise ValueError(
                        f"summary references a missing seizure record: {patient}/{annotation_name}"
                    )
        edf_paths = sorted(path for path in official_patient_records if path.is_file())
        if selected_records:
            edf_paths = [path for path in edf_paths if path.name in selected_records]
        for edf_path in edf_paths:
            relative_record = edf_path.relative_to(data_root).as_posix()
            if edf_path.name not in annotations:
                unlisted_summary_records.append(relative_record)
                if relative_record in official_seizure_records:
                    raise ValueError(
                        f"official seizure record is missing from summary: {relative_record}"
                    )
            summary_has_seizure = bool(annotations.get(edf_path.name, ()))
            official_has_seizure = relative_record in official_seizure_records
            if summary_has_seizure != official_has_seizure:
                seizure_record_mismatches.append(
                    {
                        "record": relative_record,
                        "summary_has_seizure": summary_has_seizure,
                        "official_list_has_seizure": official_has_seizure,
                        "sidecar_present": Path(str(edf_path) + ".seizures").is_file(),
                    }
                )
            staging_path = staging_root / f"{patient}_{edf_path.stem}.features.f32"
            resumed = False
            reusable = None
            if resume_staging:
                reusable = _load_valid_staging_features(
                    edf_path, staging_path, window_seconds, montage=montage
                )
            if reusable is not None:
                features, sampling_rate, duration, channel_sources = reusable
                reusable = None
                resumed = True
            else:
                features, sampling_rate, duration, channel_sources = _extract_record_features(
                    edf_path,
                    staging_path,
                    window_seconds,
                    montage=montage,
                    include_channel_audit=True,
                )
            starts, labels = _window_labels(
                features.shape[0], annotations.get(edf_path.name, ()), window_seconds
            )
            subject = CASE_TO_SUBJECT.get(patient, patient)
            patient_id = f"chbmit::{subject}"
            stream_id = f"{patient_id}::{edf_path.name}"
            feature_paths.append(staging_path)
            feature_shapes.append(features.shape)
            label_parts.append(labels)
            patient_parts.append(np.full(features.shape[0], patient_id))
            record_parts.append(np.full(features.shape[0], edf_path.name))
            start_parts.append(starts)
            durations[stream_id] = duration
            record_audits.append(
                {
                    "case": patient,
                    "subject_id": patient_id,
                    "edf_name": edf_path.name,
                    "duration_seconds": duration,
                    "sampling_rate_hz": sampling_rate,
                    "windows": int(features.shape[0]),
                    "seizure_windows": int(labels.sum()),
                    "truth_events": len(annotations.get(edf_path.name, ())),
                    "summary_listed": edf_path.name in annotations,
                    "montage": montage,
                    "channel_order": list(channel_order),
                    "feature_dim": feature_dim,
                    "staging_reused": resumed,
                    "channel_sources": channel_sources,
                    "channel_corrections": [
                        correction
                        for source in channel_sources
                        for correction in source["corrections"]
                    ],
                }
            )
            print(
                f"{'reused' if resumed else 'processed'} {patient}/{edf_path.name}: "
                f"windows={features.shape[0]}, "
                f"seizure_windows={int(labels.sum())}"
            )
            del features
            gc.collect()

    if not feature_paths:
        raise ValueError("no EDF records matched the requested selection")
    total_windows = sum(shape[0] for shape in feature_shapes)
    assembled_path = staging_root / "all_features.f32"
    assembled = np.memmap(
        assembled_path, dtype=np.float32, mode="w+", shape=(total_windows, feature_dim)
    )
    cursor = 0
    for feature_path, shape in zip(feature_paths, feature_shapes):
        part = np.memmap(feature_path, dtype=np.float32, mode="r", shape=shape)
        assembled[cursor : cursor + shape[0]] = part
        cursor += shape[0]
        del part
    assembled.flush()
    batch = WindowBatch(
        features=assembled,
        labels=np.concatenate(label_parts),
        patient_ids=np.concatenate(patient_parts),
        record_ids=np.concatenate(record_parts),
        starts_seconds=np.concatenate(start_parts),
        window_seconds=window_seconds,
        feature_schema_id=feature_schema_id,
    )
    batch_size = batch.size
    batch.to_npz(output)
    durations_output = Path(durations_output)
    durations_output.parent.mkdir(parents=True, exist_ok=True)
    durations_output.write_text(json.dumps(durations, indent=2, sort_keys=True), encoding="utf-8")
    if audit_output:
        audit_payload = {
            "data_root": str(data_root),
            "feature_schema_id": feature_schema_id,
            "montage": montage,
            "channel_order": list(channel_order),
            "feature_dim": feature_dim,
            "window_seconds": window_seconds,
            "selected_cases": patient_names,
            "subject_aliases": CASE_TO_SUBJECT,
            "selected_records": len(record_audits),
            "retained_windows": int(batch.size),
            "retained_hours": float(sum(durations.values()) / 3600.0),
            "positive_windows": int(batch.labels.sum()),
            "truth_events": int(sum(item["truth_events"] for item in record_audits)),
            "missing_official_records": sorted(set(missing_official_records)),
            "summary_unlisted_official_records": sorted(set(unlisted_summary_records)),
            "summary_missing_records": summary_missing_records,
            "seizure_record_mismatches": seizure_record_mismatches,
            "verify_checksums": bool(verify_checksums),
            "verified_files": verified_files,
            "checksum_missing_files": list(checksum_missing_files),
            "records": record_audits,
        }
        audit_path = Path(audit_output)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(
            json.dumps(audit_payload, indent=2, sort_keys=True), encoding="utf-8"
        )
    del batch, assembled
    gc.collect()
    for feature_path in feature_paths:
        feature_path.unlink(missing_ok=True)
    assembled_path.unlink(missing_ok=True)
    if not any(staging_root.iterdir()):
        staging_root.rmdir()
    print(f"saved {batch_size} windows to {output}")


def main():
    args = _parse_args()
    convert_chbmit(
        args.data_root,
        args.output,
        args.durations_output,
        patients=args.patients,
        records=args.records,
        window_seconds=args.window_seconds,
        audit_output=args.audit_output,
        verify_checksums=args.verify_checksums,
        staging_dir=args.staging_dir,
        montage=args.montage,
        resume_staging=args.resume_staging,
    )


if __name__ == "__main__":
    main()
