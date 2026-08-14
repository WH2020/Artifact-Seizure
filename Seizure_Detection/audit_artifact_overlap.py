"""Audit raw patient-token overlap before adding a TUAR artifact gate."""

import argparse
import json
from pathlib import Path


def _tokens(audit):
    return {
        str(record["patient_id"]).split("::")[-1]
        for record in audit.get("records", [])
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seizure-audit", required=True)
    parser.add_argument("--artifact-audit", required=True)
    parser.add_argument("--split-audit")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    seizure = json.loads(Path(args.seizure_audit).read_text(encoding="utf-8"))
    artifact = json.loads(Path(args.artifact_audit).read_text(encoding="utf-8"))
    seizure_tokens = _tokens(seizure)
    artifact_tokens = _tokens(artifact)
    overlap = sorted(seizure_tokens & artifact_tokens)
    test_overlap = []
    if args.split_audit:
        split = json.loads(Path(args.split_audit).read_text(encoding="utf-8"))
        test_tokens = {
            str(patient).split("::")[-1]
            for patient in split["test"]["patient_ids"]
        }
        test_overlap = sorted(test_tokens & artifact_tokens)
    payload = {
        "seizure_patients": len(seizure_tokens),
        "artifact_patients": len(artifact_tokens),
        "overlap_patients": overlap,
        "overlap_patient_count": len(overlap),
        "test_overlap_patients": test_overlap,
        "test_overlap_patient_count": len(test_overlap),
        "artifact_gate_allowed_for_independent_test": len(test_overlap) == 0,
        "required_action": (
            "exclude every overlapping raw patient token from artifact training before enabling the gate"
            if overlap
            else "no raw patient-token overlap detected"
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
