"""Full-cohort orchestration tests; no private/raw EEG data required."""
import json
from pathlib import Path

from scripts.run_bci_full_cohort import parse_args, run_cohort


def _write_fake_result(experiment, dataset, subject, args):
    from scripts.run_bci_full_cohort import OUTPUTS, EVIDENCE_FILES, SUMMARY_FILES
    path = (args.output_root / OUTPUTS[experiment] / dataset
            / f"subject_{subject:02d}" / "fake_run")
    path.mkdir(parents=True, exist_ok=True)
    for file in EVIDENCE_FILES[experiment]:
        target = path / file
        target.parent.mkdir(parents=True, exist_ok=True)
        if file.endswith(".csv"):
            target.write_text("trial_index,prediction\n1,1\n")
    summary = {"dataset": dataset, "subject": subject}
    if experiment == "optimized":
        (path / "development_split.json").write_text(json.dumps(summary))
    if experiment == "matched":
        summary.update(frozen_accuracy=0.5, adaptive_accuracy=0.6,
                       accuracy_difference_pp=10.0, adaptive_updates=1)
    else:
        summary.update(accuracy=0.6, updates=1)
    (path / SUMMARY_FILES[experiment]).write_text(json.dumps(summary))
    return path, summary


def test_full_cohort_54_combinations_and_resume(tmp_path):
    args = parse_args(["--output-root", str(tmp_path)])
    calls = []
    def runner(experiment, dataset, subject, args):
        calls.append((experiment, dataset, subject))
        return _write_fake_result(experiment, dataset, subject, args)

    assert run_cohort(args, execute=runner) == 0
    assert len(calls) == 54
    coverage = json.loads((tmp_path / "cohort_coverage/coverage.json").read_text())
    assert coverage["required_count"] == coverage["verified_count"] == 54
    assert coverage["complete"] is True

    assert run_cohort(args, execute=runner) == 0
    assert len(calls) == 54
    coverage = json.loads((tmp_path / "cohort_coverage/coverage.json").read_text())
    assert {row["status"] for row in coverage["rows"]} == {"reused"}


def test_failure_is_visible_and_continues(tmp_path):
    args = parse_args(["--output-root", str(tmp_path), "--experiments", "fixed"])
    calls = []
    def runner(experiment, dataset, subject, args):
        calls.append((dataset, subject))
        if dataset == "2a" and subject == 3:
            raise FileNotFoundError("missing subject dataset")
        return _write_fake_result(experiment, dataset, subject, args)

    assert run_cohort(args, execute=runner) == 1
    assert len(calls) == 18
    coverage = json.loads((tmp_path / "cohort_coverage/coverage.json").read_text())
    assert coverage["verified_count"] == 17
    assert coverage["complete"] is False
    failures = [r for r in coverage["rows"] if r["status"] == "failed"]
    assert len(failures) == 1
    assert failures[0]["subject"] == "A03"
    assert "FileNotFoundError" in failures[0]["error"]


def test_invalid_subject_is_rejected():
    import pytest
    with pytest.raises(SystemExit):
        parse_args(["--subjects", "10"])
