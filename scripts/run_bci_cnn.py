"""Run a single subject or a full 2A/2B frozen CNN cohort."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.adaptation.cnn.config import TrainingConfig
from src.adaptation.experiments.cnn_bci import git_revision, new_run_id, run_cnn_experiment
from src.adaptation.experiments.cnn_results import compare_archived_svm, export_cohort_figures


def run_cohort(args, execute=run_cnn_experiment):
    config = TrainingConfig(seed=args.seed, batch_size=args.batch_size,
                            max_epochs=args.max_epochs, patience=args.patience)
    datasets = ("2a", "2b") if args.dataset == "both" else (args.dataset,)
    subjects = args.subjects or (list(range(1, 10)) if args.dataset == "both" else [1])
    combinations = [(d, s) for d in datasets for s in subjects]
    cohort = Path(args.output_root) / "cohort_runs" / new_run_id()
    cohort.mkdir(parents=True, exist_ok=False)
    metadata = {"datasets": list(datasets), "subjects": subjects,
                "expected_runs": len(combinations), "training_config": asdict(config),
                "data_root": str(args.data_root), "svm_root": str(args.svm_root),
                "commit": git_revision()}
    rows = [{"dataset": d, "subject": f"{d[-1].upper()}{s:02d}",
             "status": "pending"} for d, s in combinations]

    def save_coverage():
        frame = pd.DataFrame(rows)
        frame.to_csv(cohort / "coverage.csv", index=False)
        completed = frame[frame.status == "completed"]
        summaries = []
        for dataset in datasets:
            requested = frame[frame.dataset == dataset]
            group = completed[completed.dataset == dataset]
            row = {"dataset": dataset, "requested_subjects": len(requested),
                   "completed_subjects": len(group), "failed_subjects": int((requested.status == "failed").sum()),
                   "pending_subjects": int((requested.status == "pending").sum())}
            for key in ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa"):
                if not group.empty:
                    row[f"mean_{key}"] = float(group[key].mean())
                    row[f"sd_{key}"] = float(group[key].std(ddof=1)) if len(group) > 1 else None
            if "svm_frozen_accuracy" in group:
                aligned = group.dropna(subset=["svm_frozen_accuracy"])
                row["aligned_svm_subjects"] = len(aligned)
                if len(aligned):
                    for key in ("svm_frozen_accuracy", "svm_adaptive_accuracy", "delta_frozen_pp", "delta_adaptive_pp"):
                        row[f"mean_{key}"] = float(aligned[key].mean())
                    row["mean_cnn_accuracy_aligned"] = float(aligned.accuracy.mean())
            summaries.append(row)
        pd.DataFrame(summaries).to_csv(cohort / "dataset_summary.csv", index=False)
        (cohort / "coverage.json").write_text(json.dumps(
            {**metadata, "completed_runs": len(completed), "dataset_summaries": summaries,
             "runs": rows}, indent=2, allow_nan=False), encoding="utf-8")

    save_coverage()
    for i, (dataset, subject) in enumerate(combinations):
        row = rows[i]
        print(f"[{i+1}/{len(combinations)}] {dataset.upper()} {row['subject']}", flush=True)
        try:
            path = execute(dataset=dataset, subject=subject, config=config,
                           data_root=args.data_root, output_root=args.output_root)
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            for key in ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa",
                        "training_trials", "validation_trials", "evaluation_trials",
                        "best_epoch", "epochs_trained", "training_seconds", "inference_seconds"):
                row[key] = summary[key]
            row["path"] = str(path)
            row.update(compare_archived_svm(path, args.svm_root))
            row["status"] = "completed"
            print(f"  Accuracy: {row['accuracy']:.2%}; {path}", flush=True)
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            print(f"  FAILED: {row['error']}", flush=True)
        save_coverage()
    export_cohort_figures(cohort)
    print(f"Cohort outputs: {cohort}", flush=True)
    return cohort, all(row["status"] == "completed" for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["2a", "2b", "both"], required=True)
    parser.add_argument("--subjects", "--subject", dest="subjects", nargs="+", type=int,
                        choices=range(1, 10), help="Subject numbers; both defaults to all nine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments/cnn_bci"))
    parser.add_argument("--svm-root", type=Path, default=Path("outputs/experiments_recency_h80"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()
    if min(args.batch_size, args.max_epochs, args.patience) < 1:
        parser.error("batch-size, max-epochs and patience must be positive")
    if args.subjects and len(set(args.subjects)) != len(args.subjects):
        parser.error("subject numbers must be unique")
    _, complete = run_cohort(args)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
