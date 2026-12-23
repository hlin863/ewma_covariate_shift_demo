"""Run and audit the entire BCI Competition IV 2A/2B subject cohort.

This module orchestrates the existing single-subject experiment functions.
It does not modify feature extraction, controller thresholds, or label timing.
A coverage manifest is written even when individual subjects fail.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adaptation.twin_adapt.config import TwinAdaptConfig

DATASETS = ("2a", "2b")
SUBJECTS = tuple(range(1, 10))
EXPERIMENTS = ("fixed", "matched", "optimized")
OUTPUTS = {
    "fixed": "twin_adapt_bci",
    "matched": "matched_bci_comparison",
    "optimized": "twin_adapt_optimization",
}
SUMMARY_FILES = {
    "fixed": "summary.json",
    "matched": "comparison_summary.json",
    "optimized": "optimization_summary.json",
}
EVIDENCE_FILES = {
    "fixed": ("trials.csv", "summary.json"),
    "matched": ("paired_predictions.csv", "comparison_summary.json"),
    "optimized": ("candidate_history.csv", "final_evaluation/trials.csv",
                  "development_split.json", "optimization_summary.json"),
}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _validate_run(path: Path, experiment: str, dataset: str, subject: int):
    if not path.is_dir():
        return None
    if not all((path / filename).is_file() and
               (path / filename).stat().st_size > 0
               for filename in EVIDENCE_FILES[experiment]):
        return None
    try:
        summary = json.loads((path / SUMMARY_FILES[experiment]).read_text(
            encoding="utf-8"))
        identity = summary
        if experiment == "optimized":
            identity = json.loads((path / "development_split.json").read_text(encoding="utf-8"))
        if (identity.get("dataset") != dataset
                or int(identity.get("subject", -1)) != subject):
            return None
        if experiment == "matched":
            for name in ("frozen_accuracy", "adaptive_accuracy",
                         "accuracy_difference_pp"):
                if name not in summary:
                    return None
        else:
            for name in ("accuracy", "updates"):
                if name not in summary:
                    return None
        return summary
    except (ValueError, KeyError, TypeError, OSError):
        return None


def _latest_valid(output_root: Path, experiment: str, dataset: str, subject: int):
    parent = output_root / OUTPUTS[experiment] / dataset / f"subject_{subject:02d}"
    if not parent.is_dir():
        return None
    for path in sorted(parent.iterdir(), reverse=True):
        summary = _validate_run(path, experiment, dataset, subject)
        if summary is not None:
            return path, summary
    return None


def _run(experiment, dataset, subject, args):
    if experiment == "fixed":
        from src.adaptation.experiments.twin_adapt_bci import run_bci_experiment
        config = TwinAdaptConfig(
            batch_size=args.batch_size_2a if dataset == "2a" else args.batch_size_2b,
            win_size=args.window, win_size_max=args.max_window,
            gamma=args.gamma, delta=args.delta, label_delay=args.label_delay,
            seed=args.seed,
            recency_half_life=getattr(args, "recency_half_life", None),
        )
        return run_bci_experiment(
            dataset=dataset, subject=subject, config=config,
            data_root=args.data_root,
            output_root=args.output_root / OUTPUTS[experiment],
        )
    if experiment == "matched":
        from src.adaptation.experiments.matched_bci_comparison import (
            run_matched_bci_comparison,
        )
        config = TwinAdaptConfig(
            batch_size=args.batch_size_2a if dataset == "2a" else args.batch_size_2b,
            win_size=args.window, win_size_max=args.max_window,
            gamma=args.gamma, delta=args.delta, label_delay=args.label_delay,
            seed=args.seed,
            recency_half_life=getattr(args, "recency_half_life", None),
        )
        return run_matched_bci_comparison(
            dataset=dataset, subject=subject, config=config,
            data_root=args.data_root,
            output_root=args.output_root / OUTPUTS[experiment],
        )
    from src.adaptation.experiments.twin_adapt_bci import (
        run_optimized_bci_experiment,
    )
    from src.adaptation.twin_adapt.objective import CostObjectiveConfig
    from src.adaptation.twin_adapt.optimization import TwinAdaptSearchSpace
    batch_size = args.batch_size_2a if dataset == "2a" else args.batch_size_2b
    budgets = args.budgets_2a if dataset == "2a" else args.budgets_2b
    space = TwinAdaptSearchSpace(
        batch_size=batch_size, label_delay=args.label_delay, seed=args.seed,
        recency_half_life=getattr(args, "recency_half_life", None),
    )
    return run_optimized_bci_experiment(
        dataset=dataset, subject=subject, search_space=space, budgets=budgets,
        objective=CostObjectiveConfig(alpha=args.alpha, beta=args.beta,
                                      reference_seconds=args.reference_seconds),
        initial_candidates=args.candidates,
        promotion_fraction=args.promotion_fraction,
        data_root=args.data_root,
        output_root=args.output_root / OUTPUTS[experiment],
    )


def run_cohort(args, execute=_run):
    """Run or resume the complete requested matrix; never hide partial failures."""
    rows = []
    pairs = [(experiment, dataset, subject)
             for experiment in args.experiments
             for dataset in args.datasets
             for subject in args.subjects]
    manifest = args.output_root / "cohort_coverage"
    manifest.mkdir(parents=True, exist_ok=True)
    print(f"Checking {len(pairs)} required experiment/subject combinations",
          flush=True)
    for index, (experiment, dataset, subject) in enumerate(pairs, start=1):
        row = {
            "experiment": experiment, "dataset": dataset,
            "subject": f"{'A' if dataset == '2a' else 'B'}{subject:02d}",
            "status": "failed", "path": "", "accuracy": "", "updates": "",
            "error": "", "timestamp": _now(),
        }
        try:
            previous = None if args.rerun else _latest_valid(
                args.output_root, experiment, dataset, subject)
            if previous:
                path, result = previous
                row["status"] = "reused"
            else:
                path, _ = execute(experiment, dataset, subject, args)
                path = Path(path)
                result = _validate_run(path, experiment, dataset, subject)
                if result is None:
                    raise RuntimeError(
                        "Runner returned without required valid output files")
                row["status"] = "completed"
            row["path"] = str(path)
            row["accuracy"] = result.get(
                "accuracy", result.get("adaptive_accuracy", ""))
            row["updates"] = result.get(
                "updates", result.get("adaptive_updates", ""))
            print(f"[{index}/{len(pairs)}] {experiment} {row['subject']}: "
                  f"{row['status']}", flush=True)
        except Exception as exc:
            # Continue collecting failures rather than masking missing subjects.
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{index}/{len(pairs)}] {experiment} {row['subject']}: "
                  f"FAILED: {row['error']}", file=sys.stderr, flush=True)
        rows.append(row)
        _atomic_json(manifest / "coverage.json", {
            "scope": "BCI Competition IV datasets 2A/2B, subjects 1..9",
            "generated_at": _now(), "commit": _git_sha(),
            "required_count": len(pairs),
            "verified_count": sum(r["status"] in ("completed", "reused")
                                  for r in rows),
            "complete": (len(rows) == len(pairs) and all(
                r["status"] in ("completed", "reused") for r in rows)),
            "rows": rows,
        })
        csv_path = manifest / "coverage.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
    complete = len(rows) == len(pairs) and all(
        row["status"] in ("completed", "reused") for row in rows)
    print(f"Coverage: {sum(r['status'] in ('completed', 'reused') for r in rows)}"
          f"/{len(pairs)} verified; complete={complete}")
    return 0 if complete else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS,
                        default=list(DATASETS))
    parser.add_argument("--subjects", nargs="+", type=int,
                        default=list(SUBJECTS))
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS,
                        default=list(EXPERIMENTS))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("outputs/experiments"))
    parser.add_argument("--rerun", action="store_true",
                        help="Recompute even when a valid saved run exists")
    parser.add_argument("--batch-size-2a", type=int, default=10)
    parser.add_argument("--batch-size-2b", type=int, default=40)
    parser.add_argument("--window", type=int, default=5,
                        help="Must be smaller than each dataset batch size")
    parser.add_argument("--max-window", type=int, default=120)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--delta", type=float, default=0.85)
    parser.add_argument("--label-delay", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recency-half-life", type=float, default=None,
                        help="Optional SVM forgetting half-life in replay trials")
    parser.add_argument("--budgets-2a", nargs="+", type=int, default=[20, 40])
    parser.add_argument("--budgets-2b", nargs="+", type=int, default=[40, 80])
    parser.add_argument("--candidates", type=int, default=6)
    parser.add_argument("--promotion-fraction", type=float, default=1 / 3)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--reference-seconds", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.recency_half_life is not None:
        from math import isfinite
        if not isfinite(args.recency_half_life) or args.recency_half_life <= 0:
            parser.error("--recency-half-life must be finite and positive")
        if args.output_root.resolve() == Path("outputs/experiments").resolve():
            parser.error("Use a separate --output-root for recency experiments")
        # Do not reuse older runs produced with a different weighting policy.
        args.rerun = True
    if not all(1 <= subject <= 9 for subject in args.subjects):
        parser.error("subjects must be integers from 1 through 9")
    if not (0 < args.window < min(args.batch_size_2a, args.batch_size_2b)):
        parser.error("--window must be less than both batch sizes")
    if args.label_delay < -1:
        parser.error("--label-delay must be -1 or a nonnegative batch count")
    if args.label_delay == -1:
        args.label_delay = None
    if any(x < 1 for x in args.budgets_2a + args.budgets_2b):
        parser.error("budgets must be positive")
    return args


def main(argv=None):
    return run_cohort(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
