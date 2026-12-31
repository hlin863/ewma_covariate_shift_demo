"""Controlled BCI Competition IV 2A/2B Stage-II window-size sweep.

Reuses the canonical Table 1 runner without changing its preprocessing.
Selection is based on *test feasibility/coverage*, not matching published
confirmation counts or maximising significant p-values. A separate,
labelled drift benchmark is required for optimal detection-performance claims.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd

WINDOWS = (5, 10, 15, 20)
TESTED = frozenset(("confirmed", "rejected"))


def summarise_events(events_dir: Path, h: int) -> tuple[list[dict], list[dict]]:
    """Compute denominators from saved Stage-I warnings, not Stage-II rows."""
    subjects, events = [], []
    for path in sorted(events_dir.glob("*/*_stage1.csv")):
        dataset, subject = path.parent.name, path.stem.replace("_stage1", "")
        stage1 = pd.read_csv(path)
        stage2 = pd.read_csv(path.with_name(f"{subject}_stage2.csv"))
        n_warnings = int(stage1["stage_1_alarm"].astype(bool).sum())
        n_tested = int(stage2["status"].isin(TESTED).sum())
        n_confirmed = int(stage2["status"].eq("confirmed").sum())
        n_pending = int(stage2["status"].eq("pending_current_window").sum())
        subjects.append({
            "H": h, "dataset": dataset, "subject": subject,
            "warnings": n_warnings, "tested": n_tested,
            "confirmed": n_confirmed, "pending": n_pending,
            "coverage": n_tested / n_warnings if n_warnings else float("nan"),
            "mean_confirmation_lag": (
                float((stage2.loc[stage2["status"].isin(TESTED), "validation_time"]
                       - stage2.loc[stage2["status"].isin(TESTED), "alarm_time"]).mean())
                if n_tested else float("nan")
            ),
        })
        for row in stage2.to_dict("records"):
            events.append({"H": h, "dataset": dataset, "subject": subject, **row})
    if not subjects:
        raise RuntimeError(f"No per-subject outputs found in {events_dir}")
    return subjects, events


def summarise_sweep(subjects: pd.DataFrame) -> pd.DataFrame:
    output = []
    for h, group in subjects.groupby("H", sort=True):
        warnings = int(group["warnings"].sum())
        tested = int(group["tested"].sum())
        output.append({
            "H": int(h), "subjects": len(group), "warnings": warnings,
            "tested": tested, "confirmed": int(group["confirmed"].sum()),
            "pending": int(group["pending"].sum()),
            "tested_per_warning": tested / warnings if warnings else float("nan"),
            "mean_confirmation_lag": (
                float(group["mean_confirmation_lag"].mean())
                if group["mean_confirmation_lag"].notna().any() else float("nan")
            ),
        })
    return pd.DataFrame(output).sort_values("H").reset_index(drop=True)


def select_h(summary: pd.DataFrame, min_coverage: float) -> tuple[int | None, str]:
    """Predeclared conservative feasibility rule, not drift-accuracy optimisation."""
    eligible = summary.loc[
        (summary["warnings"] > 0)
        & (summary["tested_per_warning"] >= min_coverage)
    ].sort_values("H")
    if eligible.empty:
        return None, (
            "No candidate meets the predeclared Stage-II testing coverage threshold. "
            "Report results without choosing an H; obtain a labelled drift benchmark."
        )
    return int(eligible.iloc[0]["H"]), (
        "Smallest H meeting predeclared Stage-II testing coverage threshold; "
        "NOT demonstrated optimal drift detection. Confirm on independent data."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-2a", type=Path, default=Path("data/raw/bci_competition_iv_2a"))
    parser.add_argument("--labels-2a", type=Path, default=None)
    parser.add_argument("--data-2b", type=Path, default=Path("data/raw/bci_competition_iv_2b"))
    parser.add_argument("--dataset2a-evaluation-mode", choices=("paper", "gdf-only"), default="paper")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--pca-components", default="all")
    parser.add_argument("--components-per-side", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--control-limit-multiplier", type=float, default=1.96)
    parser.add_argument("--variance-smoothing", type=float, default=0.05)
    parser.add_argument("--variance-update-mode", choices=("always", "frozen", "non_alarm"), default="always")
    parser.add_argument("--session1-split-seed", type=int, default=42)
    parser.add_argument("--dataset2b-split-seed", type=int, default=42)
    parser.add_argument("--minimum-alarm-gap", type=int, default=10)
    parser.add_argument("--min-tested-coverage", type=float, default=0.9)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments/bci_h_sweep"))
    args = parser.parse_args()
    if args.dataset2a_evaluation_mode == "paper" and args.labels_2a is None:
        parser.error("Paper-comparable 2A requires --labels-2a; use --dataset2a-evaluation-mode gdf-only explicitly for diagnostic runs.")
    if not 0 < args.min_tested_coverage <= 1:
        parser.error("--min-tested-coverage must be in (0, 1]")
    if args.minimum_alarm_gap < 0:
        parser.error("--minimum-alarm-gap must be >= 0")
    return args


def main() -> None:
    args = parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = args.output_root / run_id
    root.mkdir(parents=True, exist_ok=False)
    fixed_args = [
        "--data-2a", str(args.data_2a), "--data-2b", str(args.data_2b),
        "--dataset2a-evaluation-mode", args.dataset2a_evaluation_mode,
        "--subjects", *map(str, args.subjects),
        "--validation-mode", "paper_two_sample",
        "--report-infeasible-stage2",
        "--minimum-alarm-gap", str(args.minimum_alarm_gap),
        "--pca-components", args.pca_components,
        "--components-per-side", str(args.components_per_side),
        "--alpha", str(args.alpha),
        "--control-limit-multiplier", str(args.control_limit_multiplier),
        "--variance-smoothing", str(args.variance_smoothing),
        "--variance-update-mode", args.variance_update_mode,
        "--session1-split-seed", str(args.session1_split_seed),
        "--dataset2b-split-seed", str(args.dataset2b_split_seed),
    ]
    if args.labels_2a:
        fixed_args += ["--labels-2a", str(args.labels_2a)]
    subject_rows, event_rows = [], []
    for h in WINDOWS:
        h_dir = root / f"H_{h:02d}"
        h_dir.mkdir()
        cmd = [
            sys.executable, "-m", "scripts.run_bci_table1_reproduction",
            *fixed_args,
            "--validation-window-size", str(h),
            "--events-output-root", str(h_dir / "events"),
            "--markdown-output", str(h_dir / "table1.md"),
            "--comparison-output", str(h_dir / "table1_comparison.csv"),
        ]
        completed = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        (h_dir / "runner.log").write_text(completed.stdout, encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"H={h} failed ({completed.returncode}); inspect {h_dir / 'runner.log'}")
        rows, events = summarise_events(h_dir / "events", h)
        subject_rows.extend(rows)
        event_rows.extend(events)
    subject_table = pd.DataFrame(subject_rows)
    event_table = pd.DataFrame(event_rows)
    reference = subject_table.loc[subject_table["H"] == WINDOWS[0], ["dataset", "subject", "warnings"]].set_index(["dataset", "subject"]).sort_index()
    for h in WINDOWS[1:]:
        other = subject_table.loc[subject_table["H"] == h, ["dataset", "subject", "warnings"]].set_index(["dataset", "subject"]).sort_index()
        if not reference.equals(other):
            raise RuntimeError(f"Stage-I warning counts differ for H={h}. Sweep is not controlled.")
    # Stronger invariant: compare the complete timestamped Stage-I outputs.
    baseline = root / f"H_{WINDOWS[0]:02d}" / "events"
    for path in sorted(baseline.glob("*/*_stage1.csv")):
        for h in WINDOWS[1:]:
            counterpart = root / f"H_{h:02d}" / "events" / path.parent.name / path.name
            if path.read_bytes() != counterpart.read_bytes():
                raise RuntimeError(f"Stage-I trace changed at H={h}, {path.name}")
    summary = summarise_sweep(subject_table)
    proposed_h, selection_note = select_h(summary, args.min_tested_coverage)
    subject_table.to_csv(root / "subject_summary.csv", index=False)
    event_table.to_csv(root / "stage2_all_events.csv", index=False)
    summary.to_csv(root / "h_summary.csv", index=False)
    manifest = {
        "run_id": run_id, "window_values": WINDOWS,
        "experiment": "fixed Stage-II H sensitivity, BCI Competition IV 2A and 2B",
        "shared_args": fixed_args,
        "minimum_alarm_gap": args.minimum_alarm_gap,
        "minimum_tested_coverage": args.min_tested_coverage,
        "suggested_feasible_H": proposed_h,
        "selection_note": selection_note,
        "interpretation": "No drift ground truth or held-out post-selection accuracy; not evidence of detection-optimal H.",
        "stage1_trace_identical_across_H": True,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Provisional feasibility H: {proposed_h}; {selection_note}")
    print(f"Outputs: {root}")


if __name__ == "__main__":
    main()

