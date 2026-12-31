"""Rebuild CNN figures from saved evidence, without torch or raw EEG."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _emit(fig, directory, name, sources, manifest):
    directory.mkdir(parents=True, exist_ok=True)
    files = [f"{name}.png", f"{name}.svg"]
    for filename in files:
        fig.savefig(directory / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)
    manifest.append({"name": name, "files": files, "source_files": sources})


def _manifest(directory, artifacts):
    (directory / "manifest.json").write_text(
        json.dumps({"artifacts": artifacts, "figure_count": len(artifacts)}, indent=2),
        encoding="utf-8",
    )


def export_run_figures(run_dir: Path, window: int = 20):
    """Plot training, held-out confusion and chronological evaluation accuracy."""
    run_dir = Path(run_dir)
    if window < 1:
        raise ValueError("window must be positive")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    history = pd.read_csv(run_dir / "training_history.csv")
    trials = pd.read_csv(run_dir / "trials.csv").sort_values("trial_index")
    if history.empty or trials.empty:
        raise ValueError("Missing training or evaluation rows")
    if not np.array_equal(trials.trial_index, np.arange(len(trials))):
        raise ValueError("Evaluation trial indices must be contiguous and zero-based")
    title = f"{summary['dataset'].upper()} | Subject {summary['subject']:02d}"
    directory = run_dir / "figures"
    artifacts = []
    best_epoch = int(history.loc[history.validation_loss.idxmin(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        factor = 100 if metric == "accuracy" else 1
        for split in ("training", "validation"):
            ax.plot(history.epoch, history[f"{split}_{metric}"] * factor,
                    label=split.capitalize())
        ax.axvline(best_epoch, ls="--", color="gray", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel="Accuracy (%)" if factor == 100 else "Cross entropy",
               title=metric.capitalize())
        if factor == 100:
            ax.set_ylim(0, 105)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle(title + " — development learning curves")
    fig.tight_layout()
    _emit(fig, directory, "learning_curves", ["training_history.csv"], artifacts)

    matrix = np.asarray(summary["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Left", "Right"],
           yticklabels=["Left", "Right"], xlabel="Predicted", ylabel="True",
           title=title + " — evaluation")
    fig.colorbar(im, ax=ax, label="Trials")
    _emit(fig, directory, "confusion_matrix", ["summary.json"], artifacts)

    correct = (trials.true_label == trials.prediction).astype(float)
    fig, ax = plt.subplots(figsize=(9, 4))
    ordinal = trials.trial_index + 1
    ax.plot(ordinal, correct.expanding().mean()*100, label="Cumulative")
    if len(trials) >= window:
        ax.plot(ordinal, correct.rolling(window, min_periods=window).mean()*100,
                label=f"Trailing {window} trials", alpha=.8)
    ax.axhline(50, color="gray", ls=":", label="50% reference")
    ax.set(xlabel="Evaluation trial (chronological ordinal)", ylabel="Accuracy (%)",
           ylim=(0, 105), title=title + " — frozen CNN evaluation")
    ax.grid(alpha=.2)
    ax.legend()
    _emit(fig, directory, "evaluation_accuracy", ["trials.csv"], artifacts)
    _manifest(directory, artifacts)
    return artifacts


def compare_archived_svm(run_dir, svm_root):
    """Use only the archived matched-run coverage entry; never choose by accuracy.

    Equality of ordinal labels/count and seed is a compatibility check, not a
    proof of identical raw recordings or calibration indices.
    """
    run_dir, svm_root = Path(run_dir), Path(svm_root)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    key = f"{'A' if summary['dataset'] == '2a' else 'B'}{summary['subject']:02d}"
    try:
        coverage = pd.read_csv(svm_root / "cohort_coverage" / "coverage.csv")
        match = coverage[(coverage.experiment == "matched") &
                         (coverage.dataset == summary["dataset"]) &
                         (coverage.subject == key) & (coverage.status == "completed")]
        if len(match) != 1:
            raise ValueError("Expected one completed archived matched entry")
        parts = str(match.iloc[0].path).replace(chr(92), "/").split("/")
        offset = parts.index("matched_bci_comparison")
        path = svm_root.joinpath(*parts[offset:])
        base = json.loads((path / "comparison_summary.json").read_text(encoding="utf-8"))
        for name in ("dataset", "subject", "seed", "training_trials", "evaluation_trials"):
            if base[name] != summary[name]:
                raise ValueError(f"Archived SVM differs in {name}")
        cnn = pd.read_csv(run_dir / "trials.csv")
        svm = pd.read_csv(path / "paired_predictions.csv")
        for name in ("trial_index", "true_label"):
            if not np.array_equal(cnn[name], svm[name]):
                raise ValueError(f"Archived SVM differs in ordered {name}")
        result = {"comparison_status": "aligned_archived", "svm_source": str(path),
                  "comparison_note": "Seed, counts and ordered ordinal labels align; raw identity not verified."}
        for arm in ("frozen", "adaptive"):
            acc = float((svm[f"{arm}_prediction"] == cnn.true_label).mean())
            if not np.isclose(acc, base[f"{arm}_accuracy"]):
                raise ValueError(f"Archived {arm} summary disagrees with trials")
            result[f"svm_{arm}_accuracy"] = acc
            result[f"delta_{arm}_pp"] = 100 * (summary["accuracy"] - acc)
        return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"comparison_status": "unavailable", "comparison_note": str(exc)}


def export_cohort_figures(cohort_dir):
    """Aggregate completed rows only; incomplete or absent subjects are not zeros."""
    directory = Path(cohort_dir) / "figures"
    rows = pd.read_csv(Path(cohort_dir) / "coverage.csv")
    completed = rows[rows.status == "completed"].copy()
    artifacts = []
    if not completed.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), sharey=True)
        for dataset, ax in zip(("2a", "2b"), axes):
            group = completed[completed.dataset == dataset].sort_values("subject")
            x = np.arange(len(group))
            for offset, column, name in ((-.24, "accuracy", "Frozen CNN"),
                                         (0, "svm_frozen_accuracy", "Archived frozen SVM"),
                                         (.24, "svm_adaptive_accuracy", "Archived adaptive SVM")):
                if column in group and group[column].notna().any():
                    ax.bar(x+offset, group[column]*100, width=.23, label=name)
            ax.set(xticks=x, xticklabels=group.subject, ylim=(0, 105),
                   title=f"{dataset.upper()} — {len(group)} completed")
            ax.grid(axis="y", alpha=.2)
            if not group.empty:
                ax.legend(fontsize=7)
        axes[0].set_ylabel("Held-out accuracy (%)")
        fig.tight_layout()
        _emit(fig, directory, "subject_accuracy", ["coverage.csv"], artifacts)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for dataset, ax in zip(("2a", "2b"), axes):
            group = completed[completed.dataset == dataset].sort_values("subject")
            x = np.arange(len(group))
            ax.bar(x-.18, group.accuracy*100, width=.35, label="Accuracy")
            ax.bar(x+.18, group.balanced_accuracy*100, width=.35, label="Balanced accuracy")
            ax.set(xticks=x, xticklabels=group.subject, ylim=(0, 105),
                   title=f"{dataset.upper()} — {len(group)} completed")
            ax.grid(axis="y", alpha=.2)
            if not group.empty:
                ax.legend(fontsize=8)
        axes[0].set_ylabel("Held-out score (%)")
        fig.tight_layout()
        _emit(fig, directory, "balanced_accuracy", ["coverage.csv"], artifacts)

        if "delta_frozen_pp" in completed and completed.delta_frozen_pp.notna().any():
            group = completed.dropna(subset=["delta_frozen_pp"])
            fig, ax = plt.subplots(figsize=(11, 4))
            x = np.arange(len(group))
            ax.bar(x-.18, group.delta_frozen_pp, width=.35, label="vs archived frozen SVM")
            ax.bar(x+.18, group.delta_adaptive_pp, width=.35, label="vs archived adaptive SVM")
            ax.axhline(0, color="black", lw=.8)
            ax.set(xticks=x, xticklabels=group.subject, ylabel="CNN − SVM (percentage points)",
                   title="Compatible archived SVM comparisons")
            ax.legend()
            ax.grid(axis="y", alpha=.2)
            _emit(fig, directory, "accuracy_difference_pp", ["coverage.csv"], artifacts)
    directory.mkdir(parents=True, exist_ok=True)
    _manifest(directory, artifacts)
    return artifacts
