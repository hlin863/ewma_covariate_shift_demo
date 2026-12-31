"""Figures for archived CSE evidence and matched Stage-II audit outputs.

Archived Table 1 counts have no tested-warning denominator. Never infer
statistical eligibility from those aggregates, or mix distinct historical
protocols with new candidate comparisons.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["svg.fonttype"] = "none"
from matplotlib.ticker import PercentFormatter

BLUE = "#356C96"
GREEN = "#18836E"
ORANGE = "#D68A39"
GRAY = "#ADB9C4"
INK = "#213142"
PURPLE = "#8A629B"
COUNTS = ["warnings", "tested", "confirmed", "nonconfirmed_tests",
          "insufficient_df", "insufficient_reference", "pending", "other_untested"]


def _save(fig, destination, name):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(destination / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _context(fig, title, note):
    fig.suptitle(title, fontsize=15, color=INK, fontweight="bold")
    fig.text(0.5, -0.025, note, ha="center", va="top", fontsize=9, color=INK)


def _axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DFE5E9", linewidth=0.7)
    ax.set_axisbelow(True)


def _archive_counts(path):
    frame = pd.read_csv(path).sort_values(["dataset", "subject"])
    required = {"dataset", "subject", "published_csw", "computed_csw", "published_csv", "computed_csv"}
    if not required.issubset(frame):
        raise ValueError(f"Missing archived count columns: {path}")
    if frame.duplicated(["dataset", "subject"]).any():
        raise ValueError("Duplicate archived subject")
    for col in ("published", "computed"):
        if (frame[f"{col}_csv"] > frame[f"{col}_csw"]).any():
            raise ValueError("Confirmations cannot exceed warnings")
    return frame


def render_archive_figures(repo_root, destination):
    """Plot all available archived EEG counts, separately by experiment."""
    root = Path(repo_root)
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    table = _archive_counts(root / "outputs/metrics/bci_table1_comparison.csv")
    if len(table) != 18 or table.groupby("dataset").size().to_dict() != {"2A":9, "2B":9}:
        raise ValueError("Expected the complete 18-subject Table 1 archive")
    columns = ["published_csw", "computed_csw", "published_csv", "computed_csv"]
    summary = table.groupby("dataset")[columns].sum()
    summary["published_confirmed_per_warning"] = summary.published_csv / summary.published_csw
    summary["computed_confirmed_per_warning"] = summary.computed_csv / summary.computed_csw
    summary.to_csv(dest / "archive_cohort_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex="col", layout="constrained")
    for j, (dataset, group) in enumerate(table.groupby("dataset")):
        x = np.arange(len(group))
        for i, (stage, suffix) in enumerate([("Stage I — warnings", "csw"), ("Stage II — confirmations", "csv")]):
            ax = axes[i, j]
            ax.bar(x-.19, group[f"published_{suffix}"], .38, color=BLUE, label="Published")
            ax.bar(x+.19, group[f"computed_{suffix}"], .38, color=ORANGE, label="Archived")
            ax.set_title(f"{dataset} | {stage}", loc="left", fontsize=11)
            ax.set_xticks(x, group.subject)
            ax.set_ylabel("Event count")
            ax.set_ylim(0, max(table[f"published_{suffix}"].max(), table[f"computed_{suffix}"].max())*1.13)
            _axes(ax)
    axes[0, 0].legend(frameon=False, ncol=2, loc="upper left")
    _context(fig, "Published vs archived CSE across all 18 subjects",
             "Source: bci_table1_comparison.csv. Historical count comparison, not a new detector run.")
    _save(fig, dest, "01_archived_subject_counts")

    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    x = np.arange(len(summary))
    for i, (label, color) in enumerate([("published", BLUE), ("computed", ORANGE)]):
        data = summary[f"{label}_confirmed_per_warning"] * 100
        bars = ax.bar(x+(-.2 if i == 0 else .2), data, .4, label=label.title(), color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xticks(x, summary.index)
    ax.set_ylabel("Confirmed / warnings (%)")
    ax.set_ylim(0, 72)
    ax.legend(frameon=False)
    _axes(ax)
    _context(fig, "The separation is concentrated at Stage II",
             "Historical aggregates do not contain the tested-warning denominator.")
    _save(fig, dest, "02_archived_confirmation_ratios")

    sensitivity = pd.read_csv(root / "outputs/metrics/bci_2b_l_sensitivity.csv")
    keys = ["subject", "control_limit_multiplier", "variance_update_mode"]
    if sensitivity.duplicated(keys).any() or len(sensitivity) != 243 or sensitivity.subject.nunique() != 9:
        raise ValueError("Expected all 243 archived Dataset 2B sensitivity runs")
    if not sensitivity.groupby(keys[1:]).subject.nunique().eq(9).all():
        raise ValueError("Sensitivity group missing subjects")
    total = sensitivity.groupby(keys[1:], as_index=False)[columns].sum()
    total.to_csv(dest / "archive_2b_sensitivity_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    mode_colors = {"always": BLUE, "frozen": GREEN, "non_alarm": PURPLE}
    for ax, (suffix, title) in zip(axes, [("csw","Stage-I warnings"), ("csv","Stage-II confirmations")]):
        for mode, group in total.groupby("variance_update_mode"):
            group = group.sort_values("control_limit_multiplier")
            ax.plot(group.control_limit_multiplier, group[f"computed_{suffix}"], marker="o",
                    lw=2, color=mode_colors.get(mode), label=mode)
        reference = sensitivity.drop_duplicates("subject")[f"published_{suffix}"].sum()
        ax.axhline(reference, ls="--", color=INK, label=f"Published ({reference})")
        ax.set(xlabel="Control-limit multiplier L", ylabel="Total events (9 subjects)", title=title)
        _axes(ax)
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9)
    _context(fig, "Archived Dataset 2B sensitivity • 243 runs",
             "Nine subjects × nine L values × three variance-update modes. Historical protocol; no test-set tuning recommended.")
    _save(fig, dest, "03_archived_2b_control_limit_sensitivity")

    # Optional event-level archives: these are six exploratory subjects, NOT the Table 1 stream.
    event_rows = []
    for path in sorted((root / "outputs/experiments/kl_stage2").glob("*/*/*/kl_events.csv")):
        config = json.loads(path.with_name("manifest.json").read_text())["detector_config"]
        events = pd.read_csv(path)
        status = events.hotelling_status.value_counts()
        event_rows.append({"subject":path.parents[1].name, "run":path.parent.name,
                           "pca_components":config["pca_components"], "H":config["window_size"],
                           "warnings":len(events), "confirmed":int(status.get("confirmed",0)),
                           "nonconfirmed":int(status.get("rejected",0)),
                           "insufficient_reference":int(status.get("insufficient_reference_window",0)),
                           "pending":int(status.get("pending_current_window",0)),
                           "skipped":int(status.get("skipped_nearby_alarm",0)),
                           "other":int(len(events)-sum(status.get(s,0) for s in
                                 ["confirmed","rejected","insufficient_reference_window",
                                  "pending_current_window","skipped_nearby_alarm"]))})
    if event_rows:
        e = pd.DataFrame(event_rows).sort_values("subject")
        e.to_csv(dest / "archive_exploratory_event_status.csv", index=False)
        fig, ax = plt.subplots(figsize=(10,4.5), layout="constrained")
        left = np.zeros(len(e))
        for col, label, color in [("confirmed","Confirmed",GREEN),("nonconfirmed","Tested, not confirmed",BLUE),
                                  ("insufficient_reference","Insufficient history",ORANGE),
                                  ("pending","Pending future window",PURPLE),("skipped","Skipped nearby",GRAY),
                                  ("other","Other untested","#B6ABA4")]:
            vals = e[col].to_numpy()
            ax.barh(e.subject, vals, left=left, label=label, color=color)
            left += vals
        ax.invert_yaxis()
        ax.set_xlabel("Stage-I warnings by Stage-II status")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,-.18), ncol=3, fontsize=9)
        _context(fig, "Saved exploratory EEG event outcomes",
                 "Six subjects only; d=2, H=10, lambda=0.2. Separate experiment, not the historical Table 1 cohort.")
        _save(fig, dest, "04_archived_exploratory_event_status")
    # The alternative archived campaign is not a controlled configuration comparison.
    alternative_path = root / "outputs/metrics/table1_pca3_h10.csv"
    if alternative_path.is_file():
        alt = _archive_counts(alternative_path)
        merged = table.merge(alt, on=["dataset","subject"], suffixes=("_main","_other"),
                             validate="one_to_one")
        if len(merged) != len(table):
            raise ValueError("Alternative archive does not cover all subjects")
        fig, axes = plt.subplots(2, 2, figsize=(12,6.5), sharex="col", layout="constrained")
        for j,(dataset,group) in enumerate(merged.groupby("dataset")):
            x = np.arange(len(group))
            for i,(suffix,title) in enumerate([("csw","Warnings"),("csv","Confirmations")]):
                ax = axes[i,j]
                ax.bar(x-.19,group[f"computed_{suffix}_main"],.38,color=BLUE,label="Main archive")
                ax.bar(x+.19,group[f"computed_{suffix}_other"],.38,color=ORANGE,label="Separate archive")
                ax.set_title(f"{dataset} | {title}",loc="left")
                ax.set_xticks(x,group.subject)
                ax.set_ylabel("Events")
                _axes(ax)
        axes[0,0].legend(frameon=False,fontsize=9)
        _context(fig,"Variation across two archived count campaigns",
                 "All 18 subjects; effective settings were not matched. This is not a PCA sensitivity experiment.")
        _save(fig,dest,"05_archived_count_campaigns")
    return summary


def _candidate_order(frame):
    def order(name):
        sample = frame.loc[frame.candidate.eq(name)].iloc[0]
        if sample["mode"] == "equal_windows":
            return (0 if sample.d == frame.d.max() else 1, -int(sample.d), int(sample.H))
        return (2 if sample["mode"] == "adaptive_windows" else 3, 0, 0)
    return sorted(frame.candidate.unique(), key=order)


def _label(candidate):
    if candidate.startswith("fixed_"):
        _, d, h = candidate.split("_")
        return f"{d[0]}={d[1:]}, H={h[1:]}"
    return "Adaptive H" if candidate.startswith("adaptive_") else "Training reference"


def aggregate_audit(frame):
    """Compute ratios using pooled warning and tested denominators, not mean ratios."""
    if frame.duplicated(["dataset","subject","candidate"]).any():
        raise ValueError("Duplicate audit row")
    for count in COUNTS:
        if (frame[count] < 0).any():
            raise ValueError(f"Negative event count: {count}")
    tested_sum = frame.confirmed + frame.nonconfirmed_tests
    untested_sum = frame.insufficient_df + frame.insufficient_reference + frame.pending + frame.other_untested
    if not (tested_sum.eq(frame.tested) & (frame.tested+untested_sum).eq(frame.warnings)).all():
        raise ValueError("Event status counts do not account for all warnings")
    if not frame.groupby(["dataset","subject"]).warnings.nunique().eq(1).all():
        raise ValueError("Candidate warning counts differ within subject")
    data = frame.copy()
    data["lag_sum"] = data.mean_tested_lag_trials.fillna(0) * data.tested
    totals = data.groupby(["dataset","candidate"], as_index=False)[COUNTS+["lag_sum"]].sum()
    totals["coverage"] = totals.tested / totals.warnings.replace(0,np.nan)
    totals["conditional_confirmation"] = totals.confirmed / totals.tested.replace(0,np.nan)
    totals["confirmation_per_warning"] = totals.confirmed / totals.warnings.replace(0,np.nan)
    totals["mean_tested_lag_trials"] = totals.lag_sum / totals.tested.replace(0,np.nan)
    return totals


def render_audit_figures(audit_root, destination=None, *, evidence_label="BCI audit (new run)"):
    """Render figures from a saved subject_summary.csv, with explicit status counts."""
    root = Path(audit_root)
    dest = Path(destination) if destination is not None else root / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(root / "subject_summary.csv")
    totals = aggregate_audit(frame)
    totals.to_csv(dest / "visualisation_summary.csv", index=False)
    order = _candidate_order(frame)
    datasets = sorted(frame.dataset.unique())
    colors = [BLUE, GREEN, PURPLE, ORANGE]
    note = f"{evidence_label}; same Stage-I warnings within each subject. Untested is not a negative test."
    fig, axes = plt.subplots(1,len(datasets),figsize=(max(8,6*len(datasets)),4.8),
                             squeeze=False,layout="constrained")
    for ax, dataset in zip(axes[0],datasets):
        sub = totals[totals.dataset.eq(dataset)].set_index("candidate").reindex(order)
        x = np.arange(len(order))
        ax.bar(x,sub.confirmed,color=GREEN,label="Confirmed")
        ax.bar(x,sub.nonconfirmed_tests,bottom=sub.confirmed,color=BLUE,label="Tested, not confirmed")
        ax.bar(x,sub.warnings-sub.tested,bottom=sub.tested,color=GRAY,label="Untested")
        ax.set_xticks(x,[_label(c) for c in order],rotation=45,ha="right")
        ax.set_title(str(dataset))
        ax.set_ylabel("Warning outcomes")
        _axes(ax)
    axes[0,0].legend(frameon=False,fontsize=8)
    _context(fig,"Stage-II outcomes by validation configuration",note)
    _save(fig,dest,"01_audit_outcome_counts")

    fig, ax = plt.subplots(figsize=(max(10,len(order)*1.25),max(4.5,len(frame.subject.unique())*.38+2)),layout="constrained")
    matrix = frame.assign(coverage=frame.tested/frame.warnings.replace(0,np.nan)).pivot(index=["dataset","subject"],columns="candidate",values="coverage").reindex(columns=order)
    img = ax.imshow(matrix, cmap="YlGnBu",vmin=0,vmax=1,aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix.iloc[i,j]
            ax.text(j,i,"—" if pd.isna(v) else f"{v:.0%}",ha="center",va="center",
                    color="white" if pd.notna(v) and v>.65 else INK,fontsize=8)
    ax.set_xticks(range(len(order)),[_label(c) for c in order],rotation=45,ha="right")
    ax.set_yticks(range(len(matrix)),[f"{d} / {s}" for d,s in matrix.index])
    fig.colorbar(img,ax=ax,label="Coverage",format=PercentFormatter(1))
    _context(fig,"Subject-level validation coverage",note)
    _save(fig,dest,"02_audit_coverage_heatmap")

    fig, ax = plt.subplots(figsize=(8,4.8),layout="constrained")
    for k,dataset in enumerate(datasets):
        subset = frame.loc[frame.dataset.eq(dataset)]
        full = subset.loc[(subset["mode"]=="equal_windows") & subset.d.eq(subset.d.max()),["candidate","H"]].drop_duplicates()
        values = totals.loc[totals.dataset.eq(dataset)].merge(full,on="candidate").sort_values("H")
        ax.plot(values.H,values.coverage*100,marker="o",color=colors[k%len(colors)],label=str(dataset))
    ax.set(xlabel="Equal window length H (trials)",ylabel="Tested / warnings (%)",ylim=(-3,103))
    ax.legend(frameon=False)
    _axes(ax)
    _context(fig,"Full-dimensional fixed-window feasibility",note)
    _save(fig,dest,"03_audit_fixed_h_coverage")

    fig, axes = plt.subplots(1,len(datasets),figsize=(max(8,6*len(datasets)),4.8),squeeze=False,layout="constrained")
    for ax,dataset in zip(axes[0],datasets):
        sub = totals.loc[totals.dataset.eq(dataset) & totals.mean_tested_lag_trials.notna()]
        # One legend item per distinct point; shared coordinates stay visible.
        markers = ["o", "s", "^", "D", "P", "X", "v", "<"]
        for i, ((lag, coverage), group) in enumerate(sub.groupby(["mean_tested_lag_trials", "coverage"])):
            ax.scatter(lag,coverage*100,color=colors[i%len(colors)],s=55,
                       marker=markers[i%len(markers)],
                       label=" / ".join(_label(c) for c in group.candidate))
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01,.5), fontsize=8)
        ax.margins(x=.12)
        ax.set(xlabel="Mean tested validation lag (trials)",ylabel="Tested / warnings (%)",
               ylim=(-5,110),title=str(dataset))
        _axes(ax)
    _context(fig,"Validation coverage versus delay",f"{evidence_label}; candidates with zero tested warnings omitted (undefined lag).")
    _save(fig,dest,"04_audit_coverage_delay")
    return totals
