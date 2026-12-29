"""Run new Stage-II code on tracked multivariate *synthetic* D3/D4 streams."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.detection.preprocessing import fit_cse_pca, transform_cse_features
from src.detection.stage2.comparison import compare_stage2
from src.reporting.stage2_audit_figures import render_audit_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.repo_root / "outputs/metrics/paper2015/table4"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries, events, manifest = [], [], []
    for name in ("d3", "d4"):
        stream = pd.read_csv(source / f"{name}_stream.csv")
        trace = pd.read_csv(source / f"{name}_msd_ewma_pca_trace.csv")
        features = [f"x{i}" for i in range(1, 11)]
        train = stream.loc[stream.regime.eq(1)]
        evaluation = stream.loc[stream.regime.ne(1)]
        if len(train) != 100 or len(evaluation) != 200:
            raise ValueError("Unexpected archived synthetic stream geometry")
        times = evaluation.time.to_numpy()
        warnings = trace.loc[trace.time.isin(times)].reset_index(drop=True)
        pca = fit_cse_pca(train[features].to_numpy(), None)
        transformed = transform_cse_features(evaluation[features].to_numpy(), pca)
        result = compare_stage2(pca.training_transformed, transformed, times, warnings)
        summaries.append(result.summary.assign(dataset="Synthetic", subject=name.upper()))
        events.append(result.events.assign(dataset="Synthetic", subject=name.upper()))
        manifest.append(dict(stream=name, training=100, evaluation=200,
                             d=pca.n_components, warnings=int(warnings.stage_1_alarm.sum()),
                             alpha=.05, covariance_method="empirical",
                             stage1="archived trace, restricted to evaluation",
                             pca="new full PCA fit on first regime"))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(args.output_dir / "subject_summary.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(args.output_dir / "events.csv", index=False)
    (args.output_dir / "manifest.json").write_text(json.dumps(
        {"evidence": "synthetic software replay, not EEG or exact paper replication", "runs": manifest},
        indent=2) + "\n")
    print(render_audit_figures(args.output_dir, evidence_label="Saved synthetic D3/D4 replay (not EEG)").to_string(index=False))


if __name__ == "__main__":
    main()
