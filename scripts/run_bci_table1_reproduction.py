"""Reproduce the 2019 paper's CSE Table 1 layout for Datasets 2A and 2B."""

from argparse import ArgumentParser, ArgumentTypeError
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bci.data import (
    load_bci_competition_iv_2a_session,
    load_bci_competition_iv_2b_session,
)
from src.bci.datasets.dataset2a import (
    build_dataset_2a_development_fbcsp_features,
    extract_dataset_2a_trials,
    run_dataset_2a_subject,
    split_dataset_2a_session1,
)
from src.bci.datasets.dataset2a.evaluation_labels import (
    load_dataset_2a_evaluation_labels,
    resolve_dataset_2a_evaluation_label_path,
)
from src.bci.datasets.dataset2b import (
    PUBLISHED_2B_RESULTS,
    build_dataset_2b_development_fbcsp_features,
    extract_dataset_2b_trials,
    prepare_cse_uael_2019_protocol,
)
from src.detection import CSEConfig, run_cse
from src.detection.stage2.comparison import compare_stage2
from src.bci.datasets.dataset2a.validation_calibration import (
    calibrate_stage1_control_limit_from_validation,
)
from src.reporting.table1 import (
    Table1Row,
    comparison_dataframe,
    paper_style_dataframe,
    paper_style_markdown,
)


def _print_stage2_diagnostics(subject_id: str, validation_results) -> None:
    if validation_results.empty:
        print(f"{subject_id} Stage-II: no validation records")
        return

    print(f"\n{subject_id} Stage-II diagnostics:")
    print(validation_results["status"].value_counts(dropna=False).to_string())

    tested = validation_results[
        validation_results["status"].isin(["confirmed", "rejected"])
    ]

    print(
        f"warnings sent to Stage-II = {len(validation_results)}, "
        f"actually tested = {len(tested)}, "
        f"confirmed = {int(validation_results['confirmed_shift'].sum())}"
    )

    if not tested.empty:
        print(
            f"p-value: min={tested['p_value'].min():.4f}, "
            f"median={tested['p_value'].median():.4f}, "
            f"max={tested['p_value'].max():.4f}"
        )

        print(
            f"features={int(tested['n_features'].iloc[0])}, "
            f"df2 range="
            f"{tested['degrees_of_freedom_2'].min():.0f}-"
            f"{tested['degrees_of_freedom_2'].max():.0f}"
        )


def _parse_pca_components(value: str) -> int | float | None:
    """Parse PCA retention from CLI."""

    text = str(value).strip().lower()
    if text in {"all", "none"}:
        return None

    try:
        if any(marker in text for marker in (".", "e")):
            parsed_float = float(text)
            if 0.0 < parsed_float < 1.0:
                return parsed_float
            raise ArgumentTypeError(
                "--pca-components as a float must be in (0, 1), for example 0.95."
            )
        parsed_int = int(text)
    except ValueError as error:
        raise ArgumentTypeError(
            "--pca-components must be 'all', a positive integer, or a float in (0, 1)."
        ) from error

    if parsed_int < 1:
        raise ArgumentTypeError("--pca-components as an integer must be at least 1.")
    return parsed_int


def _fraction(value: str) -> float:
    parsed = float(value)
    if not 0.0 < parsed < 1.0:
        raise ArgumentTypeError("fraction must be in (0, 1).")
    return parsed


def _parse_args():
    parser = ArgumentParser(
        description=(
            "Run the CSE experiment for BCI Competition IV Datasets 2A and 2B "
            "and save computed results in the side-by-side Table 1 structure."
        )
    )
    parser.add_argument(
        "--data-2a", type=Path, default=Path("data/raw/bci_competition_iv_2a")
    )
    parser.add_argument(
        "--dataset2a-evaluation-mode",
        choices=("paper", "gdf-only"),
        default="paper",
        help=(
            "Dataset 2A Session-II evaluation mode. "
            "'paper' requires the released true labels and keeps only "
            "left/right trials. 'gdf-only' retains all 783 cues unlabelled."
        ),
    )
    parser.add_argument(
        "--labels-2a",
        type=Path,
        default=None,
        help=(
            "Optional directory containing separately released Dataset 2A Session-II "
            "true-label MAT files. If omitted, the runner uses the available GDF files "
            "only and keeps all Session-II 783 trials unlabelled."
        ),
    )
    parser.add_argument(
        "--data-2b", type=Path, default=Path("data/raw/bci_competition_iv_2b")
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument(
        "--validation-mode",
        choices=(
            "paper_two_sample",
            "algorithm1_training_reference",
            "retrospective_windows",
        ),
        default="paper_two_sample",
    )
    parser.add_argument("--validation-window-size", type=int, default=10)
    parser.add_argument(
        "--report-infeasible-stage2", action="store_true",
        help="Diagnostic only: retain Stage-I and mark ineligible Stage-II warnings instead of failing early.",
    )
    parser.add_argument(
        "--stage2-audit-root", type=Path, default=None,
        help="New directory for matched Stage-II candidates on one frozen PCA/warning trace per subject.",
    )
    parser.add_argument(
        "--minimum-alarm-gap",
        type=int,
        default=None,
        help=(
            "Minimum number of observations between Stage-II evaluations. "
            "None uses the validator default; 0 evaluates every eligible "
            "Stage-I warning."
        ),
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--control-limit-multiplier", type=float, default=1.96)
    parser.add_argument("--variance-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--variance-update-mode",
        choices=("always", "frozen", "non_alarm"),
        default="always",
    )
    parser.add_argument("--components-per-side", type=int, default=1)
    parser.add_argument(
        "--pca-components",
        type=_parse_pca_components,
        default=None,
        metavar="N|FRACTION|all",
        help=(
            "PCA components retained before CSE. Use a positive integer (e.g. 1 or 3), "
            "a variance fraction such as 0.95, or 'all'. Stage I still monitors PC1 only."
        ),
    )
    parser.add_argument(
        "--session1-validation-fraction",
        type=_fraction,
        default=0.30,
        help=(
            "Dataset 2A Session-I fraction held out for validation before FBCSP/PCA/CSE "
            "model fitting. The paper specifies 30%%; default: 0.30."
        ),
    )
    parser.add_argument(
        "--session1-split-seed",
        type=int,
        default=42,
        help=(
            "Deterministic seed for the stratified Dataset 2A Session-I 70/30 split. "
            "The paper does not report its exact random partition."
        ),
    )
    parser.add_argument(
        "--dataset2b-validation-fraction", type=_fraction, default=0.30,
        help="Dataset 2B Sessions I–III validation fraction before FBCSP fitting.",
    )
    parser.add_argument(
        "--dataset2b-split-seed", type=int, default=42,
        help="Reproducible 2B development partition; exact paper seed is unreported.",
    )
    parser.add_argument(
        "--calibrate-control-limit-from-validation",
        action="store_true",
        help=(
            "Dataset 2A only: estimate the Stage-I control-limit multiplier L from "
            "held-out Session-I validation prediction errors. This is a transparent "
            "repo calibration extension; the paper does not report its exact L-selection rule."
        ),
    )
    parser.add_argument(
        "--calibrate-2b-control-limit-from-validation", action="store_true",
        help="Apply the existing development-validation L calibration to Dataset 2B (no evaluation data).",
    )
    parser.add_argument(
        "--validation-false-alarm-rate",
        type=_fraction,
        default=0.05,
        help=(
            "Target upper-tail rate used when validation-error calibration of L is enabled. "
            "Default: 0.05."
        ),
    )
    parser.add_argument(
        "--events-output-root", type=Path, default=None,
        help="Optional per-subject Stage-I and Stage-II CSV exports for controlled sweeps.",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("outputs/metrics/bci_table1_reproduction.md"),
    )
    parser.add_argument(
        "--comparison-output",
        type=Path,
        default=Path("outputs/metrics/bci_table1_comparison.csv"),
    )
    return parser.parse_args()


def _save_subject_events(args, dataset: str, subject_id: str, cse_result) -> None:
    """Export paired evidence without changing the published-layout results."""
    if args.events_output_root is None:
        return
    destination = args.events_output_root / dataset
    destination.mkdir(parents=True, exist_ok=True)
    cse_result.warning_results.to_csv(
        destination / f"{subject_id}_stage1.csv", index=False
    )
    cse_result.validation_results.to_csv(
        destination / f"{subject_id}_stage2.csv", index=False
    )


def _save_stage2_audit(args, dataset, subject, result, times, effective_l) -> None:
    if args.stage2_audit_root is None:
        return
    destination = args.stage2_audit_root / dataset / subject
    destination.mkdir(parents=True, exist_ok=False)
    training = result.pca_result.training_transformed
    testing = result.testing_transformed
    audit = compare_stage2(training, testing, times, result.warning_results,
                           alpha=args.alpha, covariance_method="empirical")
    audit.summary.assign(dataset=dataset, subject=subject).to_csv(
        destination / "summary.csv", index=False)
    audit.events.to_csv(destination / "events.csv", index=False)
    result.warning_results.to_csv(destination / "stage1.csv", index=False)

    def fingerprint(values):
        array = np.ascontiguousarray(values)
        return hashlib.sha256(str((array.shape, array.dtype)).encode()
                              + array.tobytes()).hexdigest()

    config = {
        "dataset": dataset, "subject": subject, "effective_lambda": result.effective_lambda,
        "effective_L": effective_l, "effective_pca_dimension": result.pca_result.n_components,
        "training_pca_sha256": fingerprint(training), "testing_pca_sha256": fingerprint(testing),
        "times_sha256": fingerprint(times), "alpha": args.alpha,
        "variance_smoothing": args.variance_smoothing, "variance_update_mode": args.variance_update_mode,
        "ewma_initialization": "training_mean",
        "audit_minimum_alarm_gap": 0, "audit_covariance_method": "empirical",
        "audit_regularization": 1e-6, "adaptive_target_df2": 10,
        "interpretation": "Matched descriptive alternatives; not calibrated detection accuracy.",
    }
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _run_2a(args, subject: int) -> Table1Row:
    if args.dataset2a_evaluation_mode == "paper" and args.labels_2a is None:
        raise RuntimeError(
            "Dataset 2A Table 1 reproduction requires the "
            "official Session-II evaluation labels. "
            "Provide --labels-2a PATH, or explicitly use "
            "--dataset2a-evaluation-mode gdf-only "
            "for the diagnostic 288-trial experiment."
        )
    session1 = load_bci_competition_iv_2a_session(args.data_2a, subject, "T")
    session2 = load_bci_competition_iv_2a_session(args.data_2a, subject, "E")

    if args.dataset2a_evaluation_mode == "paper":
        label_path = resolve_dataset_2a_evaluation_label_path(
            subject,
            data_directory=args.data_2a,
            labels_directory=args.labels_2a,
        )
        evaluation_labels = load_dataset_2a_evaluation_labels(label_path)
        evaluation_mode = "paper-left-right"

    else:
        evaluation_labels = None
        evaluation_mode = "gdf-only-diagnostic"

    session1_trials = extract_dataset_2a_trials(session1)
    testing_trials = extract_dataset_2a_trials(
        session2,
        evaluation_labels=evaluation_labels,
    )

    if args.dataset2a_evaluation_mode == "paper":
        if testing_trials.signals.shape[0] != 144:
            raise RuntimeError(
                "Dataset 2A paper reproduction must contain exactly "
                "144 left/right Session-II trials; "
                f"got {testing_trials.signals.shape[0]} "
                f"for A{subject:02d}."
            )

    development_split = split_dataset_2a_session1(
        session1_trials,
        validation_fraction=args.session1_validation_fraction,
        random_state=args.session1_split_seed,
    )
    pipeline = build_dataset_2a_development_fbcsp_features(
        development_split,
        testing_trials,
        components_per_side=args.components_per_side,
    )
    result = run_dataset_2a_subject(
        subject,
        pipeline.training,
        pipeline.testing,
        validation=pipeline.validation,
        pca_components=args.pca_components,
        validation_mode=args.validation_mode,
        validation_window_size=args.validation_window_size,
        minimum_alarm_gap=args.minimum_alarm_gap,
        validation_alpha=args.alpha,
        control_limit_multiplier=args.control_limit_multiplier,
        variance_smoothing=args.variance_smoothing,
        variance_update_mode=args.variance_update_mode,
        calibrate_control_limit_from_validation=(
            args.calibrate_control_limit_from_validation
        ),
        validation_false_alarm_rate=args.validation_false_alarm_rate,
        report_infeasible_stage2=(args.report_infeasible_stage2 or args.stage2_audit_root is not None),
    )
    _save_subject_events(args, "2a", result.subject, result.cse_result)
    _save_stage2_audit(args, "2a", result.subject, result.cse_result,
                       pipeline.testing.times, result.selected_control_limit_multiplier)
    # Stage-II diagnostics for Dataset 2A
    _print_stage2_diagnostics(
        result.subject,
        result.cse_result.validation_results,
    )
    calibration_text = ""
    if result.validation_calibration is not None:
        calibration = result.validation_calibration
        calibration_text = (
            f", Lval={calibration.control_limit_multiplier:.3f}, "
            f"valRMSE={calibration.validation_rmse:.3f}, "
            f"valTail={calibration.observed_exceedance_rate:.3f}"
        )
    print(
        f"{result.subject}: session1={session1_trials.signals.shape[0]}, "
        f"dev_train={pipeline.training.features.shape[0]}, "
        f"validation={pipeline.validation.features.shape[0]}, "
        f"test={result.testing_trials}, "
        f"eval_mode={evaluation_mode}, "
        f"PCA={result.cse_result.pca_result.n_components}, "
        f"PC1var={result.cse_result.pca_result.explained_variance_ratio[0]:.3f}, "
        f"L={result.selected_control_limit_multiplier:.3f}, "
        f"CSW={result.computed_csw}/{result.published_csw}, "
        f"CSV={result.computed_csv}/{result.published_csv}"
        f"{calibration_text}"
    )
    return Table1Row(
        dataset="2A",
        subject=result.subject,
        lambda_value=result.published_lambda,
        published_csw=result.published_csw,
        published_csv=result.published_csv,
        computed_csw=result.computed_csw,
        computed_csv=result.computed_csv,
    )


def _run_2b(args, subject: int) -> Table1Row:
    session_trials = []
    for session_number in range(1, 6):
        session = load_bci_competition_iv_2b_session(
            args.data_2b, subject, session_number
        )
        session_trials.append(extract_dataset_2b_trials(session))
    protocol = prepare_cse_uael_2019_protocol(
        session_trials,
        validation_fraction=args.dataset2b_validation_fraction,
        random_state=args.dataset2b_split_seed,
    )
    pipeline = build_dataset_2b_development_fbcsp_features(
        protocol.development,
        protocol.evaluation,
        components_per_side=args.components_per_side,
    )

    subject_id = f"B{subject:02d}"
    published_lambda, published_csw, published_csv = PUBLISHED_2B_RESULTS[subject_id]
    covariance_method = (
        "empirical" if args.validation_mode == "paper_two_sample" else "shrinkage"
    )
    selected_l = args.control_limit_multiplier
    if args.calibrate_2b_control_limit_from_validation:
        calibration = calibrate_stage1_control_limit_from_validation(
            pipeline.training.features, pipeline.validation.features,
            lambda_value=published_lambda, pca_components=args.pca_components,
            variance_smoothing=args.variance_smoothing,
            variance_update_mode=args.variance_update_mode,
            target_false_alarm_rate=args.validation_false_alarm_rate,
        )
        selected_l = calibration.control_limit_multiplier
        print(f"{subject_id}: Lval={selected_l:.3f}, "
              f"valTail={calibration.observed_exceedance_rate:.3f}")
    cse_result = run_cse(
        training_features=pipeline.training.features,
        testing_features=pipeline.evaluation.features,
        testing_times=pipeline.evaluation.times,
        config=CSEConfig(
            pca_components=args.pca_components,
            lambda_override=published_lambda,
            variance_smoothing=args.variance_smoothing,
            control_limit_multiplier=selected_l,
            variance_update_mode=args.variance_update_mode,
            ewma_initialization="training_mean",
            validation_mode=args.validation_mode,
            validation_before_size=args.validation_window_size,
            validation_after_size=args.validation_window_size,
            validation_alpha=args.alpha,
            covariance_method=covariance_method,
            minimum_alarm_gap=args.minimum_alarm_gap,
            report_infeasible_stage2=(args.report_infeasible_stage2 or args.stage2_audit_root is not None),
        ),
    )

    _save_subject_events(args, "2b", subject_id, cse_result)
    _save_stage2_audit(args, "2b", subject_id, cse_result, pipeline.evaluation.times, selected_l)
    # Stage-II diagnostics for Dataset 2B
    _print_stage2_diagnostics(
        subject_id,
        cse_result.validation_results,
    )

    computed_csw = int(cse_result.warning_results["stage_1_alarm"].astype(bool).sum())
    computed_csv = int(
        cse_result.validation_results["confirmed_shift"].astype(bool).sum()
    )
    print(
        f"{subject_id}: dev_train={pipeline.training.features.shape[0]}, "
        f"validation={pipeline.validation.features.shape[0]}, "
        f"test={pipeline.evaluation.features.shape[0]}, "
        f"PCA={cse_result.pca_result.n_components}, "
        f"PC1var={cse_result.pca_result.explained_variance_ratio[0]:.3f}, "
        f"CSW={computed_csw}/{published_csw}, CSV={computed_csv}/{published_csv}"
    )
    return Table1Row(
        dataset="2B",
        subject=subject_id,
        lambda_value=published_lambda,
        published_csw=published_csw,
        published_csv=published_csv,
        computed_csw=computed_csw,
        computed_csv=computed_csv,
    )


def main() -> None:
    args = _parse_args()
    if args.stage2_audit_root is not None:
        args.stage2_audit_root.mkdir(parents=True, exist_ok=False)
        # Avoid overwriting the historical Table 1 archives by default.
        if args.markdown_output == Path("outputs/metrics/bci_table1_reproduction.md"):
            args.markdown_output = args.stage2_audit_root / "table1.md"
        if args.comparison_output == Path("outputs/metrics/bci_table1_comparison.csv"):
            args.comparison_output = args.stage2_audit_root / "table1_comparison.csv"
        (args.stage2_audit_root / "arguments.json").write_text(
            json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")
    rows: list[Table1Row] = []
    for subject in args.subjects:
        rows.append(_run_2a(args, subject))
        rows.append(_run_2b(args, subject))

    if args.stage2_audit_root is not None:
        summaries = pd.concat(
            [pd.read_csv(path) for path in sorted(args.stage2_audit_root.glob("*/*/summary.csv"))],
            ignore_index=True,
        )
        summaries.to_csv(args.stage2_audit_root / "subject_summary.csv", index=False)
        totals = summaries.groupby(["dataset", "candidate"], as_index=False)[
            ["warnings", "tested", "confirmed", "nonconfirmed_tests",
             "insufficient_df", "insufficient_reference", "pending", "other_untested"]
        ].sum()
        totals["tested_per_warning"] = totals["tested"] / totals["warnings"].replace(0, np.nan)
        totals["confirmed_per_tested"] = totals["confirmed"] / totals["tested"].replace(0, np.nan)
        totals["confirmed_per_warning"] = totals["confirmed"] / totals["warnings"].replace(0, np.nan)
        totals.to_csv(args.stage2_audit_root / "cohort_summary.csv", index=False)
        from src.reporting.stage2_audit_figures import render_audit_figures
        render_audit_figures(args.stage2_audit_root)
        print(f"Audit figures: {args.stage2_audit_root / 'figures'}")
    markdown = paper_style_markdown(rows)
    paper_table = paper_style_dataframe(rows)
    comparison = comparison_dataframe(rows)

    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(markdown, encoding="utf-8")
    args.comparison_output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.comparison_output, index=False)

    print("\nComputed Table 1 reproduction:\n")
    print(paper_table.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"\nSaved paper-style table to: {args.markdown_output.resolve()}")
    print(f"Saved published/computed comparison to: {args.comparison_output.resolve()}")
    print(
        "Dataset 2A uses a stratified Session-I development split before FBCSP fitting: "
        f"validation_fraction={args.session1_validation_fraction:.2f}, "
        f"seed={args.session1_split_seed}."
    )
    if args.labels_2a is None:
        print(
            "Dataset 2A is running in GDF-only mode: Session-II class labels are unavailable, "
            "so all 783 evaluation trials are retained unlabelled. These values are useful "
            "for implementation diagnostics but are not the paper's exact left/right test set."
        )
    else:
        print(
            "Dataset 2A uses separately released Session-II labels and retains left/right "
            "trials only for comparison with the paper's binary experiment."
        )
    if args.calibrate_control_limit_from_validation:
        print(
            "Dataset 2A Stage-I L was calibrated from held-out Session-I validation "
            "prediction errors only; Session-II and Table 1 targets were not used."
        )
    print(
        "Published values are retained only as reference targets. "
        "The formatted table always contains computed CSW/CSV values."
    )


if __name__ == "__main__":
    main()

