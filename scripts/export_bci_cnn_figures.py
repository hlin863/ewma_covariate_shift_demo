"""Export figures for previously saved CNN subject or cohort runs."""
import argparse
from pathlib import Path
from src.adaptation.experiments.cnn_results import export_run_figures, export_cohort_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", type=Path)
    group.add_argument("--cohort-dir", type=Path)
    args = parser.parse_args()
    if args.run_dir:
        export_run_figures(args.run_dir)
        path = args.run_dir
    else:
        export_cohort_figures(args.cohort_dir)
        path = args.cohort_dir
    print(f"Figures saved to {path / 'figures'}")


if __name__ == "__main__":
    main()
