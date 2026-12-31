"""Render archived CSE evidence or a completed matched Stage-II audit."""
import argparse
from pathlib import Path

from src.reporting.stage2_audit_figures import render_archive_figures, render_audit_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive-root", type=Path, help="Repository root containing tracked archives")
    group.add_argument("--audit-root", type=Path, help="Completed audit containing subject_summary.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--evidence-label", default="BCI audit (new run)")
    args = parser.parse_args()
    if args.archive_root is not None:
        destination = args.output_dir or args.archive_root / "outputs/figures/stage2_archive"
        print(render_archive_figures(args.archive_root, destination).to_string())
    else:
        destination = args.output_dir or args.audit_root / "figures"
        print(render_audit_figures(args.audit_root, destination, evidence_label=args.evidence_label).to_string(index=False))
    print(f"Figures saved to {destination.resolve()}")


if __name__ == "__main__":
    main()
