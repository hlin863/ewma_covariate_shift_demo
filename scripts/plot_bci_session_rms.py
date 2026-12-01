
"""Generate descriptive session-wise RMS figures for BCI IV."""

from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bci.data import plot_session_rms_distributions


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--data-2a",
        type=Path,
        default=Path("data/raw/bci_competition_iv_2a"),
    )
    parser.add_argument(
        "--data-2b",
        type=Path,
        default=Path("data/raw/bci_competition_iv_2b"),
    )
    parser.add_argument("--subject-2a", type=int, default=1)
    parser.add_argument("--subject-2b", type=int, default=1)
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/figures/session_rms_distributions.png"),
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    plot_session_rms_distributions(
        data_directory_2a=args.data_2a,
        data_directory_2b=args.data_2b,
        subject_2a=args.subject_2a,
        subject_2b=args.subject_2b,
        window_seconds=args.window_seconds,
        output_path=args.output,
        show=False,
    )

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
