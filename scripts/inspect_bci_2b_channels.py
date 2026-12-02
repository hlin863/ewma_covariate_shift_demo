"""Inspect the three EEG channels actually used by Dataset 2B extraction.

Read-only with respect to the BCI processing pipeline: loads an existing GDF
recording, reports its channel names, then exports a short time-domain view
of the C3/Cz/C4 signals selected by the canonical trial extractor.

Example:
python -m scripts.inspect_bci_2b_channels --subject 1 --session 1 --duration 10
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.bci.data import load_bci_competition_iv_2b_session
from src.bci.datasets.dataset2b.experiment import _dataset_2b_channel_indices

SELECTED_CHANNELS = ("C3", "Cz", "C4")


def build_channel_inspection(session, *, start_second: float = 0.0, duration: float = 10.0):
    """Return metadata, selected EEG times and signals in microvolts.

    Uses the existing extractor's channel-identity matching and ordering.
    Nonfinite samples are retained for export but excluded from plotting.
    """
    if not np.isfinite(start_second) or start_second < 0:
        raise ValueError("start_second must be finite and >= 0")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and > 0")
    indices = _dataset_2b_channel_indices(session.channel_names)
    sfreq = float(session.sampling_frequency)
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("sampling_frequency must be positive and finite")
    start = int(round(start_second * sfreq))
    count = max(1, int(round(duration * sfreq)))
    stop = min(start + count, len(session.times))
    if start >= stop:
        raise ValueError("Selected time range is beyond the recording")
    times = np.asarray(session.times[start:stop], dtype=float)
    signals_uv = np.asarray(session.signals[start:stop, indices], dtype=float) * 1e6
    channels = [
        {
            "selected_channel": target,
            "recorded_channel_name": str(session.channel_names[index]),
            "source_column_index_zero_based": int(index),
            "finite_fraction": float(np.isfinite(signals_uv[:, pos]).mean()),
        }
        for pos, (target, index) in enumerate(zip(SELECTED_CHANNELS, indices))
    ]
    metadata = {
        "source_file": str(session.file_path),
        "subject": int(session.subject),
        "session": str(session.session),
        "sampling_frequency_hz": sfreq,
        "all_loaded_eeg_channels": list(session.channel_names),
        "n_loaded_eeg_channels": int(session.n_channels),
        "selected_channels": channels,
        "start_second_requested": float(start_second),
        "duration_seconds_requested": float(duration),
        "sample_start_index": start,
        "sample_stop_index_exclusive": stop,
        "number_of_exported_samples": len(times),
        "signal_units": "microvolts",
        "interpretation": "Unfiltered raw EEG excerpt, not FBCSP or classifier features",
    }
    return metadata, times, signals_uv


def export_inspection(metadata, times, signals_uv, output_dir: Path, *, plot: bool = True):
    """Save inspectable CSV and JSON; optionally render a channel trace PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "channels.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "selected_channel", "recorded_channel_name",
            "source_column_index_zero_based", "finite_fraction"
        ])
        writer.writeheader()
        writer.writerows(metadata["selected_channels"])
    with (output_dir / "signal_excerpt_uv.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_seconds", "C3_uv", "Cz_uv", "C4_uv"])
        writer.writerows(
            [float(time), *map(float, row)] for time, row in zip(times, signals_uv)
        )
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
        for idx, (axis, name) in enumerate(zip(axes, SELECTED_CHANNELS)):
            finite = np.isfinite(signals_uv[:, idx]) & np.isfinite(times)
            axis.plot(times[finite], signals_uv[finite, idx], lw=0.7)
            axis.set_ylabel(f"{name} (µV)")
            axis.grid(alpha=0.25)
            if not np.any(finite):
                axis.text(0.5, 0.5, "No finite samples", transform=axis.transAxes,
                          ha="center", va="center")
        axes[-1].set_xlabel("Recording time (s)")
        fig.suptitle(
            f"BCI Competition IV 2B — B{metadata['subject']:02d} "
            f"{metadata['session']} — raw EEG C3 / Cz / C4"
        )
        fig.tight_layout()
        fig.savefig(output_dir / "channel_traces.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-2b", type=Path, default=Path(
        "data/raw/bci_competition_iv_2b"))
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--session", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--start-second", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--output-root", type=Path, default=Path(
        "outputs/figures/bci_2b_channels"))
    parser.add_argument("--no-plot", action="store_true",
                        help="Export metadata/CSV without matplotlib")
    args = parser.parse_args()
    session = load_bci_competition_iv_2b_session(
        args.data_2b, subject=args.subject, session=args.session)
    metadata, times, signals = build_channel_inspection(
        session, start_second=args.start_second, duration=args.duration)
    dest = args.output_root / f"B{args.subject:02d}_{session.session}"
    export_inspection(metadata, times, signals, dest, plot=not args.no_plot)
    print("Raw EEG channels:", ", ".join(metadata["all_loaded_eeg_channels"]))
    for record in metadata["selected_channels"]:
        print(f"Selected {record['selected_channel']}: "
              f"{record['recorded_channel_name']} "
              f"(column {record['source_column_index_zero_based']})")
    print("Saved channel inspection:", dest)


if __name__ == "__main__":
    main()
