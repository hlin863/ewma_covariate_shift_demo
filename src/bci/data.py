"""Data-loading helpers for BCI Competition IV Datasets 2A and 2B.

The CSE detector consumes feature matrices with shape
``(n_observations, n_features)``. Raw GDF loading is deliberately kept
separate from EEG preprocessing and feature extraction.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


_VALID_SESSIONS = {"T", "E"}
_DATASET_2B_SESSION_SUFFIX = {
    1: "T",
    2: "T",
    3: "T",
    4: "E",
    5: "E",
}


@dataclass(frozen=True)
class BCISessionData:
    """Raw EEG session loaded from one BCI Competition GDF file."""

    subject: int
    session: str
    file_path: Path
    signals: np.ndarray
    times: np.ndarray
    channel_names: tuple[str, ...]
    sampling_frequency: float
    annotations: tuple[tuple[float, float, str], ...]

    @property
    def n_samples(self) -> int:
        return int(self.signals.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.signals.shape[1])


def _validate_subject(subject: int) -> int:
    if isinstance(subject, bool) or not isinstance(subject, (int, np.integer)):
        raise ValueError("subject must be an integer from 1 to 9.")
    value = int(subject)
    if not 1 <= value <= 9:
        raise ValueError("subject must be an integer from 1 to 9.")
    return value


def _validate_session(session: str) -> str:
    value = str(session).upper()
    if value not in _VALID_SESSIONS:
        raise ValueError("session must be 'T' or 'E'.")
    return value


def _validate_dataset_2b_session(session: int) -> int:
    if isinstance(session, bool) or not isinstance(session, (int, np.integer)):
        raise ValueError("Dataset 2B session must be an integer from 1 to 5.")
    value = int(session)
    if value not in _DATASET_2B_SESSION_SUFFIX:
        raise ValueError("Dataset 2B session must be an integer from 1 to 5.")
    return value


def dataset_2a_filename(subject: int, session: str) -> str:
    subject_value = _validate_subject(subject)
    session_value = _validate_session(session)
    return f"A{subject_value:02d}{session_value}.gdf"


def dataset_2b_filename(subject: int, session: int) -> str:
    subject_value = _validate_subject(subject)
    session_value = _validate_dataset_2b_session(session)
    suffix = _DATASET_2B_SESSION_SUFFIX[session_value]
    return f"B{subject_value:02d}{session_value:02d}{suffix}.gdf"


def resolve_dataset_2a_path(data_directory: str | Path, subject: int, session: str) -> Path:
    path = Path(data_directory) / dataset_2a_filename(subject, session)
    if not path.is_file():
        raise FileNotFoundError(
            "BCI Competition IV Dataset 2A file was not found: " f"{path}"
        )
    return path


def resolve_dataset_2b_path(data_directory: str | Path, subject: int, session: int) -> Path:
    path = Path(data_directory) / dataset_2b_filename(subject, session)
    if not path.is_file():
        raise FileNotFoundError(
            "BCI Competition IV Dataset 2B file was not found: " f"{path}"
        )
    return path


def _import_mne() -> Any:
    try:
        import mne
    except ImportError as exc:
        raise ImportError(
            "Loading GDF files requires MNE. Install it with: python -m pip install mne"
        ) from exc
    return mne


def _read_gdf(
    file_path: Path,
    *,
    subject: int,
    session: str,
    eeg_only: bool,
    preload: bool,
    allow_nonfinite: bool,
) -> BCISessionData:
    mne = _import_mne()
    raw = mne.io.read_raw_gdf(file_path, preload=preload, verbose="ERROR")
    if eeg_only:
        raw = raw.copy().pick(picks="eeg")

    signals = np.asarray(raw.get_data(), dtype=float).T
    times = np.asarray(raw.times, dtype=float)
    if signals.ndim != 2:
        raise RuntimeError("Loaded EEG data must be two-dimensional.")
    if signals.shape[0] != times.size:
        raise RuntimeError("Loaded EEG samples and time values must have equal length.")
    if not allow_nonfinite and not np.isfinite(signals).all():
        raise ValueError("Loaded EEG signals contain non-finite values.")

    annotations = tuple(
        (float(onset), float(duration), str(description))
        for onset, duration, description in zip(
            raw.annotations.onset,
            raw.annotations.duration,
            raw.annotations.description,
        )
    )
    return BCISessionData(
        subject=subject,
        session=session,
        file_path=file_path,
        signals=signals,
        times=times,
        channel_names=tuple(str(name) for name in raw.ch_names),
        sampling_frequency=float(raw.info["sfreq"]),
        annotations=annotations,
    )


def load_bci_competition_iv_2a_session(
    data_directory: str | Path,
    subject: int,
    session: str,
    *,
    eeg_only: bool = True,
    preload: bool = True,
) -> BCISessionData:
    subject_value = _validate_subject(subject)
    session_value = _validate_session(session)
    file_path = resolve_dataset_2a_path(data_directory, subject_value, session_value)
    return _read_gdf(
        file_path,
        subject=subject_value,
        session=session_value,
        eeg_only=eeg_only,
        preload=preload,
        allow_nonfinite=False,
    )


def load_bci_competition_iv_2b_session(
    data_directory: str | Path,
    subject: int,
    session: int,
    *,
    eeg_only: bool = True,
    preload: bool = True,
) -> BCISessionData:
    subject_value = _validate_subject(subject)
    session_value = _validate_dataset_2b_session(session)
    file_path = resolve_dataset_2b_path(data_directory, subject_value, session_value)
    suffix = _DATASET_2B_SESSION_SUFFIX[session_value]
    return _read_gdf(
        file_path,
        subject=subject_value,
        session=f"{session_value:02d}{suffix}",
        eeg_only=eeg_only,
        preload=preload,
        allow_nonfinite=True,
    )


def load_cse_feature_file(file_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSE feature file was not found: {path}")

    with np.load(path, allow_pickle=False) as contents:
        if "features" not in contents or "times" not in contents:
            raise ValueError("feature file must contain 'features' and 'times' arrays.")
        features = np.asarray(contents["features"], dtype=float)
        times = np.asarray(contents["times"])
        labels = np.asarray(contents["labels"]) if "labels" in contents else None

    if features.ndim != 2:
        raise ValueError("features must be a two-dimensional matrix.")
    if times.ndim != 1:
        raise ValueError("times must be one-dimensional.")
    if features.shape[0] != times.size:
        raise ValueError("features and times must have equal length.")
    if labels is not None:
        if labels.ndim != 1:
            raise ValueError("labels must be one-dimensional.")
        if labels.size != times.size:
            raise ValueError("labels and times must have equal length.")
    if not np.isfinite(features).all():
        raise ValueError("features must contain only finite values.")
    return features, times, labels

_ROMAN_NUMERALS = ("I", "II", "III", "IV", "V")


def compute_session_rms_uv(
    session_data: BCISessionData,
    *,
    window_seconds: float = 1.0,
    channel_wise: bool = False,
) -> np.ndarray:
    """Compute root-mean-square (RMS) amplitude in microvolts (µV) across windows.

    Parameters
    ----------
    session_data:
        Loaded session from :func:`load_bci_competition_iv_2a_session` or
        :func:`load_bci_competition_iv_2b_session`.
    window_seconds:
        Duration of each non-overlapping window in seconds.
    channel_wise:
        If ``False``, returns a 1D array of pooled RMS values across channels
        per window (matching a single distribution per session). If ``True``,
        returns a 2D array of shape ``(n_windows, n_channels)``.
    """
    if window_seconds <= 0 or not np.isfinite(window_seconds):
        raise ValueError("window_seconds must be a positive finite number.")

    samples_per_window = max(1, int(round(window_seconds * session_data.sampling_frequency)))
    n_windows = session_data.n_samples // samples_per_window
    if n_windows == 0:
        raise ValueError("window_seconds exceeds total session duration.")

    trimmed = session_data.signals[: n_windows * samples_per_window]
    # Convert Volts (MNE default) to microvolts (µV)
    uv_blocks = trimmed.reshape(n_windows, samples_per_window, session_data.n_channels) * 1e6

    if channel_wise:
        with np.errstate(invalid="ignore"):
            rms = np.sqrt(np.nanmean(np.square(uv_blocks), axis=1))
        return rms[np.isfinite(rms).all(axis=1)]

    with np.errstate(invalid="ignore"):
        rms_1d = np.sqrt(np.nanmean(np.square(uv_blocks), axis=(1, 2)))
    return rms_1d[np.isfinite(rms_1d)]


def plot_session_rms_distributions(
    data_directory: str | Path | None = None,
    *,
    data_directory_2a: str | Path | None = None,
    data_directory_2b: str | Path | None = None,
    subject_2a: int = 1,
    subject_2b: int = 1,
    window_seconds: float = 1.0,
    output_path: str | Path | None = None,
    show: bool = True,
):
    path_2a = (
        data_directory_2a
        if data_directory_2a is not None
        else data_directory
    )
    path_2b = (
        data_directory_2b
        if data_directory_2b is not None
        else data_directory
    )

    if path_2a is None or path_2b is None:
        raise ValueError(
            "Provide both dataset directories, "
            "or a shared data_directory."
        )

    """Plot session-wise EEG RMS (µV) boxplots for Dataset 2A and Dataset 2B."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plotting session distributions requires matplotlib. "
            "Install it with: python -m pip install matplotlib"
        ) from exc

    subj_2a = _validate_subject(subject_2a)
    subj_2b = _validate_subject(subject_2b)

    sessions_2a = ("T", "E")
    rms_2a = [
        compute_session_rms_uv(
            load_bci_competition_iv_2a_session(data_directory, subj_2a, sess),
            window_seconds=window_seconds,
        )
        for sess in sessions_2a
    ]

    sessions_2b = (1, 2, 3, 4, 5)
    rms_2b = [
        compute_session_rms_uv(
            load_bci_competition_iv_2b_session(data_directory, subj_2b, sess),
            window_seconds=window_seconds,
        )
        for sess in sessions_2b
    ]

    bg_color = "#081219"
    panel_color = "#0b1822"
    text_color = "#e6eef5"
    muted_color = "#9fb3c4"
    grid_color = "#1d3140"
    blue_accent = "#2f89e8"
    teal_accent = "#18b8a6"

    fig, (ax_2a, ax_2b) = plt.subplots(
        2, 1, figsize=(6.5, 7.2), dpi=150, facecolor=bg_color
    )
    fig.subplots_adjust(hspace=0.45, top=0.86, bottom=0.12, left=0.16, right=0.95)

    fig.suptitle(
        "Session-wise EEG distributions",
        color=text_color,
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.915,
        f"Window RMS (µV) · {window_seconds:g}s non-overlapping windows",
        color=muted_color,
        fontsize=9.5,
        ha="center",
    )

    def _style_and_box(ax: Any, data_list: list[np.ndarray], labels: list[str], title: str, accent: str) -> None:
        ax.set_facecolor(panel_color)
        ax.set_title(title, loc="left", color=accent, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_ylabel("RMS (µV)", color=text_color, fontsize=10)
        ax.tick_params(axis="x", colors=text_color, labelsize=10, length=0, pad=6)
        ax.tick_params(axis="y", colors=muted_color, labelsize=8.5)
        ax.yaxis.grid(True, color=grid_color, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#6c8294")
        ax.spines["bottom"].set_color("#6c8294")

        bp = ax.boxplot(
            data_list,
            labels=labels,
            patch_artist=True,
            showfliers=False,
            widths=0.36 if len(labels) == 2 else 0.42,
            zorder=3,
        )
        for box in bp["boxes"]:
            box.set(facecolor=panel_color, edgecolor=accent, linewidth=2.0)
        for median in bp["medians"]:
            median.set(color=accent, linewidth=2.2)
        for whisker in bp["whiskers"]:
            whisker.set(color=accent, linewidth=1.6)
        for cap in bp["caps"]:
            cap.set(color=accent, linewidth=1.6)

    _style_and_box(
        ax_2a,
        rms_2a,
        list(_ROMAN_NUMERALS[: len(sessions_2a)]),
        f"Dataset 2A · A{subj_2a:02d}",
        blue_accent,
    )
    _style_and_box(
        ax_2b,
        rms_2b,
        list(_ROMAN_NUMERALS[: len(sessions_2b)]),
        f"Dataset 2B · B{subj_2b:02d}",
        teal_accent,
    )

    fig.text(
        0.55,
        0.03,
        "Recording session",
        color=muted_color,
        fontsize=10.5,
        ha="center",
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, facecolor=fig.get_facecolor())

    if show:
        plt.show()

    return fig
