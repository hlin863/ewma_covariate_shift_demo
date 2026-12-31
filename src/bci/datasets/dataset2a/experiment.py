"""BCI Competition IV Dataset 2A experiment for CSE Table 1 reproduction."""

from dataclasses import dataclass
import re

import numpy as np

from src.bci.data import BCISessionData
from src.bci.datasets.dataset2a.development_split import Dataset2ADevelopmentSplit
from src.bci.datasets.dataset2a.validation_calibration import (
    Dataset2AStage1ValidationCalibration,
    calibrate_stage1_control_limit_from_validation,
)
from src.bci.fbcsp import FBCSPModel, fit_transform_fbcsp
from src.bci.splitting import stratified_split_indices
from src.detection import CSEConfig, CSEResult, run_cse

PUBLISHED_2A_RESULTS: dict[str, tuple[float, int, int]] = {
    "A01": (0.50, 12, 6),
    "A02": (0.55, 15, 8),
    "A03": (0.60, 7, 6),
    "A04": (0.61, 10, 3),
    "A05": (0.72, 13, 8),
    "A06": (0.54, 12, 6),
    "A07": (0.57, 11, 4),
    "A08": (0.50, 11, 5),
    "A09": (0.70, 6, 4),
}

DATASET_2A_EEG_MONTAGE = (
    "Fz",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "P1",
    "Pz",
    "P2",
    "POz",
)

DATASET_2A_CHANNELS = (
    "C3",
    "FC3",
    "CP3",
    "C5",
    "C1",
    "C4",
    "FC4",
    "CP4",
    "C2",
    "C6",
)

_TRAINING_LABELS = {"769": 0, "770": 1}
_EVALUATION_CUE = "783"


@dataclass(frozen=True)
class Dataset2ATrialSignalResult:
    signals: np.ndarray
    labels: np.ndarray
    times: np.ndarray
    cue_descriptions: np.ndarray
    channel_names: tuple[str, ...]
    sampling_frequency: float
    session_id: str
    original_cue_indices: np.ndarray
    cue_onset_seconds: np.ndarray


@dataclass(frozen=True)
class Dataset2ATrialFeatureResult:
    features: np.ndarray
    times: np.ndarray
    feature_names: tuple[str, ...]
    cue_descriptions: np.ndarray
    session_id: str
    original_cue_indices: np.ndarray
    cue_onset_seconds: np.ndarray


@dataclass(frozen=True)
class Dataset2AFeaturePipelineResult:
    model: FBCSPModel
    training: Dataset2ATrialFeatureResult
    testing: Dataset2ATrialFeatureResult


@dataclass(frozen=True)
class Dataset2AExperimentResult:
    subject: str
    published_lambda: float
    published_csw: int
    published_csv: int
    computed_csw: int
    computed_csv: int
    training_trials: int
    testing_trials: int
    selected_control_limit_multiplier: float
    validation_calibration: Dataset2AStage1ValidationCalibration | None
    cse_result: CSEResult


def _subset_trial_signal_result(
    trials: Dataset2ATrialSignalResult,
    indices: np.ndarray,
) -> Dataset2ATrialSignalResult:
    selected = np.asarray(indices, dtype=int)
    return Dataset2ATrialSignalResult(
        signals=np.asarray(trials.signals[selected], dtype=float),
        labels=np.asarray(trials.labels[selected], dtype=int),
        times=np.asarray(trials.times[selected]),
        cue_descriptions=np.asarray(trials.cue_descriptions[selected]),
        channel_names=trials.channel_names,
        sampling_frequency=float(trials.sampling_frequency),
        session_id=trials.session_id,
        original_cue_indices=np.asarray(
            trials.original_cue_indices[selected], dtype=int
        ),
        cue_onset_seconds=np.asarray(trials.cue_onset_seconds[selected], dtype=float),
    )


def split_dataset_2a_session1(
    trials: Dataset2ATrialSignalResult,
    *,
    validation_fraction: float = 0.30,
    random_state: int = 42,
) -> Dataset2ADevelopmentSplit:
    """Create a deterministic stratified 70/30-style split of Session I."""

    if str(trials.session_id).upper() != "T":
        raise ValueError("70/30 development splitting is only valid for Session-I/T.")
    labels = np.asarray(trials.labels, dtype=int)
    if labels.ndim != 1 or labels.size != trials.signals.shape[0]:
        raise ValueError("Session-I labels must contain one label per trial.")
    indices = stratified_split_indices(
        labels, validation_fraction=validation_fraction, random_state=random_state
    )

    return Dataset2ADevelopmentSplit(
        training=_subset_trial_signal_result(trials, indices.training),
        validation=_subset_trial_signal_result(trials, indices.validation),
    )


def _canonical_channel_name(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(name).upper()).replace("EEG", "")


def _is_eog_channel(name: str) -> bool:
    return "EOG" in re.sub(r"[^A-Z0-9]", "", str(name).upper())


def _dataset_2a_channel_indices(channel_names: tuple[str, ...]) -> tuple[int, ...]:
    expected = tuple(name.upper() for name in DATASET_2A_CHANNELS)
    lookup: dict[str, int] = {}
    for index, name in enumerate(channel_names):
        canonical = _canonical_channel_name(name)
        for target in expected:
            if canonical == target and target not in lookup:
                lookup[target] = index
                break
    if len(lookup) == len(expected):
        return tuple(lookup[name] for name in expected)

    eeg_indices = [
        index for index, name in enumerate(channel_names) if not _is_eog_channel(name)
    ]
    if len(eeg_indices) == len(DATASET_2A_EEG_MONTAGE):
        montage_lookup = {
            name.upper(): position
            for position, name in enumerate(DATASET_2A_EEG_MONTAGE)
        }
        descriptive_montage_names = set(montage_lookup)
        for absolute_index in eeg_indices:
            canonical = _canonical_channel_name(channel_names[absolute_index])
            if canonical not in descriptive_montage_names:
                continue
            expected_position = montage_lookup[canonical]
            if eeg_indices[expected_position] != absolute_index:
                raise ValueError(
                    "Dataset 2A channel order does not match the documented "
                    f"22-electrode montage at {channel_names[absolute_index]!r}."
                )
        return tuple(eeg_indices[montage_lookup[name]] for name in expected)

    missing = [name for name in expected if name not in lookup]
    available = ", ".join(str(name) for name in channel_names)
    raise ValueError(
        "Dataset 2A session is missing required channels: "
        + ", ".join(missing)
        + f". Available channels ({len(channel_names)}): {available}"
    )


def extract_dataset_2a_trials(
    session: BCISessionData,
    *,
    evaluation_labels: np.ndarray | None = None,
    seconds_after_cue: float = 3.0,
) -> Dataset2ATrialSignalResult:
    if seconds_after_cue <= 0.0:
        raise ValueError("seconds_after_cue must be positive.")

    sfreq = float(session.sampling_frequency)
    segment_size = int(round(seconds_after_cue * sfreq))
    channel_indices = _dataset_2a_channel_indices(session.channel_names)

    is_evaluation = str(session.session).upper() == "E"

    if is_evaluation:
        if evaluation_labels is None:
            raise ValueError(
                "Dataset 2A Session-II requires official evaluation labels "
                "for the paper reproduction."
            )

        evaluation_labels = np.asarray(
            evaluation_labels,
            dtype=int,
        ).reshape(-1)

        if evaluation_labels.size != 288:
            raise ValueError(
                "Dataset 2A Session-II should contain 288 official labels; "
                f"received {evaluation_labels.size}."
            )

        if not np.isin(evaluation_labels, [1, 2, 3, 4]).all():
            raise ValueError("Dataset 2A evaluation labels must be in {1, 2, 3, 4}.")

    rows: list[np.ndarray] = []
    labels: list[int] = []
    descriptions: list[str] = []

    evaluation_index = 0

    original_cue_indices: list[int] = []
    cue_onset_seconds: list[float] = []

    for annotation_index, (onset, _, description) in enumerate(session.annotations):
        code = str(description).strip()

        # -------------------------
        # Session-II / evaluation
        # -------------------------
        if is_evaluation:
            if code != _EVALUATION_CUE:
                continue

            if evaluation_index >= evaluation_labels.size:
                raise ValueError(
                    "More Dataset 2A evaluation cues were found than "
                    "official evaluation labels."
                )

            original_label = int(evaluation_labels[evaluation_index])

            # Important:
            # advance for EVERY 783 cue before filtering.
            evaluation_index += 1

            # Paper reproduction uses left/right only.
            # Official Dataset 2A classes:
            # 1 = left hand
            # 2 = right hand
            # 3 = feet
            # 4 = tongue
            if original_label not in {1, 2}:
                continue

            binary_label = 0 if original_label == 1 else 1

        # -------------------------
        # Session-I / training
        # -------------------------
        else:
            if code not in _TRAINING_LABELS:
                continue

            binary_label = _TRAINING_LABELS[code]

        # -------------------------
        # Extract the 3-second EEG
        # -------------------------
        start = int(round(float(onset) * sfreq))
        stop = start + segment_size

        if start < 0 or stop > session.signals.shape[0]:
            continue

        segment = session.signals[
            start:stop,
            channel_indices,
        ].T

        if not np.isfinite(segment).all():
            continue

        rows.append(segment)
        labels.append(binary_label)
        descriptions.append(code)

        original_cue_indices.append(annotation_index)
        cue_onset_seconds.append(float(onset))

    # Validate that every Session-II cue had a released label.
    if is_evaluation and evaluation_index != evaluation_labels.size:
        raise ValueError(
            "Dataset 2A evaluation cue/label mismatch: "
            f"found {evaluation_index} cues but "
            f"{evaluation_labels.size} labels."
        )

    if not rows:
        raise ValueError(
            "no finite Dataset 2A left/right motor-imagery trials were found."
        )

    signals = np.stack(rows)

    return Dataset2ATrialSignalResult(
        signals=signals,
        labels=np.asarray(labels, dtype=int),
        times=np.arange(signals.shape[0], dtype=int),
        cue_descriptions=np.asarray(
            descriptions,
            dtype="U8",
        ),
        channel_names=DATASET_2A_CHANNELS,
        sampling_frequency=sfreq,
        session_id=str(session.session),
        original_cue_indices=np.asarray(original_cue_indices, dtype=int),
        cue_onset_seconds=np.asarray(cue_onset_seconds, dtype=float),
    )


def _feature_names(model: FBCSPModel) -> tuple[str, ...]:
    names: list[str] = []
    for band_model in model.models:
        band = f"{band_model.low_hz:g}_{band_model.high_hz:g}Hz"
        for index in range(model.components_per_side):
            names.append(f"{band}_csp_high_{index + 1}")
        for index in range(model.components_per_side):
            names.append(f"{band}_csp_low_{index + 1}")
    return tuple(names)


def build_dataset_2a_fbcsp_features(
    training: Dataset2ATrialSignalResult,
    testing: Dataset2ATrialSignalResult,
    *,
    components_per_side: int = 1,
) -> Dataset2AFeaturePipelineResult:
    if training.channel_names != testing.channel_names:
        raise ValueError("training and testing channel orders must match.")
    if np.any(training.labels < 0):
        raise ValueError(
            "Dataset 2A training trials must be labelled left/right trials."
        )
    model, train_features, test_features = fit_transform_fbcsp(
        training.signals,
        training.labels,
        testing.signals,
        training.sampling_frequency,
        components_per_side=components_per_side,
    )
    names = _feature_names(model)
    return Dataset2AFeaturePipelineResult(
        model=model,
        training=Dataset2ATrialFeatureResult(
            features=train_features,
            times=training.times,
            feature_names=names,
            cue_descriptions=training.cue_descriptions,
            session_id=training.session_id,
            original_cue_indices=training.original_cue_indices,
            cue_onset_seconds=training.cue_onset_seconds,
        ),
        testing=Dataset2ATrialFeatureResult(
            features=test_features,
            times=testing.times,
            feature_names=names,
            cue_descriptions=testing.cue_descriptions,
            session_id=testing.session_id,
            original_cue_indices=testing.original_cue_indices,
            cue_onset_seconds=testing.cue_onset_seconds,
        ),
    )


def run_dataset_2a_subject(
    subject: int,
    training: Dataset2ATrialFeatureResult,
    testing: Dataset2ATrialFeatureResult,
    *,
    validation: Dataset2ATrialFeatureResult | None = None,
    pca_components: int | float | None = None,
    validation_mode: str = "algorithm1_training_reference",
    validation_window_size: int = 10,
    minimum_alarm_gap: int | None = None,
    validation_alpha: float = 0.05,
    control_limit_multiplier: float = 1.96,
    variance_smoothing: float = 0.05,
    variance_update_mode: str = "always",
    calibrate_control_limit_from_validation: bool = False,
    validation_false_alarm_rate: float = 0.05,
    report_infeasible_stage2: bool = False,
) -> Dataset2AExperimentResult:
    subject_id = f"A{subject:02d}"
    if subject_id not in PUBLISHED_2A_RESULTS:
        raise ValueError("subject must be an integer from 1 to 9.")
    published_lambda, published_csw, published_csv = PUBLISHED_2A_RESULTS[subject_id]

    calibration: Dataset2AStage1ValidationCalibration | None = None
    selected_control_limit_multiplier = float(control_limit_multiplier)
    if calibrate_control_limit_from_validation:
        if validation is None:
            raise ValueError(
                "validation features are required when validation-based control-limit "
                "calibration is enabled."
            )
        calibration = calibrate_stage1_control_limit_from_validation(
            training_features=training.features,
            validation_features=validation.features,
            lambda_value=published_lambda,
            pca_components=pca_components,
            variance_smoothing=variance_smoothing,
            variance_update_mode=variance_update_mode,
            target_false_alarm_rate=validation_false_alarm_rate,
        )
        selected_control_limit_multiplier = calibration.control_limit_multiplier

    covariance_method = (
        "empirical" if validation_mode == "paper_two_sample" else "shrinkage"
    )
    result = run_cse(
        training_features=training.features,
        testing_features=testing.features,
        testing_times=testing.times,
        config=CSEConfig(
            pca_components=pca_components,
            lambda_override=published_lambda,
            variance_smoothing=variance_smoothing,
            control_limit_multiplier=selected_control_limit_multiplier,
            variance_update_mode=variance_update_mode,
            ewma_initialization="training_mean",
            validation_mode=validation_mode,
            validation_before_size=validation_window_size,
            validation_after_size=validation_window_size,
            validation_alpha=validation_alpha,
            covariance_method=covariance_method,
            minimum_alarm_gap=minimum_alarm_gap,
            report_infeasible_stage2=report_infeasible_stage2,
        ),
    )
    return Dataset2AExperimentResult(
        subject=subject_id,
        published_lambda=published_lambda,
        published_csw=published_csw,
        published_csv=published_csv,
        computed_csw=int(result.warning_results["stage_1_alarm"].astype(bool).sum()),
        computed_csv=int(
            result.validation_results["confirmed_shift"].astype(bool).sum()
        ),
        training_trials=int(training.features.shape[0]),
        testing_trials=int(testing.features.shape[0]),
        selected_control_limit_multiplier=selected_control_limit_multiplier,
        validation_calibration=calibration,
        cse_result=result,
    )


def build_feature_timeline(feature_result, feature_index=0):
    """Serialise one fitted FBCSP feature in original cue-onset order.

    The times field is a retained-trial index; genuine cue onset seconds
    are stored separately. Include both for unambiguous axes.
    """
    X = np.asarray(feature_result.features, dtype=float)
    onsets = np.asarray(feature_result.cue_onset_seconds, dtype=float)
    trial_indices = np.asarray(feature_result.times, dtype=int)
    cue_indices = np.asarray(feature_result.original_cue_indices, dtype=int)
    if X.ndim != 2 or not 0 <= feature_index < X.shape[1]:
        raise ValueError(f"Invalid feature index: {feature_index}")
    if any(len(values) != len(X) for values in (onsets, trial_indices, cue_indices)):
        raise ValueError("Trial features and cue provenance must be row-aligned")
    if not np.isfinite(onsets).all() or not np.isfinite(X[:, feature_index]).all():
        raise ValueError("Timeline requires finite cue times and feature values")

    order = np.argsort(onsets, kind="stable")
    return {
        "feature_name": feature_result.feature_names[feature_index],
        "observations": [
            {
                "cue_onset_seconds": float(onsets[i]),
                "trial_index": int(trial_indices[i]),
                "feature_value": float(X[i, feature_index]),
                "original_cue_index": int(cue_indices[i]),
            }
            for i in order
        ],
    }

