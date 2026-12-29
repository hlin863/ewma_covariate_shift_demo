"""Dataset-agnostic covariate-shift estimation orchestration."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2

from src.detection.preprocessing import (
    CSEPCAResult,
    extract_first_component,
    extract_retained_components,
    fit_cse_pca,
    transform_cse_features,
)
from src.detection.stage1 import (
    EWMATrainingResult,
    MSDTrainingResult,
    SD_EWMA_Config,
    fit_msd_ewma,
    fit_sd_ewma,
    run_msd_ewma,
    run_sd_ewma,
)
from src.detection.stage2 import (
    AdaptiveHotellingConfig,
    WindowSelectionPolicy,
    validate_adaptive_window_alarms,
    HotellingConfig,
    PaperTwoSampleHotellingConfig,
    TrainingReferenceHotellingConfig,
    validate_algorithm1_alarms,
    validate_multivariate_alarms,
    validate_paper_two_sample_alarms,
)


@dataclass(frozen=True)
class CSEConfig:
    """Configuration for the complete CSE algorithm."""

    pca_components: int | float | None = None
    lambda_override: float | None = None
    variance_smoothing: float = 0.05
    control_limit_multiplier: float = 1.96
    variance_update_mode: str = "always"
    ewma_initialization: str = "training_final"
    validation_mode: str = "retrospective_windows"
    adaptive_window_policy: WindowSelectionPolicy | None = None
    validation_before_size: int = 50
    validation_after_size: int = 50
    validation_alpha: float = 0.05
    covariance_method: str = "shrinkage"
    covariance_regularization: float = 1e-6
    minimum_alarm_gap: int | None = None
    stage1_mode: str = "pc1_univariate"
    multivariate_control_limit: float = 5.991
    multivariate_alpha: float = 0.05
    report_infeasible_stage2: bool = False

    def __post_init__(self) -> None:
        if self.lambda_override is not None and not 0.0 < self.lambda_override <= 1.0:
            raise ValueError("lambda_override must be in (0, 1] when provided.")
        if not 0.0 < self.variance_smoothing <= 1.0:
            raise ValueError("variance_smoothing must be in (0, 1].")
        if self.control_limit_multiplier <= 0.0:
            raise ValueError("control_limit_multiplier must be positive.")
        if self.variance_update_mode not in {"always", "frozen", "non_alarm"}:
            raise ValueError(
                "variance_update_mode must be 'always', 'frozen', or 'non_alarm'."
            )
        if self.ewma_initialization not in {"training_mean", "training_final"}:
            raise ValueError(
                "ewma_initialization must be 'training_mean' or 'training_final'."
            )
        if self.validation_mode not in {
            "paper_two_sample",
            "algorithm1_training_reference",
            "retrospective_windows",
            "adaptive_windows",
        }:
            raise ValueError(
                "validation_mode must be 'paper_two_sample', "
                "'algorithm1_training_reference', 'retrospective_windows', or 'adaptive_windows'."
            )
        if self.validation_before_size <= 0:
            raise ValueError("validation_before_size must be positive.")
        if self.validation_after_size <= 0:
            raise ValueError("validation_after_size must be positive.")
        if (
            self.validation_mode == "paper_two_sample"
            and self.validation_before_size != self.validation_after_size
        ):
            raise ValueError("paper_two_sample requires equal validation window sizes.")
        if not 0.0 < self.validation_alpha < 1.0:
            raise ValueError("validation_alpha must be in (0, 1).")
        if self.covariance_method not in {"empirical", "shrinkage"}:
            raise ValueError("covariance_method must be 'empirical' or 'shrinkage'.")
        if self.covariance_regularization < 0.0:
            raise ValueError("covariance_regularization must not be negative.")
        if self.minimum_alarm_gap is not None and self.minimum_alarm_gap < 0:
            raise ValueError("minimum_alarm_gap must not be negative.")
        if not 0.0 < self.multivariate_alpha < 1.0:
            raise ValueError("multivariate_alpha must be in (0, 1).")


@dataclass(frozen=True)
class CSEResult:
    pca_result: CSEPCAResult
    ewma_training_result: EWMATrainingResult | MSDTrainingResult
    effective_lambda: float
    training_signal: np.ndarray
    testing_transformed: np.ndarray
    testing_signal: np.ndarray
    warning_results: pd.DataFrame
    validation_results: pd.DataFrame


def _validate_cse_inputs(
    training_features: np.ndarray,
    testing_features: np.ndarray,
    testing_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    training = np.asarray(training_features, dtype=float)
    testing = np.asarray(testing_features, dtype=float)
    times = np.asarray(testing_times)
    if training.ndim != 2:
        raise ValueError("training_features must be two-dimensional.")
    if testing.ndim != 2:
        raise ValueError("testing_features must be two-dimensional.")
    if training.shape[0] < 2:
        raise ValueError("training_features must contain at least two observations.")
    if testing.shape[0] < 1:
        raise ValueError("testing_features must not be empty.")
    if training.shape[1] < 1:
        raise ValueError("training_features must contain at least one feature.")
    if training.shape[1] != testing.shape[1]:
        raise ValueError(
            "training_features and testing_features must have the same number of feature columns."
        )
    if times.ndim != 1:
        raise ValueError("testing_times must be one-dimensional.")
    if testing.shape[0] != times.size:
        raise ValueError(
            "testing_features and testing_times must contain the same number of observations."
        )
    if not np.isfinite(training).all():
        raise ValueError("training_features must contain only finite values.")
    if not np.isfinite(testing).all():
        raise ValueError("testing_features must contain only finite values.")
    if np.unique(times).size != times.size:
        raise ValueError("testing_times must uniquely identify observations.")
    return training, testing, times


def _prepare_cse_features(
    training_features: np.ndarray,
    testing_features: np.ndarray,
    *,
    pca_components: int | float | None,
    stage1_mode: str,
) -> tuple[CSEPCAResult, np.ndarray, np.ndarray, np.ndarray]:
    pca_result = fit_cse_pca(
        training_features=training_features,
        n_components=pca_components,
    )
    testing_transformed = transform_cse_features(
        features=testing_features,
        fitted_result=pca_result,
    )
    if stage1_mode == "pc1_univariate":
        training_stage1 = extract_first_component(pca_result.training_transformed)
        testing_stage1 = extract_first_component(testing_transformed)
    else:
        training_stage1 = extract_retained_components(pca_result.training_transformed)
        testing_stage1 = extract_retained_components(testing_transformed)
    return pca_result, training_stage1, testing_transformed, testing_stage1


def _run_cse_warning_stage(
    training_signal: np.ndarray,
    testing_signal: np.ndarray,
    testing_times: np.ndarray,
    config: CSEConfig,
    stage1_mode: str,
) -> tuple[EWMATrainingResult | MSDTrainingResult, float, pd.DataFrame]:
    if stage1_mode == "multivariate_pca":
        effective_lambda = (
            config.lambda_override if config.lambda_override is not None else 0.2
        )
        ewma_training_result = fit_msd_ewma(
            training_values=training_signal,
            lambda_value=effective_lambda,
        )
        n_features = ewma_training_result.n_features
        control_limit = float(chi2.ppf(1.0 - config.multivariate_alpha, df=n_features))
        initial_z = (
            ewma_training_result.initial_z
            if config.ewma_initialization == "training_mean"
            else ewma_training_result.final_z
        )
        warning_results = run_msd_ewma(
            values=testing_signal,
            times=testing_times,
            initial_z=initial_z,
            lambda_value=effective_lambda,
            inverse_error_covariance=ewma_training_result.inverse_error_covariance,
            control_limit=control_limit,
        )
    elif stage1_mode == "pc1_univariate":
        ewma_training_result = fit_sd_ewma(
            training_values=training_signal,
            lambda_override=config.lambda_override,
        )
        effective_lambda = ewma_training_result.lambda_value
        initial_z = (
            ewma_training_result.initial_z
            if config.ewma_initialization == "training_mean"
            else ewma_training_result.final_z
        )
        warning_results = run_sd_ewma(
            values=testing_signal,
            times=testing_times,
            initial_z=initial_z,
            initial_error_variance=ewma_training_result.error_variance,
            config=SD_EWMA_Config(
                lambda_value=effective_lambda,
                variance_smoothing=config.variance_smoothing,
                control_limit_multiplier=config.control_limit_multiplier,
                variance_update_mode=config.variance_update_mode,
            ),
        )
    else:
        raise ValueError("stage1_mode must be 'pc1_univariate' or 'multivariate_pca'.")
    return ewma_training_result, effective_lambda, warning_results


def _run_cse_validation_stage(
    training_transformed: np.ndarray,
    testing_transformed: np.ndarray,
    testing_times: np.ndarray,
    warning_results: pd.DataFrame,
    config: CSEConfig,
) -> pd.DataFrame:
    if config.validation_mode == "adaptive_windows":
        # A separate research extension. Existing fixed-window modes are untouched.
        policy = config.adaptive_window_policy or WindowSelectionPolicy(
            covariance_method=config.covariance_method,
            regularization=config.covariance_regularization,
        )
        return validate_adaptive_window_alarms(
            features=testing_transformed,
            times=testing_times,
            stage_1_results=warning_results,
            config=AdaptiveHotellingConfig(
                window_policy=policy,
                alpha=config.validation_alpha,
                minimum_alarm_gap=(
                    config.minimum_alarm_gap
                    if config.minimum_alarm_gap is not None
                    else 10
                ),
            ),
        )
    if config.validation_mode == "paper_two_sample":
        return validate_paper_two_sample_alarms(
            features=testing_transformed,
            times=testing_times,
            stage_1_results=warning_results,
            config=PaperTwoSampleHotellingConfig(
                window_size=config.validation_before_size,
                alpha=config.validation_alpha,
                covariance_method=config.covariance_method,
                regularization=config.covariance_regularization,
                minimum_alarm_gap=config.minimum_alarm_gap,
            ),
        )
    if config.validation_mode == "algorithm1_training_reference":
        return validate_algorithm1_alarms(
            training_features=training_transformed,
            testing_features=testing_transformed,
            testing_times=testing_times,
            stage_1_results=warning_results,
            config=TrainingReferenceHotellingConfig(
                alpha=config.validation_alpha,
                covariance_method=config.covariance_method,
                regularization=config.covariance_regularization,
            ),
        )
    return validate_multivariate_alarms(
        features=testing_transformed,
        times=testing_times,
        stage_1_results=warning_results,
        config=HotellingConfig(
            before_size=config.validation_before_size,
            after_size=config.validation_after_size,
            alpha=config.validation_alpha,
            covariance_method=config.covariance_method,
            regularization=config.covariance_regularization,
            minimum_alarm_gap=config.minimum_alarm_gap,
        ),
    )


def run_cse(
    training_features: np.ndarray,
    testing_features: np.ndarray,
    testing_times: np.ndarray,
    config: CSEConfig | None = None,
) -> CSEResult:
    cse_config = config or CSEConfig()
    training, testing, times = _validate_cse_inputs(
        training_features=training_features,
        testing_features=testing_features,
        testing_times=testing_times,
    )
    pca_result, training_signal, testing_transformed, testing_signal = (
        _prepare_cse_features(
            training_features=training,
            testing_features=testing,
            pca_components=cse_config.pca_components,
            stage1_mode=cse_config.stage1_mode,
        )
    )

    # Strict by default; diagnostic sweeps must retain Stage-I traces even
    # when every Stage-II test is dimensionally ineligible.
    if not cse_config.report_infeasible_stage2:
        _validate_stage2_feasibility(
            cse_config,
            n_features=pca_result.n_components,
        )
    ewma_training_result, effective_lambda, warning_results = _run_cse_warning_stage(
        training_signal=training_signal,
        testing_signal=testing_signal,
        testing_times=times,
        config=cse_config,
        stage1_mode=cse_config.stage1_mode,
    )
    validation_results = _run_cse_validation_stage(
        training_transformed=pca_result.training_transformed,
        testing_transformed=testing_transformed,
        testing_times=times,
        warning_results=warning_results,
        config=cse_config,
    )
    return CSEResult(
        pca_result=pca_result,
        ewma_training_result=ewma_training_result,
        effective_lambda=effective_lambda,
        training_signal=training_signal,
        testing_transformed=testing_transformed,
        testing_signal=testing_signal,
        warning_results=warning_results,
        validation_results=validation_results,
    )


def _validate_stage2_feasibility(
    config: CSEConfig,
    *,
    n_features: int,
) -> None:
    """Check dimensional feasibility of window-based Hotelling."""
    if config.validation_mode not in {
        "paper_two_sample",
        "retrospective_windows",
    }:
        return

    n_before = config.validation_before_size
    n_after = config.validation_after_size
    df2 = n_before + n_after - n_features - 1

    if df2 <= 0:
        raise ValueError(
            f"Stage-II infeasible: "
            f"before={n_before}, after={n_after}, "
            f"d={n_features}, df2={df2}. "
            "Reduce PCA dimensions or increase "
            "the validation window sizes."
        )

