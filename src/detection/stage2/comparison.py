"""Controlled Stage-II comparison using one development-fitted PCA and warning stream.

The fixed-window, reduced-dimension, adaptive-window and training-reference
arms are alternative operational interpretations, not a fitted reproduction.
No published warning/confirmation targets enter candidate selection.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.detection.stage2 import (
    AdaptiveHotellingConfig,
    PaperTwoSampleHotellingConfig,
    TrainingReferenceHotellingConfig,
    WindowSelectionPolicy,
    validate_adaptive_window_alarms,
    validate_algorithm1_alarms,
    validate_paper_two_sample_alarms,
)

TESTED = {"confirmed", "rejected"}


@dataclass(frozen=True)
class Stage2ComparisonResult:
    summary: pd.DataFrame
    events: pd.DataFrame


def compare_stage2(
    training_transformed: np.ndarray,
    testing_transformed: np.ndarray,
    times: np.ndarray,
    stage1_results: pd.DataFrame,
    *,
    alpha: float = 0.05,
    covariance_method: str = "empirical",
    regularization: float = 1e-6,
) -> Stage2ComparisonResult:
    """Evaluate each warning in each arm with identical Stage-I inputs.

    Fixed-H arms use H=5,10,15,20 at full d; H=10 also uses the
    first 3 and 18 retained PCs when available. The adaptive arm targets
    at least 10 denominator degrees of freedom using pre-warning history.
    All arms use no alarm-spacing suppression to isolate validation.
    """
    training = np.asarray(training_transformed, dtype=float)
    testing = np.asarray(testing_transformed, dtype=float)
    times = np.asarray(times)
    if training.ndim != 2 or testing.ndim != 2 or training.shape[1] != testing.shape[1]:
        raise ValueError("Training and testing must share the same fitted PCA space.")
    if min(training.shape) < 1 or min(testing.shape) < 1:
        raise ValueError("Training and testing must be nonempty.")
    if times.ndim != 1 or len(times) != len(testing) or len(np.unique(times)) != len(times):
        raise ValueError("Times must uniquely identify testing observations.")
    if not np.array_equal(stage1_results["time"].to_numpy(), times):
        raise ValueError("Stage-I trace must match the testing feature timeline.")
    if not np.isfinite(training).all() or not np.isfinite(testing).all():
        raise ValueError("PCA features must be finite.")
    expected = set(stage1_results.loc[stage1_results["stage_1_alarm"].astype(bool), "time"])
    positions = {t: i for i, t in enumerate(times.tolist())}
    d_full = testing.shape[1]
    events, summaries = [], []

    def record(name: str, mode: str, d: int, h: int | None, result: pd.DataFrame) -> None:
        if len(result) != len(expected) or set(result["alarm_time"]) != expected:
            raise RuntimeError(f"{name} did not return exactly one row per Stage-I warning.")
        frame = result.copy()
        frame.insert(0, "candidate", name)
        frame.insert(1, "mode", mode)
        frame["confirmation_lag_trials"] = [
            positions[v] - positions[a] if pd.notna(v) and v in positions else np.nan
            for a, v in zip(frame["alarm_time"], frame["validation_time"])
        ]
        counts = frame["status"].value_counts()
        tested = int(frame["status"].isin(TESTED).sum())
        confirmed = int(counts.get("confirmed", 0))
        n = len(expected)
        # These two denominators separate inability to test from non-confirmation.
        summaries.append({
            "candidate": name, "mode": mode, "d": d, "H": h,
            "warnings": n, "tested": tested, "confirmed": confirmed,
            "tested_per_warning": tested / n if n else np.nan,
            "confirmed_per_tested": confirmed / tested if tested else np.nan,
            "confirmed_per_warning": confirmed / n if n else np.nan,
            "nonconfirmed_tests": tested - confirmed,
            "insufficient_df": int(counts.get("insufficient_degrees_of_freedom", 0)),
            "insufficient_reference": int(counts.get("insufficient_reference_window", 0)),
            "pending": int(counts.get("pending_current_window", 0)),
            "other_untested": n - tested - int(counts.get("insufficient_degrees_of_freedom", 0))
                - int(counts.get("insufficient_reference_window", 0))
                - int(counts.get("pending_current_window", 0)),
            "mean_tested_lag_trials": frame.loc[frame["status"].isin(TESTED),
                                                    "confirmation_lag_trials"].mean(),
        })
        events.append(frame)

    pairs = [(d_full, h) for h in (5, 10, 15, 20)]
    pairs += [(d, 10) for d in (3, 18) if d < d_full]
    for d, h in pairs:
        result = validate_paper_two_sample_alarms(
            testing[:, :d], times, stage1_results,
            PaperTwoSampleHotellingConfig(window_size=h, alpha=alpha,
                                          covariance_method=covariance_method,
                                          regularization=regularization,
                                          minimum_alarm_gap=0),
        )
        record(f"fixed_d{d}_h{h}", "equal_windows", d, h, result)

    policy = WindowSelectionPolicy(min_window=2, max_window=40, target_df2=10,
                                   covariance_method=covariance_method,
                                   regularization=regularization)
    adaptive = validate_adaptive_window_alarms(
        testing, times, stage1_results,
        AdaptiveHotellingConfig(window_policy=policy, alpha=alpha, minimum_alarm_gap=0),
    )
    record(f"adaptive_d{d_full}", "adaptive_windows", d_full, None, adaptive)

    if len(training) > d_full:
        reference = validate_algorithm1_alarms(
            training, testing, times, stage1_results,
            TrainingReferenceHotellingConfig(alpha=alpha,
                                              covariance_method=covariance_method,
                                              regularization=regularization),
        )
    else:
        reference = pd.DataFrame([
            {"alarm_time": t, "validation_time": None, "n_features": d_full,
             "degrees_of_freedom_2": len(training) - d_full,
             "status": "insufficient_degrees_of_freedom", "confirmed_shift": False}
            for t in times if t in expected
        ], columns=["alarm_time", "validation_time", "n_features",
                    "degrees_of_freedom_2", "status", "confirmed_shift"])
    record(f"training_reference_d{d_full}", "training_reference", d_full, None, reference)
    columns = list(dict.fromkeys(column for frame in events for column in frame.columns))
    event_rows = [row for frame in events for row in frame.to_dict("records")]
    return Stage2ComparisonResult(
        pd.DataFrame(summaries), pd.DataFrame.from_records(event_rows, columns=columns)
    )
