import numpy as np


def calculate_recency_weights(
    trial_indices,
    current_time,
    half_life,
    *,
    normalize=False,
):
    times = np.asarray(trial_indices, dtype=float)
    ages = current_time - times

    if np.any(ages < 0):
        raise ValueError("Future trial indices detected")

    if half_life is None:
        return np.ones(len(times))

    if half_life <= 0:
        raise ValueError("Half-life must be positive")

    weights = np.exp2(-ages / half_life)

    if normalize:
        weights = weights / weights.mean()

    return weights