"""Trial-age exponential forgetting for sample-weighted SVM training."""
import numpy as np


def calculate_recency_weights(
    trial_indices,
    current_time,
    half_life,
    *,
    normalize=False,
):
    """Return 2**(-age / half_life); None recovers equal weights."""
    times = np.asarray(trial_indices, dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all():
        raise ValueError("Trial indices must be a nonempty finite vector")
    if not np.isfinite(current_time):
        raise ValueError("Current time must be finite")
    ages = current_time - times
    if np.any(ages < 0):
        raise ValueError("Future trial indices detected")
    if half_life is None:
        return np.ones(len(times))
    if not np.isfinite(half_life) or half_life <= 0:
        raise ValueError("Half-life must be finite and positive")
    # Subtract the youngest age only for mean normalization: this
    # cancels a common factor without changing relative weights.
    if normalize:
        ages = ages - ages.min()
    weights = np.exp2(-ages / half_life)
    if normalize:
        weights = weights / weights.mean()
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Recency weights underflow; increase half-life")
    return weights
