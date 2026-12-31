import numpy as np


class EEGChannelNormalizer:
    def __init__(self, epsilon=1e-12):
        self.epsilon = epsilon
        self.mean_ = None
        self.std_ = None

    def fit(self, signals):
        x = np.asarray(signals, dtype=np.float64)

        if x.ndim != 3:
            raise ValueError(
                "Expected (trials, channels, samples)."
            )

        if not np.isfinite(x).all():
            raise ValueError("Non-finite EEG values detected.")

        self.mean_ = x.mean(
            axis=(0, 2),
            keepdims=True,
        )

        self.std_ = np.maximum(
            x.std(axis=(0, 2), keepdims=True),
            self.epsilon,
        )

        return self

    def transform(self, signals):
        if self.mean_ is None:
            raise RuntimeError("Call fit() before transform().")

        x = np.asarray(signals, dtype=np.float64)

        if x.ndim != 3:
            raise ValueError("Expected a 3-D EEG tensor.")

        if x.shape[1] != self.mean_.shape[1]:
            raise ValueError("EEG channel count has changed.")

        if not np.isfinite(x).all():
            raise ValueError("Non-finite EEG values detected.")

        normalized = (x - self.mean_) / self.std_

        return np.ascontiguousarray(
            normalized[:, None, :, :],
            dtype=np.float32,
        )