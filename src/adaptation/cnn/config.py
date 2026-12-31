from dataclasses import dataclass


@dataclass(frozen=True)
class CNNConfig:
    n_channels: int
    n_samples: int = 750
    n_classes: int = 2

    temporal_filters: int = 8
    short_kernel: int = 33
    long_kernel: int = 65

    depth_multiplier: int = 2
    separable_kernel: int = 15

    dropout: float = 0.25
    pooled_bins: int = 4


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 16

    max_epochs: int = 150
    patience: int = 15

    seed: int = 42