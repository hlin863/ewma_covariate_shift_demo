import torch
from torch import nn

from .config import CNNConfig


class TemporalSpatialCNN(nn.Module):

    def __init__(self, config: CNNConfig):
        super().__init__()

        self.config = config

        f = config.temporal_filters
        temporal_maps = 2 * f

        spatial_maps = (
            temporal_maps * config.depth_multiplier
        )

        # Block 1: Multi-scale temporal convolutions

        self.temporal_short = nn.Conv2d(
            in_channels=1,
            out_channels=f,
            kernel_size=(1, config.short_kernel),
            padding=(0, config.short_kernel // 2),
            bias=False,
        )

        self.temporal_long = nn.Conv2d(
            in_channels=1,
            out_channels=f,
            kernel_size=(1, config.long_kernel),
            padding=(0, config.long_kernel // 2),
            bias=False,
        )

        self.temporal_norm = nn.BatchNorm2d(
            temporal_maps
        )

        # Block 2: Depthwise spatial convolution

        self.spatial = nn.Sequential(
            nn.Conv2d(
                temporal_maps,
                spatial_maps,
                kernel_size=(config.n_channels, 1),
                groups=temporal_maps,
                bias=False,
            ),
            nn.BatchNorm2d(spatial_maps),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(config.dropout),
        )

        # Block 3: Separable temporal convolution

        self.separable = nn.Sequential(
            nn.Conv2d(
                spatial_maps,
                spatial_maps,
                kernel_size=(
                    1,
                    config.separable_kernel,
                ),
                padding=(
                    0,
                    config.separable_kernel // 2,
                ),
                groups=spatial_maps,
                bias=False,
            ),
            nn.Conv2d(
                spatial_maps,
                spatial_maps,
                kernel_size=(1, 1),
                bias=False,
            ),
            nn.BatchNorm2d(spatial_maps),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(config.dropout),
        )

        # Block 4: Latent feature representation

        self.pool = nn.AdaptiveAvgPool2d(
            (1, config.pooled_bins)
        )

        # Block 5: Classification head

        self.classifier = nn.Linear(
            spatial_maps * config.pooled_bins,
            config.n_classes,
        )

    def encode(self, x):
        if x.ndim != 4:
            raise ValueError(
                "Expected (batch, 1, channels, samples)."
            )

        expected = (
            1,
            self.config.n_channels,
            self.config.n_samples,
        )

        if tuple(x.shape[1:]) != expected:
            raise ValueError(
                f"Expected input ending in {expected}."
            )

        short = self.temporal_short(x)
        long = self.temporal_long(x)

        x = torch.cat(
            (short, long),
            dim=1,
        )

        x = self.temporal_norm(x)
        x = self.spatial(x)
        x = self.separable(x)
        x = self.pool(x)

        return torch.flatten(x, start_dim=1)

    def forward(self, x):
        features = self.encode(x)

        return self.classifier(features)