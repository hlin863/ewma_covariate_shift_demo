import numpy as np
import torch

from src.bci.pipelines.cnn_preprocessing import (
    EEGChannelNormalizer,
)

from .config import CNNConfig, TrainingConfig
from .model import TemporalSpatialCNN
from .training import train_model


class CNNClassifier:

    def __init__(
        self,
        model_config: CNNConfig,
        training_config: TrainingConfig,
    ):
        self.model_config = model_config
        self.training_config = training_config

        self.normalizer = EEGChannelNormalizer()

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.model = None
        self.history = None

    def fit(
        self,
        x_train,
        y_train,
        x_validation,
        y_validation,
    ):
        y_train = np.asarray(y_train, dtype=np.int64)
        y_validation = np.asarray(
            y_validation, dtype=np.int64
        )

        if set(np.unique(y_train)) != {0, 1}:
            raise ValueError("Training requires both classes.")

        torch.manual_seed(
            self.training_config.seed
        )

        self.normalizer.fit(x_train)

        train_x = self.normalizer.transform(
            x_train
        )

        validation_x = self.normalizer.transform(
            x_validation
        )

        self.model = TemporalSpatialCNN(
            self.model_config
        )

        self.history = train_model(
            self.model,
            train_x,
            y_train,
            validation_x,
            y_validation,
            self.training_config,
            self.device,
        )

        return self

    def predict(self, signals):
        if self.model is None:
            raise RuntimeError("Fit the CNN first.")

        x = self.normalizer.transform(signals)

        predictions = []

        self.model.eval()

        with torch.inference_mode():
            for start in range(0, len(x), 64):
                batch = torch.as_tensor(
                    x[start:start + 64],
                    device=self.device,
                )

                logits = self.model(batch)

                predictions.append(
                    logits.argmax(dim=1).cpu().numpy()
                )

        return np.concatenate(predictions)