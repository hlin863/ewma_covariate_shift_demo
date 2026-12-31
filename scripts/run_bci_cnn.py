import argparse
import json

from datetime import datetime, timezone
from pathlib import Path
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
)

from src.bci.pipelines.trial_signals import (
    prepare_trial_signals,
)

from src.adaptation.cnn.config import (
    CNNConfig,
    TrainingConfig,
)

from src.adaptation.cnn.classifier import (
    CNNClassifier,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["2a", "2b"],
        required=True,
    )

    parser.add_argument(
        "--subject",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw"),
    )

    args = parser.parse_args()

    root = args.data_root

    prepared = prepare_trial_signals(
        args.dataset,
        args.subject,
        root / "bci_competition_iv_2a",
        root / "bci_competition_iv_2a_labels",
        root / "bci_competition_iv_2b",
        root / "bci_competition_iv_2b_labels",
        seed=args.seed,
    )

    training = prepared.training
    validation = prepared.validation
    evaluation = prepared.evaluation

    model_config = CNNConfig(
        n_channels=training.signals.shape[1],
        n_samples=training.signals.shape[2],
    )

    training_config = TrainingConfig(
        seed=args.seed,
    )

    classifier = CNNClassifier(
        model_config,
        training_config,
    )

    classifier.fit(
        training.signals,
        training.labels,
        validation.signals,
        validation.labels,
    )

    predictions = classifier.predict(
        evaluation.signals
    )

    accuracy = accuracy_score(
        evaluation.labels,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        evaluation.labels,
        predictions,
    )

    matrix = confusion_matrix(
        evaluation.labels,
        predictions,
        labels=[0, 1],
    )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        Path("outputs/experiments/cnn_bci")
        / args.dataset
        / f"subject_{args.subject:02d}"
        / stamp
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    metrics = {
        "dataset": args.dataset,
        "subject": args.subject,
        "seed": args.seed,
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "confusion_matrix": matrix.tolist(),
        "training_trials": len(training.labels),
        "validation_trials": len(validation.labels),
        "evaluation_trials": len(evaluation.labels),
        "sampling_frequency": training.sampling_frequency,
        "channel_names": list(training.channel_names),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
    }

    with open(output / "summary.json", "w") as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame(
        classifier.history
    ).to_csv(
        output / "training_history.csv",
        index=False,
    )

    pd.DataFrame({
        "trial_index": np.arange(len(predictions)),
        "true_label": evaluation.labels,
        "prediction": predictions,
        "correct": predictions == evaluation.labels,
    }).to_csv(
        output / "trials.csv",
        index=False,
    )

    torch.save(
        classifier.model.state_dict(),
        output / "model.pt",
    )

    np.savez(
        output / "normalization.npz",
        mean=classifier.normalizer.mean_,
        std=classifier.normalizer.std_,
    )

    print(f"Accuracy: {accuracy:.2%}")
    print(f"Balanced accuracy: {balanced_accuracy:.2%}")
    print(f"Confusion matrix:\n{matrix}")
    print(f"Outputs saved to: {output}")


if __name__ == "__main__":
    main()