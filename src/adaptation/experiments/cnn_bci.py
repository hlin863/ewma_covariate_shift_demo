"""Train one frozen CNN using the existing subject-specific BCI protocol."""
from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, cohen_kappa_score, f1_score

from .cnn_results import export_run_figures


def new_run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def git_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def run_cnn_experiment(*, dataset, subject, config, data_root, output_root):
    import torch
    from src.adaptation.cnn.classifier import CNNClassifier
    from src.adaptation.cnn.config import CNNConfig
    from src.bci.pipelines.trial_signals import prepare_trial_signals

    root = Path(data_root)
    prepared = prepare_trial_signals(
        dataset, subject, root / "bci_competition_iv_2a",
        root / "bci_competition_iv_2a_labels", root / "bci_competition_iv_2b",
        root / "bci_competition_iv_2b_labels", seed=config.seed,
    )
    training, validation, evaluation = prepared.training, prepared.validation, prepared.evaluation
    for split in (training, validation, evaluation):
        if split.channel_names != training.channel_names or not np.isclose(
                split.sampling_frequency, training.sampling_frequency):
            raise ValueError("Channel order or sampling frequency changed between splits")
        if split.signals.shape[1:] != training.signals.shape[1:]:
            raise ValueError("Trial shape changed between splits")
        if len(split.signals) != len(split.labels) or set(np.unique(split.labels)) != {0, 1}:
            raise ValueError("Expected aligned binary-labelled trials in every split")

    model_config = CNNConfig(n_channels=training.signals.shape[1],
                             n_samples=training.signals.shape[2])
    classifier = CNNClassifier(model_config, config)
    start = perf_counter()
    classifier.fit(training.signals, training.labels, validation.signals, validation.labels)
    train_seconds = perf_counter() - start
    start = perf_counter()
    predictions = classifier.predict(evaluation.signals)
    inference_seconds = perf_counter() - start
    matrix = confusion_matrix(evaluation.labels, predictions, labels=[0, 1])
    best = min(classifier.history, key=lambda row: row["validation_loss"])
    output = Path(output_root) / dataset / f"subject_{subject:02d}" / new_run_id()
    output.mkdir(parents=True, exist_ok=False)
    metrics = {
        "dataset": dataset, "subject": subject, "seed": config.seed,
        "accuracy": float(accuracy_score(evaluation.labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(evaluation.labels, predictions)),
        "macro_f1": float(f1_score(evaluation.labels, predictions, average="macro")),
        "cohen_kappa": float(cohen_kappa_score(evaluation.labels, predictions)),
        "confusion_matrix": matrix.tolist(),
        "training_trials": len(training.labels), "validation_trials": len(validation.labels),
        "evaluation_trials": len(evaluation.labels),
        "sampling_frequency": float(training.sampling_frequency),
        "channel_names": list(training.channel_names),
        "model_config": asdict(model_config), "training_config": asdict(config),
        "epochs_trained": len(classifier.history), "best_epoch": best["epoch"],
        "best_validation_loss": best["validation_loss"],
        "training_seconds": train_seconds, "inference_seconds": inference_seconds,
        "trainable_parameters": sum(p.numel() for p in classifier.model.parameters() if p.requires_grad),
        "device": str(classifier.device), "torch_version": str(torch.__version__),
        "commit": git_revision(), "evaluation_type": "frozen_cross_session_binary",
    }
    trials = pd.DataFrame({"trial_index": np.arange(len(predictions)),
                           "true_label": evaluation.labels, "prediction": predictions,
                           "correct": predictions == evaluation.labels})
    if hasattr(evaluation, "session_ids"):
        trials["session_id"] = evaluation.session_ids
    else:
        trials["session_id"] = evaluation.session_id
    if hasattr(evaluation, "original_cue_indices"):
        trials["original_cue_index"] = evaluation.original_cue_indices
        trials["cue_onset_seconds"] = evaluation.cue_onset_seconds
    trials.to_csv(output / "trials.csv", index=False)
    pd.DataFrame(classifier.history).to_csv(output / "training_history.csv", index=False)
    torch.save({k: v.detach().cpu() for k, v in classifier.model.state_dict().items()},
               output / "model.pt")
    np.savez(output / "normalization.npz", mean=classifier.normalizer.mean_,
             std=classifier.normalizer.std_)
    (output / "summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False),
                                          encoding="utf-8")
    export_run_figures(output)
    return output
