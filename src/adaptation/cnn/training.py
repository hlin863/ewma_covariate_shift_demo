from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import TrainingConfig


def train_model(
    model,
    x_train,
    y_train,
    x_validation,
    y_validation,
    config: TrainingConfig,
    device,
):
    model.to(device)

    dataset = TensorDataset(
        torch.as_tensor(x_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.long),
    )

    generator = torch.Generator()
    generator.manual_seed(config.seed)

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )

    validation_x = torch.as_tensor(
        x_validation,
        dtype=torch.float32,
        device=device,
    )

    validation_y = torch.as_tensor(
        y_validation,
        dtype=torch.long,
        device=device,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history = []
    best_loss = float("inf")
    best_state = None
    waiting = 0

    for epoch in range(config.max_epochs):

        model.train()

        total_loss = 0.0
        correct = 0
        count = 0

        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits = model(features)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            count += len(labels)

        model.eval()

        with torch.no_grad():
            logits = model(validation_x)

            validation_loss = criterion(
                logits,
                validation_y,
            ).item()

            validation_accuracy = (
                logits.argmax(dim=1) == validation_y
            ).float().mean().item()

        history.append({
            "epoch": epoch + 1,
            "training_loss": total_loss / count,
            "training_accuracy": correct / count,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })

        if validation_loss < best_loss:
            best_loss = validation_loss

            best_state = deepcopy(
                model.state_dict()
            )

            waiting = 0

        else:
            waiting += 1

        if waiting >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("No valid CNN checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    return history