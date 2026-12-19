"""Reusable training and validation loops for FER2013 models."""

import torch
import torch.nn as nn

from src.training.metrics import calculate_metrics


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
):
    """Train when an optimizer is supplied; otherwise evaluate."""

    training = optimizer is not None

    if not isinstance(criterion, nn.CrossEntropyLoss):
        raise TypeError("Expected cross-entropy loss.")

    if criterion.reduction != "mean":
        raise ValueError("Expected mean-reduced loss.")

    if not training and criterion.weight is not None:
        raise ValueError(
            "Validation must use unweighted cross-entropy."
        )

    model.train(training)

    criterion = criterion.to(device)

    total_loss = 0.0

    total_loss_weight = 0.0

    sample_count = 0

    all_targets = []

    all_predictions = []

    context = (
        torch.enable_grad()
        if training
        else torch.inference_mode()
    )

    with context:

        for images, labels in loader:

            images = images.to(
                device,
                non_blocking=True,
            )

            labels = labels.to(
                device,
                non_blocking=True,
            )

            if training:

                optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            if logits.shape != (labels.shape[0], 7):

                raise RuntimeError(
                    f"Unexpected logits shape: {logits.shape}"
                )

            loss = criterion(logits, labels)

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite loss detected."
                )

            if training:

                loss.backward()

                optimizer.step()

            predictions = logits.detach().argmax(dim=1)

            batch_size = labels.size(0)

            if criterion.weight is None:

                batch_weight = float(batch_size)

            else:

                batch_weight = (
                    criterion.weight[labels].sum().item()
                )

            total_loss += loss.item() * batch_weight

            total_loss_weight += batch_weight

            sample_count += batch_size

            all_targets.extend(
                labels.detach().cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

    if sample_count == 0 or total_loss_weight <= 0:

        raise RuntimeError(
            "No valid samples processed."
        )

    metrics = calculate_metrics(
        all_targets,
        all_predictions,
    )

    return {
        "loss": total_loss / total_loss_weight,
        **metrics,
        "num_samples": sample_count,
    }


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):

    return run_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
    )


def evaluate_one_epoch(
    model,
    loader,
    criterion,
    device,
):

    return run_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
    )
