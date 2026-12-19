"""Shared configuration for controlled FER2013 experiments."""

from dataclasses import dataclass, asdict

import random

import numpy as np
import torch


@dataclass(frozen=True)
class TrainingConfig:

    seed: int = 42

    epochs: int = 40

    batch_size: int = 64

    learning_rate: float = 0.001

    weight_decay: float = 0.0001

    minimum_learning_rate: float = 0.00001

    num_workers: int = 0

    selection_metric: str = "macro_f1"

    def __post_init__(self):

        if self.seed < 0:
            raise ValueError("Seed cannot be negative.")

        if self.epochs <= 0:
            raise ValueError("Epochs must be positive.")

        if self.batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if self.weight_decay < 0:
            raise ValueError("Weight decay cannot be negative.")

        if not (
            0 <= self.minimum_learning_rate <= self.learning_rate
        ):
            raise ValueError("Invalid minimum learning rate.")

        if self.num_workers < 0:
            raise ValueError("Invalid worker count.")

        if self.selection_metric != "macro_f1":
            raise ValueError("Unsupported selection metric.")

    def to_dict(self):

        return asdict(self)


def set_random_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True


def build_optimizer(model, config):

    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def build_scheduler(optimizer, config):

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=config.minimum_learning_rate,
    )
