"""Registry for controlled facial expression classification experiments."""

from dataclasses import dataclass
from typing import Callable

from src.models.baseline_cnn import build_baseline_model


@dataclass(frozen=True)
class Experiment:

    name: str

    description: str

    model_builder: Callable

    train_transform_factory: Callable | None = None

    training_criterion_factory: Callable | None = None


EXPERIMENTS = {

    "baseline": Experiment(
        name="baseline",
        description="Two-block baseline CNN",
        model_builder=build_baseline_model,
    ),
}


def get_experiment(name):

    if name not in EXPERIMENTS:

        raise ValueError(
            f"Unsupported experiment: {name}"
        )

    return EXPERIMENTS[name]
