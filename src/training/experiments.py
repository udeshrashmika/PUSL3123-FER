"""Registry for controlled facial expression classification experiments."""

from dataclasses import dataclass
from typing import Callable

from src.models.baseline_cnn import build_baseline_model
from src.models.deeper_cnn import build_deeper_model
from src.models.dropout_cnn import build_dropout_model


@dataclass(frozen=True)
class Experiment:

    name: str

    description: str

    model_builder: Callable

    train_transform_factory: Callable | None = None

    training_criterion_factory: Callable | None = None


EXPERIMENTS = {

    "dropout": Experiment(
        name="dropout",
        description="Baseline CNN with 50 percent classifier dropout",
        model_builder=build_dropout_model,
    ),

    "deeper": Experiment(
        name="deeper",
        description="Six-layer CNN architecture",
        model_builder=build_deeper_model,
    ),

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
