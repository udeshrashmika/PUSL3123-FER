"""Registry for controlled facial expression classification experiments."""

from dataclasses import dataclass
from typing import Callable

from src.models.baseline_cnn import build_baseline_model
from src.models.deeper_cnn import build_deeper_model
from src.models.dropout_cnn import build_dropout_model

from src.data.augmentation import (
    build_training_augmentation,
    augmentation_config,
)

from src.training.class_weights import (
    build_class_weighted_loss,
    class_weight_config,
)


@dataclass(frozen=True)
class Experiment:

    name: str

    description: str

    model_builder: Callable

    train_transform_factory: Callable | None = None

    training_criterion_factory: Callable | None = None

    train_transform_config_factory: Callable | None = None

    training_criterion_config_factory: Callable | None = None

    reference_model: str | None = None


EXPERIMENTS = {

    "augmentation": Experiment(
        name="augmentation",
        description="Deeper CNN with training-only data augmentation",
        model_builder=build_deeper_model,
        train_transform_factory=build_training_augmentation,
        train_transform_config_factory=augmentation_config,
        reference_model="deeper",
    ),

    "class_weighted": Experiment(
        name="class_weighted",
        description="Deeper CNN with class-weighted training loss",
        model_builder=build_deeper_model,
        training_criterion_factory=build_class_weighted_loss,
        training_criterion_config_factory=class_weight_config,
        reference_model="deeper",
    ),

    "combined": Experiment(
        name="combined",
        description="Deeper CNN with augmentation and class-weighted loss",
        model_builder=build_deeper_model,
        train_transform_factory=build_training_augmentation,
        training_criterion_factory=build_class_weighted_loss,
        train_transform_config_factory=augmentation_config,
        training_criterion_config_factory=class_weight_config,
        reference_model="deeper",
    ),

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
