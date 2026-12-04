"""Chapter 3 -- Being wrong less. Dictionary, section 5."""

from smolbrain.training.callbacks import calm_down, clip_gradients
from smolbrain.training.history import History
from smolbrain.training.losses import (
    binary_cross_entropy,
    cross_entropy,
    mse,
    squared_error,
    surprise,
    yes_no_surprise,
)
from smolbrain.training.optimizers import SGD, Adam, Optimizer, PlainSteps, SmartSteps
from smolbrain.training.trainer import be_wrong_less, compute_loss, how_wrong, train

__all__ = [
    "SGD",
    "Adam",
    "History",
    "Optimizer",
    "PlainSteps",
    "SmartSteps",
    "be_wrong_less",
    "binary_cross_entropy",
    "calm_down",
    "clip_gradients",
    "compute_loss",
    "cross_entropy",
    "how_wrong",
    "mse",
    "squared_error",
    "surprise",
    "train",
    "yes_no_surprise",
]
