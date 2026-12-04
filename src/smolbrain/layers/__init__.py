"""Chapter 2 -- The building blocks of a brain. Dictionary, section 3."""

from smolbrain.layers.activations import (
    gelu,
    ignore_negatives,
    into_percentages,
    relu,
    sigmoid,
    smooth_ignore_negatives,
    softmax,
    squash01,
    squash_both_ways,
    tanh,
)
from smolbrain.layers.base import Layer, is_learning, learning_mode
from smolbrain.layers.dense import Dense, Linear, Neurons, neurons
from smolbrain.layers.structural import (
    Dropout,
    Flatten,
    ForgetOnPurpose,
    flatten,
    forget_on_purpose,
)

__all__ = [
    "Dense",
    "Dropout",
    "Flatten",
    "ForgetOnPurpose",
    "Layer",
    "Linear",
    "Neurons",
    "flatten",
    "forget_on_purpose",
    "gelu",
    "ignore_negatives",
    "into_percentages",
    "is_learning",
    "learning_mode",
    "neurons",
    "relu",
    "sigmoid",
    "smooth_ignore_negatives",
    "softmax",
    "squash01",
    "squash_both_ways",
    "tanh",
]
