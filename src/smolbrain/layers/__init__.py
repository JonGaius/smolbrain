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
from smolbrain.layers.base import Layer
from smolbrain.layers.dense import Dense, Linear, Neurons, neurons
from smolbrain.layers.structural import Flatten, flatten

__all__ = [
    "Dense",
    "Flatten",
    "Layer",
    "Linear",
    "Neurons",
    "flatten",
    "gelu",
    "ignore_negatives",
    "into_percentages",
    "neurons",
    "relu",
    "sigmoid",
    "smooth_ignore_negatives",
    "softmax",
    "squash01",
    "squash_both_ways",
    "tanh",
]
