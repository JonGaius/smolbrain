"""The building blocks of a brain (chapters 2 and 8). Dictionary, section 3."""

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
from smolbrain.layers.augment import MessWithIt, RandomAugment, augment, mess_with_it
from smolbrain.layers.base import Layer, is_learning, learning_mode
from smolbrain.layers.conv import Conv2D, Conv2d, PatternFinder, pattern_finder
from smolbrain.layers.dense import Dense, Linear, Neurons, neurons
from smolbrain.layers.pooling import MaxPool2d, MaxPooling2D, Shrink, shrink
from smolbrain.layers.scaling import MakeItFair, Normalization, make_it_fair
from smolbrain.layers.structural import (
    Dropout,
    Flatten,
    ForgetOnPurpose,
    flatten,
    forget_on_purpose,
)

__all__ = [
    "Conv2D",
    "Conv2d",
    "Dense",
    "Dropout",
    "Flatten",
    "ForgetOnPurpose",
    "Layer",
    "Linear",
    "MakeItFair",
    "MaxPool2d",
    "MaxPooling2D",
    "MessWithIt",
    "Neurons",
    "Normalization",
    "PatternFinder",
    "RandomAugment",
    "Shrink",
    "augment",
    "flatten",
    "forget_on_purpose",
    "gelu",
    "ignore_negatives",
    "into_percentages",
    "is_learning",
    "learning_mode",
    "make_it_fair",
    "mess_with_it",
    "neurons",
    "pattern_finder",
    "relu",
    "shrink",
    "sigmoid",
    "smooth_ignore_negatives",
    "softmax",
    "squash01",
    "squash_both_ways",
    "tanh",
]
