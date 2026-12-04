"""The building blocks of a brain (chapters 2, 8 and 10). Dictionary, section 3."""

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
from smolbrain.layers.attention import (
    MultiHeadAttention,
    PayAttention,
    PositionalEmbedding,
    PositionTag,
    pay_attention,
    position_tag,
)
from smolbrain.layers.augment import MessWithIt, RandomAugment, augment, mess_with_it
from smolbrain.layers.base import Layer, is_learning, learning_mode
from smolbrain.layers.conv import Conv2D, Conv2d, PatternFinder, pattern_finder
from smolbrain.layers.dense import Dense, Linear, Neurons, neurons
from smolbrain.layers.embedding import (
    Embedding,
    GlobalAveragePooling1D,
    Mash,
    WordToNumbers,
    mash,
    word_to_numbers,
)
from smolbrain.layers.normalization import KeepItSteady, LayerNorm, keep_it_steady
from smolbrain.layers.pooling import MaxPool2d, MaxPooling2D, Shrink, shrink
from smolbrain.layers.recurrent import GRU, RNN, RemembersOrder, remembers_order
from smolbrain.layers.scaling import MakeItFair, Normalization, make_it_fair
from smolbrain.layers.structural import (
    Dropout,
    Flatten,
    ForgetOnPurpose,
    Residual,
    Shortcut,
    flatten,
    forget_on_purpose,
    shortcut,
)
from smolbrain.layers.transformer import ThinkingBlock, TransformerBlock, thinking_block

__all__ = [
    "GRU",
    "RNN",
    "Conv2D",
    "Conv2d",
    "Dense",
    "Dropout",
    "Embedding",
    "Flatten",
    "ForgetOnPurpose",
    "GlobalAveragePooling1D",
    "KeepItSteady",
    "Layer",
    "LayerNorm",
    "Linear",
    "MakeItFair",
    "Mash",
    "MaxPool2d",
    "MaxPooling2D",
    "MessWithIt",
    "MultiHeadAttention",
    "Neurons",
    "Normalization",
    "PatternFinder",
    "PayAttention",
    "PositionTag",
    "PositionalEmbedding",
    "RandomAugment",
    "RemembersOrder",
    "Residual",
    "Shortcut",
    "Shrink",
    "ThinkingBlock",
    "TransformerBlock",
    "WordToNumbers",
    "augment",
    "flatten",
    "forget_on_purpose",
    "gelu",
    "ignore_negatives",
    "into_percentages",
    "is_learning",
    "keep_it_steady",
    "learning_mode",
    "make_it_fair",
    "mash",
    "mess_with_it",
    "neurons",
    "pattern_finder",
    "pay_attention",
    "position_tag",
    "relu",
    "remembers_order",
    "shortcut",
    "shrink",
    "sigmoid",
    "smooth_ignore_negatives",
    "softmax",
    "squash01",
    "squash_both_ways",
    "tanh",
    "thinking_block",
    "word_to_numbers",
]
