"""Layers that move data around without learning anything."""

from __future__ import annotations

from smolbrain.core import Numbers
from smolbrain.layers.base import Layer

__all__ = ["Flatten", "flatten"]


class Flatten(Layer):
    """Turns each example into a single line of numbers. Make one with ``sb.flatten()``."""

    def think(self, x: Numbers) -> Numbers:
        # Keep the first dimension (one row per example), squash all the others.
        return x.reshape(x.shape[0], -1)

    def __repr__(self) -> str:
        return "flatten()"


def flatten() -> Flatten:
    """A layer that turns each example into a single line: a 28 x 28 image becomes 784 numbers.

    Needed before ``sb.neurons()``, which expect one line of numbers per example.
    """
    return Flatten()
