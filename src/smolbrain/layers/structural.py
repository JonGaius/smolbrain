"""Layers that move data around without learning anything."""

from __future__ import annotations

from smolbrain.backend import get_backend
from smolbrain.core import Numbers
from smolbrain.errors import BadDataError
from smolbrain.layers.base import Layer, is_learning

__all__ = ["Dropout", "Flatten", "ForgetOnPurpose", "flatten", "forget_on_purpose"]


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


class ForgetOnPurpose(Layer):
    """Hides a share of the numbers going through, at random, while learning.

    Make one with ``sb.forget_on_purpose(0.2)``. Its serious name is *dropout*.
    """

    def __init__(self, share: float) -> None:
        if not 0 <= share < 1:
            raise BadDataError(
                f"forget_on_purpose() takes the share to forget, from 0 to 1. got {share}.",
                try_this="0.2 forgets 20% of the numbers, a common choice",
            )
        self.share = share

    def think(self, x: Numbers) -> Numbers:
        if not is_learning() or self.share == 0:
            return x  # when answering, the brain uses everything it has
        # Keep each number with a chance of (1 - share), set the others to 0.
        # The kept ones grow a little, so the total stays about the same.
        backend = get_backend()
        kept = backend.chance(x.shape, x.dtype) >= self.share
        mask = backend.array(kept, x.dtype) / (1 - self.share)
        return x * Numbers(mask, dtype=x.dtype)

    def __repr__(self) -> str:
        return f"forget_on_purpose({self.share:g})"


def forget_on_purpose(share: float) -> ForgetOnPurpose:
    """A layer that forgets ``share`` of its numbers at random, but only while learning.

    Why forget on purpose? A brain that can count on every neuron can learn its
    examples by heart. If any neuron might be missing, it has to learn things
    that are true for many neurons at once: real patterns. ``0.2`` forgets 20%.
    """
    return ForgetOnPurpose(share)


#: Serious alias of :class:`ForgetOnPurpose`.
Dropout = ForgetOnPurpose
