"""``fuzzy_middle``: the middle of a brain that can invent (chapter 15).

A brain that copies its input through a narrow middle (an *autoencoder*) learns
to squeeze each example into a few numbers. But between the examples it saw,
the middle has holes: pick a few numbers at random, and what comes out is mush.

A fuzzy middle fills the holes. For each example, it doesn't give one point, but
a small cloud: an *average* and a *spread* for each of its numbers, and while
learning, a random point of that cloud goes on. The brain must copy well from
anywhere in the cloud, so nearby points must mean nearby things.

And it pays a cost for clouds that wander away from the usual place (0 on
average, 1 of spread): so the clouds of all the examples overlap, and fill the
space. Then a random point, picked the usual way, means something: the brain
can *dream*.

Its serious name is the middle of a *variational autoencoder* (VAE). The trick
of adding the noise after the average and the spread, so that blame flows back
through them, is the *reparameterization trick*. The cost is the KL divergence.
"""

from __future__ import annotations

from smolbrain.core import Numbers, random
from smolbrain.errors import WrongShapeError
from smolbrain.layers.base import Layer, also_wrong_by, is_learning
from smolbrain.layers.dense import Neurons

__all__ = ["FuzzyMiddle", "Reparameterize", "fuzzy_middle"]


class FuzzyMiddle(Layer):
    """``size`` fuzzy numbers: an average and a spread each. Make one with ``sb.fuzzy_middle()``."""

    def __init__(self, size: int) -> None:
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise WrongShapeError(
                f"fuzzy_middle() needs how many numbers the middle has, at least 1. got {size!r}.",
                try_this="sb.fuzzy_middle(8)",
            )
        self.size = size
        #: Where the cloud of each example is.
        self.average = Neurons(size, then=None)
        #: How wide it is: the log of its variance, so any number is fine.
        self.spread = Neurons(size, then=None)

    def think(self, x: Numbers) -> Numbers:
        if len(x.shape) != 2:
            raise WrongShapeError(
                f"fuzzy_middle() expects one row of numbers per example, got shape {x.shape}.",
                try_this="put sb.flatten() before it",
            )
        average = self.average(x)
        if not is_learning():
            return average  # answering: the middle of the cloud, no luck involved
        log_variance = self.spread(x)
        spread = (log_variance * 0.5).exp()
        point = average + spread * random(*average.shape)
        # How far each cloud is from the usual one: 0 if average 0 and spread 1.
        cost = (log_variance.exp() + average * average - 1.0 - log_variance) * 0.5
        also_wrong_by(cost.sum() * (1.0 / x.shape[0]))
        return point

    def dream(self, count: int) -> Numbers:
        """``count`` random points, picked the usual way: what to dream from."""
        return random(count, self.size)

    def __repr__(self) -> str:
        return f"fuzzy_middle({self.size})"


def fuzzy_middle(size: int) -> FuzzyMiddle:
    """The middle of a brain that can invent new examples: ``size`` fuzzy numbers.

    Put it at the narrow middle of a brain that copies itself (``sb.itself()``).
    While learning, each example becomes a small cloud of points instead of one;
    afterwards, ``bro.dream(10)`` picks 10 random points and turns them into
    examples nobody showed it.
    """
    return FuzzyMiddle(size)


#: Serious alias of :class:`FuzzyMiddle`: the reparameterization at the middle of a VAE.
Reparameterize = FuzzyMiddle
