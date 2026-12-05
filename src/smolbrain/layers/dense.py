"""``neurons``: the classic layer, where every input reaches every neuron.

One neuron does three things:

1. it multiplies each input by a weight (how much it cares about that input);
2. it adds everything up, plus a bias (its own starting opinion);
3. it bends the result with an activation.

A layer of neurons does this for many neurons at once, and for many examples at
once. Steps 1 and 2 become a single matrix multiplication: ``x @ weights + biases``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from smolbrain.core import Numbers, random, zeros
from smolbrain.errors import WrongShapeError
from smolbrain.layers.activations import ignore_negatives
from smolbrain.layers.base import Layer

__all__ = ["Dense", "Linear", "Neurons", "neurons"]

#: A function applied to every number after the sum.
Activation = Callable[[Numbers], Numbers]


class Neurons(Layer):
    """A layer of neurons, each connected to every input. Make one with ``sb.neurons()``."""

    def __init__(
        self,
        count: int,
        *,
        inputs: int | None = None,
        then: Activation | None = ignore_negatives,
    ) -> None:
        if count < 1:
            raise WrongShapeError(
                f"a layer needs at least 1 neuron, got {count}.",
                try_this="sb.neurons(16), for example",
            )
        self.count = count
        self.then = then
        self.weights: Numbers | None = None
        self.biases: Numbers | None = None
        if inputs is not None:
            self._build(inputs)

    def _build(self, inputs: int) -> None:
        """Create the weights, once we know how many inputs there are.

        Weights start random. If they were all equal, every neuron would learn the
        same thing. They are scaled by sqrt(2 / inputs) so that, with many inputs,
        the sums don't grow huge (this is "He initialization").
        """
        scale = math.sqrt(2 / inputs)
        self.weights = Numbers(random(inputs, self.count).data * scale, blame_me=True)
        self.biases = zeros(self.count, blame_me=True)

    @property
    def inputs(self) -> int | None:
        """How many numbers come in: known once the weights exist."""
        return None if self.weights is None else self.weights.shape[0]

    def think(self, x: Numbers) -> Numbers:
        single = len(x.shape) == 1
        if single:  # one example on its own: treat it as a batch of one
            x = x.reshape(1, -1)
        if len(x.shape) not in (2, 3):
            raise WrongShapeError(
                f"neurons() expect one example per row, shape (examples, inputs), or one word "
                f"per row, shape (examples, words, inputs). got shape {x.shape}.",
                try_this="put sb.flatten() before this layer",
            )
        # With words, the same neurons look at each word on its own.
        if self.weights is None or self.biases is None:
            self._build(x.shape[-1])
        elif x.shape[-1] != self.inputs:
            raise WrongShapeError(
                f"these neurons were built for {self.inputs} inputs, but got {x.shape[-1]}.",
                try_this="check the layer before this one, or the shape of your data",
            )
        assert self.weights is not None
        assert self.biases is not None

        out = x @ self.weights + self.biases
        if self.then is not None:
            out = self.then(out)
        return out.reshape(-1) if single else out

    def __repr__(self) -> str:
        inputs = f", inputs={self.inputs}" if self.inputs is not None else ""
        then = getattr(self.then, "__name__", repr(self.then))
        return f"neurons({self.count}{inputs}, then={then})"


def neurons(
    count: int,
    *,
    inputs: int | None = None,
    then: Activation | None = ignore_negatives,
) -> Neurons:
    """A layer of ``count`` neurons, each connected to every input.

    - ``inputs``: how many numbers come in. Leave it out, and the layer finds out
      the first time it thinks.
    - ``then``: the activation after the sum (``ignore_negatives`` by default).
      ``then=None`` for no activation at all.
    """
    return Neurons(count, inputs=inputs, then=then)


#: Serious aliases of :class:`Neurons`.
Dense = Linear = Neurons
