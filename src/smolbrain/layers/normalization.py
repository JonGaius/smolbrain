"""``keep_it_steady``: keeps the numbers of each word in a reasonable range.

Deep brains stack many layers. If each layer makes its numbers a bit bigger, or a
bit smaller, after 10 layers they are huge, or tiny, and learning goes wrong.

This layer takes the numbers of each word (or each example), and makes them
average 0 with a spread of 1: subtract their average, divide by their spread. Then
it multiplies by a learned *scale* and adds a learned *shift*, so the brain can
still choose another range if that helps.

Its serious name is *layer normalization* (``LayerNorm``, Ba et al., 2016).

``keep_it_steady(center=False)`` does less: no average taken away, no shift.
It only divides the numbers by their size (the square root of the average of
their squares), then multiplies by the scale. Cheaper, and it works as well:
recent language models (Llama, SmolLM) use it. Its serious name is ``RMSNorm``.

Dictionary, section 3.
"""

from __future__ import annotations

from smolbrain.core import Numbers, ones, zeros
from smolbrain.errors import WrongShapeError
from smolbrain.layers.base import Layer

__all__ = ["KeepItSteady", "LayerNorm", "RMSNorm", "keep_it_steady"]

#: Added to the spread, so that numbers that are all equal don't divide by 0.
TINY = 1e-5


class KeepItSteady(Layer):
    """Average 0, spread 1, for the numbers of each word. Make one with ``sb.keep_it_steady()``."""

    def __init__(self, *, center: bool = True) -> None:
        #: False: no average taken away, and no shift (RMSNorm).
        self.center = center
        self.scale: Numbers | None = None
        self.shift: Numbers | None = None

    def think(self, x: Numbers) -> Numbers:
        size = x.shape[-1]
        if self.scale is None:
            self.scale = ones(size, blame_me=True)
            if self.center:
                self.shift = zeros(size, blame_me=True)
        elif size != self.scale.shape[0]:
            raise WrongShapeError(
                f"this keep_it_steady was built for {self.scale.shape[0]} numbers, but got {size}.",
                try_this="check the layer before this one",
            )
        if not self.center:
            size_of = ((x**2).mean(axis=-1, keepdims=True) + TINY) ** 0.5
            return x / size_of * self.scale
        assert self.shift is not None
        centered = x - x.mean(axis=-1, keepdims=True)
        spread = ((centered**2).mean(axis=-1, keepdims=True) + TINY) ** 0.5
        return centered / spread * self.scale + self.shift

    def __repr__(self) -> str:
        return "keep_it_steady()" if self.center else "keep_it_steady(center=False)"


def keep_it_steady(*, center: bool = True) -> KeepItSteady:
    """A layer that gives the numbers of each word an average of 0 and a spread of 1.

    ``center=False``: only divide them by their size, keep their average (RMSNorm).
    """
    return KeepItSteady(center=center)


#: Serious alias of :class:`KeepItSteady` (as in PyTorch).
LayerNorm = KeepItSteady


def RMSNorm() -> KeepItSteady:  # noqa: N802 -- the usual name, like a class
    """Serious alias of ``keep_it_steady(center=False)``."""
    return KeepItSteady(center=False)
