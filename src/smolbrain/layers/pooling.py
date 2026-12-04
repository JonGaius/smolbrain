"""``shrink``: a layer that makes images smaller, and keeps what matters.

It cuts each map into squares of 2 x 2 pixels (for ``shrink(2)``), and keeps only
the biggest number of each square. A 26 x 26 map becomes 13 x 13: four times
fewer numbers.

Why the biggest? After a pattern finder, a big number means "the pattern is
here". Keeping the biggest says: "the pattern is somewhere in this square". The
exact pixel stops mattering, which makes the brain less fussy about where things
are. And the next layers have less to look at.

Its serious name is *max pooling* (``MaxPool2d``). It learns nothing.
"""

from __future__ import annotations

from smolbrain.core import Numbers
from smolbrain.errors import WrongShapeError
from smolbrain.layers.base import Layer
from smolbrain.layers.conv import _check_whole, as_maps

__all__ = ["MaxPool2d", "MaxPooling2D", "Shrink", "shrink"]


class Shrink(Layer):
    """Keeps the biggest number of each ``size`` x ``size`` square.

    Make one with ``sb.shrink()``.
    """

    def __init__(self, size: int = 2) -> None:
        _check_whole("shrink", size=size)
        self.size = size

    def think(self, x: Numbers) -> Numbers:
        gray = len(x.shape) == 3
        maps = as_maps(x, "shrink")
        _, height, width, _ = maps.shape
        if min(height, width) < self.size:
            raise WrongShapeError(
                f"shrink({self.size}) cuts images into squares of {self.size} x {self.size}, "
                f"but these are only {height} x {width}.",
                try_this="a smaller size, or fewer shrinks before this one",
            )
        # Squares side by side, then the biggest number of each one.
        squares = maps.windows(self.size, step=self.size)
        out = squares.max(axis=(3, 4))
        return out.reshape(*out.shape[:3]) if gray else out

    def __repr__(self) -> str:
        return f"shrink({self.size})"


def shrink(size: int = 2) -> Shrink:
    """A layer that keeps the biggest number of each ``size`` x ``size`` square.

    ``shrink(2)`` makes images 2 times smaller each way: 26 x 26 becomes 13 x 13.
    If a size doesn't divide evenly, the last row or column is left out: 13 x 13
    becomes 6 x 6.
    """
    return Shrink(size)


#: Serious aliases of :class:`Shrink`.
MaxPool2d = MaxPooling2D = Shrink
