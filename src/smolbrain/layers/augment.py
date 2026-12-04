"""``mess_with_it``: a layer that changes the images a little, while the brain learns.

A "7" moved 2 pixels to the left, turned a bit, or a bit bigger, is still a "7".
If the brain only ever sees perfectly centered digits, it can learn that a "7"
is *exactly there*, and fail on the first one drawn off-center.

So, while learning, this layer messes with every image before the brain sees
it: it moves it, turns it, zooms in or out, at random, a little. Each round,
the brain sees new versions of the same examples: more examples, for free.

When the brain answers (``guess``, ``prove_it``), it does nothing: real images
are left alone.

Its serious name is *data augmentation*.
"""

from __future__ import annotations

import copy
import math
from typing import Any, TypeVar

from smolbrain.backend import Array, get_backend
from smolbrain.core import Numbers
from smolbrain.errors import BadDataError, WrongThingError
from smolbrain.layers.base import Layer, is_learning
from smolbrain.layers.conv import as_maps

__all__ = ["MessWithIt", "RandomAugment", "augment", "mess_with_it"]

#: Images, or a dataset of images (anything with ``inputs``).
Messable = TypeVar("Messable")


class MessWithIt(Layer):
    """Moves, turns, zooms and flips images at random, while learning only.

    Make one with ``sb.mess_with_it()``.
    """

    def __init__(
        self, *, shift: int = 2, rotate: float = 10, zoom: float = 0.1, flip: bool = False
    ) -> None:
        if not isinstance(shift, int) or isinstance(shift, bool) or shift < 0:
            raise BadDataError(
                f"shift is a number of pixels, a whole number from 0. got {shift!r}.",
                try_this="shift=2 moves images by up to 2 pixels each way",
            )
        if not 0 <= rotate <= 180:
            raise BadDataError(
                f"rotate is an angle in degrees, from 0 to 180. got {rotate!r}.",
                try_this="rotate=10 turns images by up to 10 degrees each way",
            )
        if not 0 <= zoom < 1:
            raise BadDataError(
                f"zoom is a share of the size, from 0 to 1. got {zoom!r}.",
                try_this="zoom=0.1 makes images up to 10% bigger or smaller",
            )
        if not (shift or rotate or zoom or flip):
            raise BadDataError(
                "mess_with_it() with nothing to mess with: shift, rotate and zoom are 0, "
                "and flip is off.",
                try_this="leave it out of the brain, or sb.mess_with_it(shift=2)",
            )
        self.shift = shift
        self.rotate = rotate
        self.zoom = zoom
        self.flip = flip

    def think(self, x: Numbers) -> Numbers:
        if not is_learning():
            return x  # when answering, the brain sees the real image
        return self._mess(x)

    def on(self, data: Messable) -> Messable:
        """Mess with these images now, once: to test a brain on messy images.

        Give it images, or a dataset: you get back a messed-up copy. The original
        is left alone.
        """
        if isinstance(data, Numbers):
            return self._mess(data)  # type: ignore[return-value]
        inputs: Any = getattr(data, "inputs", None)
        if not isinstance(inputs, Numbers):
            raise WrongThingError(
                f"mess_with_it().on() needs images or a dataset, got {type(data).__name__}.",
                try_this="sb.mess_with_it(shift=3).on(test_data)",
            )
        messed = copy.copy(data)
        messed.inputs = self._mess(inputs)  # type: ignore[attr-defined]
        return messed

    def _mess(self, x: Numbers) -> Numbers:
        if x.blame_me:
            raise WrongThingError(
                "mess_with_it() changes the images themselves: it goes first, before any "
                "layer that learns.",
                try_this="bro.thinks_with(sb.mess_with_it(), sb.pattern_finder(16), ...)",
            )
        as_maps(x, "mess_with_it")  # complain early about anything that isn't images
        backend = get_backend()
        examples, height, width = x.shape[:3]

        # For each image, its own luck: how far it moves, turns and zooms.
        luck = backend.to_python(backend.chance((examples, 5), "float64"))
        shift_rows, shift_cols, turns, zooms, flips = [], [], [], [], []
        for move_down, move_right, turn, zoom, flip in luck:
            shift_rows.append(round((2 * move_down - 1) * self.shift))
            shift_cols.append(round((2 * move_right - 1) * self.shift))
            turns.append(math.radians((2 * turn - 1) * self.rotate))
            zooms.append(1 + (2 * zoom - 1) * self.zoom)
            flips.append(self.flip and flip < 0.5)

        def per_image(values: list[float] | list[int] | list[bool]) -> Array:
            return backend.reshape(backend.array(values, "float64"), (examples, 1, 1))

        # For every pixel of the new image, where it comes from in the old one:
        # undo the move, then the turn, then the zoom, around the middle of the image.
        middle_row, middle_col = (height - 1) / 2, (width - 1) / 2
        row = backend.reshape(backend.arange(height, "float64"), (1, height, 1))
        col = backend.reshape(backend.arange(width, "float64"), (1, 1, width))
        down = row - middle_row - per_image(shift_rows)
        right = col - middle_col - per_image(shift_cols)
        cos = per_image([math.cos(t) for t in turns])
        sin = per_image([math.sin(t) for t in turns])
        size = per_image(zooms)
        from_row = (cos * down + sin * right) / size + middle_row
        from_col = (cos * right - sin * down) / size + middle_col
        from_col = backend.where(per_image(flips) > 0, (width - 1) - from_col, from_col)

        moved = backend.pick_pixels(x.data, from_row, from_col)
        return Numbers(moved, dtype=x.dtype)

    def __repr__(self) -> str:
        parts = [
            f"shift={self.shift}",
            f"rotate={self.rotate:g}",
            f"zoom={self.zoom:g}",
        ]
        if self.flip:
            parts.append("flip=True")
        return f"mess_with_it({', '.join(parts)})"


def mess_with_it(
    *, shift: int = 2, rotate: float = 10, zoom: float = 0.1, flip: bool = False
) -> MessWithIt:
    """A layer that changes each image a little, at random, while the brain learns.

    - ``shift``: move it by up to this many pixels, each way (2 by default).
    - ``rotate``: turn it by up to this many degrees, each way (10 by default).
    - ``zoom``: make it up to this share bigger or smaller (0.1, so 10%, by default).
    - ``flip``: also flip half of them left to right (off by default: a flipped
      "7" is not a "7" anymore, but a flipped cat is still a cat).

    Put it first in the brain. It does nothing when the brain answers.
    """
    return MessWithIt(shift=shift, rotate=rotate, zoom=zoom, flip=flip)


#: Serious aliases of :class:`MessWithIt`.
RandomAugment = MessWithIt
augment = mess_with_it
