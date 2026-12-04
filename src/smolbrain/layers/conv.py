"""``pattern_finder``: a layer that looks for small patterns everywhere in an image.

``sb.neurons()`` connect every pixel to every neuron. For a 28 x 28 image, that's
784 weights per neuron, and a neuron that learned to see a "7" in the middle of
the image doesn't recognize it a few pixels to the left.

A pattern finder does something else. It holds a few small *patterns*, squares of
3 x 3 numbers for example. It slides each pattern over the image, and at every
place, it measures how much that square of the image looks like the pattern:
multiply the pixels by the pattern's numbers, add everything up, add a bias.

The result is a new image for each pattern, a *map* of where the pattern was
found. The same 9 numbers are used at every place: few numbers to learn, and a
pattern found here is also found there.

Its serious name is a *convolution* (``Conv2d``), and the patterns are called
*filters* or *kernels*.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from smolbrain.core import Numbers, random, zeros
from smolbrain.errors import WrongShapeError
from smolbrain.layers.activations import ignore_negatives
from smolbrain.layers.base import Layer

__all__ = ["Conv2D", "Conv2d", "PatternFinder", "as_maps", "pattern_finder"]

#: A function applied to every number after the sum.
Activation = Callable[[Numbers], Numbers]


class PatternFinder(Layer):
    """Looks for ``count`` small patterns everywhere in an image.

    Make one with ``sb.pattern_finder()``.
    """

    def __init__(
        self,
        count: int,
        *,
        size: int = 3,
        step: int = 1,
        keep_size: bool = False,
        inputs: int | None = None,
        then: Activation | None = ignore_negatives,
    ) -> None:
        _check_whole("pattern_finder", count=count, size=size, step=step)
        if keep_size and size % 2 == 0:
            raise WrongShapeError(
                "keep_size=True needs a pattern with a middle pixel: an odd size. "
                f"got size={size}.",
                try_this="size=3 or size=5",
            )
        self.count = count
        self.size = size
        self.step = step
        self.keep_size = keep_size
        self.then = then
        #: The patterns: shape (size, size, maps coming in, count).
        self.weights: Numbers | None = None
        #: One bias per pattern.
        self.biases: Numbers | None = None
        if inputs is not None:
            self._build(inputs)

    def _build(self, inputs: int) -> None:
        """Create the patterns, once we know how many maps come in (1 for gray images).

        Like neurons, they start random, scaled by sqrt(2 / numbers in one square).
        """
        scale = math.sqrt(2 / (self.size * self.size * inputs))
        shape = (self.size, self.size, inputs, self.count)
        self.weights = Numbers(random(*shape).data * scale, blame_me=True)
        self.biases = zeros(self.count, blame_me=True)

    @property
    def inputs(self) -> int | None:
        """How many maps come in (1 for gray images, 3 for colors): known once built."""
        return None if self.weights is None else self.weights.shape[2]

    def think(self, x: Numbers) -> Numbers:
        x = as_maps(x, "pattern_finder")
        examples, _, _, maps = x.shape
        if self.weights is None or self.biases is None:
            self._build(maps)
        elif maps != self.inputs:
            raise WrongShapeError(
                f"this pattern finder was built for images with {self.inputs} map(s) "
                f"(colors), but got {maps}.",
                try_this="check the layer before this one, or the colors of your images",
            )
        assert self.weights is not None
        assert self.biases is not None

        pad = self.size // 2 if self.keep_size else 0
        squares = x.windows(self.size, self.step, pad)
        _, rows, cols, *_ = squares.shape
        # One square per line, and one pattern per column: a single multiplication
        # measures every pattern, at every place, in every image.
        per_square = self.size * self.size * maps
        flat = squares.reshape(examples * rows * cols, per_square)
        out = flat @ self.weights.reshape(per_square, self.count) + self.biases
        out = out.reshape(examples, rows, cols, self.count)
        if self.then is not None:
            out = self.then(out)
        return out

    def __repr__(self) -> str:
        extras = ""
        if self.step != 1:
            extras += f", step={self.step}"
        if self.keep_size:
            extras += ", keep_size=True"
        if self.inputs is not None:
            extras += f", inputs={self.inputs}"
        then = getattr(self.then, "__name__", repr(self.then))
        return f"pattern_finder({self.count}, size={self.size}{extras}, then={then})"


def pattern_finder(
    count: int,
    *,
    size: int = 3,
    step: int = 1,
    keep_size: bool = False,
    inputs: int | None = None,
    then: Activation | None = ignore_negatives,
) -> PatternFinder:
    """A layer that looks for ``count`` patterns of ``size`` x ``size`` pixels in images.

    It gives one map per pattern: a 28 x 28 image and 32 patterns of 3 x 3 give
    26 x 26 x 32 numbers (a 3 x 3 square fits in 26 places on each line).

    - ``step``: move the pattern this many pixels at a time (1 by default).
    - ``keep_size``: add a border of zeros, so the maps have the size of the image.
    - ``inputs``: how many maps come in (1 for gray images, 3 for colors). Leave it
      out, and the layer finds out the first time it thinks.
    - ``then``: the activation after the sum (``ignore_negatives`` by default).
    """
    return PatternFinder(count, size=size, step=step, keep_size=keep_size, inputs=inputs, then=then)


#: Serious aliases of :class:`PatternFinder`.
Conv2d = Conv2D = PatternFinder


def as_maps(x: Numbers, layer: str) -> Numbers:
    """Images as a 4D block, (examples, height, width, maps): gray images get 1 map."""
    if len(x.shape) == 3:
        return x.reshape(*x.shape, 1)
    if len(x.shape) != 4:
        raise WrongShapeError(
            f"{layer}() looks at images: shape (examples, height, width), or "
            f"(examples, height, width, colors). got shape {x.shape}.",
            try_this="put it before sb.flatten(), and give it images: "
            "bro.looks_at(sb.image(28, 28))",
        )
    return x


def _check_whole(layer: str, **sizes: int) -> None:
    for name, value in sizes.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise WrongShapeError(
                f"{layer}() needs whole numbers of at least 1. got {name}={value!r}.",
                try_this=f"sb.{layer}(32, size=3)" if layer == "pattern_finder" else "sb.shrink(2)",
            )
