"""The ``Backend`` protocol: the small set of operations every backend must provide.

A backend stores numbers in its own kind of array (a NumPy array today, maybe a C
buffer tomorrow). The rest of smolbrain never looks inside those arrays: it only
asks the backend to create them, combine them and reshape them.

Arrays must support Python's arithmetic operators (``+ - * / ** @`` and unary ``-``)
and comparisons (``> >= < <= ==``, giving true/false arrays), with NumPy-style
broadcasting. Everything else goes through the methods below.

Keep this protocol small: every method added here must be written again for
every future backend.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Protocol

#: An n-dimensional array, in whatever form the backend uses.
Array = Any

#: A shape: one size per dimension. ``()`` is a single number.
Shape = tuple[int, ...]

#: 4-bit numbers have one scale for each group of this many rows of a table.
GROUP = 32


class Backend(Protocol):
    """What smolbrain needs from a math engine."""

    name: str

    # --- creating arrays
    def array(self, data: object, dtype: str) -> Array:
        """Turn nested lists, a number, or another array into an array."""
        ...

    def zeros(self, shape: Shape, dtype: str) -> Array:
        """An array full of 0."""
        ...

    def ones(self, shape: Shape, dtype: str) -> Array:
        """An array full of 1."""
        ...

    def random(self, shape: Shape, dtype: str) -> Array:
        """Random numbers from a standard normal distribution (mean 0, spread 1)."""
        ...

    def chance(self, shape: Shape, dtype: str) -> Array:
        """Random numbers between 0 and 1, every value equally likely (uses the same luck)."""
        ...

    def seed(self, value: int) -> None:
        """Make ``random`` give the same numbers every time."""
        ...

    def arange(self, n: int, dtype: str) -> Array:
        """The numbers 0, 1, 2, ... n - 1."""
        ...

    def shuffled_order(self, n: int) -> Array:
        """The integers 0 to n - 1, in a random order (uses the same luck as ``random``)."""
        ...

    def as_kind(self, x: Array, dtype: str) -> Array:
        """``x`` as numbers of ``dtype``, without copying them if they already are."""
        ...

    def from_bytes(self, raw: bytes, shape: Shape, dtype: str) -> Array:
        """Numbers stored one per byte (0 to 255), like pixels in a file, as ``dtype``."""
        ...

    def read_bytes(self, raw: bytes, shape: Shape, dtype: str) -> Array:
        """Numbers written by :meth:`to_bytes`: each one takes the bytes of ``dtype``."""
        ...

    def read_bfloat16(self, raw: bytes, shape: Shape) -> Array:
        """``bfloat16`` numbers, as ``float32``: each one is the first 2 bytes of a float32."""
        ...

    def to_bytes(self, x: Array) -> bytes:
        """The raw bytes of the numbers, smallest byte first (little-endian), row after row."""
        ...

    # --- looking at arrays
    def shape(self, x: Array) -> Shape:
        """The size of each dimension."""
        ...

    def dtype(self, x: Array) -> str:
        """The number type, as a string (``"float32"``, ...)."""
        ...

    def to_python(self, x: Array) -> Any:
        """Nested Python lists, or a plain number for a 0-dimensional array."""
        ...

    def pretty(self, x: Array) -> str:
        """A short, readable text version of the numbers."""
        ...

    # --- math that operators can't express
    def exp(self, x: Array) -> Array: ...

    def log(self, x: Array) -> Array: ...

    def tanh(self, x: Array) -> Array: ...

    def cos(self, x: Array) -> Array: ...

    def sin(self, x: Array) -> Array: ...

    def power(self, x: Array, p: float) -> Array:
        """Every number to the power ``p``. Squares and square roots should be fast."""
        ...

    def sum(self, x: Array, axis: tuple[int, ...] | None, keepdims: bool) -> Array: ...

    def max(self, x: Array, axis: tuple[int, ...] | None, keepdims: bool) -> Array: ...

    # --- moving numbers around
    def reshape(self, x: Array, shape: Shape) -> Array: ...

    def transpose(self, x: Array, axes: tuple[int, ...]) -> Array: ...

    def broadcast_to(self, x: Array, shape: Shape) -> Array: ...

    def take(self, x: Array, indices: Array) -> Array:
        """The rows of ``x`` at the given positions, along the first dimension."""
        ...

    def put_back(self, blame: Array, shape: Shape, index: Any) -> Array:
        """Zeros of ``shape``, with ``blame`` added at ``index`` (as in ``x[index]``).

        Where the same place is picked several times, its blame adds up.
        """
        ...

    def stack(self, arrays: list[Array], axis: int) -> Array:
        """Blocks of the same shape, piled up along a new dimension ``axis``."""
        ...

    def join(self, arrays: list[Array], axis: int) -> Array:
        """Blocks put end to end along the dimension ``axis`` (a *concatenation*)."""
        ...

    def windows(self, x: Array, size: int, step: int, pad: int) -> Array:
        """Every ``size`` x ``size`` square of a batch of images, side by side.

        ``x`` has the shape (examples, height, width, maps). The squares start every
        ``step`` pixels, after ``pad`` rows and columns of zeros are added around
        each image. The result has the shape
        (examples, rows of squares, columns of squares, size, size, maps).
        """
        ...

    def add_windows(self, squares: Array, shape: Shape, size: int, step: int, pad: int) -> Array:
        """The opposite of :meth:`windows`: put every square back where it came from.

        Where squares overlap, their numbers are added up. The result has ``shape``,
        the shape of the images given to :meth:`windows`.
        """
        ...

    def pick_pixels(self, x: Array, rows: Array, cols: Array) -> Array:
        """New images made of pixels picked from a batch of images.

        ``x`` has the shape (examples, height, width), or (examples, height, width,
        colors). ``rows`` and ``cols`` have the shape (examples, height, width): for
        each new pixel, where to take it from, rounded to the nearest pixel. A
        place outside the image gives 0.
        """
        ...

    def where(self, condition: Array, yes: Array, no: Array) -> Array:
        """``yes`` where the condition is true, ``no`` elsewhere (with broadcasting)."""
        ...

    def is_missing(self, x: Array) -> Array:
        """True where a number is missing (NaN, "not a number")."""
        ...

    # --- squeezed numbers (chapters 9, 12 and 14)
    #
    # A table of ``shape`` (rows, ..., neurons), kept in fewer bits:
    #
    # - 16 bits: ``codes`` is the table in ``float16``, ``scale`` is ``None``;
    # - 8 bits: ``codes`` is the table in ``int8``, times ``scale``, one per neuron;
    # - 4 bits: the table as (rows, neurons), filled with rows of zeros up to whole
    #   groups of ``GROUP`` rows, row after row, two numbers per byte of ``codes``
    #   (the first one in the low half), each stored as 1 to 15 for -7 to 7. ``scale``
    #   has the shape (groups, 1, neurons): one per group of rows and neuron.

    def unpack(self, codes: Array, scale: Array | None, bits: int, shape: Shape) -> Array:
        """A squeezed table, unpacked to ``float32``."""
        ...

    def unpack_rows(
        self, codes: Array, scale: Array | None, bits: int, shape: Shape, rows: Array
    ) -> Array:
        """Only the rows ``rows`` (whole numbers, any shape) of a squeezed 2-dimensional table.

        The result has the shape of ``rows``, plus one dimension: the neurons.
        """
        ...

    def times_squeezed(
        self, x: Array, codes: Array, scale: Array | None, bits: int, shape: Shape
    ) -> Array:
        """``x @ table``, for ``x`` of shape (examples, rows) and a squeezed 2-dimensional table."""
        ...

    # --- errors
    def quiet_overflow(self) -> AbstractContextManager[Any]:
        """Inside this block, overflows and NaN give inf/nan silently, without warnings.

        For code that checks the results itself and explains the problem better
        (like ``be_wrong_less``, which raises ``GaveUpError``).
        """
        ...
