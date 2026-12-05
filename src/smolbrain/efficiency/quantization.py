"""``squeeze``: keep a brain's numbers in fewer bits, so it takes less room.

A ``float32`` number takes 32 bits (4 bytes), and can be very precise: 0.12345678.
A brain rarely needs that much. Its answers barely change if each weight is a bit
rounded. So, once it has learned, its weights can be *squeezed*:

- **16 bits** (``float16``): the same kind of number, less precise. Half the room.
- **8 bits**: each weight becomes a whole number from -127 to 127, plus one *scale*
  per neuron (or per pattern) to turn it back: ``weight ≈ whole number x scale``.
  A quarter of the room.
- **4 bits** (chapter 12): a whole number from -7 to 7, two in each byte. So few
  levels need a finer scale: one for every 32 weights of a neuron, not one per
  neuron. About 7 times smaller than ``float32``. That's how QLoRA fits big
  language models on small machines.

The squeezed numbers are unpacked to ``float32`` only while a layer thinks, then
thrown away: the brain stays small. A squeezed brain can answer, but not learn:
its weights are rounded, and rounding has no blame.

Only weights are squeezed (numbers with 2 dimensions or more). Biases and
``make_it_fair``'s averages are few, and small changes in them matter more.

Its serious name is *quantization*.

Dictionary, section 6.
"""

from __future__ import annotations

from math import prod
from typing import Any

from smolbrain.backend import GROUP, Array, Shape, get_backend
from smolbrain.core import Numbers
from smolbrain.core.tensor import _check_matmul, _flipped
from smolbrain.errors import WrongThingError
from smolbrain.layers import Layer
from smolbrain.layers.base import _put

__all__ = ["BITS", "Squeezed", "squeeze_layer", "squeeze_numbers", "squeezed_bytes"]

#: The sizes a brain can be squeezed to, from the biggest.
BITS = (16, 8, 4)
#: The biggest whole number an 8-bit weight uses (-127 to 127).
LEVELS = 127
#: The biggest whole number a 4-bit weight uses (-7 to 7).
LEVELS_4 = 7


def _nothing_to_do(out: Numbers) -> None:
    """Squeezed numbers have no one to pass blame to."""


class Squeezed(Numbers):
    """Numbers kept in fewer bits. Reading ``.data`` unpacks them to ``float32``."""

    def __init__(self, codes: Array, scale: Array | None, bits: int, shape: Shape) -> None:
        # Not Numbers.__init__: the numbers are kept packed, in ``codes``.
        #: The packed numbers: ``float16``, or whole numbers in ``int8``.
        self.codes = codes
        #: For 8 bits: one scale per neuron (the last dimension). ``None`` for 16 bits.
        self.scale = scale
        #: 16 or 8.
        self.bits = bits
        self._shape = shape
        self.blame_me = False
        self.blame = None
        self._parents = ()
        self._backward = _nothing_to_do
        self._op = "squeezed"

    @property
    def data(self) -> Array:
        """The numbers, unpacked to ``float32`` (a new copy each time)."""
        return get_backend().unpack(self.codes, self.scale, self.bits, self._shape)

    @data.setter
    def data(self, value: Array) -> None:
        raise WrongThingError(
            "squeezed numbers can't be changed: they're rounded, and rounding has no blame.",
            try_this="learn before squeezing. keep a copy first: bro.keep(file), "
            "then bro.squeeze()",
        )

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    def dtype(self) -> str:
        return "float32"

    @property
    def nbytes(self) -> int:
        """The room it really takes: the packed numbers, plus the scales."""
        backend = get_backend()
        return _bytes(backend, self.codes) + (
            0 if self.scale is None else _bytes(backend, self.scale)
        )

    def __rmatmul__(self, other: Numbers) -> Numbers:
        """``x @ squeezed``, without unpacking the whole table when the engine can.

        Python asks this first, before ``Numbers.__matmul__``: ``Squeezed`` is a
        kind of ``Numbers`` with its own ``@``. The backend multiplies (chapter 14);
        the blame goes back to ``x`` only, through the unpacked table.
        """
        x = other if isinstance(other, Numbers) else Numbers(other)
        _check_matmul(x, self)
        if len(self._shape) != 2:
            return Numbers.__matmul__(x, self)
        backend = get_backend()
        rows, neurons = self._shape
        flat = backend.reshape(x.data, (-1, rows))
        times = backend.times_squeezed(flat, self.codes, self.scale, self.bits, self._shape)
        out = Numbers._from_op(backend.reshape(times, (*x.shape[:-1], neurons)), (x,), "@")

        def backward(out: Numbers) -> None:
            blame = backend.reshape(out.blame, (-1, neurons))
            x._receive_blame(backend.reshape(blame @ _flipped(self.data), x.shape))

        out._backward = backward
        return out

    def __getitem__(self, index: Any) -> Numbers:
        """Some rows. With word numbers, only their rows are unpacked, not the whole table."""
        if isinstance(index, Numbers) and len(self._shape) == 2:
            backend = get_backend()
            rows = backend.as_kind(index.data, "int64")
            picked = backend.unpack_rows(self.codes, self.scale, self.bits, self._shape, rows)
            return Numbers._from_op(picked, (), "pick")
        return super().__getitem__(index)

    def __repr__(self) -> str:
        return f"squeezed({self.bits} bits, shape {self.shape})"


def squeeze_numbers(numbers: Numbers, bits: int) -> Squeezed:
    """``numbers``, kept in ``bits`` bits (16 or 8)."""
    _check_bits(bits)
    backend = get_backend()
    values = numbers.data
    if bits == 16:
        return Squeezed(backend.array(values, "float16"), None, 16, numbers.shape)
    if bits == 4:
        return _squeeze_4(backend, values, numbers.shape)
    # 8 bits: one scale per neuron, so that its biggest weight becomes 127.
    every_but_last = tuple(range(len(numbers.shape) - 1))
    size = backend.max(backend.where(values < 0, -values, values), every_but_last, False)
    scale = backend.where(size > 0, size / LEVELS, 1.0)
    scaled = values / scale
    # Round to the nearest whole number: add a half (away from 0), then cut the rest.
    codes = backend.array(backend.where(scaled < 0, scaled - 0.5, scaled + 0.5), "int8")
    return Squeezed(codes, backend.array(scale, "float32"), 8, numbers.shape)


def squeeze_layer(layer: Layer, bits: int) -> int:
    """Squeeze every weight of ``layer`` (and of the layers inside it). Returns how many."""
    _check_bits(bits)
    count = 0
    for name, numbers in layer.what_it_knows().items():
        if len(numbers.shape) < 2 or "little_changes" in name:
            continue  # biases, averages and little changes (LoRA) stay as they are
        if isinstance(numbers, Squeezed) and numbers.bits <= bits:
            if numbers.bits < bits:
                raise WrongThingError(
                    f"this brain is already squeezed to {numbers.bits} bits: the precision is "
                    f"gone, and squeezing to {bits} bits can't bring it back.",
                    try_this="open the brain kept before squeezing, and squeeze that one",
                )
            continue
        _put(layer, name, squeeze_numbers(numbers, bits))
        count += 1
    return count


def squeezed_bytes(numbers: Numbers, bits: int) -> int:
    """The room ``numbers`` would take squeezed to ``bits`` bits (or not squeezed: 32)."""
    if isinstance(numbers, Squeezed) and bits >= numbers.bits:
        return numbers.nbytes
    if bits == 32 or len(numbers.shape) < 2:
        return numbers.size * _bytes_per(numbers.dtype)
    if bits == 16:
        return numbers.size * 2
    if bits == 4:  # half a byte each (whole groups of 32), plus a 2-byte scale per group
        neurons = numbers.shape[-1]
        groups = -(-(numbers.size // neurons) // GROUP)
        return (groups * GROUP * neurons + 1) // 2 + groups * neurons * 2
    return numbers.size + numbers.shape[-1] * 4  # 1 byte each, plus a scale per neuron


def _check_bits(bits: int) -> None:
    if bits not in BITS:
        raise WrongThingError(
            f"a brain can be squeezed to 16, 8 or 4 bits, not {bits!r}.",
            try_this="bro.squeeze(8): 4 times smaller. bro.squeeze(16): 2 times smaller. "
            "bro.squeeze(4): about 7 times smaller",
        )


def _squeeze_4(backend: Any, values: Array, shape: Shape) -> Squeezed:
    """Groups of 32 weights per neuron, each with its scale; two weights per byte."""
    neurons = shape[-1]
    rows = int(prod(shape)) // neurons
    groups = -(-rows // GROUP)
    grid = backend.reshape(values, (rows, neurons))
    if groups * GROUP != rows:  # fill the last group with zeros
        filler = backend.zeros((groups * GROUP - rows, neurons), "float32")
        grid = backend.join([grid, filler], 0)
    grouped = backend.reshape(grid, (groups, GROUP, neurons))
    size = backend.max(backend.where(grouped < 0, -grouped, grouped), (1,), True)
    scale = backend.where(size > 0, size / LEVELS_4, 1.0)
    scaled = grouped / scale
    whole = backend.array(backend.where(scaled < 0, scaled - 0.5, scaled + 0.5), "int8")
    # From -7..7 to 1..15, then two of them in each byte: the first one in the low half.
    flat = backend.reshape(backend.array(whole + 8, "uint8"), (-1,))
    if backend.shape(flat)[0] % 2:
        flat = backend.join([flat, backend.zeros((1,), "uint8")], 0)
    pairs = backend.reshape(flat, (-1, 2))
    codes = backend.array(pairs[:, 0] + pairs[:, 1] * 16, "uint8")
    return Squeezed(codes, backend.array(scale, "float16"), 4, shape)


def _bytes(backend: Any, array: Array) -> int:
    return int(prod(backend.shape(array))) * _bytes_per(backend.dtype(array))


def _bytes_per(dtype: str) -> int:
    bits = "".join(c for c in dtype if c.isdigit())
    return int(bits) // 8 if bits else 1
