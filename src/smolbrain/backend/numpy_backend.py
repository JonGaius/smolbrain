"""The default backend, built on NumPy."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

import numpy as np

from smolbrain.backend.base import GROUP, Array, Shape


class NumpyBackend:
    """Stores numbers in NumPy arrays."""

    name = "numpy"

    def __init__(self) -> None:
        self._rng = np.random.default_rng()

    # --- creating arrays
    def array(self, data: object, dtype: str) -> Array:
        return np.array(data, dtype=dtype)

    def zeros(self, shape: Shape, dtype: str) -> Array:
        return np.zeros(shape, dtype=dtype)

    def ones(self, shape: Shape, dtype: str) -> Array:
        return np.ones(shape, dtype=dtype)

    def random(self, shape: Shape, dtype: str) -> Array:
        return self._rng.standard_normal(shape).astype(dtype)

    def chance(self, shape: Shape, dtype: str) -> Array:
        return self._rng.random(shape).astype(dtype)

    def seed(self, value: int) -> None:
        self._rng = np.random.default_rng(value)

    def arange(self, n: int, dtype: str) -> Array:
        return np.arange(n, dtype=dtype)

    def shuffled_order(self, n: int) -> Array:
        return self._rng.permutation(n)

    def as_kind(self, x: Array, dtype: str) -> Array:
        return np.asarray(x, dtype=dtype)

    def from_bytes(self, raw: bytes, shape: Shape, dtype: str) -> Array:
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape).astype(dtype)

    def read_bytes(self, raw: bytes, shape: Shape, dtype: str) -> Array:
        little = np.dtype(dtype).newbyteorder("<")
        return np.frombuffer(raw, dtype=little).reshape(shape).astype(dtype)

    def read_bfloat16(self, raw: bytes, shape: Shape) -> Array:
        halves = np.frombuffer(raw, dtype=np.dtype("uint16").newbyteorder("<"))
        return (halves.astype(np.uint32) << 16).view(np.float32).reshape(shape)

    def to_bytes(self, x: Array) -> bytes:
        array = np.ascontiguousarray(x)
        return array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()

    # --- looking at arrays
    def shape(self, x: Array) -> Shape:
        return tuple(np.shape(x))

    def dtype(self, x: Array) -> str:
        return str(np.asarray(x).dtype)

    def to_python(self, x: Array) -> Any:
        return np.asarray(x).tolist()

    def pretty(self, x: Array) -> str:
        return np.array2string(np.asarray(x), precision=4, separator=", ", threshold=50)

    # --- math that operators can't express
    def exp(self, x: Array) -> Array:
        return np.exp(x)

    def log(self, x: Array) -> Array:
        return np.log(x)

    def tanh(self, x: Array) -> Array:
        return np.tanh(x)

    def cos(self, x: Array) -> Array:
        return np.cos(x)

    def sin(self, x: Array) -> Array:
        return np.sin(x)

    def power(self, x: Array, p: float) -> Array:
        # np.power is slow: multiplying, or np.sqrt, is many times faster.
        if p == 2:
            return x * x
        if p == 3:
            return x * x * x
        if p == 0.5:
            return np.sqrt(x)
        if p == 1:
            return x.copy()
        return np.power(x, p)

    def sum(self, x: Array, axis: tuple[int, ...] | None, keepdims: bool) -> Array:
        return x.sum(axis=axis, keepdims=keepdims)

    def max(self, x: Array, axis: tuple[int, ...] | None, keepdims: bool) -> Array:
        return x.max(axis=axis, keepdims=keepdims)

    # --- moving numbers around
    def reshape(self, x: Array, shape: Shape) -> Array:
        return np.reshape(x, shape)

    def transpose(self, x: Array, axes: tuple[int, ...]) -> Array:
        return np.transpose(x, axes)

    def broadcast_to(self, x: Array, shape: Shape) -> Array:
        return np.broadcast_to(x, shape)

    def take(self, x: Array, indices: Array) -> Array:
        return np.take(x, indices, axis=0)

    def put_back(self, blame: Array, shape: Shape, index: Any) -> Array:
        out = np.zeros(shape, dtype=blame.dtype)
        np.add.at(out, index, blame)
        return out

    def stack(self, arrays: list[Array], axis: int) -> Array:
        return np.stack(arrays, axis=axis)

    def join(self, arrays: list[Array], axis: int) -> Array:
        return np.concatenate(arrays, axis=axis)

    def windows(self, x: Array, size: int, step: int, pad: int) -> Array:
        if pad:
            x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
        view = np.lib.stride_tricks.sliding_window_view(x, (size, size), axis=(1, 2))  # type: ignore[call-overload, unused-ignore]
        # The view is (examples, rows, cols, maps, size, size): put the maps last.
        return np.ascontiguousarray(view[:, ::step, ::step].transpose(0, 1, 2, 4, 5, 3))

    def add_windows(self, squares: Array, shape: Shape, size: int, step: int, pad: int) -> Array:
        examples, height, width, maps = shape
        out = np.zeros((examples, height + 2 * pad, width + 2 * pad, maps), dtype=squares.dtype)
        rows, cols = squares.shape[1], squares.shape[2]
        for i in range(size):
            for j in range(size):
                out[:, i : i + step * rows : step, j : j + step * cols : step] += squares[
                    :, :, :, i, j
                ]
        return out[:, pad : pad + height, pad : pad + width]

    def pick_pixels(self, x: Array, rows: Array, cols: Array) -> Array:
        height, width = x.shape[1], x.shape[2]
        r = np.rint(rows).astype(np.int64)
        c = np.rint(cols).astype(np.int64)
        inside = (r >= 0) & (r < height) & (c >= 0) & (c < width)
        which = np.arange(x.shape[0]).reshape(-1, 1, 1)
        picked = x[which, np.clip(r, 0, height - 1), np.clip(c, 0, width - 1)]
        if picked.ndim == 4:
            inside = inside[..., None]
        return np.where(inside, picked, 0).astype(x.dtype)

    def where(self, condition: Array, yes: Array, no: Array) -> Array:
        return np.where(condition, yes, no)

    def is_missing(self, x: Array) -> Array:
        return np.isnan(x)

    # --- squeezed numbers
    def unpack(self, codes: Array, scale: Array | None, bits: int, shape: Shape) -> Array:
        if bits == 4:
            assert scale is not None  # 4 bits always have scales
            neurons = shape[-1]
            rows = int(np.prod(shape)) // neurons
            groups = scale.shape[0]
            # Each byte holds two whole numbers: a table gives both, for all 256 bytes.
            flat = _BYTE_PAIRS[codes].reshape(-1)[: groups * GROUP * neurons]
            grid = flat.reshape(groups, GROUP, neurons) * scale.astype(np.float32)
            return grid.reshape(groups * GROUP, neurons)[:rows].reshape(shape)
        unpacked = codes.astype(np.float32)
        return unpacked if scale is None else unpacked * scale

    def unpack_rows(
        self, codes: Array, scale: Array | None, bits: int, shape: Shape, rows: Array
    ) -> Array:
        rows = np.asarray(rows, dtype=np.int64)
        neurons = shape[-1]
        if bits == 4:
            assert scale is not None
            # Where each number of each row is, then its byte, then its half of the byte.
            where = rows[..., None] * neurons + np.arange(neurons)
            halves = _BYTE_PAIRS[codes[where >> 1]]
            whole = np.where(where & 1, halves[..., 1], halves[..., 0])
            return whole * scale.reshape(-1, neurons)[rows // GROUP].astype(np.float32)
        picked = codes[rows].astype(np.float32)
        return picked if scale is None else picked * scale

    def times_squeezed(
        self, x: Array, codes: Array, scale: Array | None, bits: int, shape: Shape
    ) -> Array:
        return x @ self.unpack(codes, scale, bits, shape)

    # --- errors
    def quiet_overflow(self) -> AbstractContextManager[Any]:
        return np.errstate(over="ignore", invalid="ignore")


#: (256, 2): the two whole numbers (-7 to 7) packed in each possible byte.
_BYTE_PAIRS = np.array([[byte % 16 - 8, byte // 16 - 8] for byte in range(256)], np.float32)
