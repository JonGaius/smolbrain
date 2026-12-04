"""The default backend, built on NumPy."""

from __future__ import annotations

from typing import Any

import numpy as np

from smolbrain.backend.base import Array, Shape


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

    def seed(self, value: int) -> None:
        self._rng = np.random.default_rng(value)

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

    def sum(self, x: Array, axis: tuple[int, ...] | None, keepdims: bool) -> Array:
        return np.sum(x, axis=axis, keepdims=keepdims)

    def max(self, x: Array, axis: tuple[int, ...] | None, keepdims: bool) -> Array:
        return np.max(x, axis=axis, keepdims=keepdims)

    # --- moving numbers around
    def reshape(self, x: Array, shape: Shape) -> Array:
        return np.reshape(x, shape)

    def transpose(self, x: Array, axes: tuple[int, ...]) -> Array:
        return np.transpose(x, axes)

    def broadcast_to(self, x: Array, shape: Shape) -> Array:
        return np.broadcast_to(x, shape)
