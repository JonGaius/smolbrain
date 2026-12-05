"""The graphics card engine (chapter 14): NVIDIA cards, through CuPy.

CuPy is NumPy for NVIDIA graphics cards: the same functions, with the numbers
kept in the card's memory, and computed by its thousands of small processors.
So this engine is the NumPy engine, with ``np`` replaced by ``cupy``, and a few
things done differently:

* **the dice stay on the processor**: random numbers are drawn by NumPy, then
  sent to the card. ``sb.same_luck(7)`` gives the same brain on every engine;
* **files go through the processor**: bytes are read and written there, the card
  only gets (or gives back) whole tables;
* **printing goes through the processor**: the card has no screen of its own.

It needs an NVIDIA card, its driver, and CuPy with the CUDA libraries:
``pip install smolbrain[gpu]`` (CUDA 12, ``cupy-cuda12x[ctk]``), or
``smolbrain[cuda13]`` for CUDA 13. One CuPy only: two of them break each other.

Every number must live in the same place: make the brain and load the data
*after* ``sb.run_on("gpu")``, not before.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from contextlib import AbstractContextManager
from importlib import metadata
from types import ModuleType
from typing import Any

import numpy as np

from smolbrain.backend.base import GROUP, Array, Shape
from smolbrain.backend.numpy_backend import _BYTE_PAIRS, NumpyBackend

__all__ = ["GpuBackend", "card_name"]


def _load_cupy() -> tuple[ModuleType, Callable[..., None], Callable[[Any], Any]]:
    """CuPy, its ``add.at``, and its way back to NumPy. ``OSError`` if there's no card."""
    packages = cupy_packages()
    if len(packages) > 1:
        raise OSError(
            f"several CuPy packages are installed ({', '.join(packages)}), "
            "and they break each other. keep one: "
            + ", ".join(f"pip uninstall {name}" for name in packages[1:])
        )
    try:
        import cupy
        import cupyx
    except ImportError:
        raise OSError("CuPy is not installed") from None
    try:
        cards = cupy.cuda.runtime.getDeviceCount()
    except Exception as problem:  # no driver, or a broken one: CuPy has its own errors
        raise OSError(f"no NVIDIA graphics card found ({problem})") from None
    if cards == 0:
        raise OSError("no NVIDIA graphics card found")
    _try_the_card(cupy, packages[0] if packages else "cupy-cuda12x")
    return cupy, cupyx.scatter_add, cupy.asnumpy


def cupy_packages() -> list[str]:
    """The CuPy packages installed (``cupy-cuda12x``, ``cupy-cuda13x``...), newest CUDA first."""
    names = {(found.metadata["Name"] or "").lower() for found in metadata.distributions()}
    return sorted((n for n in names if n == "cupy" or n.startswith("cupy-")), reverse=True)


def _try_the_card(cupy: ModuleType, package: str) -> None:
    """Multiply once, and compute once, right away.

    CuPy loads the CUDA libraries only when it needs them: cuBLAS for the first
    multiplication, NVRTC for the first ``exp``. A missing one would stop the
    brain in the middle of learning. Better to know now.
    """
    try:
        x = cupy.ones((2, 2), dtype="float32")
        cupy.exp(x @ x).sum().item()
    except Exception as problem:  # ImportError, or one of CuPy's own errors
        raise OSError(
            f"the CUDA libraries CuPy needs are missing ({problem}). "
            f'pip install "{package}[ctk]" installs them'
        ) from None


def card_name() -> str:
    """The name of the first NVIDIA graphics card, like ``"Tesla T4"``."""
    cupy, _, _ = _load_cupy()
    name = cupy.cuda.runtime.getDeviceProperties(0)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


class GpuBackend(NumpyBackend):
    """Stores numbers in the memory of an NVIDIA graphics card (CuPy arrays).

    ``xp`` is the NumPy-like module doing the math: CuPy, unless given. The tests
    give it NumPy itself, to check this engine on computers without a card.
    """

    name = "gpu"

    def __init__(self, xp: ModuleType | None = None) -> None:
        super().__init__()  # the dice: NumPy's, on the processor
        if xp is None:
            self.xp, self._add_at, self._to_host = _load_cupy()
        else:
            self.xp, self._add_at, self._to_host = xp, np.add.at, np.asarray
        #: (256, 2), on the card: the two whole numbers packed in each byte (4 bits).
        self._pairs = self.xp.asarray(_BYTE_PAIRS)

    # --- creating arrays
    def array(self, data: object, dtype: str) -> Array:
        return self.xp.array(data, dtype=dtype)

    def zeros(self, shape: Shape, dtype: str) -> Array:
        return self.xp.zeros(shape, dtype=dtype)

    def ones(self, shape: Shape, dtype: str) -> Array:
        return self.xp.ones(shape, dtype=dtype)

    def random(self, shape: Shape, dtype: str) -> Array:
        return self.xp.asarray(super().random(shape, dtype))

    def chance(self, shape: Shape, dtype: str) -> Array:
        return self.xp.asarray(super().chance(shape, dtype))

    def arange(self, n: int, dtype: str) -> Array:
        return self.xp.arange(n, dtype=dtype)

    def shuffled_order(self, n: int) -> Array:
        return self.xp.asarray(super().shuffled_order(n))

    def as_kind(self, x: Array, dtype: str) -> Array:
        return self.xp.asarray(x, dtype=dtype)

    def from_bytes(self, raw: bytes, shape: Shape, dtype: str) -> Array:
        return self.xp.asarray(super().from_bytes(raw, shape, dtype))

    def read_bytes(self, raw: bytes, shape: Shape, dtype: str) -> Array:
        return self.xp.asarray(super().read_bytes(raw, shape, dtype))

    def read_bfloat16(self, raw: bytes, shape: Shape) -> Array:
        return self.xp.asarray(super().read_bfloat16(raw, shape))

    def to_bytes(self, x: Array) -> bytes:
        return super().to_bytes(self._to_host(x))

    # --- looking at arrays
    def shape(self, x: Array) -> Shape:
        return tuple(x.shape) if hasattr(x, "shape") else ()

    def dtype(self, x: Array) -> str:
        return str(x.dtype) if hasattr(x, "dtype") else str(np.asarray(x).dtype)

    def to_python(self, x: Array) -> Any:
        return self._to_host(x).tolist()

    def pretty(self, x: Array) -> str:
        return super().pretty(self._to_host(x))

    # --- math that operators can't express
    def exp(self, x: Array) -> Array:
        return self.xp.exp(x)

    def log(self, x: Array) -> Array:
        return self.xp.log(x)

    def tanh(self, x: Array) -> Array:
        return self.xp.tanh(x)

    def cos(self, x: Array) -> Array:
        return self.xp.cos(x)

    def sin(self, x: Array) -> Array:
        return self.xp.sin(x)

    def power(self, x: Array, p: float) -> Array:
        if p == 2:
            return x * x
        if p == 3:
            return x * x * x
        if p == 0.5:
            return self.xp.sqrt(x)
        if p == 1:
            return x.copy()
        return self.xp.power(x, p)

    # --- moving numbers around
    def reshape(self, x: Array, shape: Shape) -> Array:
        return self.xp.reshape(x, shape)

    def transpose(self, x: Array, axes: tuple[int, ...]) -> Array:
        return self.xp.transpose(x, axes)

    def broadcast_to(self, x: Array, shape: Shape) -> Array:
        return self.xp.broadcast_to(x, shape)

    def take(self, x: Array, indices: Array) -> Array:
        return self.xp.take(x, self.xp.asarray(indices), axis=0)

    def put_back(self, blame: Array, shape: Shape, index: Any) -> Array:
        out = self.xp.zeros(shape, dtype=blame.dtype)
        self._add_at(out, index, blame)
        return out

    def stack(self, arrays: list[Array], axis: int) -> Array:
        return self.xp.stack(arrays, axis=axis)

    def join(self, arrays: list[Array], axis: int) -> Array:
        return self.xp.concatenate(arrays, axis=axis)

    def windows(self, x: Array, size: int, step: int, pad: int) -> Array:
        # Not NumPy's sliding window view: one copy per place in the square instead
        # (size x size of them), which every version of CuPy can do.
        if pad:
            x = self.xp.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
        examples, height, width, maps = x.shape
        rows, cols = (height - size) // step + 1, (width - size) // step + 1
        out = self.xp.empty((examples, rows, cols, size, size, maps), dtype=x.dtype)
        for i in range(size):
            for j in range(size):
                out[:, :, :, i, j] = x[:, i : i + step * rows : step, j : j + step * cols : step]
        return out

    def add_windows(self, squares: Array, shape: Shape, size: int, step: int, pad: int) -> Array:
        examples, height, width, maps = shape
        out = self.xp.zeros((examples, height + 2 * pad, width + 2 * pad, maps), squares.dtype)
        rows, cols = squares.shape[1], squares.shape[2]
        for i in range(size):
            for j in range(size):
                out[:, i : i + step * rows : step, j : j + step * cols : step] += squares[
                    :, :, :, i, j
                ]
        return out[:, pad : pad + height, pad : pad + width]

    def pick_pixels(self, x: Array, rows: Array, cols: Array) -> Array:
        xp = self.xp
        height, width = x.shape[1], x.shape[2]
        r = xp.rint(rows).astype(xp.int64)
        c = xp.rint(cols).astype(xp.int64)
        inside = (r >= 0) & (r < height) & (c >= 0) & (c < width)
        which = xp.arange(x.shape[0]).reshape(-1, 1, 1)
        picked = x[which, xp.clip(r, 0, height - 1), xp.clip(c, 0, width - 1)]
        if picked.ndim == 4:
            inside = inside[..., None]
        return xp.where(inside, picked, 0).astype(x.dtype)

    def where(self, condition: Array, yes: Array, no: Array) -> Array:
        return self.xp.where(condition, yes, no)

    def is_missing(self, x: Array) -> Array:
        return self.xp.isnan(x)

    # --- squeezed numbers: the same unpacking as NumPy's, on the card
    def unpack(self, codes: Array, scale: Array | None, bits: int, shape: Shape) -> Array:
        xp = self.xp
        if bits == 4:
            assert scale is not None
            neurons = shape[-1]
            rows = int(np.prod(shape)) // neurons
            groups = scale.shape[0]
            flat = self._pairs[codes].reshape(-1)[: groups * GROUP * neurons]
            grid = flat.reshape(groups, GROUP, neurons) * scale.astype(xp.float32)
            return grid.reshape(groups * GROUP, neurons)[:rows].reshape(shape)
        unpacked = codes.astype(xp.float32)
        return unpacked if scale is None else unpacked * scale

    def unpack_rows(
        self, codes: Array, scale: Array | None, bits: int, shape: Shape, rows: Array
    ) -> Array:
        xp = self.xp
        rows = xp.asarray(rows, dtype=xp.int64)
        neurons = shape[-1]
        if bits == 4:
            assert scale is not None
            where = rows[..., None] * neurons + xp.arange(neurons)
            halves = self._pairs[codes[where >> 1]]
            whole = xp.where(where & 1, halves[..., 1], halves[..., 0])
            return whole * scale.reshape(-1, neurons)[rows // GROUP].astype(xp.float32)
        picked = codes[rows].astype(xp.float32)
        return picked if scale is None else picked * scale

    # --- errors
    def quiet_overflow(self) -> AbstractContextManager[Any]:
        if self.xp is np:
            return super().quiet_overflow()
        return contextlib.nullcontext()  # CuPy never warns: inf and nan come silently
