"""The native engine (chapter 14): NumPy, plus a few loops in C.

``kernels.c`` is compiled the first time, with the C compiler of your machine
(``cc``, ``gcc`` or ``clang``, or the one in ``$CC``), into smolbrain's cache
folder, then loaded with ``ctypes``. No compiler, no native engine: smolbrain
says so, and NumPy does everything as before.

Only squeezed tables (8 and 4 bits) go through C. Everything else is NumPy's,
which already calls fast native code for big multiplications (BLAS).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from smolbrain.backend.base import Array, Shape
from smolbrain.backend.numpy_backend import NumpyBackend

__all__ = ["SMALL", "NativeBackend", "compile_kernels", "find_compiler"]

SOURCE = Path(__file__).with_name("kernels.c")

#: Up to this many examples at once, C multiplies straight from the packed bytes.
#: Above, it unpacks the table once, and NumPy's own multiplication (BLAS) is faster.
SMALL = 4

_FLOATS = ctypes.POINTER(ctypes.c_float)
_BYTES = ctypes.POINTER(ctypes.c_uint8)
_SIGNED = ctypes.POINTER(ctypes.c_int8)
_LONG = ctypes.c_long


def find_compiler() -> list[str] | None:
    """The C compiler to use, as a command: ``$CC``, or the first of cc, gcc, clang."""
    chosen = os.environ.get("CC")
    if chosen:
        return shlex.split(chosen)
    for name in ("cc", "gcc", "clang"):
        found = shutil.which(name)
        if found:
            return [found]
    return None


def _cache() -> Path:
    home = os.environ.get("SMOLBRAIN_HOME")
    return (Path(home) if home else Path.home() / ".cache" / "smolbrain") / "native"


def compile_kernels() -> Path:
    """The compiled kernels, compiled now if they aren't yet. ``OSError`` if it can't."""
    compiler = find_compiler()
    if compiler is None:
        raise OSError("no C compiler found (cc, gcc or clang)")
    source = SOURCE.read_bytes()
    # A new file for each version of the source and each compiler: never a stale one.
    tag = hashlib.sha256(source + " ".join(compiler).encode()).hexdigest()[:16]
    library = _cache() / f"kernels-{tag}{'.dll' if sys.platform == 'win32' else '.so'}"
    if library.exists():
        return library
    library.parent.mkdir(parents=True, exist_ok=True)
    partial = library.with_suffix(".part")
    command = [*compiler, "-O3", "-std=c99", "-shared", "-fPIC", "-o", str(partial), str(SOURCE)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError) as problem:
        raise OSError(f"{compiler[0]} didn't run: {problem}") from None
    if done.returncode != 0:
        partial.unlink(missing_ok=True)
        said = (done.stderr or done.stdout).strip().splitlines()
        raise OSError(f"{compiler[0]} couldn't compile kernels.c: {said[0] if said else '?'}")
    partial.replace(library)
    return library


def _load(library: Path) -> Any:
    kernels = ctypes.CDLL(str(library))
    kernels.unpack_8.argtypes = [_SIGNED, _FLOATS, _LONG, _LONG, _FLOATS]
    kernels.unpack_4.argtypes = [_BYTES, _FLOATS, _LONG, _LONG, _FLOATS]
    kernels.times_8.argtypes = [_FLOATS, _LONG, _SIGNED, _FLOATS, _LONG, _LONG, _FLOATS]
    kernels.times_4.argtypes = [_FLOATS, _LONG, _BYTES, _FLOATS, _LONG, _LONG, _FLOATS, _FLOATS]
    for name in ("unpack_8", "unpack_4", "times_8", "times_4"):
        getattr(kernels, name).restype = None
    return kernels


def _pointer(array: Array, kind: Any) -> Any:
    return array.ctypes.data_as(kind)


class NativeBackend(NumpyBackend):
    """NumPy, with squeezed tables multiplied and unpacked in C."""

    name = "native"

    def __init__(self) -> None:
        super().__init__()
        self.library = compile_kernels()
        self._kernels = _load(self.library)

    def _ready(self, codes: Array, scale: Array, bits: int) -> tuple[Array, Array]:
        codes = np.ascontiguousarray(codes, dtype=np.int8 if bits == 8 else np.uint8)
        return codes, np.ascontiguousarray(scale, dtype=np.float32)

    def unpack(self, codes: Array, scale: Array | None, bits: int, shape: Shape) -> Array:
        if bits == 16 or scale is None:
            return super().unpack(codes, scale, bits, shape)
        neurons = shape[-1]
        rows = int(np.prod(shape)) // neurons
        codes, scale = self._ready(codes, scale, bits)
        out = np.empty((rows, neurons), np.float32)
        if bits == 8:
            self._kernels.unpack_8(
                _pointer(codes, _SIGNED), _pointer(scale, _FLOATS), rows, neurons,
                _pointer(out, _FLOATS),
            )  # fmt: skip
        else:
            self._kernels.unpack_4(
                _pointer(codes, _BYTES), _pointer(scale, _FLOATS), rows, neurons,
                _pointer(out, _FLOATS),
            )  # fmt: skip
        return out.reshape(shape)

    def times_squeezed(
        self, x: Array, codes: Array, scale: Array | None, bits: int, shape: Shape
    ) -> Array:
        examples = x.shape[0]
        if bits == 16 or scale is None or examples > SMALL:
            return super().times_squeezed(x, codes, scale, bits, shape)
        rows, neurons = shape
        x = np.ascontiguousarray(x, dtype=np.float32)
        codes, scale = self._ready(codes, scale, bits)
        y = np.empty((examples, neurons), np.float32)
        if bits == 8:
            self._kernels.times_8(
                _pointer(x, _FLOATS), examples, _pointer(codes, _SIGNED),
                _pointer(scale, _FLOATS), rows, neurons, _pointer(y, _FLOATS),
            )  # fmt: skip
        else:
            sums = np.empty(neurons, np.float32)
            self._kernels.times_4(
                _pointer(x, _FLOATS), examples, _pointer(codes, _BYTES),
                _pointer(scale, _FLOATS), rows, neurons, _pointer(y, _FLOATS),
                _pointer(sums, _FLOATS),
            )  # fmt: skip
        return y
