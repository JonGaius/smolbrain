"""Where the math actually happens.

The rest of smolbrain never calls NumPy directly: it goes through a backend, an
*engine*. There are three (chapter 14):

* ``numpy``: NumPy does everything. Always there.
* ``native``: NumPy, plus a few loops in C for squeezed tables, compiled once on
  your machine. Needs a C compiler.
* ``gpu``: CuPy, on an NVIDIA graphics card. Needs the card, and
  ``pip install smolbrain[gpu]``.

``run_on`` picks one. Nothing above this folder knows which one is running.
"""

from smolbrain.backend.base import GROUP, Array, Backend, Shape
from smolbrain.backend.gpu import GpuBackend, card_name
from smolbrain.backend.native import NativeBackend
from smolbrain.backend.numpy_backend import NumpyBackend
from smolbrain.errors import NoGpuError, NotFoundError, WrongThingError

__all__ = [
    "GROUP",
    "Array",
    "Backend",
    "GpuBackend",
    "NativeBackend",
    "NumpyBackend",
    "Shape",
    "engine",
    "get_backend",
    "run_on",
    "set_backend",
    "use_engine",
]

_current: Backend = NumpyBackend()

_ENGINES = ("auto", "native", "numpy", "gpu")
_NVIDIA = ("gpu", "cuda", "nvidia", "graphics card")
_OTHER_CARDS = ("mps", "metal", "apple", "rocm", "amd")


def get_backend() -> Backend:
    """The backend every new calculation uses."""
    return _current


def engine() -> str:
    """The name of the engine doing the math right now: ``"numpy"``, ``"native"`` or ``"gpu"``."""
    return _current.name


def use_engine(backend: Backend) -> None:
    """Make ``backend`` do every new calculation. The dice (random numbers) carry over."""
    global _current
    dice = getattr(_current, "_rng", None)
    if dice is not None and hasattr(backend, "_rng"):
        backend._rng = dice
    _current = backend


def run_on(engine: str = "auto", *, quiet: bool = False) -> str:
    """Choose the engine that does the math, and say which one runs.

    ``"native"``: NumPy plus C loops for squeezed tables (compiled the first time).
    ``"numpy"``: NumPy only. ``"auto"``: native if this computer can, NumPy if not.
    ``"gpu"``: an NVIDIA graphics card, through CuPy (``pip install smolbrain[gpu]``).
    ``"auto"`` never picks the graphics card: you ask for it.
    Returns the name of the engine now running.
    """
    asked = engine.lower().strip() if isinstance(engine, str) else engine
    if asked in _OTHER_CARDS:
        raise NoGpuError(
            f"smolbrain only uses NVIDIA graphics cards (CUDA), not {engine!r}",
            try_this='sb.run_on("native"), the fastest engine for this computer',
        )
    if asked in _NVIDIA:
        return _run_on_gpu(quiet)
    if asked in ("cpu", "processor"):
        asked = "auto"
    if asked not in _ENGINES:
        raise WrongThingError(
            f"there is no engine called {engine!r}",
            try_this='sb.run_on("native"), sb.run_on("numpy"), sb.run_on("gpu") '
            'or sb.run_on("auto")',
        )
    why_not = ""
    if asked == "numpy":
        chosen: Backend = NumpyBackend()
    else:
        try:
            chosen = NativeBackend()  # compiles kernels.c the first time
        except OSError as problem:
            if asked == "native":
                raise NotFoundError(
                    f"the native engine can't be built here: {problem}",
                    try_this="install a C compiler (macOS: xcode-select --install, "
                    'Linux: apt install gcc), or keep sb.run_on("numpy")',
                ) from None
            chosen, why_not = NumpyBackend(), f" (no native engine: {problem})"
    use_engine(chosen)
    if not quiet:
        print(f"smolbrain runs on: {chosen.name}{why_not}")
    return chosen.name


def _run_on_gpu(quiet: bool) -> str:
    try:
        chosen = GpuBackend()
        card = card_name()
    except OSError as problem:
        raise NoGpuError(
            f"smolbrain can't use a graphics card here: {problem}",
            try_this="an NVIDIA card with pip install smolbrain[gpu] (Google Colab has one), "
            'or sb.run_on("native") on the processor',
        ) from None
    use_engine(chosen)
    if not quiet:
        print(f"smolbrain runs on: gpu ({card})")
    return chosen.name


#: Serious alias of :func:`run_on`.
set_backend = run_on
