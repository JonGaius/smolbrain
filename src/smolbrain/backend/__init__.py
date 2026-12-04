"""Where the math actually happens.

The rest of smolbrain never calls NumPy directly: it goes through a backend.
Today there is one (NumPy). Later, a C backend can replace it without touching
anything above.
"""

from smolbrain.backend.base import Array, Backend, Shape
from smolbrain.backend.numpy_backend import NumpyBackend

__all__ = ["Array", "Backend", "NumpyBackend", "Shape", "get_backend"]

_current: Backend = NumpyBackend()


def get_backend() -> Backend:
    """The backend every new calculation uses."""
    return _current
