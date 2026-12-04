"""Safety rails for learning.

- ``calm_down``: when the blame is huge, scale it down before stepping, so one bad
  batch can't throw the brain off (gradient clipping).
- ``stop_when_bored`` and ``slow_down_over_time`` are options of ``be_wrong_less``.

Dictionary, section 5.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from smolbrain.backend import get_backend
from smolbrain.core import Numbers

__all__ = ["calm_down", "clip_gradients"]


def calm_down(numbers: Iterable[Numbers], limit: float = 1.0) -> float:
    """Shrink the blame of all ``numbers`` together if it's bigger than ``limit``.

    The size of the blame is measured over all numbers at once (the square root of
    the sum of every blame squared). If it's above ``limit``, every blame is scaled
    down by the same factor: the direction stays, only the step gets smaller.

    Returns the size of the blame before calming down.
    """
    backend = get_backend()
    blamed = [n for n in numbers if n.blame is not None]
    size = math.sqrt(sum(float(backend.sum(n.blame * n.blame, None, False)) for n in blamed))
    if size > limit:
        for n in blamed:
            n.blame = n.blame * (limit / size)
    return size


#: Serious alias of :func:`calm_down`.
clip_gradients = calm_down
