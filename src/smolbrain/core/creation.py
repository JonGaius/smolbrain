"""Making new ``Numbers``.

These are the functions you call to start: ``sb.numbers``, ``sb.zeros``,
``sb.ones`` and ``sb.random``. Everything else is made by combining them.

Dictionary, section 1.
"""

from __future__ import annotations

from collections.abc import Sequence

from smolbrain.backend import get_backend
from smolbrain.core.dtypes import DEFAULT_DTYPE
from smolbrain.core.tensor import Numbers, _shape_from_args

__all__ = ["numbers", "ones", "randn", "random", "same_luck", "seed", "tensor", "zeros"]


def numbers(data: object, *, blame_me: bool = False, dtype: str | None = None) -> Numbers:
    """Make a block of numbers from a number or nested lists.

        >>> sb.numbers([[1, 2], [3, 4]])
        numbers([[1., 2.],
                 [3., 4.]])

    ``blame_me=True`` means: "this block will be improved, so tell me my share of
    the blame". Use it for the numbers a brain learns (its weights).
    """
    return Numbers(data, blame_me=blame_me, dtype=dtype)


def zeros(*shape: int | Sequence[int], blame_me: bool = False, dtype: str | None = None) -> Numbers:
    """A block full of 0. ``sb.zeros(3, 4)`` and ``sb.zeros((3, 4))`` both work."""
    dtype = dtype or DEFAULT_DTYPE
    data = get_backend().zeros(_shape_from_args(shape), dtype)
    return Numbers(data, blame_me=blame_me, dtype=dtype)


def ones(*shape: int | Sequence[int], blame_me: bool = False, dtype: str | None = None) -> Numbers:
    """A block full of 1."""
    dtype = dtype or DEFAULT_DTYPE
    data = get_backend().ones(_shape_from_args(shape), dtype)
    return Numbers(data, blame_me=blame_me, dtype=dtype)


def random(
    *shape: int | Sequence[int], blame_me: bool = False, dtype: str | None = None
) -> Numbers:
    """A block of random numbers, mostly between -2 and 2 (a standard normal distribution).

    This is how a brain starts: with random weights, before it learns anything.
    """
    dtype = dtype or DEFAULT_DTYPE
    data = get_backend().random(_shape_from_args(shape), dtype)
    return Numbers(data, blame_me=blame_me, dtype=dtype)


def same_luck(value: int) -> None:
    """Make every random number the same, run after run.

    ``sb.same_luck(42)`` at the top of a script, and ``sb.random`` gives the same
    numbers each time you run it. Handy to compare two ideas fairly, or to get the
    exact results shown in the book.
    """
    get_backend().seed(value)


#: Serious alias of :func:`numbers`.
tensor = numbers
#: Serious alias of :func:`random`.
randn = random
#: Serious alias of :func:`same_luck`.
seed = same_luck
