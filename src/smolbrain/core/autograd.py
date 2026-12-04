"""Autograd: figuring out who to blame.

Every time two ``Numbers`` are combined, the result remembers where it came from
(its *parents*) and how to pass blame back to them (its *backward rule*). Chained
together, these memories form a graph: from the inputs, through every operation,
down to the loss.

``loss.find_who_to_blame()`` walks that graph backwards. Starting from the loss, each
number hands its parents their share of the blame. At the end, every number made
with ``blame_me=True`` knows how much it contributed to the error: that is its
gradient, stored in ``.blame``.

This module holds the two pieces that are not about any single operation:

- ``no_blame()``: a switch to stop recording the graph;
- ``walk_backwards()``: the order in which blame must flow.

Dictionary, section 1.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smolbrain.core.tensor import Numbers

__all__ = ["blame_is_on", "no_blame", "no_grad", "walk_backwards"]

_blame_is_on = True


def blame_is_on() -> bool:
    """Whether new calculations are being recorded for ``find_who_to_blame()``."""
    return _blame_is_on


@contextmanager
def no_blame() -> Iterator[None]:
    """Calculate without recording anything. Faster, and uses less memory.

    Use it when you only want answers, not gradients (for example, when testing
    a trained brain)::

        with sb.no_blame():
            guess = w * x
    """
    global _blame_is_on
    previous = _blame_is_on
    _blame_is_on = False
    try:
        yield
    finally:
        _blame_is_on = previous


#: Serious alias of :func:`no_blame`.
no_grad = no_blame


def walk_backwards(root: Numbers) -> list[Numbers]:
    """Every number that led to ``root``, each one listed after its parents.

    Read the list from the end and you get the order blame must flow in: a number
    only passes blame back once it has received all of its own.

    (This is a *topological sort*. It uses an explicit stack instead of recursion,
    so very deep graphs don't hit Python's recursion limit.)
    """
    order: list[Numbers] = []
    visited: set[int] = set()
    stack: list[tuple[Numbers, bool]] = [(root, False)]

    while stack:
        node, parents_done = stack.pop()
        if parents_done:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))
        for parent in node._parents:
            if id(parent) not in visited:
                stack.append((parent, False))

    return order
