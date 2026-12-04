"""``Layer``: the base class of every layer.

A layer is a building block of a brain: numbers go in, numbers come out.
Most layers also hold numbers of their own, which they learn: their *weights*.

To make your own layer, write one method, ``think(x)``::

    class Doubler(sb.Layer):
        def think(self, x):
            return x * 2

smolbrain does the rest: calling the layer like a function, finding the numbers
it can learn, and clearing their blame.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from smolbrain.core import Numbers

__all__ = ["Layer", "is_learning", "learning_mode"]

_learning = False


@contextmanager
def learning_mode() -> Iterator[None]:
    """While inside, layers know the brain is learning (and not just answering).

    A few layers behave differently while learning: ``forget_on_purpose`` only
    forgets during learning. ``be_wrong_less`` turns this on by itself.
    """
    global _learning
    before, _learning = _learning, True
    try:
        yield
    finally:
        _learning = before


def is_learning() -> bool:
    """True inside :func:`learning_mode`."""
    return _learning


class Layer:
    """A building block of a brain: numbers go in, numbers come out."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Keep the fun name and the serious name pointing to the same method,
        # whichever one the subclass wrote.
        if "think" in cls.__dict__:
            cls.forward = cls.think
        elif "forward" in cls.__dict__:
            cls.think = cls.forward  # type: ignore[method-assign]

    def think(self, x: Numbers) -> Numbers:
        """What the layer does to its input. Every layer writes its own."""
        raise NotImplementedError(
            f"{type(self).__name__} doesn't know how to think yet: give it a think(self, x) method."
        )

    #: Serious alias of :meth:`think`.
    forward = think

    def __call__(self, x: Numbers) -> Numbers:
        return self.think(x)

    def learnable(self) -> list[Numbers]:
        """Every number this layer can learn, including those of the layers inside it.

        It looks through the layer's attributes for ``Numbers`` made with
        ``blame_me=True``, and for other layers (alone, or in lists and dicts).
        """
        found: list[Numbers] = []
        seen: set[int] = set()

        def visit(value: object) -> None:
            if id(value) in seen:
                return
            if isinstance(value, Numbers):
                if value.blame_me:
                    seen.add(id(value))
                    found.append(value)
            elif isinstance(value, Layer):
                seen.add(id(value))
                for attribute in vars(value).values():
                    visit(attribute)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)
            elif isinstance(value, dict):
                for item in value.values():
                    visit(item)

        visit(self)
        return found

    def get_to_know(self, inputs: Numbers) -> None:
        """Look at all the training data once, before learning starts.

        Most layers have nothing to do here. A few, like ``make_it_fair``, need
        to see the whole data first (to learn the usual size of each column).
        ``be_wrong_less`` calls it for you.
        """

    def forget_blame(self) -> None:
        """Clear the blame of every number this layer can learn."""
        for number in self.learnable():
            number.forget_blame()

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    #: Serious alias of :meth:`learnable`.
    parameters = learnable
    #: Serious alias of :meth:`forget_blame`.
    zero_grad = forget_blame
    #: Serious alias of :meth:`get_to_know` (as in Keras).
    adapt = get_to_know
