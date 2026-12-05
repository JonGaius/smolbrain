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

import difflib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from smolbrain.core import Numbers
from smolbrain.errors import NotFoundError, WrongShapeError

__all__ = ["Layer", "also_wrong_by", "is_learning", "learning_mode", "taken_costs"]

_learning = False
_costs: list[Numbers] = []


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


def also_wrong_by(cost: Numbers) -> None:
    """A layer adds a cost of its own to the judge's, while learning (chapter 15).

    ``cost`` is one number for the whole bite, already averaged over its examples.
    ``fuzzy_middle`` uses it to stay fuzzy. Outside learning, it does nothing.
    """
    if _learning:
        _costs.append(cost)


def taken_costs() -> list[Numbers]:
    """The costs added with :func:`also_wrong_by` since the last call, and forget them."""
    taken = list(_costs)
    _costs.clear()
    return taken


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

    def what_it_knows(self) -> dict[str, Numbers]:
        """Every number this layer holds, with a name that says where it is.

        ``{"layers.1.weights": ..., "layers.1.biases": ...}``: the attribute names,
        joined with dots, and positions in lists. Unlike :meth:`learnable`, it also
        holds the numbers that aren't learned by blame (like ``make_it_fair``'s
        averages). Attributes starting with ``_`` are left out: they're private.
        """
        found: dict[str, Numbers] = {}
        seen: set[int] = set()

        def visit(value: object, name: str) -> None:
            if id(value) in seen:
                return
            if isinstance(value, Numbers):
                seen.add(id(value))
                found[name] = value
            elif isinstance(value, Layer):
                seen.add(id(value))
                for attribute, inside in vars(value).items():
                    if not attribute.startswith("_"):
                        visit(inside, _join(name, attribute))
            elif isinstance(value, (list, tuple)):
                for position, item in enumerate(value):
                    visit(item, _join(name, str(position)))
            elif isinstance(value, dict):
                for key, item in value.items():
                    visit(item, _join(name, str(key)))

        visit(self, "")
        return found

    def remember(
        self, known: Mapping[str, Numbers], *, learns: set[str] | frozenset[str] | None = None
    ) -> None:
        """Put back numbers from :meth:`what_it_knows`, in the same places.

        Every number of the layer must be there, with the same shape. ``learns``
        says which ones get ``blame_me=True`` when the layer doesn't have them yet
        (layers built on first use): by default, all of them.
        """
        mine = self.what_it_knows()
        unknown = [name for name in known if name not in mine and not _empty_slot(self, name)]
        if unknown:
            close = difflib.get_close_matches(unknown[0], list(mine), n=1)
            raise NotFoundError(
                f'this layer has no number called "{unknown[0]}".'
                + (f' did you mean "{close[0]}"?' if close else ""),
                try_this="the numbers must come from the same kind of layer, built the same way",
            )
        missing = [name for name in mine if name not in known]
        if missing:
            raise NotFoundError(
                f'the numbers to remember don\'t have "{missing[0]}"'
                + (f", and {len(missing) - 1} more." if len(missing) > 1 else "."),
                try_this="the numbers must come from the same kind of layer, built the same way",
            )
        for name, numbers in known.items():
            before = mine.get(name)
            if before is not None and before.shape != numbers.shape:
                raise WrongShapeError(
                    f'"{name}" has the shape {before.shape} here, but {numbers.shape} in what '
                    "you're putting back.",
                    try_this="build the layer with the same sizes as the one that was kept",
                )
            learn = before.blame_me if before is not None else learns is None or name in learns
            _put(self, name, Numbers(numbers.data, dtype=numbers.dtype, blame_me=learn))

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
    #: Serious alias of :meth:`what_it_knows` (as in PyTorch).
    state_dict = what_it_knows
    #: Serious alias of :meth:`remember` (as in PyTorch).
    load_state_dict = remember


def _join(before: str, after: str) -> str:
    return f"{before}.{after}" if before else after


def _empty_slot(layer: Layer, name: str) -> bool:
    """True if ``name`` leads to an attribute that exists but holds nothing yet (``None``)."""
    try:
        holder, last = _holder(layer, name)
    except (AttributeError, IndexError, KeyError, ValueError, TypeError):
        return False
    return isinstance(holder, Layer) and last in vars(holder) and vars(holder)[last] is None


def _holder(layer: Layer, name: str) -> tuple[Any, str]:
    """The object that holds the last part of ``name``, and that last part."""
    *path, last = name.split(".")
    value: Any = layer
    for part in path:
        if isinstance(value, Layer):
            value = vars(value)[part]
        elif isinstance(value, (list, tuple)):
            value = value[int(part)]
        else:
            value = value[part]
    return value, last


def _put(layer: Layer, name: str, numbers: Numbers) -> None:
    holder, last = _holder(layer, name)
    if isinstance(holder, Layer):
        setattr(holder, last, numbers)
    elif isinstance(holder, list):
        holder[int(last)] = numbers
    else:
        holder[last] = numbers
