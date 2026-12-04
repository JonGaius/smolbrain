"""``make_it_fair``: put every column on the same scale.

A house has 3 bedrooms and costs 300,000. If both numbers go into a brain as they
are, the price is 100,000 times bigger, and it gets 100,000 times more blame: the
brain spends all its effort on the big column and ignores the small one.

``make_it_fair`` fixes that. It learns, once, the average and the usual spread of
each column of the training data. Then it moves every column around 0, with a
spread of 1: "2 bedrooms" and "a lot cheaper than average" become numbers of the
same size.

Because the layer *remembers* the scale, the brain can be given raw numbers later,
in ``bro.guess()``, and they get the same treatment.
"""

from __future__ import annotations

from smolbrain.backend import get_backend
from smolbrain.core import Numbers, no_blame
from smolbrain.errors import NoDataError
from smolbrain.layers.base import Layer

__all__ = ["MakeItFair", "Normalization", "make_it_fair"]


class MakeItFair(Layer):
    """Puts each column around 0, with a spread of 1. Make one with ``sb.make_it_fair()``."""

    def __init__(self, *, fill_missing: bool = False) -> None:
        self.fill_missing = fill_missing
        #: The average of each column, learned by :meth:`get_to_know`.
        self.average: Numbers | None = None
        #: The usual distance from the average, for each column.
        self.spread: Numbers | None = None

    def get_to_know(self, inputs: Numbers) -> None:
        """Learn the average and the spread of each column, ignoring missing values."""
        if self.average is not None:
            return  # learned once, kept forever: test data must get the same treatment
        backend = get_backend()
        with no_blame():
            missing = backend.is_missing(inputs.data)
            present = Numbers(backend.where(missing, 0.0, 1.0), dtype=inputs.dtype)
            values = Numbers(backend.where(missing, 0.0, inputs.data), dtype=inputs.dtype)
            count = present.sum(axis=0)
            average = values.sum(axis=0) / count
            squares = ((values - average) * present) ** 2
            spread = (squares.sum(axis=0) / count) ** 0.5
        # A column that never changes has a spread of 0: keep it as it is, centered.
        self.average = average
        self.spread = Numbers(backend.where(spread.data == 0, 1.0, spread.data), dtype=inputs.dtype)

    def think(self, x: Numbers) -> Numbers:
        if self.average is None or self.spread is None:
            raise NoDataError(
                "make_it_fair() doesn't know the scale yet: it hasn't seen the training data.",
                try_this="put it in a sb.Brain and train it, or call layer.get_to_know(inputs)",
            )
        if self.fill_missing:
            # A missing value becomes the average, so after scaling it's exactly 0.
            backend = get_backend()
            filled = backend.where(backend.is_missing(x.data), self.average.data, x.data)
            x = Numbers(filled, dtype=x.dtype)
        return (x - self.average) / self.spread

    def __repr__(self) -> str:
        return "make_it_fair(fill_missing=True)" if self.fill_missing else "make_it_fair()"


def make_it_fair(*, fill_missing: bool = False) -> MakeItFair:
    """A layer that puts every column on the same scale. Put it first.

    ``fill_missing=True`` also replaces missing values with the column's average.
    Its serious name is *normalization*.
    """
    return MakeItFair(fill_missing=fill_missing)


#: Serious alias of :class:`MakeItFair` (as in Keras).
Normalization = MakeItFair
