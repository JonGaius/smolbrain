"""``ask_the_neighbors``: a layer for points linked to each other (chapter 16).

Some data isn't a list of separate examples, but points linked together: people
and who's friends with whom, web pages and their links, atoms and their bonds.
A point says something about itself, and its links say something more: your
friends tell a lot about you.

``ask_the_neighbors`` lets every point mix what it knows with what its neighbors
know: each point takes the average of itself and its neighbors, then a layer of
neurons works on that average. Two of these layers, and each point hears from
the friends of its friends.

The links come from the data (``sb.from_graph``): while a brain thinks about a
graph, it tells this layer who is linked to whom, with :func:`linked`.

Its serious name is a *graph convolution* (``GCNConv``, ``GraphConv``): this is
the mean version, the simplest one.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from smolbrain.core import Numbers
from smolbrain.errors import WrongShapeError, WrongThingError
from smolbrain.layers.activations import ignore_negatives
from smolbrain.layers.base import Layer
from smolbrain.layers.dense import Activation, Neurons

__all__ = ["AskTheNeighbors", "GCNConv", "GraphConv", "ask_the_neighbors", "linked"]

_mix: Numbers | None = None


@contextmanager
def linked(mix: Numbers) -> Iterator[None]:
    """While inside, ``ask_the_neighbors`` layers know who is linked to whom.

    ``mix`` is a (points, points) table: row ``i`` says how much point ``i`` listens
    to each point (itself and its neighbors, the same share each). ``sb.Brain`` does
    this by itself when it thinks about a graph.
    """
    global _mix
    before, _mix = _mix, mix
    try:
        yield
    finally:
        _mix = before


class AskTheNeighbors(Layer):
    """Each point averages itself with its neighbors, then ``count`` neurons.

    Make one with ``sb.ask_the_neighbors()``.
    """

    def __init__(self, count: int, *, then: Activation | None = ignore_negatives) -> None:
        self.neurons = Neurons(count, then=then)

    @property
    def count(self) -> int:
        return self.neurons.count

    @property
    def then(self) -> Activation | None:
        return self.neurons.then

    def think(self, x: Numbers) -> Numbers:
        mix = _mix
        if mix is None:
            raise WrongThingError(
                "ask_the_neighbors() needs to know who is linked to whom, but these "
                "examples aren't points of a graph.",
                try_this="learn from a graph: sb.from_graph(points, links, answers), "
                "or sb.datasets.school()",
            )
        if len(x.shape) != 2 or x.shape[0] != mix.shape[0]:
            raise WrongShapeError(
                f"ask_the_neighbors() expects one row per point of the graph, "
                f"{mix.shape[0]} rows. got shape {x.shape}.",
                try_this="put it before layers that mix the points together",
            )
        return self.neurons(mix @ x)

    def __repr__(self) -> str:
        then = getattr(self.then, "__name__", repr(self.then))
        return f"ask_the_neighbors({self.count}, then={then})"


def ask_the_neighbors(count: int, *, then: Activation | None = ignore_negatives) -> AskTheNeighbors:
    """A layer where each point of a graph mixes what it knows with what its neighbors know.

    Each point takes the average of itself and the points it's linked to, then
    ``count`` neurons (with ``then``, ``ignore_negatives`` by default) work on that.
    Needs a graph: ``sb.from_graph()``.
    """
    return AskTheNeighbors(count, then=then)


#: Serious aliases of :class:`AskTheNeighbors`.
GCNConv = GraphConv = AskTheNeighbors
