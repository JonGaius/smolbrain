"""``from_graph``: points, and who is linked to whom (chapter 16).

A graph is points (people, pages, atoms...), each with its own numbers, and
links between them. The brain learns the answers of some points, and guesses
the others: who's in which club, from what each one likes *and* who their
friends are.

A graph dataset is a dataset like the others: its examples are the points whose
answers we know. But each example remembers the whole graph it belongs to, so
that the brain can look at the neighbors. Splitting it keeps the whole graph:
it hides some answers, not some points.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from smolbrain.backend import get_backend
from smolbrain.core import Numbers
from smolbrain.data.dataset import Dataset
from smolbrain.errors import BadDataError, WrongShapeError

__all__ = ["Graph", "GraphData", "Points", "from_graph"]


class Graph:
    """Every point of a graph, and how much each one listens to each other one."""

    def __init__(self, points: Numbers, links: list[tuple[int, int]]) -> None:
        count = points.shape[0]
        for a, b in links:
            if not (0 <= a < count and 0 <= b < count):
                raise BadDataError(
                    f"the link ({a}, {b}) goes to a point that doesn't exist: there are "
                    f"{count} points, numbered 0 to {count - 1}.",
                    try_this="links are pairs of point numbers, counting from 0",
                )
        #: The numbers of every point, one row each.
        self.points = points
        #: Every link, once each way: (a, b) and (b, a).
        self.links = sorted(
            {(a, b) for a, b in links if a != b} | {(b, a) for a, b in links if a != b}
        )
        backend = get_backend()
        table = backend.to_python(backend.zeros((count, count), "float32"))
        for i in range(count):
            table[i][i] = 1.0  # each point listens to itself too
        for a, b in self.links:
            table[a][b] = 1.0
        # Each row adds up to 1: the same share for itself and each neighbor.
        #: (points, points): row i is how much point i listens to each point.
        self.mix = Numbers([[value / sum(row) for value in row] for row in table])

    @property
    def count(self) -> int:
        """How many points."""
        return self.points.shape[0]

    def neighbors(self, point: int) -> list[int]:
        """The points linked to ``point``."""
        return [b for a, b in self.links if a == point]

    def __repr__(self) -> str:
        return f"graph({self.count:,} points, {len(self.links) // 2:,} links)"


class Points(Numbers):
    """Some points of a graph: their numbers, and the graph they belong to.

    ``sb.Brain`` sees the graph, thinks about every point at once (so each one can
    hear from its neighbors), and keeps the rows of these points.
    """

    graph: Graph
    rows: list[int]

    @classmethod
    def of(cls, graph: Graph, rows: list[int]) -> Points:
        backend = get_backend()
        data = backend.take(graph.points.data, backend.array(rows, "int64"))
        made = cls(data, dtype=graph.points.dtype)
        made.graph = graph
        made.rows = list(rows)
        return made

    def pick_rows(self, positions: Any) -> Points:
        """Some of these points (by their place here), still in their graph."""
        backend = get_backend()
        picked = backend.to_python(backend.array(positions, "int64"))
        return Points.of(self.graph, [self.rows[int(i)] for i in picked])


class GraphData(Dataset):
    """A dataset of points of a graph: the points whose answers we know."""

    def __init__(self, graph: Graph, rows: list[int], answers: Numbers, **settings: Any) -> None:
        super().__init__(Points.of(graph, rows), answers, **settings)
        self.graph = graph
        self.rows = list(rows)

    def pick(self, rows: Sequence[int] | Any) -> GraphData:
        backend = get_backend()
        order = rows if not isinstance(rows, (list, tuple)) else backend.array(rows, "int64")
        positions = [int(i) for i in backend.to_python(backend.array(order, "int64"))]
        return GraphData(
            self.graph,
            [self.rows[i] for i in positions],
            Numbers(backend.take(self.answers.data, order), dtype=self.answers.dtype),
            name=self.name,
            columns=self.columns,
            answer_name=self.answer_name,
            choices=self.choices,
            answers_are_numbers=self.answers_are_numbers,
        )

    def __repr__(self) -> str:
        return (
            f'GraphData("{self.name}": {len(self):,} of the {self.graph.count:,} points of a '
            f"graph with {len(self.graph.links) // 2:,} links, answers {self.answer_words})"
        )


def from_graph(
    points: object,
    links: Sequence[tuple[int, int]],
    answers: Sequence[Any],
    *,
    name: str = "graph",
    columns: Sequence[str] | None = None,
) -> GraphData:
    """A dataset from a graph: the points' numbers, the links, and the answers we know.

    - ``points``: one row of numbers per point.
    - ``links``: pairs of point numbers, ``(0, 3)``: point 0 and point 3 are linked
      (both ways).
    - ``answers``: one per point; ``None`` for the points whose answer we don't know.
      Names become choices, as in ``sb.from_lists``.

    The examples are the points with an answer. Their neighbors without one still
    count: the brain hears from them.
    """
    found = points if isinstance(points, Numbers) else Numbers(points)
    if len(found.shape) != 2:
        raise WrongShapeError(
            f"from_graph() needs one row of numbers per point, got shape {found.shape}.",
            try_this="points = [[1, 0, 3], [0, 2, 1], ...]",
        )
    answer_list = list(answers)
    if len(answer_list) != found.shape[0]:
        raise BadDataError(
            f"from_graph() needs one answer per point: got {found.shape[0]} points and "
            f"{len(answer_list)} answers.",
            try_this="None for the points whose answer you don't know",
        )
    graph = Graph(found, [(int(a), int(b)) for a, b in links])
    rows = [i for i, answer in enumerate(answer_list) if answer is not None]
    known = [answer_list[i] for i in rows]
    if not rows:
        raise BadDataError(
            "from_graph() got no answer at all: there's nothing to learn from.",
            try_this="give the answers you know, and None for the others",
        )
    settings: dict[str, Any] = {"name": name, "columns": columns}
    if all(isinstance(answer, str) for answer in known):
        choices = sorted(set(known))
        return GraphData(
            graph, rows, Numbers([choices.index(a) for a in known]), choices=choices, **settings
        )
    return GraphData(graph, rows, Numbers(known), **settings)
