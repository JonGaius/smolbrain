"""Graphs (chapter 16): from_graph, ask_the_neighbors, the school."""

import warnings
from pathlib import Path

import numpy as np
import pytest

import smolbrain as sb
from smolbrain.data.graph import Points
from smolbrain.layers.graph import linked


def _triangle_and_line() -> sb.GraphData:
    # Points 0, 1, 2 are friends with each other; 3 and 4 only with each other.
    points = [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
    links = [(0, 1), (1, 2), (2, 0), (3, 4)]
    return sb.from_graph(points, links, ["a", None, "a", "b", None], name="tiny")


def test_a_graph_dataset_holds_the_points_with_an_answer() -> None:
    tiny = _triangle_and_line()
    assert len(tiny) == 3
    assert tiny.rows == [0, 2, 3]
    assert tiny.choices == ["a", "b"]
    assert tiny.right_answers() == ["a", "a", "b"]
    assert tiny.graph.count == 5
    assert tiny.graph.neighbors(1) == [0, 2]
    assert repr(tiny.graph) == "graph(5 points, 4 links)"
    assert "3 of the 5 points" in repr(tiny)
    assert isinstance(tiny.inputs, Points)
    assert tiny.inputs.tolist()[2] == [0.0, 1.0]
    # Each point listens to itself and its neighbors, the same share each.
    assert tiny.graph.mix.tolist()[3] == [0.0, 0.0, 0.0, 0.5, 0.5]
    picked = tiny.pick([2])
    assert picked.rows == [3]
    assert picked.graph is tiny.graph
    assert picked.inputs.pick_rows(np.array([0])).rows == [3]  # type: ignore[attr-defined]


def test_from_graph_explains_what_is_wrong() -> None:
    with pytest.raises(sb.BadDataError, match="doesn't exist"):
        sb.from_graph([[1.0], [2.0]], [(0, 5)], ["a", "b"])
    with pytest.raises(sb.BadDataError, match="one answer per point"):
        sb.from_graph([[1.0], [2.0]], [], ["a"])
    with pytest.raises(sb.BadDataError, match="no answer at all"):
        sb.from_graph([[1.0], [2.0]], [], [None, None])
    with pytest.raises(sb.WrongShapeError, match="one row of numbers per point"):
        sb.from_graph([1.0, 2.0], [], ["a", "b"])
    numbers = sb.from_graph([[1.0], [2.0]], [(0, 1)], [0.5, None])
    assert numbers.choices is None
    assert numbers.answers.tolist() == [0.5]


def test_ask_the_neighbors_averages_then_thinks() -> None:
    layer = sb.ask_the_neighbors(3, then=None)
    tiny = _triangle_and_line()
    with linked(tiny.graph.mix):
        out = layer(tiny.graph.points)
    assert out.shape == (5, 3)
    assert layer.count == 3
    assert layer.then is None
    assert repr(layer) == "ask_the_neighbors(3, then=None)"
    assert sb.GCNConv is sb.AskTheNeighbors
    with pytest.raises(sb.WrongThingError, match="aren't points of a graph"):
        layer(sb.zeros(5, 2))
    with linked(tiny.graph.mix), pytest.raises(sb.WrongShapeError, match="one row per point"):
        layer(sb.zeros(4, 2))


def test_friends_help_guess_the_club() -> None:
    school = sb.datasets.school(120)
    assert len(school) == 120
    assert school.columns is not None
    assert len(school.columns) == 12
    sb.same_luck(0)
    learn, later = sb.split(school, keep_for_later=0.5)
    assert isinstance(learn, sb.GraphData)
    assert learn.graph is school.graph  # hiding answers, not points
    scores = {}
    firsts: list[tuple[str, sb.Layer | int]] = [
        ("alone", 16),
        ("friends", sb.ask_the_neighbors(16)),
    ]
    for name, first in firsts:
        sb.same_luck(0)
        bro = sb.Brain(name)
        bro.thinks_with(first, sb.ask_the_neighbors(16) if name == "friends" else 16)
        history = bro.be_wrong_less(learn, times=60, check_with=later, quiet=True)
        assert history.check_losses
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sb.MemorizedItWarning)  # alone, it memorizes
            scores[name] = bro.prove_it(later, quiet=True).score or 0.0
        assert len(bro.guess(later)) == len(later)
        assert bro.how_wrong(later) > 0
    assert scores["friends"] > scores["alone"] + 0.2
    with pytest.raises(sb.BadDataError, match="from 8"):
        sb.datasets.school(3)


def test_graph_brains_are_kept_and_opened(tmp_path: Path) -> None:
    tiny = _triangle_and_line()
    bro = sb.Brain("friends")
    bro.thinks_with(sb.make_it_fair(), sb.ask_the_neighbors(4))
    bro.be_wrong_less(tiny, times=3, quiet=True)
    again = sb.open(bro.keep(tmp_path / "friends.smol", quiet=True))
    assert again.guess(tiny) == bro.guess(tiny)
