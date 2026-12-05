"""Brains that copy themselves (chapter 15): itself, unshrink, fuzzy_middle, dream."""

from pathlib import Path

import numpy as np
import pytest

import smolbrain as sb
from smolbrain.layers.base import also_wrong_by, learning_mode, taken_costs


def _pictures(count: int = 64, size: int = 8) -> sb.Dataset:
    """Little pictures: a bright square somewhere, in [0, 1]. Answers: which half it's in."""
    sb.same_luck(0)
    luck = np.random.default_rng(0)
    images = np.zeros((count, size, size), np.float32)
    halves = []
    for i in range(count):
        row, col = luck.integers(0, size - 3, 2)
        images[i, row : row + 3, col : col + 3] = 1.0
        halves.append("left" if col < size // 2 - 1 else "right")
    return sb.from_lists(sb.numbers(images), halves, name="squares")


def _copier(*middle: sb.Layer | int) -> sb.Brain:
    bro = sb.Brain("copier")
    bro.thinks_with(sb.flatten(), 32, *(middle or (4,)), 32)
    bro.answers(sb.itself())
    return bro


def test_a_brain_learns_to_copy_its_input() -> None:
    data = _pictures()
    bro = _copier()
    history = bro.be_wrong_less(data, times=30, quiet=True)
    assert history.last < history.first / 2
    copies = bro.copies_of(data.pick(range(3)))
    assert copies.inputs.shape == (3, 8, 8)
    assert copies.name == "copies of squares"
    assert copies.right_answers() == data.pick(range(3)).right_answers()
    assert copies.inputs.data.min() >= 0
    assert copies.inputs.data.max() <= 1
    assert bro.how_wrong(data) < history.first
    assert bro.how_wrong(data.inputs) == pytest.approx(bro.how_wrong(data))
    guess = bro.guess(data.example(0))
    assert len(guess) == 8
    assert len(guess[0]) == 8
    assert "784" not in bro.why()
    assert "64 neurons with squash01" in bro.why()


def test_numbers_that_are_not_pixels_are_copied_as_they_are() -> None:
    sb.same_luck(1)
    rows = sb.randn(40, 5) * 3
    bro = sb.Brain("columns")
    bro.thinks_with(8, 2, 8)
    bro.answers(sb.itself())
    bro.be_wrong_less(rows, times=5, quiet=True)
    assert bro.output is not None
    assert bro.output.then is None
    assert bro.copies_of(sb.from_lists(rows, [0.0] * 40)).inputs.shape == (40, 5)


def test_copying_has_no_right_or_wrong() -> None:
    data = _pictures(16)
    bro = _copier()
    bro.be_wrong_less(data, times=1, quiet=True)
    for method in (bro.prove_it, bro.worst_guesses):
        with pytest.raises(sb.WrongThingError, match="only more or less close"):
            method(data)
    assert bro.output is not None
    with pytest.raises(sb.WrongShapeError, match="copies examples of shape"):
        bro.output.sees((4, 4))
    other = sb.Brain("chooser")
    other.answers(sb.one_of(2))
    with pytest.raises(sb.WrongThingError, match="copies itself"):
        other.copies_of(data)
    with pytest.raises(sb.WrongThingError, match="needs a dataset"):
        bro.copies_of(data.inputs)  # type: ignore[arg-type]


def test_a_copier_that_never_learned_says_so() -> None:
    bro = _copier()
    with pytest.raises(sb.WrongShapeError, match="doesn't know yet"):
        bro.output.last_layer()(sb.zeros(1, 4))  # type: ignore[union-attr]


def test_unshrink_makes_squares_and_shares_the_blame() -> None:
    x = sb.numbers([[[1.0, 2.0], [3.0, 4.0]]], blame_me=True)
    bigger = sb.unshrink(2)(x)
    assert bigger.tolist() == [
        [[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]],
    ]
    bigger.sum().find_who_to_blame()
    assert x.blame is not None
    assert x.blame.tolist() == [[[4, 4], [4, 4]]]
    assert sb.unshrink(3)(sb.ones(2, 2, 2, 5)).shape == (2, 6, 6, 5)
    assert repr(sb.unshrink()) == "unshrink(2)"
    assert sb.Upsample is sb.Unshrink
    with pytest.raises(sb.WrongShapeError):
        sb.unshrink(0)


def test_pixel_by_pixel_copies_after_pattern_finders() -> None:
    data = _pictures(16)
    bro = sb.Brain("drawer")
    bro.thinks_with(
        sb.pattern_finder(4, keep_size=True),
        sb.shrink(2),
        sb.unshrink(2),
        sb.pattern_finder(4, keep_size=True),
    )
    bro.answers(sb.itself())
    bro.be_wrong_less(data, times=2, quiet=True)
    assert bro.output is not None
    assert getattr(bro.output, "per_pixel", None) is True
    assert bro.answer_layer is not None
    assert bro.answer_layer.count == 1
    assert bro.copies_of(data).inputs.shape == (16, 8, 8)


def test_fuzzy_middle_is_fuzzy_only_while_learning() -> None:
    sb.same_luck(2)
    middle = sb.fuzzy_middle(3)
    x = sb.randn(5, 6)
    assert np.array_equal(middle(x).data, middle(x).data)  # answering: the average
    taken_costs()
    with learning_mode():
        first, second = middle(x), middle(x)
    assert not np.array_equal(first.data, second.data)
    costs = taken_costs()
    assert len(costs) == 2
    assert all(cost.item() >= 0 for cost in costs)
    assert taken_costs() == []
    also_wrong_by(sb.numbers(1.0))  # not learning: nothing is added
    assert taken_costs() == []
    assert repr(middle) == "fuzzy_middle(3)"
    assert sb.Reparameterize is sb.FuzzyMiddle
    with pytest.raises(sb.WrongShapeError, match="at least 1"):
        sb.fuzzy_middle(0)
    with pytest.raises(sb.WrongShapeError, match="put sb\\.flatten"):
        middle(sb.zeros(2, 3, 3))


def test_a_fuzzy_brain_dreams() -> None:
    data = _pictures()
    dreamer = _copier(sb.fuzzy_middle(2))
    dreamer.be_wrong_less(data, times=10, quiet=True)
    dreams = dreamer.dream(5)
    assert dreams.inputs.shape == (5, 8, 8)
    assert dreams.name == "dreams"
    assert dreams.right_answers() == ["dream"] * 5
    assert dreamer.sample is not None
    assert "dreamed 5 examples" in dreamer.why()
    with pytest.raises(sb.WrongShapeError, match="at least 1"):
        dreamer.dream(0)


def test_dreaming_needs_a_fuzzy_middle_that_learned() -> None:
    with pytest.raises(sb.WrongThingError, match="no fuzzy middle"):
        _copier().dream()
    with pytest.raises(sb.NoDataError, match="never learned"):
        _copier(sb.fuzzy_middle(2)).dream()


def test_copiers_and_dreamers_are_kept_and_opened(tmp_path: Path) -> None:
    data = _pictures(32)
    dreamer = _copier(sb.fuzzy_middle(2))
    dreamer.be_wrong_less(data, times=3, quiet=True)
    file = dreamer.keep(tmp_path / "dreamer.smol", quiet=True)
    again = sb.open(file)
    assert np.allclose(again.copies_of(data).inputs.data, dreamer.copies_of(data).inputs.data)
    sb.same_luck(5)
    first = dreamer.dream(3).inputs.data
    sb.same_luck(5)
    assert np.allclose(again.dream(3).inputs.data, first)

    drawer = sb.Brain("drawer")
    drawer.thinks_with(sb.pattern_finder(2, keep_size=True), sb.shrink(2), sb.unshrink(2))
    drawer.answers(sb.itself())
    drawer.be_wrong_less(data, times=1, quiet=True)
    opened = sb.open(drawer.keep(tmp_path / "drawer.smol", quiet=True))
    assert np.allclose(opened.copies_of(data).inputs.data, drawer.copies_of(data).inputs.data)

    unlearned = _copier()
    assert sb.open(unlearned.keep(tmp_path / "new.smol", quiet=True)).output is not None
