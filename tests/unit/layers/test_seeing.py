"""Layers that see (chapter 8): pattern_finder, shrink, mess_with_it."""

import math
from typing import Any

import pytest

import smolbrain as sb
from smolbrain.layers import is_learning, learning_mode

# ---------------------------------------------------------------- pattern_finder


def test_pattern_finder_gives_one_map_per_pattern() -> None:
    layer = sb.pattern_finder(4)
    out = layer(sb.ones(2, 28, 28))
    assert out.shape == (2, 26, 26, 4)
    assert layer.weights is not None
    assert layer.weights.shape == (3, 3, 1, 4)
    assert layer.inputs == 1
    assert len(layer.learnable()) == 2


def test_pattern_finder_reads_colors_and_maps() -> None:
    layer = sb.pattern_finder(5, size=5, inputs=3)
    assert layer.inputs == 3
    assert layer(sb.ones(1, 10, 12, 3)).shape == (1, 6, 8, 5)


def test_keep_size_and_step() -> None:
    assert sb.pattern_finder(2, keep_size=True)(sb.ones(1, 9, 9)).shape == (1, 9, 9, 2)
    assert sb.pattern_finder(2, step=2)(sb.ones(1, 9, 9)).shape == (1, 4, 4, 2)
    assert sb.pattern_finder(2, step=2, keep_size=True)(sb.ones(1, 9, 9)).shape == (1, 5, 5, 2)


def test_pattern_finder_measures_how_much_each_square_looks_like_the_pattern() -> None:
    layer = sb.pattern_finder(1, size=2, inputs=1, then=None)
    assert layer.weights is not None
    assert layer.biases is not None
    layer.weights.data[:] = [[[[1.0]], [[0.0]]], [[[0.0]], [[-1.0]]]]  # top-left minus bottom-right
    layer.biases.data[:] = [0.5]
    image = sb.numbers([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
    assert layer(image).reshape(2, 2).tolist() == [[-3.5, -3.5], [-3.5, -3.5]]


def test_pattern_finder_ignores_negatives_by_default() -> None:
    layer = sb.pattern_finder(1, size=1, inputs=1)
    assert layer.weights is not None
    layer.weights.data[:] = -1.0
    assert layer(sb.ones(1, 2, 2)).tolist() == [[[[0.0], [0.0]], [[0.0], [0.0]]]]


def test_pattern_finder_blame_matches_a_small_nudge() -> None:
    sb.same_luck(3)
    layer = sb.pattern_finder(2, size=3, step=2, keep_size=True, then=None)
    image = sb.random(1, 5, 5, 2)
    loss = (layer(image) ** 2).sum()
    loss.find_who_to_blame()
    assert layer.weights is not None
    blame = float(layer.weights.blame[1, 2, 0, 1])
    nudge = 1e-2
    layer.weights.data[1, 2, 0, 1] += nudge
    up = (layer(image) ** 2).sum().item()
    layer.weights.data[1, 2, 0, 1] -= 2 * nudge
    down = (layer(image) ** 2).sum().item()
    assert blame == pytest.approx((up - down) / (2 * nudge), rel=1e-2)


def test_pattern_finder_checks_what_it_gets() -> None:
    with pytest.raises(sb.WrongShapeError, match="looks at images"):
        sb.pattern_finder(4)(sb.ones(3, 8))
    layer = sb.pattern_finder(4, inputs=3)
    with pytest.raises(sb.WrongShapeError, match="built for images with 3 map"):
        layer(sb.ones(1, 8, 8))
    with pytest.raises(sb.WrongShapeError, match="don't fit"):
        sb.pattern_finder(4, size=5)(sb.ones(1, 3, 3))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"count": 0}, "count=0"),
        ({"count": 4, "size": 0}, "size=0"),
        ({"count": 4, "step": 1.5}, "step=1.5"),
        ({"count": True}, "count=True"),
        ({"count": 4, "size": 2, "keep_size": True}, "odd size"),
    ],
)
def test_pattern_finder_refuses_bad_sizes(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(sb.WrongShapeError, match=message):
        sb.pattern_finder(**kwargs)


def test_pattern_finder_says_what_it_is() -> None:
    assert repr(sb.pattern_finder(8)) == "pattern_finder(8, size=3, then=ignore_negatives)"
    layer = sb.pattern_finder(8, size=5, step=2, keep_size=True, inputs=3, then=None)
    assert repr(layer) == "pattern_finder(8, size=5, step=2, keep_size=True, inputs=3, then=None)"
    assert sb.Conv2d is sb.Conv2D is sb.PatternFinder


# ---------------------------------------------------------------- shrink


def test_shrink_keeps_the_biggest_of_each_square() -> None:
    image = sb.numbers([[[1.0, 5.0, 2.0, 0.0], [3.0, 4.0, 8.0, 1.0], [0.0, 0.0, 1.0, 1.0]]])
    assert sb.shrink(2)(image).tolist() == [[[5.0, 8.0]]]  # the last row is left out


def test_shrink_keeps_the_maps() -> None:
    assert sb.shrink(2)(sb.ones(2, 13, 13, 8)).shape == (2, 6, 6, 8)
    assert sb.shrink(3)(sb.ones(2, 9, 9)).shape == (2, 3, 3)


def test_shrink_blames_only_the_winners() -> None:
    image = sb.numbers([[[1.0, 5.0], [3.0, 4.0]]], blame_me=True)
    sb.shrink(2)(image).sum().find_who_to_blame()
    assert image.blame.tolist() == [[[0.0, 1.0], [0.0, 0.0]]]


def test_shrink_checks_its_size_and_images() -> None:
    with pytest.raises(sb.WrongShapeError, match="only 2 x 2"):
        sb.shrink(3)(sb.ones(1, 2, 2))
    with pytest.raises(sb.WrongShapeError, match="size=0"):
        sb.shrink(0)
    with pytest.raises(sb.WrongShapeError, match="looks at images"):
        sb.shrink(2)(sb.ones(4))
    assert repr(sb.shrink()) == "shrink(2)"
    assert sb.MaxPool2d is sb.MaxPooling2D is sb.Shrink


# ---------------------------------------------------------------- mess_with_it


def _line() -> sb.Numbers:
    """A batch of 4 images of 9 x 9, each with a vertical line in the middle."""
    rows = [[1.0 if col == 4 and 1 <= row <= 7 else 0.0 for col in range(9)] for row in range(9)]
    return sb.numbers([rows] * 4)


def test_mess_with_it_does_nothing_when_answering() -> None:
    images = _line()
    assert sb.mess_with_it()(images) is images


def test_mess_with_it_changes_images_while_learning() -> None:
    sb.same_luck(0)
    images = _line()
    with learning_mode():
        assert is_learning()
        messed = sb.mess_with_it(shift=1, rotate=0, zoom=0)(images)
    assert messed.shape == images.shape
    assert messed.tolist() != images.tolist()
    # Moving keeps the line whole, unless it goes over the edge: here it can't.
    assert [sum(sum(row) for row in image) for image in messed.tolist()] == [7.0] * 4


def test_mess_with_it_on_moves_a_line_by_whole_pixels() -> None:
    sb.same_luck(1)
    moved = sb.mess_with_it(shift=1, rotate=0, zoom=0).on(_line())
    for image in moved.tolist():
        columns = {col for row in image for col, value in enumerate(row) if value}
        assert len(columns) == 1
        assert columns <= {3, 4, 5}


def test_mess_with_it_turns_and_flips() -> None:
    sb.same_luck(2)
    turned = sb.mess_with_it(shift=0, rotate=90, zoom=0).on(_line())
    assert turned.tolist() != _line().tolist()
    picture = [[0.0, 1.0, 0.0]] * 3
    flipped = sb.mess_with_it(shift=0, rotate=0, zoom=0, flip=True).on(sb.numbers([picture] * 2))
    assert flipped.tolist() == [picture] * 2  # a centered line flipped is the same line
    corner = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    sb.same_luck(0)
    results = sb.mess_with_it(shift=0, rotate=0, zoom=0, flip=True).on(sb.numbers([corner] * 8))
    assert {tuple(image[0]) for image in results.tolist()} == {(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)}


def test_mess_with_it_zooms_around_the_middle() -> None:
    sb.same_luck(0)
    dot = [[1.0 if (row, col) == (2, 2) else 0.0 for col in range(5)] for row in range(5)]
    zoomed = sb.mess_with_it(shift=0, rotate=0, zoom=0.5).on(sb.numbers([dot]))
    assert zoomed.tolist()[0][2][2] == 1.0  # the middle stays in the middle


def test_mess_with_it_keeps_colors() -> None:
    images = sb.ones(2, 6, 6, 3)
    assert sb.mess_with_it().on(images).shape == (2, 6, 6, 3)


def test_mess_with_it_on_a_dataset_gives_a_messed_copy() -> None:
    sb.same_luck(0)
    data = sb.Dataset(_line(), sb.numbers([0, 1, 0, 1]), name="lines", choices=["a", "b"])
    messed = sb.mess_with_it(shift=3, rotate=0, zoom=0).on(data)
    assert isinstance(messed, sb.Dataset)
    assert messed is not data
    assert messed.inputs.tolist() != data.inputs.tolist()
    assert data.inputs.tolist() == _line().tolist()
    assert messed.answers is data.answers
    assert messed.choices == ["a", "b"]


def test_mess_with_it_needs_images() -> None:
    with pytest.raises(sb.WrongThingError, match="images or a dataset"):
        sb.mess_with_it().on([1, 2, 3])
    with pytest.raises(sb.WrongShapeError, match="looks at images"):
        sb.mess_with_it().on(sb.ones(3, 4))


def test_mess_with_it_goes_first() -> None:
    images = sb.numbers([[[1.0, 2.0], [3.0, 4.0]]], blame_me=True)
    with learning_mode(), pytest.raises(sb.WrongThingError, match="goes first"):
        sb.mess_with_it()(images)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"shift": -1}, "shift is a number of pixels"),
        ({"shift": 1.5}, "shift is a number of pixels"),
        ({"rotate": 200}, "rotate is an angle"),
        ({"zoom": 1}, "zoom is a share"),
        ({"shift": 0, "rotate": 0, "zoom": 0}, "nothing to mess with"),
    ],
)
def test_mess_with_it_refuses_strange_amounts(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(sb.BadDataError, match=message):
        sb.mess_with_it(**kwargs)


def test_mess_with_it_says_what_it_does() -> None:
    assert repr(sb.mess_with_it()) == "mess_with_it(shift=2, rotate=10, zoom=0.1)"
    assert repr(sb.mess_with_it(flip=True, rotate=15)) == (
        "mess_with_it(shift=2, rotate=15, zoom=0.1, flip=True)"
    )
    assert sb.augment is sb.mess_with_it
    assert sb.RandomAugment is sb.MessWithIt


# ---------------------------------------------------------------- the low floor


def test_windows_cuts_images_into_squares() -> None:
    image = sb.numbers([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]).reshape(1, 3, 3, 1)
    squares = image.windows(2)
    assert squares.shape == (1, 2, 2, 2, 2, 1)
    assert squares.reshape(4, 4).tolist()[0] == [1.0, 2.0, 4.0, 5.0]
    assert squares.reshape(4, 4).tolist()[3] == [5.0, 6.0, 8.0, 9.0]
    padded = image.windows(3, pad=1)
    assert padded.shape == (1, 3, 3, 3, 3, 1)
    assert padded.reshape(9, 9).tolist()[0] == [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 4.0, 5.0]
    assert sb.Numbers.unfold is sb.Numbers.windows


def test_windows_blame_adds_up_where_squares_overlap() -> None:
    image = sb.ones(1, 3, 3, 1, blame_me=True)
    image.windows(2).sum().find_who_to_blame()
    assert image.blame.reshape(3, 3).tolist() == [[1, 2, 1], [2, 4, 2], [1, 2, 1]]


def test_windows_checks_its_input() -> None:
    with pytest.raises(sb.WrongShapeError, match="batch of images"):
        sb.ones(3, 3).windows(2)
    with pytest.raises(sb.WrongShapeError, match="at least 1"):
        sb.ones(1, 3, 3, 1).windows(2, step=0)
    with pytest.raises(sb.WrongShapeError, match="don't fit"):
        sb.ones(1, 3, 3, 1).windows(4)


def test_a_rotation_by_hand_matches_the_math() -> None:
    # A 1-pixel dot, one step right of the middle, stays about one step from the
    # middle however it turns: the formula used by mess_with_it is a real rotation.
    # (Copying the nearest pixel can show it twice, side by side.)
    sb.same_luck(0)
    dot = [[1.0 if (row, col) == (2, 3) else 0.0 for col in range(5)] for row in range(5)]
    turned = sb.mess_with_it(shift=0, rotate=90, zoom=0).on(sb.numbers([dot] * 16)).tolist()
    for image in turned:
        found = [(r, c) for r in range(5) for c in range(5) if image[r][c]]
        assert len(found) <= 2
        for r, c in found:
            assert math.hypot(r - 2, c - 2) == pytest.approx(1, abs=0.5)
