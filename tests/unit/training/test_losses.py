"""Judges: values, shape checks, and blame."""

import math

import numpy as np
import pytest

import smolbrain as sb


def test_squared_error() -> None:
    loss = sb.squared_error(sb.numbers([[1.0], [3.0]]), sb.numbers([[2.0], [1.0]]))
    assert loss.item() == pytest.approx((1 + 4) / 2)


def test_squared_error_refuses_shapes_that_would_broadcast() -> None:
    with pytest.raises(sb.WrongShapeError, match=r"guesses \(4, 1\), answers \(4,\)") as error:
        sb.squared_error(sb.ones(4, 1), sb.ones(4))
    assert error.value.try_this is not None
    assert "reshape(-1, 1)" in error.value.try_this


def test_surprise_is_minus_log_of_the_right_share() -> None:
    scores = sb.numbers([[2.0, 1.0, 0.1]])
    share = sb.into_percentages(scores).tolist()[0][0]
    assert sb.surprise(scores, sb.numbers([0])).item() == pytest.approx(-math.log(share), rel=1e-5)


def test_surprise_accepts_shares_as_answers() -> None:
    scores = sb.numbers([[2.0, 1.0, 0.1], [0.0, 3.0, 0.0]])
    by_choice = sb.surprise(scores, sb.numbers([0, 1])).item()
    by_share = sb.surprise(scores, sb.numbers([[1, 0, 0], [0, 1, 0]])).item()
    assert by_choice == pytest.approx(by_share)


def test_surprise_survives_huge_scores() -> None:
    assert math.isfinite(sb.surprise(sb.numbers([[1000.0, -1000.0]]), sb.numbers([1])).item())


def test_surprise_explains_bad_answers() -> None:
    with pytest.raises(sb.BadDataError, match="from 0 to 2") as error:
        sb.surprise(sb.ones(2, 3), sb.numbers([0, 3]))
    assert error.value.try_this is not None
    assert "4 here" in error.value.try_this
    with pytest.raises(sb.WrongShapeError, match="one choice number per example"):
        sb.surprise(sb.ones(2, 3), sb.ones(2, 1))
    with pytest.raises(sb.WrongShapeError, match="examples, choices"):
        sb.surprise(sb.ones(3), sb.numbers([0, 1, 2]))


def test_yes_no_surprise() -> None:
    loss = sb.yes_no_surprise(sb.numbers([[0.9], [0.2]]), sb.numbers([[1.0], [0.0]]))
    assert loss.item() == pytest.approx(-(math.log(0.9) + math.log(0.8)) / 2, rel=1e-4)


def test_yes_no_surprise_survives_certainty() -> None:
    loss = sb.yes_no_surprise(sb.numbers([[0.0], [1.0]]), sb.numbers([[1.0], [0.0]]))
    assert math.isfinite(loss.item())


@pytest.mark.parametrize(
    ("judge", "guesses", "answers"),
    [
        (sb.squared_error, np.array([[0.3], [-1.2]]), np.array([[1.0], [0.0]])),
        (sb.surprise, np.array([[0.3, -1.0, 2.0], [1.0, 0.5, -0.5]]), np.array([2.0, 0.0])),
        (sb.yes_no_surprise, np.array([[0.3], [0.8]]), np.array([[1.0], [0.0]])),
    ],
)
def test_blame_matches_numerical_estimate(judge, guesses, answers) -> None:  # type: ignore[no-untyped-def]
    g = sb.numbers(guesses, blame_me=True, dtype="float64")
    a = sb.numbers(answers, dtype="float64")
    judge(g, a).find_who_to_blame()
    eps = 1e-6
    expected = np.zeros_like(guesses)
    for index in np.ndindex(guesses.shape):
        up, down = guesses.copy(), guesses.copy()
        up[index] += eps
        down[index] -= eps
        f_up = judge(sb.numbers(up, dtype="float64"), a).item()
        f_down = judge(sb.numbers(down, dtype="float64"), a).item()
        expected[index] = (f_up - f_down) / (2 * eps)
    np.testing.assert_allclose(g.blame, expected, rtol=1e-5, atol=1e-8)


def test_surprise_for_every_word() -> None:
    scores = sb.random(2, 3, 4)
    answers = sb.numbers([[0, 1, 2], [3, 0, 1]])
    flat = sb.surprise(scores.reshape(6, 4), answers.reshape(6)).item()
    assert sb.surprise(scores, answers).item() == pytest.approx(flat)
    shares = sb.numbers(np.eye(4)[[0, 1, 2, 3, 0, 1]].reshape(2, 3, 4))
    assert sb.surprise(scores, shares).item() == pytest.approx(flat, rel=1e-5)
    with pytest.raises(sb.WrongShapeError, match="examples, choices"):
        sb.surprise(scores, sb.numbers([0, 1]))
