"""Activations: values, and blame that flows through them."""

import numpy as np
import pytest

import smolbrain as sb


def test_ignore_negatives() -> None:
    out = sb.ignore_negatives(sb.numbers([-2.0, 0.0, 3.0]))
    assert out.tolist() == [0.0, 0.0, 3.0]
    assert repr(out) == "numbers([0., 0., 3.])"  # no "-0."


def test_ignore_negatives_blames_only_positives() -> None:
    x = sb.numbers([-2.0, 3.0], blame_me=True)
    sb.ignore_negatives(x).sum().find_who_to_blame()
    assert x.blame.tolist() == [0.0, 1.0]


def test_squash01_is_a_sigmoid() -> None:
    x = np.array([-3.0, 0.0, 2.0])
    got = sb.squash01(sb.numbers(x, dtype="float64")).tolist()
    np.testing.assert_allclose(got, 1 / (1 + np.exp(-x)))


def test_squash01_survives_huge_numbers() -> None:
    assert sb.squash01(sb.numbers([-1000.0, 1000.0])).tolist() == [0.0, 1.0]


def test_squash_both_ways() -> None:
    np.testing.assert_allclose(sb.squash_both_ways(sb.numbers([0.5])).tolist(), [np.tanh(0.5)])


def test_smooth_ignore_negatives_is_close_to_relu_far_from_zero() -> None:
    got = sb.smooth_ignore_negatives(sb.numbers([-5.0, 0.0, 5.0])).tolist()
    assert got == pytest.approx([0.0, 0.0, 5.0], abs=1e-5)


def test_into_percentages_adds_up_to_one() -> None:
    p = sb.into_percentages(sb.numbers([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert p.sum(axis=-1).tolist() == pytest.approx([1.0, 1.0])
    assert p.tolist()[1] == pytest.approx([1 / 3] * 3)


def test_into_percentages_survives_huge_scores() -> None:
    p = sb.into_percentages(sb.numbers([1000.0, 1001.0]))
    assert p.tolist() == pytest.approx([0.2689, 0.7311], abs=1e-4)


@pytest.mark.parametrize(
    "activation",
    [sb.squash01, sb.squash_both_ways, sb.smooth_ignore_negatives, sb.into_percentages],
)
def test_blame_matches_numerical_estimate(activation) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(1)
    x0 = rng.standard_normal((3, 4))
    weights = rng.standard_normal((3, 4))  # so that the loss isn't trivially constant

    x = sb.numbers(x0, blame_me=True, dtype="float64")
    (activation(x) * weights).sum().find_who_to_blame()

    eps = 1e-6
    expected = np.zeros_like(x0)
    for index in np.ndindex(x0.shape):
        up, down = x0.copy(), x0.copy()
        up[index] += eps
        down[index] -= eps
        f_up = (activation(sb.numbers(up, dtype="float64")) * weights).sum().item()
        f_down = (activation(sb.numbers(down, dtype="float64")) * weights).sum().item()
        expected[index] = (f_up - f_down) / (2 * eps)
    np.testing.assert_allclose(x.blame, expected, rtol=1e-5, atol=1e-8)
