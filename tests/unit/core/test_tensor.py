"""Numbers: creating them, looking at them, combining them."""

import numpy as np
import pytest

import smolbrain as sb


def test_numbers_default_to_float32() -> None:
    x = sb.numbers([[1, 2], [3, 4]])
    assert x.shape == (2, 2)
    assert x.dtype == "float32"
    assert x.size == 4
    assert x.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_numbers_from_numbers_copies_the_values() -> None:
    a = sb.numbers([1.0, 2.0])
    b = sb.numbers(a)
    b.data += 1
    assert a.tolist() == [1.0, 2.0]


@pytest.mark.parametrize("make", [sb.zeros, sb.ones, sb.random])
def test_creation_accepts_both_shape_styles(make) -> None:  # type: ignore[no-untyped-def]
    assert make(3, 4).shape == (3, 4)
    assert make((3, 4)).shape == (3, 4)


def test_zeros_and_ones() -> None:
    assert sb.zeros(2).tolist() == [0.0, 0.0]
    assert sb.ones(2, 1).tolist() == [[1.0], [1.0]]


def test_item_and_its_error() -> None:
    assert sb.numbers([[3.5]]).item() == 3.5
    with pytest.raises(sb.WrongShapeError, match="exactly one number"):
        sb.numbers([1, 2]).item()


def test_repr_mentions_blame_only_when_asked() -> None:
    assert repr(sb.numbers(1.0)) == "numbers(1.)"
    assert repr(sb.numbers(1.0, blame_me=True)) == "numbers(1., blame_me=True)"


def test_arithmetic_with_plain_python_numbers() -> None:
    x = sb.numbers([1.0, 2.0])
    assert (x + 1).tolist() == [2.0, 3.0]
    assert (1 - x).tolist() == [0.0, -1.0]
    assert (2 * x).tolist() == [2.0, 4.0]
    assert (x / 2).tolist() == [0.5, 1.0]
    assert (2 / x).tolist() == [2.0, 1.0]
    assert (x**2).tolist() == [1.0, 4.0]
    assert (x * 2).dtype == "float32"


def test_numpy_on_the_left_still_gives_numbers() -> None:
    result = np.array([1.0, 2.0]) * sb.numbers([3.0, 4.0])
    assert isinstance(result, sb.Numbers)


def test_matmul() -> None:
    a = sb.numbers([[1, 2], [3, 4]])
    b = sb.numbers([[5], [6]])
    assert (a @ b).tolist() == [[17.0], [39.0]]


def test_matmul_explains_mismatched_shapes() -> None:
    with pytest.raises(sb.WrongShapeError, match=r"2 columns.*3 rows") as error:
        sb.ones(4, 2) @ sb.ones(3, 5)
    assert error.value.try_this is not None


def test_matmul_explains_non_2d() -> None:
    with pytest.raises(sb.WrongShapeError, match="2 dimensions or more"):
        sb.ones(3) @ sb.ones(3)


def test_matmul_explains_blocks_that_dont_line_up() -> None:
    with pytest.raises(sb.WrongShapeError, match="can't @ shapes"):
        sb.ones(2, 3, 4) @ sb.ones(3, 4, 5)


def test_picking_explains_what_went_wrong() -> None:
    with pytest.raises(sb.WrongShapeError, match=r"can't pick \[5, 1:\]"):
        sb.ones(3, 4)[5, 1:]
    with pytest.raises(sb.WrongShapeError, match=r"\[\.\.\.\]"):
        sb.ones(3, 4)["nope"]


def test_stack_explains_what_went_wrong() -> None:
    with pytest.raises(sb.WrongShapeError, match="at least one"):
        sb.stack([])
    with pytest.raises(sb.WrongShapeError, match="same shape"):
        sb.stack([sb.ones(2), sb.ones(3)])
    with pytest.raises(sb.WrongShapeError, match="from 0 to 1"):
        sb.stack([sb.ones(2)], axis=2)
    assert sb.stack([[1.0, 2.0], sb.ones(2)]).shape == (2, 2)
    assert sb.ones(4)[::2].tolist() == [1.0, 1.0]
    assert sb.ones(4, 5)[1:3:2, 0].shape == (1,)


def test_broadcasting_error_is_explained() -> None:
    with pytest.raises(sb.WrongShapeError, match=r"\(2, 3\) and \(4,\)"):
        sb.ones(2, 3) + sb.ones(4)


def test_sum_and_mean() -> None:
    x = sb.numbers([[1, 2, 3], [4, 5, 6]])
    assert x.sum().item() == 21
    assert x.sum(axis=0).tolist() == [5.0, 7.0, 9.0]
    assert x.sum(axis=-1, keepdims=True).shape == (2, 1)
    assert x.mean().item() == 3.5
    assert x.mean(axis=1).tolist() == [2.0, 5.0]


def test_sum_explains_bad_axis() -> None:
    with pytest.raises(sb.WrongShapeError, match="no dimension 2"):
        sb.ones(2, 3).sum(axis=2)


def test_reshape_flatten_transpose() -> None:
    x = sb.numbers([[1, 2, 3], [4, 5, 6]])
    assert x.reshape(3, 2).shape == (3, 2)
    assert x.reshape((3, -1)).shape == (3, 2)
    assert x.flatten().tolist() == [1, 2, 3, 4, 5, 6]
    assert x.T.tolist() == [[1, 4], [2, 5], [3, 6]]
    assert sb.ones(2, 3, 4).transpose(1, 0, 2).shape == (3, 2, 4)


def test_reshape_explains_wrong_sizes() -> None:
    with pytest.raises(sb.WrongShapeError, match="6 numbers"):
        sb.ones(2, 3).reshape(4, 2)


def test_exp_and_log() -> None:
    x = sb.numbers([0.0, 1.0])
    assert x.exp().log().tolist() == pytest.approx([0.0, 1.0])


def test_random_is_random() -> None:
    assert sb.random(100).tolist() != sb.random(100).tolist()


def test_comparisons_give_ones_and_zeros_without_blame() -> None:
    x = sb.numbers([-1.0, 0.0, 2.0], blame_me=True)
    assert (x > 0).tolist() == [0.0, 0.0, 1.0]
    assert (x >= 0).tolist() == [0.0, 1.0, 1.0]
    assert (x < 0).tolist() == [1.0, 0.0, 0.0]
    assert (x <= 0).tolist() == [1.0, 1.0, 0.0]
    assert not (x > 0).blame_me


def test_tanh_and_max() -> None:
    assert sb.numbers([0.0]).tanh().tolist() == [0.0]
    x = sb.numbers([[1, 5], [7, 2]])
    assert x.max().item() == 7
    assert x.max(axis=0).tolist() == [7.0, 5.0]


def test_same_luck_repeats_random_numbers() -> None:
    sb.same_luck(7)
    first = sb.random(5).tolist()
    sb.same_luck(7)
    assert sb.random(5).tolist() == first
