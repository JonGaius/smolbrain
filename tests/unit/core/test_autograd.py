"""Autograd: every backward rule is checked against a numerical estimate.

The estimate nudges each input by a tiny amount and watches how the result moves
(finite differences). If the backward rule is right, both agree.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import smolbrain as sb

Fn = Callable[..., sb.Numbers]
Array = np.ndarray[Any, np.dtype[np.float64]]


def estimate_blame(fn: Fn, inputs: list[Array], eps: float = 1e-6) -> list[Array]:
    """Gradient of ``fn(*inputs).sum()`` by central finite differences, in float64."""
    estimates = []
    for i, x in enumerate(inputs):
        grad = np.zeros_like(x)
        for index in np.ndindex(x.shape):
            plus = [a.copy() for a in inputs]
            minus = [a.copy() for a in inputs]
            plus[i][index] += eps
            minus[i][index] -= eps
            up = fn(*(sb.numbers(a, dtype="float64") for a in plus)).sum().item()
            down = fn(*(sb.numbers(a, dtype="float64") for a in minus)).sum().item()
            grad[index] = (up - down) / (2 * eps)
        estimates.append(grad)
    return estimates


def check(fn: Fn, *shapes: tuple[int, ...], positive: bool = False) -> None:
    rng = np.random.default_rng(0)
    inputs = [rng.standard_normal(shape) for shape in shapes]
    if positive:
        inputs = [np.abs(x) + 0.5 for x in inputs]

    blocks = [sb.numbers(x, blame_me=True, dtype="float64") for x in inputs]
    fn(*blocks).sum().find_who_to_blame()

    for block, expected in zip(blocks, estimate_blame(fn, inputs), strict=True):
        assert block.blame is not None
        np.testing.assert_allclose(block.blame, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    ("name", "fn", "shapes"),
    [
        ("add", lambda a, b: a + b, [(3, 4), (3, 4)]),
        ("add broadcast", lambda a, b: a + b, [(3, 4), (4,)]),
        ("add broadcast column", lambda a, b: a + b, [(3, 4), (3, 1)]),
        ("sub", lambda a, b: a - b, [(2, 3), (2, 3)]),
        ("neg", lambda a: -a, [(5,)]),
        ("mul", lambda a, b: a * b, [(3, 4), (3, 4)]),
        ("mul broadcast", lambda a, b: a * b, [(2, 3, 4), (1, 4)]),
        ("scalar ops", lambda a: 3 * a - 1 + a / 2, [(4,)]),
        ("square", lambda a: a**2, [(3, 3)]),
        ("matmul", lambda a, b: a @ b, [(3, 4), (4, 2)]),
        ("sum axis", lambda a: a.sum(axis=0), [(3, 4)]),
        ("sum keepdims", lambda a: a.sum(axis=1, keepdims=True) * a, [(3, 4)]),
        ("mean", lambda a: a.mean(axis=-1), [(2, 5)]),
        ("reshape", lambda a, b: a.reshape(4, 3) @ b, [(3, 4), (3, 2)]),
        ("flatten", lambda a: a.flatten() * 2, [(2, 3)]),
        ("transpose", lambda a, b: a.T @ b, [(3, 4), (3, 2)]),
        ("transpose 3d", lambda a: a.transpose(2, 0, 1) * 3, [(2, 3, 4)]),
        ("exp", lambda a: a.exp(), [(3,)]),
        ("reuse", lambda a: a * a + a, [(4,)]),
        ("tanh", lambda a: a.tanh(), [(3, 4)]),
        ("max all", lambda a: a.max() * a, [(3, 4)]),
        ("max axis", lambda a: a.max(axis=1), [(3, 4)]),
        ("max keepdims", lambda a: a - a.max(axis=0, keepdims=True), [(3, 4)]),
        ("mask", lambda a: a * (a > 0.1), [(3, 4)]),
        ("tiny network", lambda x, w, b: ((x @ w + b) ** 2).mean(), [(5, 3), (3, 2), (2,)]),
        ("matmul 3d", lambda a, b: a @ b, [(2, 3, 4), (2, 4, 5)]),
        ("matmul 3d by 2d", lambda a, b: a @ b, [(2, 3, 4), (4, 5)]),
        ("matmul 4d broadcast", lambda a, b: a @ b, [(2, 1, 3, 4), (3, 4, 2)]),
        ("pick a column", lambda a: a[:, 1] * a[:, 2], [(3, 4)]),
        ("pick a slice", lambda a: a[1:, ::2] * 3, [(3, 4)]),
        ("pick rows twice", lambda a: a[sb.numbers([[0, 2], [2, 2]])] ** 2, [(3, 4)]),
        ("stack", lambda a, b: sb.stack([a, b * a], axis=1) ** 2, [(3, 4), (3, 4)]),
        (
            "stack last",
            lambda a, b: sb.stack([a, b], axis=-1) @ sb.numbers([[1.0], [2.0]], dtype="float64"),
            [(3, 4), (3, 4)],
        ),
    ],
)
def test_backward_rules_match_numerical_estimate(
    name: str, fn: Fn, shapes: list[tuple[int, ...]]
) -> None:
    check(fn, *shapes)


def test_log_and_division_on_positive_numbers() -> None:
    check(lambda a: a.log(), (4,), positive=True)
    check(lambda a, b: a / b, (3,), (3,), positive=True)
    check(lambda a: a**0.5, (3,), positive=True)


def test_blame_adds_up_until_forgotten() -> None:
    w = sb.numbers(2.0, blame_me=True)
    (w * 3).find_who_to_blame()
    (w * 3).find_who_to_blame()
    assert w.blame == pytest.approx(6.0)
    w.forget_blame()
    assert w.blame is None


def test_walking_the_same_graph_twice_does_not_double_count() -> None:
    w = sb.numbers(2.0, blame_me=True)
    loss = (w * 3) * 1
    loss.find_who_to_blame()
    loss.find_who_to_blame()
    assert w.blame == pytest.approx(6.0)


def test_only_numbers_that_ask_get_blame() -> None:
    w = sb.numbers([1.0, 2.0], blame_me=True)
    x = sb.numbers([3.0, 4.0])
    (w * x).sum().find_who_to_blame()
    assert w.blame.tolist() == [3.0, 4.0]
    assert x.blame is None


def test_no_blame_records_nothing() -> None:
    w = sb.numbers(1.0, blame_me=True)
    with sb.no_blame():
        y = w * 2
    assert not y.blame_me
    with pytest.raises(sb.NothingToBlameError):
        y.find_who_to_blame()


def test_no_blame_switch_is_restored_after_an_error() -> None:
    with pytest.raises(RuntimeError), sb.no_blame():
        raise RuntimeError
    assert (sb.numbers(1.0, blame_me=True) * 2).blame_me


def test_nothing_to_blame_is_explained() -> None:
    with pytest.raises(sb.NothingToBlameError, match="blame_me=True") as error:
        (sb.numbers(1.0) * 2).find_who_to_blame()
    assert error.value.try_this is not None


def test_blame_starts_from_a_single_number() -> None:
    w = sb.numbers([1.0, 2.0], blame_me=True)
    with pytest.raises(sb.WrongShapeError, match="single number"):
        (w * 2).find_who_to_blame()


def test_a_size_one_block_is_fine_as_a_loss() -> None:
    w = sb.numbers([0.5], blame_me=True)
    ((w * 2 - 3) ** 2).find_who_to_blame()
    assert w.blame.tolist() == [-8.0]


def test_deep_graphs_do_not_hit_the_recursion_limit() -> None:
    w = sb.numbers(1.0, blame_me=True)
    y = w
    for _ in range(5000):
        y = y + 0
    y.find_who_to_blame()
    assert w.blame == pytest.approx(1.0)


def test_learning_by_hand() -> None:
    """The example from the dictionary: w learns that 2 * w should be 3."""
    w = sb.numbers([0.5], blame_me=True)
    x = sb.numbers([2.0])
    target = sb.numbers([3.0])
    for _ in range(20):
        loss = (w * x - target) ** 2
        loss.find_who_to_blame()
        w.data -= 0.1 * w.blame
        w.forget_blame()
    assert w.item() == pytest.approx(1.5, abs=1e-4)


def test_max_shares_blame_between_ties() -> None:
    a = sb.numbers([1.0, 3.0, 3.0], blame_me=True)
    a.max().find_who_to_blame()
    assert a.blame.tolist() == [0.0, 0.5, 0.5]


def test_a_finished_calculation_is_freed_at_once() -> None:
    # Each blame rule gets its result as an argument instead of holding on to it:
    # no loop of references, so Python frees the calculation as soon as it's unused.
    import gc
    import weakref

    gc.disable()
    try:
        w = sb.numbers([[1.0, 2.0]], blame_me=True)
        out = ((w * 2) @ sb.numbers([[1.0], [3.0]])).sum() + 1
        out.find_who_to_blame()
        watch = weakref.ref(out)
        del out
        assert watch() is None
        assert w.blame is not None
    finally:
        gc.enable()
