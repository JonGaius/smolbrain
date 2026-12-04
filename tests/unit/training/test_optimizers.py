"""Optimizers: how numbers move against their blame."""

import pytest

import smolbrain as sb
from smolbrain.training.optimizers import make_optimizer


def blamed(value: float, blame: float) -> sb.Numbers:
    n = sb.numbers([value], blame_me=True, dtype="float64")
    n.blame = sb.numbers([blame], dtype="float64").data
    return n


def test_plain_steps_is_step_times_blame() -> None:
    n = blamed(1.0, 2.0)
    sb.PlainSteps([n], step=0.1).take_step()
    assert n.item() == pytest.approx(0.8)


def test_plain_steps_can_keep_rolling() -> None:
    n = blamed(0.0, 1.0)
    opt = sb.PlainSteps([n], step=1.0, keep_rolling=0.5)
    opt.take_step()  # speed 1 -> value -1
    opt.take_step()  # speed 0.5 * 1 + 1 = 1.5 -> value -2.5
    assert n.item() == pytest.approx(-2.5)


def test_smart_steps_first_step_is_about_step_size() -> None:
    # Adam's first step is step_size in the direction of the blame, whatever its size.
    small, big = blamed(0.0, 0.001), blamed(0.0, 1000.0)
    sb.SmartSteps([small, big], step=0.1).take_step()
    assert small.item() == pytest.approx(-0.1, rel=1e-3)
    assert big.item() == pytest.approx(-0.1, rel=1e-3)


def test_smart_steps_can_shrink_weights() -> None:
    n = blamed(10.0, 0.0)
    sb.SmartSteps([n], step=0.1, shrink_weights=0.5).take_step()
    assert n.item() == pytest.approx(10.0 - 0.1 * 0.5 * 10.0)


def test_numbers_without_blame_do_not_move() -> None:
    n = sb.numbers([1.0], blame_me=True)
    sb.SmartSteps([n]).take_step()
    assert n.item() == 1.0


def test_forget_blame() -> None:
    n = blamed(1.0, 2.0)
    sb.PlainSteps([n]).forget_blame()
    assert n.blame is None


def test_empty_list_is_explained() -> None:
    with pytest.raises(sb.NothingToBlameError, match="nothing to learn"):
        sb.SmartSteps([])


def test_optimizers_by_name() -> None:
    n = [sb.numbers([1.0], blame_me=True)]
    assert isinstance(make_optimizer("adam", n), sb.SmartSteps)
    assert isinstance(make_optimizer("sgd", n), sb.PlainSteps)
    adamw = make_optimizer("adamw", n)
    assert isinstance(adamw, sb.SmartSteps)
    assert adamw.shrink_weights == 0.01
    assert make_optimizer("plain_steps", n, step=0.5).step_size == 0.5
    assert isinstance(make_optimizer(sb.PlainSteps, n), sb.PlainSteps)


def test_unknown_optimizer_suggests_a_name() -> None:
    with pytest.raises(sb.NotFoundError, match='did you mean "smart_steps"'):
        make_optimizer("smart_step", [sb.numbers([1.0], blame_me=True)])


def test_aliases() -> None:
    assert sb.SGD is sb.PlainSteps
    assert sb.Adam is sb.SmartSteps
    assert sb.Optimizer.step is sb.Optimizer.take_step
    assert sb.Optimizer.zero_grad is sb.Optimizer.forget_blame
