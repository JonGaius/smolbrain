"""Serious aliases are the very same objects as the fun names (ADR 0003)."""

import smolbrain as sb


def test_function_aliases_are_identical() -> None:
    assert sb.tensor is sb.numbers
    assert sb.randn is sb.random
    assert sb.no_grad is sb.no_blame
    assert sb.seed is sb.same_luck


def test_method_aliases_are_identical() -> None:
    assert sb.Numbers.backward is sb.Numbers.find_who_to_blame
    assert sb.Numbers.zero_grad is sb.Numbers.forget_blame


def test_property_aliases_read_the_same_value() -> None:
    w = sb.numbers(2.0, blame_me=True)
    (w * 3).backward()
    assert w.grad is w.blame
    assert w.requires_grad is w.blame_me is True


def test_layer_aliases_are_identical() -> None:
    assert sb.Dense is sb.Linear is sb.Neurons
    assert sb.relu is sb.ignore_negatives
    assert sb.gelu is sb.smooth_ignore_negatives
    assert sb.sigmoid is sb.squash01
    assert sb.tanh is sb.squash_both_ways
    assert sb.softmax is sb.into_percentages
    assert sb.Layer.parameters is sb.Layer.learnable
    assert sb.Layer.zero_grad is sb.Layer.forget_blame
