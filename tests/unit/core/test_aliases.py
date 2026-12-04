"""Serious aliases are the very same objects as the fun names (ADR 0003)."""

import smolbrain as sb


def test_function_aliases_are_identical() -> None:
    assert sb.tensor is sb.numbers
    assert sb.randn is sb.random
    assert sb.no_grad is sb.no_blame


def test_method_aliases_are_identical() -> None:
    assert sb.Numbers.backward is sb.Numbers.find_who_to_blame
    assert sb.Numbers.zero_grad is sb.Numbers.forget_blame


def test_property_aliases_read_the_same_value() -> None:
    w = sb.numbers(2.0, blame_me=True)
    (w * 3).backward()
    assert w.grad is w.blame
    assert w.requires_grad is w.blame_me is True
