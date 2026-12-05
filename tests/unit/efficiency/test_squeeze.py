"""Squeezing numbers into fewer bits (quantization)."""

import pytest

import smolbrain as sb
from smolbrain.efficiency import Squeezed, squeeze_layer, squeeze_numbers, squeezed_bytes


def test_eight_bits_keep_each_weight_close() -> None:
    weights = sb.numbers([[0.5, -2.0, 0.0], [-0.25, 1.0, 0.0]])
    squeezed = squeeze_numbers(weights, 8)
    assert squeezed.shape == (2, 3)
    assert squeezed.dtype == "float32"
    assert squeezed.codes.tolist() == [[127, -127, 0], [-64, 64, 0]]
    back = squeezed.tolist()
    for row, original in zip(back, weights.tolist(), strict=True):
        assert row == pytest.approx(original, abs=2.0 / 127)
    assert squeezed.nbytes == 6 + 3 * 4  # 1 byte each, and one scale per column
    assert repr(squeezed) == "squeezed(8 bits, shape (2, 3))"


def test_sixteen_bits() -> None:
    squeezed = squeeze_numbers(sb.numbers([[1 / 3, 1000.0]]), 16)
    assert squeezed.scale is None
    assert squeezed.nbytes == 4
    assert squeezed.tolist()[0] == pytest.approx([1 / 3, 1000.0], rel=1e-3)


def test_squeezed_numbers_work_in_calculations_but_cant_learn() -> None:
    squeezed = squeeze_numbers(sb.numbers([[1.0, 2.0], [3.0, 4.0]]), 16)
    assert (sb.numbers([[1.0, 1.0]]) @ squeezed).tolist() == [[4.0, 6.0]]
    assert not squeezed.blame_me
    with pytest.raises(sb.WrongThingError, match="can't be changed"):
        squeezed.data = squeezed.data


def test_squeeze_layer_leaves_biases_alone() -> None:
    layer = sb.neurons(3, inputs=4)
    assert squeeze_layer(layer, 8) == 1
    assert isinstance(layer.weights, Squeezed)
    assert not isinstance(layer.biases, Squeezed)
    assert squeeze_layer(layer, 8) == 0  # already squeezed: nothing to do
    with pytest.raises(sb.WrongThingError, match="can't bring it back"):
        squeeze_layer(layer, 16)
    with pytest.raises(sb.WrongThingError, match="16, 8 or 4 bits, not 2"):
        squeeze_layer(layer, 2)


def test_squeezed_bytes() -> None:
    weights = sb.ones(100, 10)
    assert squeezed_bytes(weights, 32) == 4000
    assert squeezed_bytes(weights, 16) == 2000
    assert squeezed_bytes(weights, 8) == 1000 + 40
    assert squeezed_bytes(sb.ones(10), 8) == 40  # biases stay as they are
    eight = squeeze_numbers(weights, 8)
    assert squeezed_bytes(eight, 32) == eight.nbytes
    assert squeezed_bytes(squeeze_numbers(weights, 16), 8) == 1040
