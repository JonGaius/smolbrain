"""Layers: neurons, flatten, and making your own."""

import pytest

import smolbrain as sb


def test_neurons_build_themselves_on_first_think() -> None:
    layer = sb.neurons(3)
    assert layer.learnable() == []
    out = layer(sb.ones(5, 4))
    assert out.shape == (5, 3)
    assert layer.weights is not None
    assert layer.weights.shape == (4, 3)
    assert layer.biases is not None
    assert layer.biases.shape == (3,)
    assert len(layer.learnable()) == 2


def test_neurons_can_be_built_right_away() -> None:
    layer = sb.neurons(3, inputs=4)
    assert len(layer.learnable()) == 2


def test_neurons_compute_x_at_weights_plus_biases() -> None:
    layer = sb.neurons(2, inputs=3, then=None)
    assert layer.weights is not None
    assert layer.biases is not None
    layer.weights.data[:] = [[1, 0], [0, 1], [1, 1]]
    layer.biases.data[:] = [10, -10]
    assert layer(sb.numbers([[1.0, 2.0, 3.0]])).tolist() == [[14.0, -5.0]]


def test_neurons_ignore_negatives_by_default() -> None:
    layer = sb.neurons(2, inputs=1)
    assert layer.weights is not None
    layer.weights.data[:] = [[1, -1]]
    assert layer(sb.numbers([[3.0]])).tolist() == [[3.0, 0.0]]


def test_a_single_example_stays_a_single_example() -> None:
    layer = sb.neurons(3, inputs=4)
    assert layer(sb.ones(4)).shape == (3,)


def test_neurons_explain_wrong_input_sizes() -> None:
    layer = sb.neurons(3, inputs=4)
    with pytest.raises(sb.WrongShapeError, match="built for 4 inputs, but got 5"):
        layer(sb.ones(2, 5))


def test_neurons_explain_images_without_flatten() -> None:
    with pytest.raises(sb.WrongShapeError) as error:
        sb.neurons(3)(sb.ones(2, 28, 28))
    assert error.value.try_this is not None
    assert "flatten" in error.value.try_this


def test_neurons_need_at_least_one_neuron() -> None:
    with pytest.raises(sb.WrongShapeError, match="at least 1 neuron"):
        sb.neurons(0)


def test_starting_weights_are_scaled_to_the_number_of_inputs() -> None:
    sb.same_luck(0)
    layer = sb.neurons(500, inputs=200)
    assert layer.weights is not None
    spread = (layer.weights * layer.weights).mean().item() ** 0.5
    assert spread == pytest.approx((2 / 200) ** 0.5, rel=0.05)


def test_neurons_repr() -> None:
    assert repr(sb.neurons(8)) == "neurons(8, then=ignore_negatives)"
    assert repr(sb.neurons(1, inputs=8, then=sb.squash01)) == "neurons(1, inputs=8, then=squash01)"
    assert repr(sb.neurons(4, then=None)) == "neurons(4, then=None)"


def test_flatten_keeps_one_row_per_example() -> None:
    assert sb.flatten()(sb.ones(10, 28, 28)).shape == (10, 784)
    assert repr(sb.flatten()) == "flatten()"


def test_a_custom_layer_only_needs_think() -> None:
    class Doubler(sb.Layer):
        def think(self, x: sb.Numbers) -> sb.Numbers:
            return x * 2

    assert Doubler()(sb.numbers([1.0, 2.0])).tolist() == [2.0, 4.0]
    assert Doubler.forward is Doubler.think


def test_a_layer_written_with_forward_also_thinks() -> None:
    class Halver(sb.Layer):
        def forward(self, x: sb.Numbers) -> sb.Numbers:
            return x / 2

    assert Halver.think is Halver.forward
    assert Halver()(sb.numbers([4.0])).tolist() == [2.0]


def test_a_layer_without_think_says_so() -> None:
    class Lazy(sb.Layer):
        pass

    with pytest.raises(NotImplementedError, match="Lazy doesn't know how to think"):
        Lazy()(sb.ones(1))


def test_learnable_finds_numbers_in_nested_layers() -> None:
    class Stack(sb.Layer):
        def __init__(self) -> None:
            self.first = sb.neurons(4, inputs=2)
            self.others = [sb.neurons(3, inputs=4), {"last": sb.neurons(1, inputs=3)}]
            self.constant = sb.numbers([1.0])  # no blame_me: not learnable
            self.again = self.first  # the same layer twice is counted once

        def think(self, x: sb.Numbers) -> sb.Numbers:
            return x

    assert len(Stack().learnable()) == 6


def test_forget_blame_clears_every_learnable_number() -> None:
    layer = sb.neurons(2, inputs=3)
    layer(sb.ones(1, 3)).sum().find_who_to_blame()
    assert all(n.blame is not None for n in layer.learnable())
    layer.forget_blame()
    assert all(n.blame is None for n in layer.learnable())


def test_two_layers_learn_xor() -> None:
    """The chapter 2 example: one hidden layer is enough to learn XOR."""
    sb.same_luck(0)
    x = sb.numbers([[0, 0], [0, 1], [1, 0], [1, 1]])
    target = sb.numbers([[0], [1], [1], [0]])
    hidden = sb.neurons(8, inputs=2)
    answer = sb.neurons(1, inputs=8, then=sb.squash01)

    for _ in range(1000):
        loss = ((answer(hidden(x)) - target) ** 2).mean()
        loss.find_who_to_blame()
        for number in hidden.learnable() + answer.learnable():
            number.data -= 1.0 * number.blame
        hidden.forget_blame()
        answer.forget_blame()

    guesses = [round(g[0]) for g in answer(hidden(x)).tolist()]
    assert guesses == [0, 1, 1, 0]
