"""Layers: neurons, flatten, and making your own."""

from typing import Any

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
        sb.neurons(3)(sb.ones(2, 28, 28, 1))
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


# ---------------------------------------------------------------- forget_on_purpose


def test_forget_on_purpose_does_nothing_outside_learning() -> None:
    x = sb.ones(4, 10)
    assert sb.forget_on_purpose(0.5)(x).tolist() == x.tolist()


def test_forget_on_purpose_hides_numbers_while_learning() -> None:
    from smolbrain.layers import is_learning, learning_mode

    sb.same_luck(0)
    x = sb.ones(100, 100)
    assert not is_learning()
    with learning_mode():
        assert is_learning()
        out = sb.forget_on_purpose(0.2)(x)
    assert not is_learning()
    values = out.tolist()
    zeros = sum(v == 0 for row in values for v in row)
    assert 1500 < zeros < 2500  # about 20% of 10,000
    assert out.mean().item() == pytest.approx(1, abs=0.05)  # the total stays about the same


def test_forget_on_purpose_zero_and_bad_shares() -> None:
    from smolbrain.layers import learning_mode

    x = sb.ones(2, 2)
    with learning_mode():
        assert sb.forget_on_purpose(0)(x).tolist() == x.tolist()
    for share in (-0.1, 1, 1.5):
        with pytest.raises(sb.BadDataError, match="from 0 to 1"):
            sb.forget_on_purpose(share)
    assert sb.Dropout is sb.ForgetOnPurpose


# ---------------------------------------------------------------- make_it_fair


def test_make_it_fair_centers_and_scales_each_column() -> None:
    fair = sb.make_it_fair()
    data = sb.numbers([[1.0, 100.0], [3.0, 300.0]])
    fair.get_to_know(data)
    assert fair(data).tolist() == [[-1, -1], [1, 1]]
    assert fair(sb.numbers([[2.0, 500.0]])).tolist() == [[0, 3]]
    assert repr(fair) == "make_it_fair()"
    assert sb.Normalization is sb.MakeItFair


def test_make_it_fair_learns_only_once() -> None:
    fair = sb.make_it_fair()
    fair.get_to_know(sb.numbers([[0.0], [2.0]]))
    fair.get_to_know(sb.numbers([[100.0], [300.0]]))
    assert fair(sb.numbers([[2.0]])).tolist() == [[1]]


def test_make_it_fair_keeps_constant_columns_and_fills_missing() -> None:
    nan = float("nan")
    fair = sb.make_it_fair(fill_missing=True)
    data = sb.numbers([[5.0, 1.0], [5.0, nan], [5.0, 3.0]])
    fair.get_to_know(data)
    assert fair(data).tolist() == [[0, -1], [0, 0], [0, 1]]
    assert repr(fair) == "make_it_fair(fill_missing=True)"


def test_make_it_fair_must_see_the_data_first() -> None:
    with pytest.raises(sb.NoDataError, match="doesn't know the scale yet"):
        sb.make_it_fair()(sb.zeros(2, 2))


def test_most_layers_have_nothing_to_get_to_know() -> None:
    layer = sb.neurons(2, inputs=2)
    layer.get_to_know(sb.zeros(2, 2))  # nothing happens
    assert sb.Layer.adapt is sb.Layer.get_to_know


def test_what_it_knows_names_every_number() -> None:
    sb.same_luck(0)
    layer = sb.neurons(2, inputs=3)
    known = layer.what_it_knows()
    assert list(known) == ["weights", "biases"]
    assert layer.state_dict == layer.what_it_knows


def test_remember_checks_names_and_shapes() -> None:
    sb.same_luck(0)
    source = sb.neurons(2, inputs=3)
    target = sb.neurons(2)
    target.remember(source.what_it_knows(), learns=set())
    assert target.inputs == 3
    assert target.weights is not None
    assert not target.weights.blame_me
    known = source.what_it_knows()
    with pytest.raises(sb.NotFoundError, match='did you mean "weights"'):
        sb.neurons(2, inputs=3).remember({"weight": known["weights"], "biases": known["biases"]})
    with pytest.raises(sb.NotFoundError, match='don\'t have "biases"'):
        sb.neurons(2, inputs=3).remember({"weights": known["weights"]})
    with pytest.raises(sb.WrongShapeError, match="same sizes"):
        sb.neurons(5, inputs=3).remember(source.what_it_knows())


def test_remember_reaches_into_lists_and_dicts() -> None:
    class Holder(sb.Layer):
        def __init__(self) -> None:
            self.parts: list[Any] = [sb.numbers([1.0]), {"x": sb.numbers([2.0])}]
            self._private = sb.numbers([9.0])

    holder = Holder()
    known = holder.what_it_knows()
    assert list(known) == ["parts.0", "parts.1.x"]
    other = Holder()
    other.remember({"parts.0": sb.numbers([5.0]), "parts.1.x": sb.numbers([6.0])})
    assert other.parts[0].tolist() == [5.0]
    assert other.parts[1]["x"].tolist() == [6.0]
