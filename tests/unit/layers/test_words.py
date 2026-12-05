"""Layers for sentences (chapter 10): words, order, attention, transformer blocks."""

from typing import Any

import numpy as np
import pytest

import smolbrain as sb
from smolbrain.layers import Layer, learning_mode
from smolbrain.layers.base import _put


def in_float64(layer: Layer, x: sb.Numbers) -> None:
    """Build ``layer`` on ``x``, then turn every number it knows into float64."""
    layer(x)
    for name, numbers in layer.what_it_knows().items():
        _put(layer, name, sb.numbers(numbers.data, dtype="float64", blame_me=True))


def check_blame(layer: Layer, x: sb.Numbers, *, eps: float = 1e-6) -> None:
    """Every number's blame matches a finite-difference estimate of ``sum(out * out)``."""
    in_float64(layer, x)
    target = np.random.default_rng(0).standard_normal(layer(x).shape)

    def loss() -> float:
        out = layer(x)
        return float(((out * sb.numbers(target, dtype="float64")).sum()).item())

    layer.forget_blame()
    (layer(x) * sb.numbers(target, dtype="float64")).sum().find_who_to_blame()
    for name, numbers in layer.what_it_knows().items():
        assert numbers.blame is not None, name
        values = numbers.data
        for index in list(np.ndindex(values.shape))[:: max(1, values.size // 12)]:
            keep = values[index]
            values[index] = keep + eps
            up = loss()
            values[index] = keep - eps
            down = loss()
            values[index] = keep
            assert numbers.blame[index] == pytest.approx((up - down) / (2 * eps), abs=1e-6), name


def sentences(examples: int = 3, words: int = 5, size: int = 8) -> sb.Numbers:
    sb.same_luck(0)
    return sb.numbers(sb.random(examples, words, size).data, dtype="float64")


@pytest.mark.parametrize(
    "layer",
    [
        sb.remembers_order(4, kind="simple"),
        sb.remembers_order(4),
        sb.remembers_order(3, every_step=True),
        sb.pay_attention(),
        sb.pay_attention(heads=2),
        sb.position_tag(),
        sb.keep_it_steady(),
        sb.shortcut(sb.keep_it_steady(), sb.pay_attention()),
        sb.thinking_block(2, wider=2),
    ],
    ids=repr,
)
def test_blame_matches_a_numerical_estimate(layer: Layer) -> None:
    check_blame(layer, sentences())


def test_word_to_numbers_picks_one_row_per_word() -> None:
    layer = sb.word_to_numbers(3, words=5)
    ids = sb.numbers([[1, 4, 1], [0, 2, 3]])
    out = layer(ids)
    assert out.shape == (2, 3, 3)
    table = layer.weights
    assert table is not None
    assert out.tolist()[0][0] == table.tolist()[1] == out.tolist()[0][2]
    out.sum().find_who_to_blame()
    assert table.blame is not None
    assert table.blame.tolist()[1] == [2.0, 2.0, 2.0]  # word 1 was used twice
    assert table.blame.tolist()[4] == [1.0, 1.0, 1.0]
    assert repr(layer) == "word_to_numbers(3, words=5)"
    assert sb.Embedding is sb.WordToNumbers


def test_word_to_numbers_counts_the_words_of_the_data() -> None:
    layer = sb.word_to_numbers(2)
    assert repr(layer) == "word_to_numbers(2)"
    layer.get_to_know(sb.numbers([[0, 7], [3, 2]]))
    assert layer.words == 8
    layer.get_to_know(sb.numbers([[0, 9]]))  # already built: nothing changes
    assert layer.words == 8
    fresh = sb.word_to_numbers(2)
    assert fresh(sb.numbers([[0, 2]])).shape == (1, 2, 2)


def test_word_to_numbers_explains_its_mistakes() -> None:
    layer = sb.word_to_numbers(2, words=3)
    with pytest.raises(sb.BadDataError, match="got word number 3"):
        layer(sb.numbers([[0, 3]]))
    with pytest.raises(sb.BadDataError, match="got word number -1"):
        layer(sb.numbers([[0, -1]]))
    with pytest.raises(sb.WrongShapeError, match=r"shape \(examples, words\)"):
        layer(sb.numbers([[[0, 1]]]))
    with pytest.raises(sb.WrongShapeError, match="size to be a whole number"):
        sb.word_to_numbers(0)
    with pytest.raises(sb.WrongShapeError, match="words to be a whole number"):
        sb.word_to_numbers(2, words=0)


def test_mash_forgets_the_order() -> None:
    x = sentences()
    flipped = x[:, ::-1]
    assert np.allclose(sb.mash()(x).data, sb.mash()(flipped).data)
    assert sb.mash()(x).shape == (3, 8)
    assert repr(sb.mash()) == "mash()"
    with pytest.raises(sb.WrongShapeError, match=r"put sb\.word_to_numbers"):
        sb.mash()(sb.ones(2, 3))
    assert sb.GlobalAveragePooling1D is sb.Mash


@pytest.mark.parametrize("kind", ["simple", "gru"])
def test_remembers_order_tells_the_order(kind: str) -> None:
    x = sentences()
    layer = sb.remembers_order(4, kind=kind)
    assert layer(x).shape == (3, 4)
    assert not np.allclose(layer(x).data, layer(x[:, ::-1]).data)
    every = sb.remembers_order(4, kind=kind, every_step=True)
    assert every(x).shape == (3, 5, 4)


def test_remembers_order_names_and_mistakes() -> None:
    layer = sb.remembers_order(4, kind="simple", every_step=True)
    assert repr(layer) == 'remembers_order(4, kind="simple", every_step=True)'
    layer(sentences())
    assert repr(layer) == 'remembers_order(4, kind="simple", every_step=True, inputs=8)'
    with pytest.raises(sb.WrongShapeError, match="words of 8 numbers, but got 2"):
        layer(sb.ones(1, 3, 2))
    with pytest.raises(sb.WrongShapeError, match="two kinds"):
        sb.remembers_order(4, kind="lstm")
    assert sb.RNN(3).kind == "simple"
    assert sb.RNN(3, every_step=True).every_step
    assert sb.GRU is sb.RemembersOrder


def test_attention_shares_add_up_to_one() -> None:
    layer = sb.pay_attention(heads=2)
    x = sentences()
    with learning_mode():
        layer(x)
    assert layer.last_looks is None  # not kept while learning
    out = layer(x)
    assert out.shape == x.shape
    looks: Any = layer.last_looks
    assert looks.shape == (3, 2, 5, 5)
    assert np.allclose(looks.sum(axis=-1), 1.0)
    assert repr(layer) == "pay_attention(heads=2, size=8)"
    assert sb.MultiHeadAttention is sb.PayAttention


def test_attention_alone_doesnt_see_the_order() -> None:
    layer = sb.pay_attention()
    x = sentences()
    flipped = x[:, ::-1]
    assert np.allclose(layer(flipped).data, layer(x).data[:, ::-1])
    tagged = sb.position_tag()
    assert not np.allclose(layer(tagged(flipped)).data, layer(tagged(x)).data[:, ::-1])


def test_attention_explains_its_mistakes() -> None:
    with pytest.raises(sb.WrongShapeError, match="multiple of 3"):
        sb.pay_attention(heads=3)(sentences())
    layer = sb.pay_attention()
    layer(sentences())
    with pytest.raises(sb.WrongShapeError, match="words of 8 numbers, but got 4"):
        layer(sb.ones(1, 2, 4))
    with pytest.raises(sb.WrongShapeError, match="heads to be a whole number"):
        sb.pay_attention(heads=0)


def test_position_tag_knows_its_places() -> None:
    layer = sb.position_tag()
    assert repr(layer) == "position_tag()"
    assert layer(sentences(words=5)).shape == (3, 5, 8)
    assert repr(layer) == "position_tag(places=5)"
    assert layer(sentences(words=3)).shape == (3, 3, 8)  # shorter is fine
    with pytest.raises(sb.WrongShapeError, match="knows 5 places of 8 numbers"):
        layer(sentences(words=6))
    assert sb.PositionalEmbedding is sb.PositionTag


def test_keep_it_steady() -> None:
    out = sb.keep_it_steady()(sentences() * 10 + 3)
    assert np.allclose(out.data.mean(axis=-1), 0.0, atol=1e-6)
    assert np.allclose(out.data.std(axis=-1), 1.0, atol=1e-3)
    layer = sb.keep_it_steady()
    layer(sb.ones(2, 4))
    with pytest.raises(sb.WrongShapeError, match="built for 4 numbers, but got 3"):
        layer(sb.ones(2, 3))
    assert repr(layer) == "keep_it_steady()"
    assert sb.LayerNorm is sb.KeepItSteady


def test_shortcut() -> None:
    x = sentences()
    double = sb.shortcut(sb.keep_it_steady())
    assert np.allclose(double(x).data, x.data + sb.keep_it_steady()(x).data)
    assert repr(double) == "shortcut(keep_it_steady())"
    with pytest.raises(sb.WrongShapeError, match="same shape"):
        sb.shortcut(sb.mash())(x)
    with pytest.raises(sb.WrongThingError, match="layers to go around"):
        sb.shortcut()
    with pytest.raises(sb.WrongThingError, match="layers to go around"):
        sb.shortcut(3)  # type: ignore[arg-type]
    assert sb.Residual is sb.Shortcut


def test_thinking_block() -> None:
    block = sb.thinking_block(2)
    assert repr(block) == "thinking_block(heads=2)"
    assert block(sentences()).shape == (3, 5, 8)
    assert repr(block) == "thinking_block(heads=2, size=8)"
    assert repr(sb.thinking_block(wider=2)) == "thinking_block(heads=1, wider=2)"
    with pytest.raises(sb.WrongShapeError, match="words of 8 numbers, but got 4"):
        block(sb.ones(1, 2, 4))
    with pytest.raises(sb.WrongShapeError, match="wider to be a whole number"):
        sb.thinking_block(wider=0)
    assert sb.TransformerBlock is sb.ThinkingBlock


def test_attention_can_only_look_back() -> None:
    layer = sb.pay_attention(2, only_looks_back=True)
    x = sentences()
    out = layer(x)
    assert repr(layer) == "pay_attention(heads=2, only_looks_back=True, size=8)"
    looks: Any = layer.last_looks
    assert np.allclose(np.triu(looks[0, 0], k=1), 0.0)  # never a later word
    assert looks[0, 0, 0, 0] == pytest.approx(1.0)  # the first word only sees itself
    changed = x.data.copy()
    changed[:, -1] += 5  # change the last word: the words before it don't see it
    after = layer(sb.numbers(changed)).data
    assert np.allclose(after[:, :-1], out.data[:, :-1], atol=1e-5)
    assert not np.allclose(after[:, -1], out.data[:, -1])


def test_thinking_block_can_only_look_back() -> None:
    block = sb.thinking_block(2, only_looks_back=True)
    assert block.attention.only_looks_back
    assert repr(block) == "thinking_block(heads=2, only_looks_back=True)"
    x = sentences()
    out = block(x).data
    changed = x.data.copy()
    changed[:, -1] += 5
    assert np.allclose(block(sb.numbers(changed)).data[:, :-1], out[:, :-1], atol=1e-5)


def test_blame_through_attention_that_only_looks_back() -> None:
    check_blame(sb.pay_attention(2, only_looks_back=True), sentences())
