"""What real language models add (chapter 12): swish, RMSNorm, spins, shared labels, gates."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import smolbrain as sb
from smolbrain.efficiency.quantization import squeeze_numbers, squeezed_bytes
from smolbrain.layers import remembering
from smolbrain.training.losses import surprise


def test_swish_lets_big_numbers_through() -> None:
    x = sb.numbers([-10.0, 0.0, 10.0, 1.0])
    found = sb.swish(x).tolist()
    assert found[0] == pytest.approx(0, abs=1e-3)
    assert found[1] == 0
    assert found[2] == pytest.approx(10, abs=1e-3)
    assert found[3] == pytest.approx(1 / (1 + math.exp(-1)))
    assert sb.silu is sb.swish


def test_keep_it_steady_without_centering() -> None:
    layer = sb.keep_it_steady(center=False)
    x = sb.numbers([[3.0, 4.0]])
    size = math.sqrt((9 + 16) / 2 + 1e-5)
    assert layer(x).tolist()[0] == pytest.approx([3 / size, 4 / size])
    assert layer.shift is None
    assert repr(layer) == "keep_it_steady(center=False)"
    assert repr(sb.RMSNorm()) == "keep_it_steady(center=False)"


def test_heads_can_share_their_labels() -> None:
    sb.same_luck(0)
    attention = sb.pay_attention(4, share_labels=2, biases=False)
    out = attention(sb.random(2, 5, 8))
    assert out.shape == (2, 5, 8)
    assert attention.labels is not None
    assert attention.labels.shape == (8, 4)
    assert attention.biases is None
    assert attention.last_looks is not None
    assert attention.last_looks.shape == (2, 4, 5, 5)
    assert repr(attention) == "pay_attention(heads=4, share_labels=2, size=8)"
    with pytest.raises(sb.WrongShapeError, match="3 must divide 4"):
        sb.pay_attention(4, share_labels=3)


def test_sharing_labels_is_copying_them() -> None:
    """Two heads sharing labels give the same answers as two heads with equal labels."""
    sb.same_luck(0)
    shared = sb.pay_attention(2, share_labels=1)
    x = sb.random(1, 4, 4)
    shared(x)
    alone = sb.pay_attention(2)
    alone(x)
    assert shared.labels is not None
    assert shared.contents is not None
    alone.questions, alone.mix, alone.biases = shared.questions, shared.mix, shared.biases
    alone.labels = sb.Numbers(np.concatenate([shared.labels.data] * 2, 1))
    alone.contents = sb.Numbers(np.concatenate([shared.contents.data] * 2, 1))
    assert np.allclose(shared(x).data, alone(x).data, atol=1e-6)


def test_spinning_scores_depend_on_how_far_apart() -> None:
    """With spins, the same two words get the same score wherever they are."""
    sb.same_luck(0)
    attention = sb.pay_attention(1, spins=True)
    word = sb.random(1, 1, 8)
    other = sb.random(1, 1, 8)
    filler = sb.zeros(1, 1, 8)
    attention(sb.stack([word[0, 0], other[0, 0]], 0).reshape(1, 2, 8))
    first = attention.last_looks
    attention(sb.stack([filler[0, 0], filler[0, 0], word[0, 0], other[0, 0]], 0).reshape(1, 4, 8))
    later = attention.last_looks
    assert first is not None
    assert later is not None
    # Row "other" (the 2nd, then the 4th): its share for "word" vs itself, ignoring filler.
    a = first[0, 0, 1, 0] / first[0, 0, 1, 1]
    b = later[0, 0, 3, 2] / later[0, 0, 3, 3]
    assert a == pytest.approx(b, rel=1e-4)
    assert repr(attention) == "pay_attention(heads=1, spins=True, size=8)"


def test_remembering_reads_one_word_at_a_time() -> None:
    sb.same_luck(0)
    attention = sb.pay_attention(2, only_looks_back=True, spins=True)
    x = sb.random(1, 5, 8)
    with sb.no_blame():
        whole = attention(x).data
        with remembering([attention]):
            parts = [attention(x[:, :3]).data]
            parts += [attention(x[:, i : i + 1]).data for i in range(3, 5)]
    assert np.allclose(np.concatenate(parts, 1), whole, atol=1e-5)
    assert attention._memory is None


def test_a_gated_block() -> None:
    sb.same_luck(0)
    block = sb.thinking_block(2, middle=6, gated=True, center=False, biases=False, spins=True)
    out = block(sb.random(2, 3, 4))
    assert out.shape == (2, 3, 4)
    assert block.gate_weights is not None
    assert block.gate_weights.shape == (4, 6)
    assert block.wide_biases is None
    assert repr(block) == "thinking_block(heads=2, middle=6, gated=True, spins=True, size=4)"
    loss = (block(sb.random(2, 3, 4)) ** 2).mean()
    loss.find_who_to_blame()
    assert block.gate_weights.blame is not None
    assert repr(sb.thinking_block(1, wider=2)) == "thinking_block(heads=1, wider=2)"


def test_modern_layers_are_kept(tmp_path: Path) -> None:
    sb.same_luck(0)
    bro = sb.Brain("modern")
    bro.thinks_with(
        sb.word_to_numbers(8),
        sb.thinking_block(4, middle=12, gated=True, share_labels=2, spins=True, center=False),
        sb.pay_attention(2, only_looks_back=True, spins=True, spin_speed=500.0, biases=False),
        sb.keep_it_steady(center=False),
        sb.mash(),
    )
    data = sb.from_sentences(["a b c", "b c a", "c a b", "a c b"], ["x", "y", "x", "y"])
    bro.here_is_stuff(data)
    bro.be_wrong_less(times=1, quiet=True)
    bro.keep(tmp_path / "modern", quiet=True)
    again = sb.open(tmp_path / "modern")
    assert [repr(layer) for layer in again.layers] == [repr(layer) for layer in bro.layers]
    attention = again.layers[2]
    assert isinstance(attention, sb.PayAttention)
    assert attention.spin_speed == 500.0
    assert again.guess("a b c") == bro.guess("a b c")


def test_four_bits() -> None:
    sb.same_luck(0)
    weights = sb.random(70, 9)
    four = squeeze_numbers(weights, 4)
    assert repr(four) == "squeezed(4 bits, shape (70, 9))"
    assert four.shape == (70, 9)
    biggest = np.abs(weights.data).max()
    assert np.abs(four.data - weights.data).max() <= biggest / 7
    assert four.nbytes == 96 * 9 // 2 + 3 * 9 * 2  # 3 groups of 32 rows, 2-byte scales
    assert squeezed_bytes(weights, 4) == four.nbytes
    assert squeezed_bytes(four, 8) == four.nbytes


def test_a_four_bit_brain_is_kept(tmp_path: Path) -> None:
    sb.same_luck(0)
    bro = sb.Brain("flowers")
    bro.thinks_with(8)
    bro.here_is_stuff(sb.datasets.flowers())
    bro.be_wrong_less(times=3, quiet=True)
    bro.squeeze(4, quiet=True)
    bro.keep(tmp_path / "four", quiet=True)
    again = sb.open(tmp_path / "four")
    first = again.layers[0]
    assert isinstance(first, sb.Neurons)
    assert isinstance(first.weights, sb.Numbers)
    assert first.weights.shape == (4, 8)
    flowers = sb.datasets.flowers()
    assert again.guess(flowers.inputs[:5]) == bro.guess(flowers.inputs[:5])


def test_nothing_to_guess_does_not_count() -> None:
    scores = sb.numbers([[2.0, 0.0], [0.0, 2.0], [5.0, -5.0]])
    every = surprise(scores[:2], sb.numbers([0, 1])).item()
    some = surprise(scores, sb.numbers([0, 1, -1])).item()
    assert some == pytest.approx(every)
    words = sb.numbers([[[2.0, 0.0], [0.0, 2.0]]])
    assert surprise(words, sb.numbers([[0, -1]])).item() == pytest.approx(
        surprise(scores[:1], sb.numbers([0])).item()
    )
    with pytest.raises(sb.BadDataError, match="or -1: nothing to guess"):
        surprise(scores, sb.numbers([0, 1, -2]))
