"""A brain that reads sentences (chapter 10)."""

from pathlib import Path

import numpy as np
import pytest

import smolbrain as sb
from smolbrain.brain.inputs import looks_at_from_data


@pytest.fixture(scope="module")
def stories() -> tuple[sb.Dataset, sb.Dataset]:
    sb.same_luck(0)
    return sb.split(sb.datasets.who_did_it(1500), keep_for_later=0.2)


def reader(*layers: sb.Layer | int) -> sb.Brain:
    sb.same_luck(0)
    bro = sb.Brain("who did it")
    bro.thinks_with(*layers)
    return bro


def test_a_brain_with_attention_learns_who_did_it(
    stories: tuple[sb.Dataset, sb.Dataset], capsys: pytest.CaptureFixture[str]
) -> None:
    learning, later = stories
    bro = reader(sb.word_to_numbers(16), sb.position_tag(), sb.pay_attention(), sb.mash(), 32)
    bro.here_is_stuff(learning)
    bro.be_wrong_less(times=8, quiet=True)
    assert (bro.prove_it(later, quiet=True).score or 0) > 0.9
    assert bro.guess("the dog was seen by the cat") == "cat"
    assert bro.guess(["the dog saw the cat", "the hen was found by the pig"]) == ["dog", "pig"]
    sure = bro.how_sure("the fox saw the bee")
    assert max(sure, key=sure.get) == "fox"
    capsys.readouterr()
    shares = bro.who_looks_at_whom("the dog was seen by the cat")
    text = capsys.readouterr().out
    assert shares.shape == (18, 18)
    assert np.allclose(shares.data.sum(axis=-1), 1.0, atol=1e-5)
    assert 'layer 3, pay_attention(heads=1, size=16): "the dog was seen by the cat"' in text
    assert "(empty)" in text
    assert sb.Brain.attention_map is sb.Brain.who_looks_at_whom


def test_show_me_inside_and_keep(
    stories: tuple[sb.Dataset, sb.Dataset], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    learning, later = stories
    bro = reader(
        sb.word_to_numbers(8),
        sb.position_tag(),
        sb.thinking_block(2, wider=2),
        sb.shortcut(sb.keep_it_steady(), sb.pay_attention(2)),
        sb.remembers_order(8, every_step=True),
        sb.remembers_order(8, kind="simple", every_step=True),
        sb.mash(),
        16,
    )
    bro.here_is_stuff(learning)
    bro.be_wrong_less(times=1, quiet=True)
    capsys.readouterr()
    bro.show_me_inside()
    text = capsys.readouterr().out
    assert "looks at sentences of 18 words" in text
    assert "word_to_numbers(8, words=33)" in text
    assert "18 x 8" in text
    bro.keep(tmp_path / "reader", quiet=True)
    again = sb.open(tmp_path / "reader")
    assert again.input is not None
    assert again.input.vocabulary == tuple(learning.vocabulary or [])
    assert again.guess(later) == bro.guess(later)
    assert again.guess("the cat saw the dog") == bro.guess("the cat saw the dog")
    assert [repr(layer) for layer in again.layers] == [repr(layer) for layer in bro.layers]
    head = again.who_looks_at_whom("the cat saw the dog", layer=4, head=2, quiet=True)
    assert head.shape == (18, 18)
    capsys.readouterr()
    again.who_looks_at_whom("the cat saw the dog", layer=3, head=1)
    assert "thinking_block(heads=2, wider=2, size=8), head 1" in capsys.readouterr().out
    again.who_looks_at_whom("the cat saw the dog", layer=4)
    assert "2 heads together" in capsys.readouterr().out


def test_who_looks_at_whom_explains_its_mistakes(stories: tuple[sb.Dataset, sb.Dataset]) -> None:
    learning, _ = stories
    plain = reader(sb.word_to_numbers(4), sb.mash())
    plain.here_is_stuff(learning)
    plain.be_wrong_less(times=1, quiet=True)
    with pytest.raises(sb.WrongThingError, match="doesn't pay attention"):
        plain.who_looks_at_whom("the cat saw the dog")
    with pytest.raises(sb.WrongThingError, match="layers 1 to 2, not 5"):
        plain.who_looks_at_whom("the cat saw the dog", layer=5)
    with pytest.raises(sb.WrongThingError, match="layer 1, word_to_numbers"):
        plain.who_looks_at_whom("the cat saw the dog", layer=1)
    steady = reader(sb.word_to_numbers(4), sb.shortcut(sb.keep_it_steady()), sb.mash())
    steady.here_is_stuff(learning)
    steady.be_wrong_less(times=1, quiet=True)
    with pytest.raises(sb.WrongThingError, match="doesn't pay attention"):
        steady.who_looks_at_whom("the cat saw the dog")
    looking = reader(sb.word_to_numbers(4), sb.pay_attention(), sb.mash())
    looking.here_is_stuff(learning)
    looking.be_wrong_less(times=1, quiet=True)
    with pytest.raises(sb.WrongThingError, match="1 head: 1 to 1, not 2"):
        looking.who_looks_at_whom("the cat saw the dog", head=2)
    flowers = sb.Brain()
    flowers.thinks_with(sb.make_it_fair(), sb.neurons(4))
    flowers.be_wrong_less(sb.datasets.flowers(), times=1, quiet=True)
    with pytest.raises(sb.WrongThingError, match="got text, but it doesn't read sentences"):
        flowers.guess("the cat saw the dog")
    with pytest.raises(sb.WrongThingError, match="doesn't read sentences"):
        flowers.who_looks_at_whom([5.0, 3.0, 1.5, 0.2])


def test_the_word_table_is_sized_from_the_vocabulary() -> None:
    bro = sb.Brain()
    bro.looks_at(sb.sentences(4, ["", "?", "a", "b", "c"]))
    bro.answers("x", "y")
    bro.thinks_with(sb.word_to_numbers(3), sb.mash())
    assert bro.guess("a b") in ("x", "y")
    table = bro.layers[0].what_it_knows()["weights"]
    assert table.shape == (5, 3)
    assert str(bro.input) == "sentences of 4 words"
    assert looks_at_from_data((6,), ["", "?"]) == sb.sentences(6, ["", "?"])
    with pytest.raises(sb.WrongShapeError, match="sentences"):
        sb.sentences(0, ["a"])


def test_the_budget_of_a_reader(stories: tuple[sb.Dataset, sb.Dataset]) -> None:
    learning, _ = stories
    bro = reader(sb.word_to_numbers(16), sb.remembers_order(16), 16)
    budget = bro.budget(learning, quiet=True)
    assert budget.numbers == 33 * 16 + (16 * 48 + 16 * 48 + 48) + (16 * 16 + 16) + (16 * 8 + 8)
    assert budget.bite > 0
