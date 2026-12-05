"""Blabber (chapter 11): a small language model that learns from text, and writes."""

from pathlib import Path

import pytest

import smolbrain as sb
from smolbrain.layers import PositionTag, ThinkingBlock

TEXT = "to be or not to be, that is the question. " * 30


def blabber(**settings: object) -> sb.Blabber:
    sb.same_luck(0)
    bro = sb.Blabber("bard", context=8, **settings)  # type: ignore[arg-type]
    bro.here_is_stuff(TEXT, quiet=True)
    return bro


def test_a_blabber_is_a_brain_that_writes(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    bro = sb.Blabber("bard", context=8)
    assert repr(bro) == 'Blabber("bard": tiny, reads 8 pieces at once)'
    assert isinstance(bro, sb.Brain)
    assert all(block.only_looks_back for block in bro.layers if isinstance(block, ThinkingBlock))
    bro.here_is_stuff(sb.Text(TEXT, "hamlet"))
    assert "cuts text into 16 pieces, one per letter (from the hamlet text)" in (
        capsys.readouterr().out
    )
    assert repr(bro) == 'Blabber("bard": tiny, reads 8 pieces at once, 16 pieces)'
    assert str(bro.input) == "text, 8 pieces at a time"
    assert str(bro.output) == "the next piece of text, among 16"
    assert bro.chop("to be") == ["t", "o", " ", "b", "e"]
    assert bro.unchop(bro.chop("to be")) == "to be"
    assert bro.count_pieces("to be") == 5
    assert sb.GPT is sb.Blabber


def test_it_learns_to_guess_the_next_piece() -> None:
    bro = blabber()
    before = bro.how_wrong(TEXT)
    history = bro.be_wrong_less(times=8, step=0.01, quiet=True, check_with=TEXT[:200])
    assert len(history.check_losses) == 8
    assert bro.how_wrong() < before / 2
    assert bro.guess("to be or not to b") == "e"
    sure = bro.how_sure("to be or not to b", count=3)
    assert next(iter(sure)) == "e"
    assert len(sure) == 3
    assert "it learns in bites of 32 windows" in bro.why()


def test_it_writes() -> None:
    bro = blabber()
    bro.be_wrong_less(TEXT, times=8, step=0.01, quiet=True)
    sb.same_luck(1)
    text = bro.make_stuff_up("to be", max_pieces=30)
    assert text.startswith("to be")
    assert len(text) == 35
    assert bro.make_stuff_up("to be", max_pieces=10, weirdness=0) == bro.make_stuff_up(
        "to be", max_pieces=10, weirdness=0
    )
    stopped = bro.make_stuff_up("to be", max_pieces=100, weirdness=0, stop_at=" or")
    assert stopped.endswith(" or")
    assert len(stopped) < 30
    sb.same_luck(1)
    wild = bro.generate("to be", max_tokens=30, temperature=1.0)
    assert wild == text


def test_it_writes_live(capsys: pytest.CaptureFixture[str]) -> None:
    bro = blabber()
    text = bro.make_stuff_up("to", max_pieces=12, stop_at=" ", live=True)
    assert capsys.readouterr().out == text + "\n"


def test_it_writes_before_learning_anything() -> None:
    bro = blabber()
    assert len(bro.make_stuff_up("t", max_pieces=3)) == 4
    tags = [layer for layer in bro.layers if isinstance(layer, PositionTag)]
    assert tags[0].weights is not None
    assert tags[0].weights.shape[0] == 8  # built for a whole window, not for the prompt


def test_it_reads_only_its_last_pieces() -> None:
    bro = blabber()
    long = TEXT[:50]
    assert bro.guess(long) == bro.guess(long[-8:])
    assert bro._read("abc").shape == (1, 3)


def test_a_chopper_of_your_own() -> None:
    chopper = sb.make_chopper(TEXT, pieces=30)
    sb.same_luck(0)
    bro = sb.Blabber("bard", size="tiny", context=8, chopper=chopper)
    assert bro.chopper is chopper
    bro.be_wrong_less(TEXT, times=1, quiet=True)
    assert "chopper(30 pieces, 14 glued)" in bro.why()
    with pytest.raises(sb.WrongThingError, match="already learned"):
        bro.uses_chopper(sb.make_chopper(TEXT))
    with pytest.raises(sb.WrongThingError, match="needs a chopper"):
        sb.Blabber().uses_chopper("abc")  # type: ignore[arg-type]


def test_keep_and_open_a_blabber(tmp_path: Path) -> None:
    bro = blabber(chopper=sb.make_chopper(TEXT, pieces=25))
    bro.be_wrong_less(times=2, quiet=True, bite_size=16)
    bro.keep(tmp_path / "bard", quiet=True)
    back = sb.open(tmp_path / "bard")
    assert isinstance(back, sb.Blabber)
    assert back.context == 8
    assert back.how_big == "tiny"
    assert back.chopper is not None
    assert back.chopper.pieces == bro.chopper.pieces  # type: ignore[union-attr]
    assert back.chopper.glued == bro.chopper.glued  # type: ignore[union-attr]
    assert back.how_sure("to be or n") == bro.how_sure("to be or n")
    assert back.history.losses == bro.history.losses


def test_budget_and_inside(capsys: pytest.CaptureFixture[str]) -> None:
    bro = blabber()
    found = bro.budget(TEXT, quiet=True)
    assert found.bite_size == 32
    bro.show_me_inside()
    inside = capsys.readouterr().out
    assert "word_to_numbers(32, words=16)" in inside
    assert "thinking_block(heads=2, only_looks_back=True, size=32)" in inside
    assert "neurons(16, inputs=32, then=None)" in inside


def test_bigger_blabbers() -> None:
    small = sb.Blabber(size="small")
    assert len([layer for layer in small.layers if isinstance(layer, ThinkingBlock)]) == 4
    assert small.layers[0].size == 64  # type: ignore[attr-defined]


def test_blabber_explains_its_mistakes() -> None:
    with pytest.raises(sb.BadDataError, match='no Blabber of size "huge"'):
        sb.Blabber(size="huge")
    with pytest.raises(sb.BadDataError, match="at least 2"):
        sb.Blabber(context=1)
    empty = sb.Blabber()
    with pytest.raises(sb.NoDataError, match="no chopper"):
        empty.make_stuff_up("to")
    with pytest.raises(sb.NoDataError, match="no chopper"):
        empty.budget()
    with pytest.raises(sb.NoDataError, match="has no text"):
        empty.how_wrong()
    with pytest.raises(sb.WrongThingError, match="learns from text, got int"):
        empty.here_is_stuff(3)
    bro = blabber()
    with pytest.raises(sb.BadDataError, match="too short for even one window"):
        bro.be_wrong_less("to be")
    with pytest.raises(sb.WrongThingError, match="answers are in the text"):
        bro.how_wrong(TEXT, [1, 2])
    with pytest.raises(sb.WrongThingError, match="no right answers"):
        bro.prove_it(TEXT)
    with pytest.raises(sb.WrongThingError, match="reads text, got int"):
        bro.guess(3)
    with pytest.raises(sb.BadDataError, match="a prompt to start from"):
        bro.make_stuff_up("")
    with pytest.raises(sb.BadDataError, match="some text to guess"):
        bro.how_sure("")
    with pytest.raises(sb.BadDataError, match="max_pieces"):
        bro.make_stuff_up("to", max_pieces=0)
    with pytest.raises(sb.BadDataError, match="weirdness"):
        bro.make_stuff_up("to", weirdness=-1)
    with pytest.raises(sb.BadDataError, match="stop_at"):
        bro.make_stuff_up("to", stop_at="")
    with pytest.raises(sb.WrongShapeError, match="reads up to 8 pieces"):
        bro(sb.zeros(1, 9))


def test_open_a_brain_of_an_unknown_kind(tmp_path: Path) -> None:
    from smolbrain.brain import keeping

    bro = blabber()
    recipe = keeping._brain_recipe(bro)
    recipe["brain_kind"] = "oracle"
    with pytest.raises(sb.BadFileError, match='kind "oracle"'):
        keeping._rebuild(recipe)


def test_it_reads_numbers_too() -> None:
    bro = blabber()
    assert bro._read([[1, 2, 3]]).shape == (1, 3)


def test_a_roll_past_rounding_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from smolbrain.backend import get_backend

    bro = blabber()
    backend = get_backend()
    monkeypatch.setattr(backend, "chance", lambda shape, dtype: backend.array([1.5], dtype))
    assert bro.make_stuff_up("t", max_pieces=1) == "t" + bro.chopper.pieces[-1]  # type: ignore[union-attr]
