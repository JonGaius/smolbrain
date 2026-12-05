"""The chopper (chapter 11): text cut into pieces, and glued back."""

import pytest

import smolbrain as sb
from smolbrain.llm.tokenizer import UNKNOWN_PIECE

TEXT = "the cat and the hat, the bat and the rat. that is that.\n" * 20


def test_letters_only() -> None:
    chopper = sb.make_chopper("hello world")
    assert chopper.pieces == [UNKNOWN_PIECE, " ", "d", "e", "h", "l", "o", "r", "w"]
    assert len(chopper) == 9
    assert repr(chopper) == "chopper(9 pieces, letters only)"
    assert chopper.chop("hello") == ["h", "e", "l", "l", "o"]
    assert chopper.numbers("hold") == [4, 6, 5, 2]
    assert chopper.chop("help!") == ["h", "e", "l", UNKNOWN_PIECE, UNKNOWN_PIECE]
    assert chopper.count_pieces("hello world") == 11
    assert chopper.unchop(["h", "e"]) == "he"
    assert chopper.unchop([4, 3, 99]) == "he" + UNKNOWN_PIECE
    assert sb.make_chopper(sb.Text("ab"), pieces=2).pieces == [UNKNOWN_PIECE, "a", "b"]


def test_glued_pieces() -> None:
    chopper = sb.make_chopper(TEXT, pieces=30)
    assert len(chopper) == 30
    assert "glued" in repr(chopper)
    assert " the" in chopper.pieces
    pieces = chopper.chop("the cat and the hat")
    assert " the" in pieces
    assert chopper.unchop(pieces) == "the cat and the hat"
    assert chopper.unchop(chopper.numbers(TEXT)) == TEXT
    assert chopper.count_pieces(TEXT) < len(TEXT) / 2
    # Pieces never cross from one word to the next.
    assert all(piece.strip(" ").isalpha() or len(piece) == 1 for piece in chopper.pieces)
    assert chopper.chop("zebra") == [UNKNOWN_PIECE, "e", "b", "r", "a"]  # no z in the text
    assert chopper.chop("hat hat") == chopper.chop("hat hat")  # cached chunks


def test_gluing_stops_when_nothing_is_worth_it() -> None:
    chopper = sb.make_chopper("ab cd", pieces=100)
    assert len(chopper) == 6  # no pair is seen twice: only letters (and the space)


def test_chopper_aliases() -> None:
    chopper = sb.make_chopper("abc")
    assert chopper.tokenize("ab") == chopper.chop("ab")
    assert chopper.encode("ab") == chopper.numbers("ab")
    assert chopper.decode([1]) == chopper.detokenize([1]) == "a"
    assert chopper.count_tokens("abc") == 3
    assert sb.Tokenizer is sb.Chopper
    assert sb.train_tokenizer is sb.make_chopper


def test_chopper_explains_its_mistakes() -> None:
    with pytest.raises(sb.WrongThingError, match="an empty text"):
        sb.make_chopper("")
    with pytest.raises(sb.WrongThingError, match="got int"):
        sb.make_chopper(3)
    with pytest.raises(sb.BadDataError, match="at least 2"):
        sb.make_chopper("abc", pieces=1)
    with pytest.raises(sb.WrongThingError, match="cuts text, got list"):
        sb.make_chopper("abc").chop(["a"])  # type: ignore[arg-type]


def test_a_chopper_cuts_whole_texts_too() -> None:
    chopper = sb.make_chopper("abc")
    assert chopper.count_pieces(sb.Text("abcab")) == 5
