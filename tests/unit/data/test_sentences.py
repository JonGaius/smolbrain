"""Sentences as data (chapter 10): from_sentences, who_did_it."""

import pytest

import smolbrain as sb
from smolbrain.data.text import to_numbers, to_words


def test_from_sentences_numbers_each_word() -> None:
    data = sb.from_sentences(["the cat saw the dog", "a dog"], ["cat", "dog"])
    assert data.vocabulary == ["", "?", "a", "cat", "dog", "saw", "the"]
    assert data.inputs.tolist() == [[6, 3, 5, 6, 4], [2, 4, 0, 0, 0]]
    assert data.right_answers() == ["cat", "dog"]
    assert data.example_words == "sentences of 5 words"
    assert repr(data).startswith('Dataset("sentences": 2 examples of sentences of 5 words')
    assert sb.TextVectorization is sb.from_sentences


def test_from_sentences_with_numbers_as_answers() -> None:
    data = sb.from_sentences(["good", "bad"], [1.0, 0.0], length=3, name="moods")
    assert data.answers_are_numbers
    assert data.inputs.shape == (2, 3)
    assert data.name == "moods"


def test_long_sentences_are_cut_with_a_warning() -> None:
    with pytest.warns(sb.TooMuchChoppingWarning, match="1 sentence was longer than 2 words"):
        data = sb.from_sentences(["one two three", "one"], ["a", "b"], length=2)
    assert data.inputs.tolist() == [[2, 4], [2, 0]]  # "", "?", one, three, two
    with pytest.warns(sb.TooMuchChoppingWarning, match="2 sentences were"):
        to_numbers(["a b c", "a b c"], data.vocabulary or [], 1)


def test_unknown_words_and_back_to_words() -> None:
    vocabulary = ["", "?", "cat", "the"]
    numbers = to_numbers("the dog", vocabulary, 4)
    assert numbers.tolist() == [[3, 1, 0, 0]]
    assert to_words(numbers.reshape(-1), vocabulary) == "the ?"
    assert to_words([3, 2, 9], vocabulary) == "the cat ?"


@pytest.mark.parametrize(
    ("sentences", "match"),
    [([], "list of sentences"), ([1, 2], "list of sentences"), (["", " "], "no words at all")],
)
def test_strange_sentences(sentences: list[object], match: str) -> None:
    with pytest.raises(sb.BadDataError, match=match):
        sb.from_sentences(sentences, ["a"] * len(sentences))  # type: ignore[arg-type]


@pytest.mark.parametrize("length", [0, -2, 2.5, True])
def test_strange_lengths(length: object) -> None:
    with pytest.raises(sb.BadDataError, match="length is a number of words"):
        sb.from_sentences(["a b"], ["x"], length=length)  # type: ignore[arg-type]


def test_peek_shows_sentences(capsys: pytest.CaptureFixture[str]) -> None:
    sb.peek(sb.from_sentences(["the cat saw the dog", "a dog"], ["cat", "dog"]), 2)
    text = capsys.readouterr().out
    assert "  the cat saw the dog  ->  cat\n  a dog                ->  dog" in text


def test_who_did_it() -> None:
    data = sb.datasets.who_did_it(500)
    assert len(data) == 500
    assert data.inputs.shape == (500, 18)
    assert data.choices == ["bee", "cat", "cow", "dog", "fox", "hen", "owl", "pig"]
    again = sb.datasets.who_did_it(500)
    assert again.inputs.tolist() == data.inputs.tolist()  # the same every time
    vocabulary = data.vocabulary or []
    for row, answer in zip(data.inputs.tolist()[:50], data.right_answers()[:50], strict=True):
        words = to_words(row, vocabulary).split()
        doer = words[-1] if "by" in words else words[1 if words[1] in data.choices else 2]
        assert doer == answer
    calm = sb.datasets.who_did_it(200, chatter=False)
    assert all("who" not in to_words(row, calm.vocabulary or []) for row in calm.inputs.tolist())
    with pytest.raises(sb.BadDataError, match="from 1"):
        sb.datasets.who_did_it(0)


def test_a_brain_cuts_long_sentences_with_its_own_advice() -> None:
    bro = sb.Brain()
    bro.looks_at(sb.sentences(3, ["", "?", "a"]))
    bro.answers("x", "y")
    bro.thinks_with(sb.word_to_numbers(2), sb.mash())
    with pytest.warns(sb.TooMuchChoppingWarning, match="reads 3 words at most") as caught:
        bro.guess("a a a a")
    assert caught[0].filename == __file__
