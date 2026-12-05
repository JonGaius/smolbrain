"""What a brain looks at, and what it answers."""

import pytest

import smolbrain as sb


def test_columns_and_images() -> None:
    assert sb.columns(8).shape == (8,)
    assert str(sb.columns(1)) == "1 column"
    assert str(sb.columns(8)) == "8 columns"
    assert sb.image(28, 28).shape == (28, 28)
    assert str(sb.image(28, 28)) == "28 x 28 images"
    assert sb.image(32, 32, colors=3).shape == (32, 32, 3)
    assert str(sb.image(32, 32, colors=3)) == "32 x 32 images in 3 colors"


@pytest.mark.parametrize("size", [0, -1, 2.5, True])
def test_sizes_must_be_whole_numbers(size: object) -> None:
    with pytest.raises(sb.WrongShapeError, match="whole numbers"):
        sb.columns(size)  # type: ignore[arg-type]


def test_one_of_by_count_or_names() -> None:
    assert sb.one_of(10).neurons == 10
    assert str(sb.one_of(10)) == "one of 10 choices"
    assert str(sb.one_of("cat", "dog")) == "one of: cat, dog"


@pytest.mark.parametrize(
    ("choices", "error", "message"),
    [
        ((1,), sb.BadDataError, "one choice isn't a choice"),
        (("cat",), sb.BadDataError, "at least 2"),
        (("cat", "cat"), sb.BadDataError, "same name twice"),
        ((), sb.WrongThingError, "how many choices"),
        ((2, "cat"), sb.WrongThingError, "how many choices"),
        ((True,), sb.WrongThingError, "how many choices"),
    ],
)
def test_one_of_needs_real_choices(
    choices: tuple[object, ...], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        sb.one_of(*choices)  # type: ignore[arg-type]


def test_one_of_prepares_names_and_columns() -> None:
    answers = sb.one_of("cat", "dog", "bird")
    assert answers.prepare(["dog", "bird"]).tolist() == [1, 2]
    assert answers.prepare([[0], [2]]).tolist() == [0, 2]
    assert answers.prepare("dog").tolist() == [1]


def test_one_of_complains_about_unknown_names_and_big_answers() -> None:
    with pytest.raises(sb.BadDataError, match='did you mean "dog"'):
        sb.one_of("cat", "dog").prepare(["dgo"])
    with pytest.raises(sb.BadDataError, match=r"sb\.one_of\(4\)"):
        sb.one_of(3).prepare([0, 3])


def test_one_of_reads_the_biggest_score() -> None:
    scores = sb.numbers([[0.1, 2.0, 0.3], [5.0, 1.0, 0.0]])
    assert sb.one_of(3).read(scores) == [1, 0]
    assert sb.one_of("a", "b", "c").read(scores) == ["b", "a"]


def test_yes_or_no() -> None:
    answers = sb.yes_or_no()
    assert answers.prepare([True, False]).shape == (2, 1)
    assert answers.read(sb.numbers([[0.7], [0.2]])) == [True, False]
    with pytest.raises(sb.BadDataError, match="1 \\(yes\\) or 0 \\(no\\)"):
        answers.prepare([0, 2])


def test_some_of() -> None:
    answers = sb.some_of("cat", "dog", "bird")
    assert str(answers) == "some of: cat, dog, bird"
    assert answers.prepare([["cat", "bird"], []]).tolist() == [[1, 0, 1], [0, 0, 0]]
    assert answers.prepare([[1, 1, 0]]).tolist() == [[1, 1, 0]]
    chances = sb.numbers([[0.9, 0.1, 0.8], [0.2, 0.3, 0.1]])
    assert answers.read(chances) == [["cat", "bird"], []]
    assert sb.some_of(3).read(chances) == [[0, 2], []]
    assert str(sb.some_of(3)) == "some of 3 choices"


def test_some_of_complains() -> None:
    with pytest.raises(sb.BadDataError, match='"fish" is not one of the choices'):
        sb.some_of("cat", "dog").prepare([["cat", "fish"]])
    with pytest.raises(sb.WrongShapeError, match="one row of 2"):
        sb.some_of(2).prepare([1, 0])
    with pytest.raises(sb.BadDataError):
        sb.some_of(2).prepare([[1, 3]])


def test_some_of_trains() -> None:
    sb.same_luck(0)
    bro = sb.Brain()
    bro.looks_at(sb.columns(2))
    bro.thinks_with(sb.neurons(8))
    bro.answers(sb.some_of("first", "second"))
    inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
    answers: list[list[str]] = [[], ["second"], ["first"], ["first", "second"]]
    bro.be_wrong_less(inputs, answers, times=300, quiet=True)
    assert bro.guess(inputs) == answers


def test_a_number() -> None:
    assert str(sb.a_number()) == "a number"
    assert str(sb.a_number(2)) == "2 numbers"
    assert sb.a_number().prepare([1.0, 2.0]).shape == (2, 1)
    assert sb.a_number().read(sb.numbers([[1.5], [2.5]])) == [1.5, 2.5]
    assert sb.a_number(2).read(sb.numbers([[1.5, 2.5]])) == [[1.5, 2.5]]
    with pytest.raises(sb.WrongShapeError, match="at least 1"):
        sb.a_number(0)


def test_answers_must_be_made_by_a_subclass() -> None:
    with pytest.raises(NotImplementedError):
        sb.Answers().prepare([1])
    with pytest.raises(NotImplementedError):
        sb.Answers().read(sb.numbers([1]))


def test_answers_from_numbers() -> None:
    assert sb.one_of(3).prepare(sb.numbers([0.0, 2.0])).tolist() == [0, 2]
    assert sb.some_of("a", "b").prepare(sb.numbers([[1.0, 0.0]])).tolist() == [[1, 0]]


# ---------------------------------------------------------------- guessing from the data


@pytest.mark.parametrize(
    ("answers", "words"),
    [
        (["top", "left", "top", "right"], "one of: left, right, top"),
        ([["cat", "dog"], [], ["bird"]], "some of: bird, cat, dog"),
        ([0, 1, 1, 0], "yes or no"),
        ([True, False], "yes or no"),
        ([[0], [1]], "yes or no"),
        ([[1, 0, 1], [0, 0, 1]], "some of 3 choices"),
        ([1.5, 2.0, 3.25], "a number"),
        ([32, 50, 68], "a number"),
        ([1, 2, 3], "a number"),
        ([[1.5, 2.0], [3.0, 4.0]], "2 numbers"),
    ],
)
def test_answers_from_data(answers: object, words: str) -> None:
    from smolbrain.brain.outputs import answers_from_data

    assert str(answers_from_data(answers)) == words


def test_whole_numbers_from_0_are_not_guessed() -> None:
    from smolbrain.brain.outputs import answers_from_data

    with pytest.raises(sb.NoAnswerError, match=r"sb\.one_of\(3\)"):
        answers_from_data([0, 1, 2, 1])


def test_looks_at_shortcut_errors() -> None:
    from smolbrain.brain.inputs import as_looks_at, looks_at_from_data

    assert as_looks_at((4, 4, 3)) == sb.image(4, 4, colors=3)
    assert looks_at_from_data((5,)) == sb.columns(5)
    assert looks_at_from_data((4, 4)) == sb.image(4, 4)
    assert looks_at_from_data((4, 4, 3)) == sb.image(4, 4, colors=3)
    assert looks_at_from_data((1, 2, 3, 4)) is None
    with pytest.raises(sb.WrongThingError):
        as_looks_at((1, 2, 3, 4))


def test_next_word() -> None:
    answers = sb.next_word(["?", "a", "b"])
    assert str(answers) == "the next piece of text, among 3"
    assert answers.neurons == 3
    assert answers.choices == ["?", "a", "b"]
    assert answers.prepare([[1, 2], [2, 0]]).shape == (2, 2)
    scores = sb.numbers([[[0, 5, 0], [0, 0, 5]], [[5, 0, 0], [0, 5, 0]]])
    assert answers.read(scores) == ["b", "a"]  # after the last piece
    assert answers.read(scores[:, -1]) == ["b", "a"]
    assert answers.read_answers(sb.numbers([[1, 2], [2, 0]])) == ["b", "?"]
    sure = answers.sureness(scores)
    assert max(sure[0], key=sure[0].__getitem__) == "b"
    with pytest.raises(sb.BadDataError, match="knows 3 pieces"):
        answers.prepare([[3, 0]])
    with pytest.raises(sb.WrongThingError, match="at least 2"):
        sb.next_word(["a"])
