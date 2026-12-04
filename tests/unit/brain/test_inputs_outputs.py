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
    brain = sb.Brain()
    brain.looks_at(sb.columns(2))
    brain.thinks_with(sb.neurons(8))
    brain.answers(sb.some_of("first", "second"))
    inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
    answers: list[list[str]] = [[], ["second"], ["first"], ["first", "second"]]
    brain.be_wrong_less(inputs, answers, times=300, quiet=True)
    assert brain.guess(inputs) == answers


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
