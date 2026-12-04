"""Dataset, from_lists, split, shuffle."""

import pytest

import smolbrain as sb


def small() -> sb.Dataset:
    return sb.from_lists([[i, i * 2] for i in range(10)], [i % 2 for i in range(10)], name="small")


def test_a_dataset_keeps_inputs_and_answers_together() -> None:
    data = small()
    assert len(data) == 10
    assert repr(data) == 'Dataset("small": 10 examples of 2 columns, answers answers)'
    picked = data.pick([3, 1])
    assert picked.inputs.tolist() == [[3, 6], [1, 2]]
    assert picked.answers.tolist() == [1, 1]


def test_one_answer_per_example() -> None:
    with pytest.raises(sb.WrongShapeError, match="3 examples and 2 answers"):
        sb.Dataset(sb.zeros(3, 2), sb.zeros(2))
    with pytest.raises(sb.WrongShapeError, match="0 answers"):
        sb.Dataset(sb.zeros(3, 2), sb.numbers(1.0))


def test_names_become_choices_in_alphabetical_order() -> None:
    data = sb.from_lists([[1], [2], [3]], ["dog", "cat", "dog"])
    assert data.choices == ["cat", "dog"]
    assert data.answers.tolist() == [1, 0, 1]
    assert data.answer_words == "one of: cat, dog"
    assert data.answer_text(1.0) == "dog"


def test_from_lists_with_numbers() -> None:
    data = sb.from_lists(sb.zeros(2, 3), sb.numbers([1.5, 2.5]))
    assert data.answers.tolist() == [1.5, 2.5]
    assert data.answer_text(1.5) == "1.5"


@pytest.mark.parametrize(
    ("shape", "words"),
    [
        ((2, 1), "1 column"),
        ((2, 3), "3 columns"),
        ((2, 4, 5), "4 x 5 images"),
        ((2, 4, 5, 3), "4 x 5 images in 3 colors"),
        ((2, 1, 1, 1, 1), "examples of shape (1, 1, 1, 1)"),
    ],
)
def test_example_words(shape: tuple[int, ...], words: str) -> None:
    assert sb.Dataset(sb.zeros(*shape), sb.zeros(2)).example_words == words


def test_answer_words_and_text() -> None:
    assert sb.Dataset(sb.zeros(2, 1), sb.zeros(2), choices=10).answer_words == "one of 10 choices"
    assert sb.Dataset(sb.zeros(2, 1), sb.zeros(2), choices=10).answer_text(7.0) == "7"
    numbers = sb.Dataset(sb.zeros(2, 1), sb.zeros(2), answers_are_numbers=True)
    assert numbers.answer_words == "a number"
    assert numbers.answer_text(2.0) == "2"
    assert numbers.answer_text("x") == "x"


def test_split_shuffles_and_keeps_a_share_for_later() -> None:
    sb.same_luck(0)
    learning, later = sb.split(small(), keep_for_later=0.2)
    assert (len(learning), len(later)) == (8, 2)
    together = sorted(learning.inputs.tolist() + later.inputs.tolist())
    assert together == small().inputs.tolist()
    sb.same_luck(0)
    assert sb.split(small(), keep_for_later=0.2)[1].inputs.tolist() == later.inputs.tolist()


@pytest.mark.parametrize("share", [0, 1, -0.5, 2])
def test_split_needs_a_share_between_0_and_1(share: float) -> None:
    with pytest.raises(sb.BadDataError, match="between 0 and 1"):
        sb.split(small(), keep_for_later=share)


def test_split_refuses_an_empty_part() -> None:
    with pytest.raises(sb.NoDataError, match="too few"):
        sb.split(small(), keep_for_later=0.01)


def test_shuffle_keeps_every_example_with_its_answer() -> None:
    sb.same_luck(1)
    mixed = sb.shuffle(small())
    assert mixed.inputs.tolist() != small().inputs.tolist()
    for (x, _), answer in zip(mixed.inputs.tolist(), mixed.answers.tolist(), strict=True):
        assert answer == x % 2


def test_right_answers_are_in_the_words_of_guess() -> None:
    assert sb.from_lists([[1], [2]], ["dog", "cat"]).right_answers() == ["dog", "cat"]
    assert sb.Dataset(sb.zeros(2, 1), sb.numbers([3, 7]), choices=10).right_answers() == [3, 7]
    assert sb.from_lists([[1], [2]], [1.5, 2.5]).right_answers() == [1.5, 2.5]


def test_one_example() -> None:
    data = sb.from_lists([[1, 2], [3, 4]], ["a", "b"])
    assert data.example(1).tolist() == [3.0, 4.0]
    assert data.example(-1).tolist() == [3.0, 4.0]
    with pytest.raises(sb.NoDataError, match="from 0 to 1"):
        data.example(2)
