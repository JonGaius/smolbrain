"""sb.Brain with datasets: here_is_stuff, missing values, make_it_fair."""

from typing import Any

import pytest

import smolbrain as sb
from smolbrain.brain import brain as brain_module


def flowers_split() -> tuple[sb.Dataset, sb.Dataset]:
    sb.same_luck(0)
    return sb.split(sb.datasets.flowers(), keep_for_later=0.2)


def test_here_is_stuff_then_be_wrong_less(capsys: pytest.CaptureFixture[str]) -> None:
    learning, later = flowers_split()
    bro = sb.Brain("flowers")
    bro.thinks_with(sb.make_it_fair(), 16)
    bro.here_is_stuff(learning)
    bro.be_wrong_less(times=200)
    out = capsys.readouterr().out
    assert out.splitlines()[0] == (
        'brain "flowers" looks at 4 columns and answers one of: '
        "setosa, versicolor, virginica (from the flowers data)"
    )
    guesses = bro.guess(later)
    right = [later.answer_text(a) for a in later.answers.tolist()]
    assert sum(g == r for g, r in zip(guesses, right, strict=True)) >= 27
    assert bro.how_wrong(later) < 0.3
    assert bro.how_wrong() < 0.3  # its own data
    assert bro.guess([5.1, 3.5, 1.4, 0.2]) == "setosa"  # raw numbers: make_it_fair remembers


def test_a_dataset_can_be_given_directly() -> None:
    sb.same_luck(0)
    data = sb.from_lists([[0, 0], [0, 1], [1, 0], [1, 1]], ["no", "yes", "yes", "no"])
    bro = sb.Brain()
    bro.thinks_with(8)
    bro.be_wrong_less(data, times=300, quiet=True)
    assert bro.guess(data) == ["no", "yes", "yes", "no"]


def test_answers_of_a_dataset() -> None:
    zeros = sb.zeros(3, 1)
    assert str(brain_module._answers_of(sb.Dataset(zeros, sb.zeros(3), choices=4))) == (
        "one of 4 choices"
    )
    numbers = sb.Dataset(zeros, sb.zeros(3, 2), answers_are_numbers=True)
    assert str(brain_module._answers_of(numbers)) == "2 numbers"
    assert str(brain_module._answers_of(sb.Dataset(zeros, sb.numbers([0, 1, 1])))) == "yes or no"


def test_a_brain_with_its_own_choices_reads_dataset_choices_by_name() -> None:
    sb.same_luck(0)
    data = sb.from_lists([[0.0], [1.0]] * 20, ["a", "b"] * 20)
    bro = sb.Brain()
    bro.answers("b", "a")  # the other order
    bro.be_wrong_less(data, times=200, quiet=True)
    assert bro.guess([[0.0], [1.0]]) == ["a", "b"]


def test_no_data() -> None:
    bro = sb.Brain()
    with pytest.raises(sb.NoDataError, match=r"be_wrong_less\.\.\. with what"):
        bro.be_wrong_less()
    with pytest.raises(sb.NoDataError, match="not their right answers"):
        bro.how_wrong([[1.0]])
    with pytest.raises(sb.WrongThingError, match="needs a dataset"):
        bro.here_is_stuff([[1.0]])  # type: ignore[arg-type]


def test_missing_values_are_explained() -> None:
    nan = float("nan")
    data = sb.Dataset(sb.numbers([[1.0, 2.0], [3.0, nan]]), sb.numbers([1.0, 2.0]))
    data.columns = ["rooms", "bedrooms"]
    bro = sb.Brain()
    with pytest.raises(sb.BadDataError, match=r'example 1 \(counting from 0\).* in "bedrooms"'):
        bro.be_wrong_less(data, quiet=True)
    with pytest.raises(sb.BadDataError, match=r"example 0 .*value\."):
        sb.Brain().be_wrong_less([[nan]], [1.5], quiet=True)
    filled = sb.Brain()
    filled.thinks_with(sb.make_it_fair(fill_missing=True))
    filled.be_wrong_less(data, times=2, quiet=True)
    assert filled.guess([3.0, nan]) == pytest.approx(filled.guess([3.0, 2.0]))


def test_many_examples_are_learned_in_bites(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_train(*args: Any, **options: Any) -> sb.History:
        seen.update(options)
        return sb.History([1.0])

    monkeypatch.setattr(brain_module, "train_layer", fake_train)
    bro = sb.Brain()
    bro.be_wrong_less(sb.zeros(1001, 1), sb.ones(1001) * 1.5, quiet=True)
    assert seen["bite_size"] == 32
    bro.be_wrong_less(sb.zeros(1000, 1), sb.ones(1000) * 1.5, quiet=True)
    assert seen["bite_size"] is None


def test_get_to_know_goes_through_the_layers_before() -> None:
    bro = sb.Brain()
    bro.looks_at(1)
    double = sb.neurons(1, inputs=1, then=None)
    assert double.weights is not None
    double.weights.data = double.weights.data * 0 + 2
    fair = sb.make_it_fair()
    bro.thinks_with(double, fair)
    bro.answers(sb.a_number())
    bro.get_to_know(sb.numbers([[1.0], [3.0]]))
    assert fair.average is not None
    assert fair.average.tolist() == [4]  # it saw the numbers after doubling
    sb.Brain().get_to_know(sb.zeros(1, 1))  # nothing curious: nothing to do
