"""Checking a brain's work: prove_it, how_sure, where_it_fails, worst_guesses, why..."""

import random
import warnings

import pytest

import smolbrain as sb


def zones(count: int = 300, seed: int = 0) -> sb.Dataset:
    rng = random.Random(seed)
    points, names = [], []
    for _ in range(count):
        x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
        points.append([x, y])
        names.append("top" if y > 0.3 else "left" if x < 0 else "right")
    return sb.from_lists(points, names, name="zones")


@pytest.fixture
def trained() -> tuple[sb.Brain, sb.Dataset]:
    sb.same_luck(0)
    learning, later = sb.split(zones(), keep_for_later=0.2)
    bro = sb.Brain("zones")
    bro.thinks_with(16)
    bro.be_wrong_less(learning, times=200, check_with=later, quiet=True)
    return bro, later


def test_prove_it_prints_the_score_and_the_lazy_score(
    trained: tuple[sb.Brain, sb.Dataset], capsys: pytest.CaptureFixture[str]
) -> None:
    bro, later = trained
    proof = bro.prove_it(later)
    assert proof.examples == 60
    assert proof.score is not None
    assert proof.score > 0.9
    assert proof.score > proof.lazy_score
    assert proof.loss == pytest.approx(bro.how_wrong(later))
    out = capsys.readouterr().out
    assert out.startswith(f"right {proof.right} times out of 60: ")
    assert "(always answering " in out
    assert bro.prove_it(later, quiet=True) == proof


def test_prove_it_on_numbers() -> None:
    sb.same_luck(0)
    inputs = [[i / 10] for i in range(20)]
    data = sb.from_lists(inputs, [2 * x[0] + 1 for x in inputs])
    bro = sb.Brain()
    bro.answers(sb.a_number())
    bro.be_wrong_less(data, times=300, quiet=True)
    proof = bro.prove_it(data, quiet=True)
    assert proof.score is None
    assert proof.off_by is not None
    assert proof.off_by < proof.lazy_score


def test_memorizing_is_noticed(trained: tuple[sb.Brain, sb.Dataset]) -> None:
    bro, later = trained
    shuffled = later.pick(list(range(len(later))))
    sb.same_luck(1)
    random.Random(1).shuffle(names := shuffled.right_answers())
    lies = sb.from_lists(shuffled.inputs, names)  # the same points, with the wrong answers
    with pytest.warns(sb.MemorizedItWarning, match="it memorized instead of learning"):
        bro.prove_it(lies, quiet=True)


def test_no_warning_on_the_data_it_learned_from() -> None:
    sb.same_luck(0)
    data = zones(100)
    bro = sb.Brain()
    bro.thinks_with(8)
    bro.be_wrong_less(data, times=50, quiet=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bro.prove_it(data, quiet=True)


def test_memorizing_numbers_is_noticed() -> None:
    sb.same_luck(0)
    xs = [[i / 10] for i in range(10)]
    bro = sb.Brain()
    bro.answers(sb.a_number())
    bro.thinks_with(16)
    bro.be_wrong_less(xs, [x[0] for x in xs], times=300, quiet=True)
    with pytest.warns(sb.MemorizedItWarning, match="off by"):
        bro.prove_it(sb.from_lists(xs, [5 - x[0] for x in xs]), quiet=True)


def test_how_sure_for_one_example_and_for_many(trained: tuple[sb.Brain, sb.Dataset]) -> None:
    bro, later = trained
    sure = bro.how_sure([0.0, 0.9])
    assert set(sure) == {"left", "right", "top"}
    assert max(sure, key=sure.get) == "top"
    assert sum(sure.values()) == pytest.approx(1.0, abs=1e-5)
    assert len(bro.how_sure(later)) == len(later)


def test_how_sure_for_yes_or_no_and_numbers() -> None:
    sb.same_luck(0)
    bro = sb.Brain()
    bro.thinks_with(4)
    bro.be_wrong_less([[0.0], [1.0]], [True, False], times=50, quiet=True)
    assert set(bro.how_sure([0.0])) == {True, False}
    numbers = sb.Brain()
    numbers.be_wrong_less([[0.0], [1.0]], [0.5, 2.5], times=5, quiet=True)
    with pytest.raises(sb.WrongThingError):
        numbers.how_sure([0.0])


def test_where_it_fails(
    trained: tuple[sb.Brain, sb.Dataset], capsys: pytest.CaptureFixture[str]
) -> None:
    bro, later = trained
    confusion = bro.where_it_fails(later)
    assert confusion.choices == ["left", "right", "top"]
    assert sum(map(sum, confusion.counts)) == len(later)
    right = sum(confusion.counts[i][i] for i in range(3))
    assert right == bro.prove_it(later, quiet=True).right
    assert "guessed" in capsys.readouterr().out


def test_where_it_fails_needs_choices() -> None:
    bro = sb.Brain()
    bro.answers(sb.a_number())
    with pytest.raises(sb.WrongThingError, match="worst_guesses"):
        bro.where_it_fails(sb.from_lists([[1.0]], [1.0]))


def test_worst_guesses_are_the_surest_mistakes(
    trained: tuple[sb.Brain, sb.Dataset], capsys: pytest.CaptureFixture[str]
) -> None:
    bro, later = trained
    worst = bro.worst_guesses(later, 3)
    out = capsys.readouterr().out
    wrong = len(later) - (bro.prove_it(later, quiet=True).right or 0)
    assert len(worst) == min(3, wrong)
    if wrong:
        assert out.startswith("- said ")
        assert "% sure: column 0=" in out
        assert all(g != r for g, r in zip(bro.guess(worst), worst.right_answers(), strict=True))


def test_worst_guesses_when_all_are_right(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    data = sb.from_lists([[0.0], [1.0]], ["a", "b"])
    bro = sb.Brain()
    bro.be_wrong_less(data, times=200, quiet=True)
    assert len(bro.worst_guesses(data)) == 0
    assert "no wrong guesses" in capsys.readouterr().out


def test_worst_guesses_for_numbers_are_the_furthest(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    data = sb.from_lists([[0.0], [1.0], [2.0]], [0.0, 1.0, 10.0])
    bro = sb.Brain()
    bro.answers(sb.a_number())
    bro.be_wrong_less(data, times=100, quiet=True)
    worst = bro.worst_guesses(data, 1)
    assert worst.right_answers() == [10.0]
    assert "was 10" in capsys.readouterr().out


def test_worst_guesses_draws_images(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    images = sb.from_lists([[[0.0] * 4] * 4, [[1.0] * 4] * 4], ["dark", "light"])
    bro = sb.Brain()
    bro.thinks_with(sb.flatten())
    bro.be_wrong_less(images, times=1, quiet=True)
    bro.worst_guesses(sb.from_lists(images.inputs, ["light", "dark"]), 2)
    out = capsys.readouterr().out
    assert "said " in out
    assert "sure" in out


def test_what_it_looks_at_columns(
    trained: tuple[sb.Brain, sb.Dataset], capsys: pytest.CaptureFixture[str]
) -> None:
    bro, later = trained
    blame = bro.what_it_looks_at([0.0, 0.9])
    assert blame.shape == (2,)
    out = capsys.readouterr().out
    assert out.startswith("the brain answers top. what mattered most")
    assert "column 1" in out
    assert bro.what_it_looks_at(later.example(0), quiet=True).shape == (2,)
    assert all(n.blame is None for n in bro.learnable())


def test_what_it_looks_at_needs_one_example(trained: tuple[sb.Brain, sb.Dataset]) -> None:
    bro, later = trained
    with pytest.raises(sb.WrongThingError, match="one example"):
        bro.what_it_looks_at(later)


def test_what_it_looks_at_images(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    images = sb.from_lists([[[0.0] * 4] * 4, [[1.0] * 4] * 4], ["dark", "light"])
    bro = sb.Brain()
    bro.thinks_with(sb.flatten())
    bro.be_wrong_less(images, times=10, quiet=True)
    assert bro.what_it_looks_at(images.example(1)).shape == (4, 4)
    assert "what mattered" in capsys.readouterr().out


def test_show_progress(
    trained: tuple[sb.Brain, sb.Dataset], capsys: pytest.CaptureFixture[str]
) -> None:
    bro, _ = trained
    assert bro.show_progress() is None
    out = capsys.readouterr().out
    assert out.startswith("wrong by")
    assert "o check data" in out


def test_why_tells_every_decision(
    trained: tuple[sb.Brain, sb.Dataset], capsys: pytest.CaptureFixture[str]
) -> None:
    bro, later = trained
    bro.prove_it(later, quiet=True)
    text = bro.why()
    assert capsys.readouterr().out.strip() == text
    assert text.splitlines()[2:] == [
        "- it looks at 2 columns: the zones data says so.",
        "- it answers one of: left, right, top: the zones data says so.",
        "- its last layer has 3 neurons without activation: "
        "that's what one of: left, right, top needs.",
        "- it's judged by surprise: the right judge for one of: left, right, top.",
        "- it learns like smart_steps: the default.",
        "- it learns from all 240 examples at once: few enough.",
        text.splitlines()[8],
        text.splitlines()[9],
    ]
    assert text.splitlines()[8].startswith("- it trained 200 rounds: wrong by ")
    assert "on the check data)" in text.splitlines()[8]
    assert text.splitlines()[9].startswith("- on 60 examples, it was right ")


def test_why_after_you_said_everything() -> None:
    bro = sb.Brain()
    bro.looks_at(3)
    bro.thinks_with(sb.make_it_fair(), 4)
    bro.answers("a", "b")
    bro.judged_by("surprise")
    bro.learns_like("plain_steps")
    bro.be_wrong_less([[1.0, 2.0, 3.0]] * 4, ["a", "b", "a", "b"], times=1, bite_size=2, quiet=True)
    text = bro.why()
    assert "it looks at 3 columns: you said so." in text
    assert "it answers one of: a, b: you said so." in text
    assert "it's judged by surprise: you chose it." in text
    assert "it learns like plain_steps: you chose it." in text
    assert "it learns in bites of 2: you said so." in text
    assert "make_it_fair learned the average and spread of each input from the 4 examples" in text


def test_why_guessed_and_auto_bites() -> None:
    bro = sb.Brain()
    bro.thinks_with(sb.neurons(2))
    bro.be_wrong_less([[0.0]] * 1001, [0.5] * 1001, times=1, quiet=True)
    text = bro.why()
    assert "it looks at 1 column: guessed from the data it learned from." in text
    assert "bites of 32: 1,001 examples are more than 1,000" in text


def test_serious_aliases() -> None:
    brain = sb.Brain
    assert brain.evaluate is brain.prove_it
    assert brain.predict_proba is brain.how_sure
    assert brain.confusion_matrix is brain.where_it_fails
    assert brain.top_errors is brain.worst_guesses
    assert brain.saliency_map is brain.what_it_looks_at
    assert brain.plot_history is brain.show_progress
    assert brain.explain is brain.why
    assert brain.predict is brain.guess
