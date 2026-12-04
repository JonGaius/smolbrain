"""Keeping a brain in a .smol file, and opening it again."""

import warnings
from pathlib import Path

import pytest

import smolbrain as sb
from smolbrain.brain import keeping
from smolbrain.storage import read_smol, write_smol


def flowers_brain() -> tuple[sb.Brain, sb.Dataset]:
    sb.same_luck(0)
    learning, later = sb.split(sb.datasets.flowers(), keep_for_later=0.2)
    bro = sb.Brain("flowers")
    bro.thinks_with(sb.make_it_fair(), 16)
    bro.forget_on_purpose(0.2)
    bro.calm_down(2.0)
    bro.stop_when_bored(50)
    bro.slow_down_over_time()
    bro.be_wrong_less(learning, times=60, check_with=later, quiet=True)
    return bro, later


def test_keep_and_open_give_the_same_brain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bro, later = flowers_brain()
    path = bro.keep(tmp_path / "flowers")
    assert path == tmp_path / "flowers.smol"
    out = capsys.readouterr().out
    assert out.startswith(f'kept brain "flowers" in {path}: 139 numbers, ')
    again = sb.open(path)
    assert repr(again) == repr(bro)
    assert again.guess(later) == bro.guess(later)
    assert again.how_wrong(later) == pytest.approx(bro.how_wrong(later))
    assert again.history.losses == pytest.approx(bro.history.losses)
    assert again.history.check_losses == pytest.approx(bro.history.check_losses)
    assert again._calm_down == 2.0
    assert again._patience == 50
    assert again._slow_down is True
    assert again._seen_shape == (4,)
    assert len(again.learnable()) == len(bro.learnable()) == 4
    fair = again.layers[0]
    assert isinstance(fair, sb.MakeItFair)
    assert fair.average is not None
    assert not fair.average.blame_me
    assert "it was opened from" in again.why()


def test_an_opened_brain_can_learn_more(tmp_path: Path) -> None:
    bro, _later = flowers_brain()
    bro.keep(tmp_path / "f.smol", quiet=True)
    again = sb.load(tmp_path / "f.smol")
    learning, _ = sb.split(sb.datasets.flowers(), keep_for_later=0.2)
    again.be_wrong_less(learning, times=3, quiet=True)
    assert again.history.rounds == bro.history.rounds + 3


def test_every_kind_of_answer_and_activation(tmp_path: Path) -> None:
    sb.same_luck(0)
    for answers, ys in [
        (sb.yes_or_no(), [True, False]),
        (sb.one_of(2), [0, 1]),
        (sb.some_of("a", "b"), [["a"], ["b"]]),
        (sb.a_number(2), [[1.0, 2.0], [3.0, 4.0]]),
    ]:
        bro = sb.Brain("kinds")
        bro.thinks_with(
            sb.neurons(3, then=sb.squash01),
            sb.neurons(3, then=sb.squash_both_ways),
            sb.neurons(3, then=sb.gelu),
            sb.neurons(3, then=None),
        )
        bro.answers(answers)
        bro.judged_by(answers.judge)
        bro.learns_like("plain_steps")
        bro.be_wrong_less([[0.0, 1.0], [1.0, 0.0]], ys, times=2, quiet=True)
        bro.keep(tmp_path / "kinds", quiet=True)
        again = sb.open(tmp_path / "kinds")
        assert again.guess([0.0, 1.0]) == bro.guess([0.0, 1.0])
        assert again._judge is answers.judge
        assert again._learns_like == "plain_steps"


def test_a_brain_inside_a_brain(tmp_path: Path) -> None:
    sb.same_luck(0)
    inner = sb.Brain("inner")
    inner.thinks_with(4)
    inner.answers(sb.a_number(3))
    bro = sb.Brain("outer")
    bro.thinks_with(sb.flatten(), inner)
    bro.be_wrong_less([[[1.0, 2.0]], [[3.0, 4.0]]], [0.5, 1.5], times=2, quiet=True)
    bro.keep(tmp_path / "nested", quiet=True)
    again = sb.open(tmp_path / "nested")
    assert isinstance(again.layers[1], sb.Brain)
    assert again.guess([[1.0, 2.0]]) == pytest.approx(bro.guess([[1.0, 2.0]]))


def test_a_brain_that_never_learned(tmp_path: Path) -> None:
    bro = sb.Brain("empty")
    bro.thinks_with(8)
    bro.keep(tmp_path / "empty", quiet=True)
    again = sb.open(tmp_path / "empty")
    assert again.output is None
    first = again.layers[0]
    assert isinstance(first, sb.Neurons)
    assert first.weights is None
    assert "no numbers yet" in str(again.weigh())


def test_weigh(tmp_path: Path) -> None:
    bro, _ = flowers_brain()
    weight = bro.weigh()
    assert (weight.numbers, weight.in_memory, weight.on_disk) == (139, 556, None)
    assert str(weight).splitlines() == [
        'brain "flowers": 139 numbers',
        "  in memory: 556 bytes (4 bytes per number: float32)",
        '  on disk:   not kept yet. bro.keep("flowers.smol") keeps it',
    ]
    path = bro.keep(tmp_path / "flowers", quiet=True)
    weight = bro.size()
    assert weight.on_disk == path.stat().st_size
    assert str(weight).endswith(f"({path})")


def test_your_own_layer_cant_be_kept_whole(tmp_path: Path) -> None:
    class Doubler(sb.Layer):
        def think(self, x: sb.Numbers) -> sb.Numbers:
            return x * 2

    bro = sb.Brain()
    bro.thinks_with(Doubler())
    with pytest.raises(sb.WrongThingError, match="not Doubler"):
        bro.keep(tmp_path / "x")
    bro = sb.Brain()
    bro.thinks_with(sb.neurons(2, then=lambda x: x))
    with pytest.raises(sb.WrongThingError, match="activations"):
        bro.keep(tmp_path / "x")

    class Odd(sb.Answers):
        neurons = 1
        then = None
        words = "something odd"

    bro = sb.Brain()
    bro.answers(Odd())
    with pytest.raises(sb.WrongThingError, match="kinds of answers"):
        bro.keep(tmp_path / "x")


def test_your_own_judge_and_steps_are_left_out(tmp_path: Path) -> None:
    def my_judge(guesses: sb.Numbers, answers: sb.Numbers) -> sb.Numbers:
        return ((guesses - answers) ** 2).mean()

    bro = sb.Brain()
    bro.answers(sb.a_number())
    bro.judged_by(my_judge)
    bro.learns_like(sb.training.optimizers.find_optimizer("plain_steps"))
    with pytest.warns(sb.NotKeptWarning) as caught:
        bro.keep(tmp_path / "x", quiet=True)
    assert len(caught) == 2
    assert "my_judge" in str(caught[0].message)
    again = sb.open(tmp_path / "x")
    assert again._judge is None
    assert again._learns_like == "smart_steps"


def test_files_that_are_not_brains(tmp_path: Path) -> None:
    write_smol(tmp_path / "numbers.smol", {"w": sb.numbers([1.0])}, {"format": 1})
    with pytest.raises(sb.BadFileError, match="no brain recipe"):
        sb.open(tmp_path / "numbers.smol")
    bro = sb.Brain()
    bro.keep(tmp_path / "new", quiet=True)
    found = read_smol(tmp_path / "new.smol")
    assert found.about is not None
    write_smol(tmp_path / "new.smol", found.numbers, {**found.about, "format": 99})
    with pytest.raises(sb.BadFileError, match="upgrade"):
        sb.open(tmp_path / "new.smol")
    for part, kind in [("layers", [{"kind": "wormhole"}]), ("answers", {"kind": "poem"})]:
        recipe = {**found.about["brain"], part: kind}
        write_smol(tmp_path / "odd.smol", {}, {**found.about, "brain": recipe})
        with pytest.raises(sb.BadFileError, match="doesn't know"):
            sb.open(tmp_path / "odd.smol")


def test_keep_numbers_for_your_own_layers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Mine(sb.Layer):
        def __init__(self) -> None:
            self.hidden = sb.neurons(3, inputs=2)
            self.scale = sb.numbers([2.0])

        def think(self, x: sb.Numbers) -> sb.Numbers:
            return self.hidden(x) * self.scale

    sb.same_luck(0)
    mine = Mine()
    path = sb.keep_numbers(mine, tmp_path / "mine")
    assert "kept the numbers of Mine in" in capsys.readouterr().out
    sb.same_luck(1)
    other = sb.open_numbers(Mine(), path)
    x = sb.numbers([[1.0, 2.0]])
    assert other(x).tolist() == mine(x).tolist()
    assert sb.save_weights is sb.keep_numbers
    assert sb.load_weights is sb.open_numbers


def test_open_numbers_into_a_layer_that_doesnt_match(tmp_path: Path) -> None:
    path = sb.keep_numbers(sb.neurons(3, inputs=2), tmp_path / "n", quiet=True)
    with pytest.raises(sb.WrongShapeError, match="same sizes"):
        sb.open_numbers(sb.neurons(4, inputs=2), path)
    with pytest.raises(sb.NotFoundError, match='"weights"'):
        sb.open_numbers(sb.flatten(), path)


def test_names_and_aliases() -> None:
    assert keeping.as_path("digits") == Path("digits.smol")
    assert keeping.as_path("digits.bin") == Path("digits.bin")
    assert sb.Brain.save is sb.Brain.keep
    assert sb.Brain.size is sb.Brain.weigh
    assert sb.load is sb.open
    assert "open" not in sb.__all__
    assert "load" not in sb.__all__


def test_no_warning_when_everything_is_ours(tmp_path: Path) -> None:
    bro, _ = flowers_brain()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bro.keep(tmp_path / "f", quiet=True)
