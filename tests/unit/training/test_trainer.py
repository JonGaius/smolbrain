"""be_wrong_less: the training loop, its options, and its warnings."""

import pytest

import smolbrain as sb
from smolbrain.training.schedulers import slowed_down_step

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
XOR = [[0], [1], [1], [0]]


class XorBrain(sb.Layer):
    def __init__(self) -> None:
        self.hidden = sb.neurons(8)  # built on first use
        self.answer = sb.neurons(1, then=sb.squash01)

    def think(self, x: sb.Numbers) -> sb.Numbers:
        return self.answer(self.hidden(x))


def test_xor_in_one_line() -> None:
    sb.same_luck(0)
    brain = XorBrain()
    history = sb.be_wrong_less(brain, X, XOR, times=300, quiet=True)
    assert history.rounds == 300
    assert history.last < 0.01 < history.first
    assert [round(g[0]) for g in brain(sb.numbers(X)).tolist()] == [0, 1, 1, 0]


def test_progress_is_printed_about_ten_times(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    sb.be_wrong_less(XorBrain(), X, XOR, times=100)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("round   1/100  wrong by ")
    assert lines[-1].startswith("round 100/100")
    assert len(lines) == 11


def test_quiet_prints_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    sb.be_wrong_less(XorBrain(), X, XOR, times=3, quiet=True)
    assert capsys.readouterr().out == ""


def test_bites_and_other_options_still_learn() -> None:
    sb.same_luck(0)
    brain = XorBrain()
    history = sb.be_wrong_less(
        brain,
        X,
        XOR,
        times=400,
        bite_size=2,
        judged_by="yes_no_surprise",
        calm_down=1.0,
        slow_down_over_time=True,
        quiet=True,
    )
    assert history.last < 0.1


def test_carefully_divides_the_step_by_ten() -> None:
    sb.same_luck(0)
    careful = sb.be_wrong_less(XorBrain(), X, XOR, times=20, carefully=True, quiet=True)
    sb.same_luck(0)
    normal = sb.be_wrong_less(XorBrain(), X, XOR, times=20, quiet=True)
    assert abs(careful.last - careful.first) < abs(normal.last - normal.first)


def test_stop_when_bored(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    neuron = sb.neurons(1, inputs=2, then=sb.squash01)  # can't learn XOR: it gets bored
    with pytest.warns(sb.NotLearningWarning, match="about the same amount"):
        history = sb.be_wrong_less(neuron, X, XOR, times=1000, stop_when_bored=10)
    assert history.stopped_early
    assert history.rounds < 100
    assert "bored: no progress for 10 rounds" in capsys.readouterr().out
    assert "stopped early" in repr(history)


def test_exploding_numbers_are_explained() -> None:
    x = sb.numbers([[1.0], [2.0], [3.0], [4.0]])
    sb.same_luck(0)
    line = sb.neurons(1, inputs=1, then=None)
    with pytest.raises(sb.GaveUpError, match="exploded") as error:
        sb.be_wrong_less(line, x, x * 2 + 1, times=100, learns_like="plain_steps", step=0.5)
    assert error.value.try_this is not None


def test_getting_worse_is_explained() -> None:
    sb.same_luck(0)
    with pytest.warns(sb.NotLearningWarning, match="more wrong"):
        sb.be_wrong_less(
            XorBrain(), X, XOR, times=20, learns_like="plain_steps", step=1000, quiet=True
        )


def test_no_examples() -> None:
    with pytest.raises(sb.NoDataError):
        sb.be_wrong_less(XorBrain(), sb.zeros(0, 2), sb.zeros(0, 1))


def test_answers_must_match_examples() -> None:
    with pytest.raises(sb.WrongShapeError, match="4 examples but 3 answers"):
        sb.be_wrong_less(XorBrain(), X, XOR[:3])


def test_a_brain_with_nothing_to_learn() -> None:
    class Doubler(sb.Layer):
        def think(self, x: sb.Numbers) -> sb.Numbers:
            return x * 2

    with pytest.raises(sb.NothingToBlameError, match="Doubler has nothing to learn"):
        sb.be_wrong_less(Doubler(), X, XOR)


def test_unknown_judge_suggests_a_name() -> None:
    with pytest.raises(sb.NotFoundError, match='did you mean "surprise"'):
        sb.be_wrong_less(XorBrain(), X, XOR, judged_by="suprise")


def test_how_wrong_does_not_learn() -> None:
    sb.same_luck(0)
    brain = XorBrain()
    before = sb.how_wrong(brain, X, XOR)
    assert sb.how_wrong(brain, X, XOR) == before
    assert all(n.blame is None for n in brain.learnable())


def test_choices_with_surprise() -> None:
    sb.same_luck(0)
    points = sb.random(60, 2)
    zones = (points.T.sum(axis=0) > 0) * 1.0  # zone 1 above the diagonal, else 0

    class Classifier(sb.Layer):
        def __init__(self) -> None:
            self.hidden = sb.neurons(8)
            self.scores = sb.neurons(2, then=None)

        def think(self, x: sb.Numbers) -> sb.Numbers:
            return self.scores(self.hidden(x))

    history = sb.be_wrong_less(
        Classifier(), points, zones, times=100, judged_by="surprise", quiet=True
    )
    assert history.last < 0.2


def test_calm_down_scales_all_blame_together() -> None:
    a, b = sb.numbers([3.0], blame_me=True), sb.numbers([4.0], blame_me=True)
    (a * 1 + b * 1).find_who_to_blame()
    a.blame, b.blame = a.blame * 3, b.blame * 4  # blame sizes 3 and 4: total 5
    assert sb.calm_down([a, b], limit=1.0) == pytest.approx(5.0)
    assert a.blame.tolist() == pytest.approx([0.6])
    assert b.blame.tolist() == pytest.approx([0.8])


def test_slowed_down_step_goes_from_start_to_almost_zero() -> None:
    assert slowed_down_step(0.1, 0, 100) == pytest.approx(0.1)
    assert slowed_down_step(0.1, 50, 100) == pytest.approx(0.05)
    assert slowed_down_step(0.1, 99, 100) < 0.001


def test_history() -> None:
    history = sb.History(losses=[0.5, 0.2, 0.3])
    assert (history.rounds, history.first, history.last, history.best) == (3, 0.5, 0.3, 0.2)
    assert repr(sb.History()) == "History(no rounds)"


def test_aliases() -> None:
    assert sb.train is sb.be_wrong_less
    assert sb.compute_loss is sb.how_wrong
    assert sb.mse is sb.squared_error
    assert sb.cross_entropy is sb.surprise
    assert sb.binary_cross_entropy is sb.yes_no_surprise
    assert sb.clip_gradients is sb.calm_down


def test_check_with_measures_data_it_does_not_learn_from(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sb.same_luck(0)
    brain = XorBrain()
    history = sb.be_wrong_less(brain, X, XOR, times=20, check_with=(X[:2], XOR[:2]))
    assert len(history.check_losses) == 20
    assert "on the check data)" in capsys.readouterr().out
    assert repr(history).endswith(f"({history.check_losses[-1]:.4f} on the check data))")
    assert history.check_losses[-1] == pytest.approx(sb.how_wrong(brain, X[:2], XOR[:2]))


def test_stop_when_bored_watches_the_check_data(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    upside_down = [[1 - a[0]] for a in XOR]  # the more it learns, the worse it gets here
    history = sb.be_wrong_less(
        XorBrain(), X, XOR, times=500, stop_when_bored=5, check_with=(X, upside_down)
    )
    assert history.stopped_early
    assert history.rounds < 100
    assert "bored: no progress on the check data" in capsys.readouterr().out


def test_check_data_must_have_one_answer_per_example() -> None:
    with pytest.raises(sb.WrongShapeError):
        sb.be_wrong_less(XorBrain(), X, XOR, times=1, check_with=(X, XOR[:2]), quiet=True)
