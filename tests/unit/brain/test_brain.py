"""sb.Brain: describing, training and using a whole brain."""

import random

import pytest

import smolbrain as sb

X = [[0, 0], [0, 1], [1, 0], [1, 1]]


def xor_brain() -> sb.Brain:
    brain = sb.Brain("xor")
    brain.looks_at(sb.columns(2))
    brain.thinks_with(sb.neurons(8))
    brain.answers(sb.yes_or_no())
    return brain


def zones() -> tuple[list[list[float]], list[str]]:
    rng = random.Random(0)
    points, names = [], []
    for _ in range(300):
        x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
        points.append([x, y])
        names.append("top" if y > 0.3 else "left" if x < 0 else "right")
    return points, names


def test_model_is_the_same_class() -> None:
    assert sb.Model is sb.Brain


def test_a_brain_is_a_layer_and_finds_all_its_numbers() -> None:
    brain = xor_brain()
    brain(sb.numbers(X))
    assert isinstance(brain, sb.Layer)
    assert len(brain.learnable()) == 4  # 2 layers x (weights, biases)


def test_xor_yes_or_no() -> None:
    sb.same_luck(0)
    brain = xor_brain()
    history = brain.be_wrong_less(X, [0, 1, 1, 0], times=300, quiet=True)
    assert history.last < 0.05
    assert brain.guess(X) == [False, True, True, False]
    assert brain.guess([1, 0]) is True
    assert brain.history.rounds == 300


def test_history_adds_up_over_several_trainings() -> None:
    sb.same_luck(0)
    brain = xor_brain()
    brain.be_wrong_less(X, [0, 1, 1, 0], times=3, quiet=True)
    brain.be_wrong_less(X, [0, 1, 1, 0], times=4, quiet=True)
    assert brain.history.rounds == 7


def test_one_of_with_names() -> None:
    points, names = zones()
    sb.same_luck(0)
    brain = sb.Brain("zones")
    brain.looks_at(sb.columns(2))
    brain.thinks_with(sb.neurons(16))
    brain.answers(sb.one_of("top", "left", "right"))
    brain.be_wrong_less(points, names, times=100, bite_size=32, quiet=True)
    guesses = brain.guess(points)
    assert sum(g == n for g, n in zip(guesses, names, strict=True)) >= 295
    assert brain.guess([0.5, -0.5]) == "right"
    assert brain.how_wrong(points, names) < 0.1


def test_a_number() -> None:
    times = [[t / 10] for t in range(41)]
    heights = [20 * t - 5 * t * t for [t] in times]
    sb.same_luck(0)
    ball = sb.Brain("ball")
    ball.looks_at(sb.columns(1))
    ball.thinks_with(sb.neurons(16), sb.neurons(16))
    ball.answers(sb.a_number())
    ball.be_wrong_less(times, heights, times=200, bite_size=8, quiet=True)
    assert ball.guess([2.5]) == pytest.approx(18.75, abs=1)
    assert isinstance(ball.guess([2.5]), float)


def test_without_looks_at_it_learns_the_shape_from_the_data() -> None:
    sb.same_luck(0)
    brain = sb.Brain()
    brain.thinks_with(sb.neurons(8))
    brain.answers(sb.yes_or_no())
    brain.be_wrong_less(X, [0, 1, 1, 0], times=300, quiet=True)
    assert brain.guess([0, 1]) is True


def test_images_need_flatten_and_single_images_work() -> None:
    sb.same_luck(0)
    brain = sb.Brain("pictures")
    brain.looks_at(sb.image(3, 3))
    brain.thinks_with(sb.flatten(), sb.neurons(4))
    brain.answers(sb.one_of(2))
    picture = [[0, 1, 0], [0, 1, 0], [0, 1, 0]]
    assert brain.guess(picture) in (0, 1)
    assert len(brain.guess([picture, picture])) == 2
    with sb.no_blame():
        assert brain(sb.numbers(picture)).shape == (2,)  # one picture in, one row of scores out


def test_forget_on_purpose_adds_a_layer_used_only_while_learning() -> None:
    sb.same_luck(0)
    brain = sb.Brain()
    brain.thinks_with(sb.neurons(16))
    brain.forget_on_purpose(0.2)
    brain.answers(sb.yes_or_no())
    assert repr(brain.layers[-1]) == "forget_on_purpose(0.2)"
    brain.be_wrong_less(X, [0, 1, 1, 0], times=300, quiet=True)
    with sb.no_blame():
        assert brain(sb.numbers(X)).tolist() == brain(sb.numbers(X)).tolist()


def test_settings_are_used_by_be_wrong_less(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    brain = sb.Brain()
    brain.thinks_with(sb.neurons(1))
    brain.answers(sb.yes_or_no())
    brain.learns_like("plain_steps")
    brain.calm_down(1.0)
    brain.slow_down_over_time()
    brain.stop_when_bored(patience=3)
    history = brain.be_wrong_less(X, [0, 1, 1, 0], times=1000)
    assert history.stopped_early
    assert brain.history.stopped_early
    assert "bored" in capsys.readouterr().out


def test_judged_by_a_fair_judge() -> None:
    sb.same_luck(0)
    brain = xor_brain()
    brain.judged_by("squared_error")
    history = brain.be_wrong_less(X, [0, 1, 1, 0], times=5, quiet=True)
    assert history.first < 0.5  # squared error, not surprise


def test_judged_by_your_own_judge_is_trusted() -> None:
    def always_one(guesses: sb.Numbers, answers: sb.Numbers) -> sb.Numbers:
        return (guesses * 0).sum() + 1

    brain = xor_brain()
    brain.judged_by(always_one)
    assert brain.how_wrong(X, [0, 1, 1, 0]) == 1


def test_an_unfair_judge_is_refused() -> None:
    brain = sb.Brain()
    brain.answers(sb.one_of(3))
    with pytest.raises(sb.WrongJudgeError, match='judged_by\\("surprise"\\)'):
        brain.judged_by("squared_error")


def test_an_unfair_judge_chosen_before_answers_is_refused_at_training() -> None:
    brain = sb.Brain()
    brain.judged_by("surprise")
    brain.answers(sb.a_number())
    with pytest.raises(sb.WrongJudgeError, match="answers a number"):
        brain.how_wrong([[1.0]], [2.0])


def test_unknown_way_of_learning_is_refused_at_once() -> None:
    with pytest.raises(sb.NotFoundError, match="smart_steps"):
        sb.Brain().learns_like("smart_step")


def test_no_answers() -> None:
    brain = sb.Brain("lost")
    brain.thinks_with(sb.neurons(2))
    with pytest.raises(sb.NoAnswerError, match='"lost" knows how to look and think'):
        brain.guess([1, 2])
    with pytest.raises(sb.NoAnswerError):
        brain.be_wrong_less(X, [0, 1, 1, 0])


def test_wrong_example_shapes() -> None:
    brain = xor_brain()
    with pytest.raises(sb.WrongShapeError, match=r"one example of shape \(3,\)"):
        brain.guess([1, 2, 3])
    with pytest.raises(sb.WrongShapeError, match=r"examples of shape \(3,\)"):
        brain.guess([[1, 2, 3]])


@pytest.mark.parametrize(
    ("thing", "hint"),
    [
        (sb.squash01, "activations go inside neurons"),
        (sb.Flatten, r"sb\.flatten\(\.\.\.\)"),
        (sb.Layer, r"Layer\(\.\.\.\)"),
        (16, "sb.neurons"),
    ],
)
def test_thinks_with_needs_layers(thing: object, hint: str) -> None:
    with pytest.raises(sb.WrongThingError, match=hint):
        sb.Brain().thinks_with(thing)  # type: ignore[arg-type]


def test_looks_at_and_answers_need_descriptions() -> None:
    with pytest.raises(sb.WrongThingError, match=r"sb\.columns"):
        sb.Brain().looks_at(8)  # type: ignore[arg-type]
    with pytest.raises(sb.WrongThingError, match=r"sb\.one_of"):
        sb.Brain().answers("yes")  # type: ignore[arg-type]


def test_answers_again_replaces_the_last_layer() -> None:
    brain = sb.Brain()
    brain.answers(sb.one_of(3))
    brain.answers(sb.one_of(5))
    assert brain.answer_layer is not None
    assert brain.answer_layer.count == 5


def test_repr() -> None:
    assert repr(xor_brain()) == 'Brain("xor": looks at 2 columns, 1 layer, answers yes or no)'
    assert repr(sb.Brain()) == 'Brain("brain": looks at ?, 0 layers, answers ?)'


def test_show_me_inside(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    xor_brain().show_me_inside()
    text = capsys.readouterr().out
    assert 'brain "xor": looks at 2 columns, answers yes or no' in text
    assert "neurons(8, inputs=2, then=ignore_negatives)" in text
    assert "33 numbers to learn, 132 bytes" in text
    assert "judged by yes_no_surprise, learns like smart_steps" in text


def test_show_me_inside_before_knowing_the_shape(capsys: pytest.CaptureFixture[str]) -> None:
    brain = sb.Brain()
    brain.thinks_with(sb.neurons(8))
    brain.show_me_inside()
    text = capsys.readouterr().out
    assert "looks at ?, answers ?" in text
    assert "judged by ?" in text
    assert "?" in text.splitlines()[3]


def test_show_me_inside_with_your_own_steps(capsys: pytest.CaptureFixture[str]) -> None:
    brain = xor_brain()
    brain.learns_like(sb.PlainSteps)
    brain.show_me_inside()
    assert "learns like your own steps" in capsys.readouterr().out


def test_show_me_inside_sizes(capsys: pytest.CaptureFixture[str]) -> None:
    brain = sb.Brain()
    brain.looks_at(sb.columns(1000))
    brain.thinks_with(sb.neurons(1000))
    brain.answers(sb.a_number())
    brain.show_me_inside()
    assert "1,002,001 numbers to learn, 3.8 MB" in capsys.readouterr().out


def test_sizes_in_words() -> None:
    from smolbrain.brain.brain import _bytes_per_number, _size

    assert _size(1536) == "1.5 KB"
    assert _size(3 * 1024**3) == "3.0 GB"
    assert _bytes_per_number("float16") == 2
    assert _bytes_per_number("weird") == 4
