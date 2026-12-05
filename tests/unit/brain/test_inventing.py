"""Brains that invent (chapter 17): less_noise (diffusion), forger_and_detective (GAN)."""

from pathlib import Path

import numpy as np
import pytest

import smolbrain as sb


def _pictures(count: int = 64, size: int = 8) -> sb.Dataset:
    """Little pictures: a bright square somewhere, in [0, 1]."""
    luck = np.random.default_rng(0)
    images = np.zeros((count, size, size), np.float32)
    for i in range(count):
        row, col = luck.integers(0, size - 3, 2)
        images[i, row : row + 3, col : col + 3] = 1.0
    return sb.from_lists(sb.numbers(images), ["square"] * count, name="squares")


def _cleaner(steps: int = 10) -> sb.Brain:
    sb.same_luck(0)
    bro = sb.Brain("cleaner")
    bro.thinks_with(sb.flatten(), 32, 32)
    bro.answers(sb.less_noise(steps))
    return bro


def test_less_noise_learns_to_clean_and_dreams() -> None:
    data = _pictures()
    bro = _cleaner()
    history = bro.be_wrong_less(data, times=20, quiet=True)
    assert history.last < history.first
    dreams = bro.dream(3)
    assert dreams.inputs.shape == (3, 8, 8)
    assert dreams.name == "dreams"
    assert dreams.inputs.data.min() >= 0
    assert dreams.inputs.data.max() <= 1
    assert "pure noise" in bro.diary.lines["dream"]


def test_less_noise_dream_every_shows_the_steps() -> None:
    bro = _cleaner()
    bro.be_wrong_less(_pictures(), times=2, quiet=True)
    steps = bro.dream(2, every=5)
    # 0 and 5 steps along the way, then the end (10 steps): 3 pictures of each dream
    assert steps.inputs.shape == (6, 8, 8)
    assert steps.right_answers() == ["0 steps"] * 2 + ["5 steps"] * 2 + ["10 steps"] * 2
    with pytest.raises(sb.WrongShapeError, match="every="):
        bro.dream(2, every=0)


def test_less_noise_noise_levels() -> None:
    cleaner = sb.less_noise(100)
    assert len(cleaner.left) == 100
    assert cleaner.left[0] == pytest.approx(1 - 1e-4)
    assert cleaner.left[-1] < 1e-3  # at the end, almost nothing of the image is left
    assert all(a > b for a, b in zip(cleaner.left, cleaner.left[1:], strict=False))
    x = sb.numbers(np.ones((2, 4, 4), np.float32))
    noisy = cleaner.noisy(x, [0, 99])
    assert noisy.shape == (2, 5, 4)  # one more row: the noise level
    assert np.allclose(noisy.data[0, :4], 1, atol=0.1)  # level 0: barely any noise
    assert np.allclose(noisy.data[1, 4], 0.99)
    assert sb.diffusion is sb.less_noise


def test_less_noise_complains() -> None:
    with pytest.raises(sb.WrongShapeError, match="at least 2"):
        sb.less_noise(1)
    bro = _cleaner()
    with pytest.raises(sb.NoDataError, match="never learned"):
        bro.dream(2)
    bad = sb.from_lists(sb.numbers(np.full((4, 3, 3), 255, np.float32)), ["a"] * 4)
    with pytest.raises(sb.BadDataError, match="between 0 and 1"):
        bro.be_wrong_less(bad, times=1, quiet=True)
    plain = sb.Brain("plain")
    plain.thinks_with(sb.flatten(), 8)
    plain.answers(sb.itself())
    with pytest.raises(sb.WrongThingError, match="every="):
        plain.dream(2, every=5)


def test_less_noise_brain_can_be_kept(tmp_path: Path) -> None:
    bro = _cleaner()
    bro.be_wrong_less(_pictures(), times=2, quiet=True)
    back = sb.open(bro.keep(tmp_path / "cleaner.smol", quiet=True))
    assert isinstance(back.output, sb.LessNoise)
    assert back.output.steps == 10
    assert back.dream(2).inputs.shape == (2, 8, 8)


def _duel(ideas: int = 4) -> sb.ForgerAndDetective:
    sb.same_luck(0)
    forger = sb.Brain("forger")
    forger.thinks_with(32)
    detective = sb.Brain("detective")
    detective.thinks_with(sb.flatten(), 16)
    return sb.forger_and_detective(forger, detective, ideas=ideas, step=0.002)


def test_forger_and_detective_learn_against_each_other(capsys: pytest.CaptureFixture[str]) -> None:
    duel = _duel()
    assert repr(duel) == 'forger_and_detective("forger", "detective")'
    history = duel.be_wrong_less(_pictures(), times=3, bite_size=16)
    out = capsys.readouterr().out
    assert "round 1/3  detective wrong by" in out
    assert "forger wrong by" in out
    assert len(history.losses) == 3
    assert len(duel.detective_history.losses) == 3
    dreams = duel.dream(5)
    assert dreams.inputs.shape == (5, 8, 8)
    assert dreams.inputs.data.min() >= 0
    assert dreams.inputs.data.max() <= 1
    assert duel.sample is not None
    assert "detective" in duel.forger.diary.lines["duel"]
    # the detective answers yes or no: is it real?
    assert duel.detective.guess(_pictures().pick([0]))[0] in (True, False)
    assert sb.GAN is sb.ForgerAndDetective


def test_forger_and_detective_complains() -> None:
    forger = sb.Brain("forger")
    with pytest.raises(sb.WrongThingError, match="two brains"):
        sb.forger_and_detective(forger, "detective")  # type: ignore[arg-type]
    with pytest.raises(sb.WrongThingError, match="same brain"):
        sb.forger_and_detective(forger, forger)
    with pytest.raises(sb.WrongShapeError, match="ideas="):
        sb.forger_and_detective(forger, sb.Brain("d"), ideas=0)
    duel = _duel()
    with pytest.raises(sb.NoDataError, match="never learned"):
        duel.dream(2)
    with pytest.raises(sb.NoDataError, match="real pictures"):
        duel.be_wrong_less("digits")  # type: ignore[arg-type]
    with pytest.raises(sb.WrongShapeError, match="at least 1"):
        duel.dream(0)


def test_french_names_for_inventing() -> None:
    from smolbrain import fr

    assert fr.moins_de_bruit(etapes=10).steps == 10
    duel = fr.faussaire_et_detective(
        faussaire=sb.Brain("forger"), detective=sb.Brain("detective"), idees=3
    )
    assert duel.ideas == 3
    assert callable(duel.rever)
    assert callable(duel.se_tromper_moins)
