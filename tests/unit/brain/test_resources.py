"""What a brain costs: budget, pretend_bigger_bites, squeeze, fit_in."""

from pathlib import Path

import pytest

import smolbrain as sb
from smolbrain.brain.resources import in_bytes
from smolbrain.efficiency import Squeezed


def trained(times: int = 30) -> tuple[sb.Brain, sb.Dataset]:
    sb.same_luck(0)
    learning, later = sb.split(sb.datasets.flowers(), keep_for_later=0.2)
    bro = sb.Brain("flowers")
    bro.thinks_with(sb.make_it_fair(), 16, 16)
    bro.be_wrong_less(learning, times=times, quiet=True)
    return bro, later


def test_pretend_bigger_bites_takes_the_same_steps_as_bigger_bites() -> None:
    data = sb.datasets.flowers()
    losses = []
    for bite, times in ((40, 1), (10, 4)):
        sb.same_luck(0)
        bro = sb.Brain("flowers")
        bro.thinks_with(sb.make_it_fair(), 8)
        bro.pretend_bigger_bites(times)
        losses.append(bro.be_wrong_less(data, times=5, bite_size=bite, quiet=True).losses)
    assert losses[0] == pytest.approx(losses[1], rel=1e-4)
    assert "one step every 4 bites (pretend_bigger_bites)" in bro.why()
    assert sb.Brain.gradient_accumulation is sb.Brain.pretend_bigger_bites


def test_pretend_bigger_bites_needs_a_whole_number() -> None:
    with pytest.raises(sb.WrongShapeError, match="from 1"):
        sb.Brain().pretend_bigger_bites(0)
    with pytest.raises(sb.WrongShapeError, match="from 1"):
        sb.be_wrong_less(sb.neurons(1), [[1.0]], [[1.0]], pretend_bigger_bites=0)


def test_squeeze_makes_it_smaller_and_answers_the_same(
    capsys: pytest.CaptureFixture[str],
) -> None:
    bro, later = trained()
    before = bro.guess(later)
    size = bro.weigh().in_memory
    bro.squeeze(8)
    assert "squeezed to 8 bits:" in capsys.readouterr().out
    after = bro.weigh()
    assert after.in_memory < size / 2
    assert "weights squeezed to 8 bits" in str(after)
    same = sum(a == b for a, b in zip(before, bro.guess(later), strict=True))
    assert same >= len(later) - 1
    assert "its weights were squeezed to 8 bits" in bro.why()
    assert sb.Brain.quantize is sb.Brain.squeeze


def test_a_squeezed_brain_cant_learn() -> None:
    bro, later = trained(5)
    bro.squeeze(16, quiet=True)
    with pytest.raises(sb.WrongThingError, match="can answer, but not learn"):
        bro.be_wrong_less(later, times=1, quiet=True)


def test_show_me_inside_a_squeezed_brain(capsys: pytest.CaptureFixture[str]) -> None:
    bro, _ = trained(5)
    bro.squeeze(8, quiet=True)
    bro.show_me_inside()
    text = capsys.readouterr().out
    assert "403 numbers squeezed" in text


def test_a_squeezed_brain_is_kept_squeezed(tmp_path: Path) -> None:
    bro, later = trained(5)
    bro.keep(tmp_path / "big", quiet=True)
    bro.squeeze(8, quiet=True)
    bro.keep(tmp_path / "small", quiet=True)
    assert (tmp_path / "small.smol").stat().st_size < (tmp_path / "big.smol").stat().st_size
    again = sb.open(tmp_path / "small")
    assert isinstance(again.what_it_knows()["layers.1.weights"], Squeezed)
    assert again.guess(later) == bro.guess(later)
    assert again.weigh().squeezed == 8
    sixteen = sb.open(tmp_path / "big")
    sixteen.squeeze(16, quiet=True)
    sixteen.keep(tmp_path / "sixteen", quiet=True)
    assert sb.open(tmp_path / "sixteen").guess(later) == sixteen.guess(later)


def test_fit_in_squeezes_just_enough(capsys: pytest.CaptureFixture[str]) -> None:
    bro, _ = trained(5)
    assert bro.fit_in("1MB") == 32
    assert "already fits in 1.0 MB" in capsys.readouterr().out
    size = bro.weigh().in_memory
    assert bro.fit_in(size - 1) == 16
    assert "squeezed to 16 bits to fit" in capsys.readouterr().out
    small, _ = trained(5)
    assert small.fit_in("800 bytes") == 8
    with pytest.raises(sb.TooBigError, match="even squeezed to 4 bits"):
        small.fit_in("100 bytes")


def test_nothing_to_squeeze_yet() -> None:
    bro = sb.Brain()
    bro.answers("a", "b")
    with pytest.raises(sb.NoDataError, match="nothing to squeeze"):
        bro.squeeze()
    with pytest.raises(sb.NoDataError, match="nothing to fit"):
        bro.fit_in("1KB")


@pytest.mark.parametrize(
    ("size", "expected"),
    [("64KB", 65536), ("1.5 GB", int(1.5 * 1024**3)), ("10mb", 10 * 1024**2), (500, 500),
     ("300", 300), ("2 bytes", 2)],
)  # fmt: skip
def test_sizes_in_words(size: str | int, expected: int) -> None:
    assert in_bytes(size) == expected


@pytest.mark.parametrize("size", ["big", "4 parsecs", "0KB", -3, True])
def test_strange_sizes(size: object) -> None:
    with pytest.raises(sb.BadDataError, match="not a size I understand"):
        in_bytes(size)  # type: ignore[arg-type]


def test_missing_values_far_down_are_found() -> None:
    rows = [[1.0, 2.0]] * 5000 + [[1.0, float("nan")]]
    data = sb.from_lists(rows, ["a", "b"] * 2500 + ["a"])
    bro = sb.Brain()
    with pytest.raises(sb.BadDataError, match=r"example 5000 \(counting from 0\)"):
        bro.be_wrong_less(data, times=1, quiet=True)


def test_huge_numbers_are_not_missing_values() -> None:
    # 3e38 + 3e38 is inf, and inf - inf is NaN: the sum looks missing, but nothing is.
    inputs = sb.numbers([[3e38, 3e38, -3e38, -3e38], [1.0, 2.0, 3.0, 4.0]])
    sb.Brain()._check_nothing_is_missing(inputs, None)  # no BadDataError


def test_fit_in_can_be_quiet(capsys: pytest.CaptureFixture[str]) -> None:
    bro, _ = trained(5)
    assert bro.fit_in("1MB", quiet=True) == 32
    assert bro.fit_in("800 bytes", quiet=True) == 8
    assert capsys.readouterr().out == ""


def test_the_budget_after_learning_remembers_what_it_saw() -> None:
    bro = sb.Brain()
    bro.be_wrong_less([[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0], times=1, quiet=True)
    bro.input = None  # only what it saw is left
    assert bro.budget(quiet=True).numbers == 3
