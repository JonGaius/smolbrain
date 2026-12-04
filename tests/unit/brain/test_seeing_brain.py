"""A brain that sees (chapter 8): pattern finders inside a brain."""

from pathlib import Path

import pytest

import smolbrain as sb


def lines(count: int = 40) -> sb.Dataset:
    """8 x 8 images of a line: standing up, or lying down, anywhere in the image."""
    images, answers = [], []
    for n in range(count):
        place = 1 + n % 6
        standing = n % 2 == 0
        image = [
            [1.0 if (col if standing else row) == place and 1 <= (row if standing else col) <= 6
             else 0.0 for col in range(8)]
            for row in range(8)
        ]  # fmt: skip
        images.append(image)
        answers.append("standing" if standing else "lying")
    return sb.from_lists(images, answers, name="lines")


def seeing_brain() -> sb.Brain:
    bro = sb.Brain("lines")
    bro.thinks_with(
        sb.mess_with_it(shift=1, rotate=0, zoom=0),
        sb.pattern_finder(4, keep_size=True),
        sb.shrink(2),
        sb.pattern_finder(4, then=sb.squash_both_ways),
        sb.flatten(),
    )
    return bro


def test_a_brain_with_pattern_finders_learns() -> None:
    sb.same_luck(0)
    data = lines()
    bro = seeing_brain()
    bro.be_wrong_less(data, times=60, quiet=True)
    assert bro.prove_it(data, quiet=True).right == len(data)


def test_show_me_inside_gives_the_shape_of_every_map(capsys: pytest.CaptureFixture[str]) -> None:
    bro = seeing_brain()
    bro.looks_at(sb.image(8, 8))
    bro.answers("lying", "standing")
    bro.show_me_inside()
    rows = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "1 mess_with_it(shift=1, rotate=0, zoom=0) 8 x 8 0" in rows
    assert (
        "2 pattern_finder(4, size=3, keep_size=True, inputs=1, then=ignore_negatives) 8 x 8 x 4 40"
        in rows
    )
    assert "3 shrink(2) 4 x 4 x 4 0" in rows
    assert "4 pattern_finder(4, size=3, inputs=4, then=squash_both_ways) 2 x 2 x 4 148" in rows
    assert "5 flatten() 16 0" in rows
    assert "222 numbers to learn, 888 bytes" in rows


def test_show_me_inside_before_it_knows_what_it_looks_at(
    capsys: pytest.CaptureFixture[str],
) -> None:
    bro = seeing_brain()
    bro.show_me_inside()
    assert "pattern_finder(4, size=3, keep_size=True, then=ignore_negatives)  ?" in (
        capsys.readouterr().out
    )


def test_a_seeing_brain_is_kept_and_opened(tmp_path: Path) -> None:
    sb.same_luck(0)
    data = lines()
    bro = seeing_brain()
    bro.be_wrong_less(data, times=5, quiet=True)
    bro.keep(tmp_path / "lines", quiet=True)
    again = sb.open(tmp_path / "lines")
    assert [repr(layer) for layer in again.layers] == [repr(layer) for layer in bro.layers]
    assert again.guess(data.inputs) == bro.guess(data.inputs)


def test_what_it_sees_draws_the_maps(capsys: pytest.CaptureFixture[str]) -> None:
    sb.same_luck(0)
    data = lines()
    bro = seeing_brain()
    bro.be_wrong_less(data, times=3, quiet=True)
    maps = bro.what_it_sees(data.example(0))
    assert maps.shape == (8, 8, 4)
    text = capsys.readouterr().out
    assert text.startswith("layer 2, pattern_finder(4, size=3, keep_size=True, inputs=1")
    assert "4 maps of 8 x 8. bright = its pattern is there." in text
    assert "map 4" in text
    shrunk = bro.what_it_sees(data.pick([0]), layer=3, quiet=True)
    assert shrunk.shape == (4, 4, 4)
    gray = bro.what_it_sees(data.example(1), layer=1, quiet=True)
    assert gray.shape == (8, 8, 1)
    assert sb.Brain.feature_maps is sb.Brain.what_it_sees


def test_what_it_sees_explains_its_limits() -> None:
    data = lines()
    bro = seeing_brain()
    bro.be_wrong_less(data, times=1, quiet=True)
    with pytest.raises(sb.WrongThingError, match="needs one example"):
        bro.what_it_sees(data)
    with pytest.raises(sb.WrongThingError, match="layers 1 to 5, not 9"):
        bro.what_it_sees(data.example(0), layer=9)
    with pytest.raises(sb.WrongThingError, match="doesn't give images: it gives 16"):
        bro.what_it_sees(data.example(0), layer=5)
    plain = sb.Brain("plain")
    plain.thinks_with(sb.flatten(), 4)
    plain.be_wrong_less(data, times=1, quiet=True)
    with pytest.raises(sb.WrongThingError, match="has no pattern_finder"):
        plain.what_it_sees(data.example(0))


def test_what_it_looks_at_still_works_with_patterns(capsys: pytest.CaptureFixture[str]) -> None:
    data = lines()
    bro = seeing_brain()
    bro.be_wrong_less(data, times=1, quiet=True)
    assert bro.what_it_looks_at(data.example(0), quiet=True).shape == (8, 8)


def test_a_brain_that_memorized_images_hears_about_mess_with_it() -> None:
    sb.same_luck(0)
    data = lines()
    flipped = sb.from_lists(
        data.inputs, ["lying" if a == "standing" else "standing" for a in data.right_answers()]
    )
    plain = sb.Brain("plain")
    plain.thinks_with(sb.pattern_finder(4), sb.flatten())
    plain.be_wrong_less(data, times=60, quiet=True)
    with pytest.warns(sb.MemorizedItWarning, match=r"for images, sb\.mess_with_it\(\) makes more"):
        plain.prove_it(flipped, quiet=True)
    bro = seeing_brain()
    bro.be_wrong_less(data, times=60, quiet=True)
    with pytest.warns(sb.MemorizedItWarning, match="more examples first. then") as caught:
        bro.prove_it(flipped, quiet=True)
    assert "mess_with_it" not in str(caught[0].message)
