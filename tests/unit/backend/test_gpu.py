"""The graphics card engine (chapter 14).

Most computers that run these tests have no NVIDIA card. So the engine is also
checked with NumPy in CuPy's place (a "pretend card"): it must then give exactly
what the NumPy engine gives. On a real card, the last test runs too.
"""

import sys
import types
from collections.abc import Iterator

import numpy as np
import pytest

import smolbrain as sb
from smolbrain import backend as engines
from smolbrain.backend import GpuBackend, NumpyBackend, gpu
from smolbrain.efficiency import squeeze_numbers


def lines(count: int = 20) -> sb.Dataset:
    """8 x 8 images of a line, standing up or lying down (as in the chapter 8 tests)."""
    images, answers = [], []
    for n in range(count):
        place, standing = 1 + n % 6, n % 2 == 0
        image = [
            [1.0 if (col if standing else row) == place and 1 <= (row if standing else col) <= 6
             else 0.0 for col in range(8)]
            for row in range(8)
        ]  # fmt: skip
        images.append(image)
        answers.append("standing" if standing else "lying")
    return sb.from_lists(images, answers, name="lines")


def seeing_brain() -> sb.Brain:
    """Pattern finders, shrinking, moving images: most of what the engine does."""
    bro = sb.Brain("lines")
    bro.thinks_with(
        sb.mess_with_it(shift=1, rotate=0, zoom=0),
        sb.pattern_finder(4, keep_size=True),
        sb.shrink(2),
        sb.pattern_finder(4, then=sb.squash_both_ways),
        sb.flatten(),
    )
    return bro


@pytest.fixture(autouse=True)
def _back_to_numpy() -> Iterator[None]:
    yield
    engines.use_engine(NumpyBackend())


def _pretend_card() -> GpuBackend:
    return GpuBackend(xp=np)


def _learn(engine: NumpyBackend) -> tuple[float, list[str]]:
    engines.use_engine(engine)
    sb.same_luck(0)
    data = lines()
    bro = seeing_brain()
    bro.be_wrong_less(data, times=5, quiet=True)
    return bro.history.last, bro.guess(data.inputs)


def test_a_brain_learns_the_same_on_the_pretend_card() -> None:
    assert _learn(_pretend_card()) == _learn(NumpyBackend())


@pytest.mark.parametrize(("size", "step", "pad"), [(3, 1, 1), (2, 2, 0), (3, 2, 1), (4, 1, 0)])
def test_windows_are_the_same_squares(size: int, step: int, pad: int) -> None:
    card, plain = _pretend_card(), NumpyBackend()
    x = np.random.default_rng(1).standard_normal((2, 7, 6, 3)).astype("float32")
    squares = card.windows(x, size, step, pad)
    assert np.array_equal(squares, plain.windows(x, size, step, pad))
    assert np.array_equal(
        card.add_windows(squares, x.shape, size, step, pad),
        plain.add_windows(squares, x.shape, size, step, pad),
    )


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_squeezed_tables_unpack_the_same(bits: int) -> None:
    sb.same_luck(bits)
    table = squeeze_numbers(sb.randn(40, 7), bits)
    card, plain = _pretend_card(), NumpyBackend()
    shape = (40, 7)
    assert np.array_equal(
        card.unpack(table.codes, table.scale, bits, shape),
        plain.unpack(table.codes, table.scale, bits, shape),
    )
    rows = np.array([[0, 33], [39, 5]])
    assert np.array_equal(
        card.unpack_rows(table.codes, table.scale, bits, shape, rows),
        plain.unpack_rows(table.codes, table.scale, bits, shape, rows),
    )


def test_the_dice_stay_the_same_on_every_engine() -> None:
    engines.use_engine(_pretend_card())
    sb.same_luck(7)
    on_card = sb.randn(4).tolist()
    engines.use_engine(NumpyBackend())
    sb.same_luck(7)
    assert sb.randn(4).tolist() == on_card


def test_no_cupy_no_card(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cupy", None)  # import cupy now fails
    with pytest.raises(sb.NoGpuError, match="CuPy is not installed") as caught:
        sb.run_on("gpu")
    assert "pip install smolbrain[gpu]" in str(caught.value)
    assert sb.engine() == "numpy"  # nothing changed


def test_only_nvidia_cards() -> None:
    with pytest.raises(sb.NoGpuError, match="only uses NVIDIA graphics cards"):
        sb.run_on("mps")


def test_numbers_in_two_places_say_so() -> None:
    class OnTheCard:
        def __add__(self, other: object) -> object:
            raise TypeError("Unsupported type <class 'numpy.ndarray'>")

    here, there = sb.numbers([1.0, 2.0]), sb.numbers([1.0, 2.0])
    there.data = OnTheCard()
    with pytest.raises(sb.WrongThingError, match="live in two places") as caught:
        there + here
    assert 'sb.run_on("gpu") first' in str(caught.value)


def test_on_a_real_card() -> None:
    try:
        sb.run_on("gpu", quiet=True)
    except sb.NoGpuError as problem:
        pytest.skip(str(problem))
    on_card = _learn(engines.get_backend())  # type: ignore[arg-type]
    assert on_card[1] == _learn(NumpyBackend())[1]


def test_missing_cuda_libraries_are_found_right_away(monkeypatch: pytest.MonkeyPatch) -> None:
    """A card, but no cuBLAS: the error comes when choosing the engine, not while learning."""

    class Runtime:
        @staticmethod
        def getDeviceCount() -> int:
            return 1

    class Broken:
        def __matmul__(self, other: object) -> object:
            raise ImportError("libcublas.so.12: cannot open shared object file")

    fake = types.ModuleType("cupy")
    fake.cuda = types.SimpleNamespace(runtime=Runtime)  # type: ignore[attr-defined]
    fake.ones = lambda *args, **kwargs: Broken()  # type: ignore[attr-defined]
    fake.exp = lambda x: x  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setitem(sys.modules, "cupyx", types.ModuleType("cupyx"))
    with pytest.raises(sb.NoGpuError, match=r"libcublas\.so\.12") as caught:
        sb.run_on("gpu")
    assert "cupy-cuda12x[ctk]" in str(caught.value)
    assert sb.engine() == "numpy"


def test_two_cupys_say_which_one_to_remove(monkeypatch: pytest.MonkeyPatch) -> None:
    """Colab comes with cupy-cuda13x: adding cupy-cuda12x breaks both."""
    monkeypatch.setattr(gpu, "cupy_packages", lambda: ["cupy-cuda13x", "cupy-cuda12x"])
    with pytest.raises(sb.NoGpuError, match="several CuPy packages") as caught:
        sb.run_on("gpu")
    assert "pip uninstall cupy-cuda12x" in str(caught.value)


def test_the_cupy_packages_here_are_listed() -> None:
    assert all(name.startswith("cupy") for name in gpu.cupy_packages())
