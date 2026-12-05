"""The native engine (chapter 14): C loops for squeezed tables, and choosing an engine."""

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import smolbrain as sb
from smolbrain import backend as engines
from smolbrain.backend import NativeBackend, NumpyBackend, get_backend, native
from smolbrain.efficiency import Squeezed, squeeze_numbers


@pytest.fixture(autouse=True)
def _back_to_numpy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("SMOLBRAIN_HOME", str(tmp_path))
    yield
    engines.use_engine(NumpyBackend())


@pytest.fixture(scope="module")
def compiled(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The kernels compiled once for this file, or the whole test skipped without a compiler."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SMOLBRAIN_HOME", str(tmp_path_factory.mktemp("home")))
        try:
            library = native.compile_kernels()
            native._load(library)
        except OSError as problem:
            pytest.skip(f"no native engine here: {problem}")
    return library


@pytest.fixture
def fast(compiled: Path, monkeypatch: pytest.MonkeyPatch) -> NativeBackend:
    monkeypatch.setattr(native, "compile_kernels", lambda: compiled)
    return NativeBackend()


def _table(rows: int, neurons: int, bits: int) -> Squeezed:
    sb.same_luck(rows * neurons + bits)
    return squeeze_numbers(sb.randn(rows, neurons), bits)


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize(("rows", "neurons"), [(64, 6), (40, 7), (33, 1)])
def test_native_unpacks_exactly_like_numpy(
    fast: NativeBackend, bits: int, rows: int, neurons: int
) -> None:
    table = _table(rows, neurons, bits)
    shape = (rows, neurons)
    plain = NumpyBackend().unpack(table.codes, table.scale, bits, shape)
    assert np.array_equal(fast.unpack(table.codes, table.scale, bits, shape), plain)


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("examples", [1, 3, 9])
@pytest.mark.parametrize(("rows", "neurons"), [(64, 6), (40, 7)])
def test_native_multiplies_like_numpy(
    fast: NativeBackend, bits: int, examples: int, rows: int, neurons: int
) -> None:
    table = _table(rows, neurons, bits)
    x = np.random.default_rng(examples).standard_normal((examples, rows)).astype(np.float32)
    x[0, 0] = 0.0  # a zero is skipped: the answer must not change
    shape = (rows, neurons)
    expected = x @ NumpyBackend().unpack(table.codes, table.scale, bits, shape)
    got = fast.times_squeezed(x, table.codes, table.scale, bits, shape)
    assert got.shape == (examples, neurons)
    assert np.allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_sixteen_bits_stay_with_numpy(fast: NativeBackend) -> None:
    table = squeeze_numbers(sb.numbers([[1.0, 2.0], [3.0, 4.0]]), 16)
    x = np.ones((1, 2), np.float32)
    assert fast.times_squeezed(x, table.codes, None, 16, (2, 2)).tolist() == [[4.0, 6.0]]
    assert fast.unpack(table.codes, None, 16, (2, 2)).tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_kernels_are_compiled_once(compiled: Path) -> None:
    assert compiled.exists()
    assert compiled.parent.name == "native"
    assert "kernels-" in compiled.name


def test_compiling_without_a_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native, "find_compiler", lambda: None)
    with pytest.raises(OSError, match="no C compiler"):
        native.compile_kernels()


@pytest.mark.skipif(sys.platform == "win32", reason="no `false` command on Windows")
def test_a_compiler_that_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CC", "false")
    with pytest.raises(OSError, match="couldn't compile"):
        native.compile_kernels()
    monkeypatch.setenv("CC", "no-such-compiler-anywhere")
    with pytest.raises(OSError, match="didn't run"):
        native.compile_kernels()


def test_cc_chooses_the_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CC", "gcc -m64")
    assert native.find_compiler() == ["gcc", "-m64"]


# ---------------------------------------------------------------- choosing an engine


def test_run_on_numpy(capsys: pytest.CaptureFixture[str]) -> None:
    assert sb.run_on("numpy") == "numpy"
    assert capsys.readouterr().out == "smolbrain runs on: numpy\n"
    assert sb.engine() == "numpy"
    assert sb.set_backend is sb.run_on


def test_run_on_native(fast: NativeBackend, capsys: pytest.CaptureFixture[str]) -> None:
    assert sb.run_on("native") == "native"
    assert capsys.readouterr().out == "smolbrain runs on: native\n"
    assert isinstance(get_backend(), NativeBackend)
    assert sb.run_on("CPU", quiet=True) == "native"
    assert capsys.readouterr().out == ""


def test_auto_falls_back_to_numpy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(native, "find_compiler", lambda: None)
    assert sb.run_on() == "numpy"
    said = capsys.readouterr().out
    assert (
        said
        == "smolbrain runs on: numpy (no native engine: no C compiler found (cc, gcc or clang))\n"
    )
    with pytest.raises(sb.NotFoundError, match="can't be built here") as caught:
        sb.run_on("native")
    assert "xcode-select" in str(caught.value)


def test_no_graphics_card_and_no_unknown_engine() -> None:
    with pytest.raises(sb.NoGpuError, match="doesn't use graphics cards"):
        sb.run_on("cuda")
    with pytest.raises(sb.WrongThingError, match="no engine called 'rocket'"):
        sb.run_on("rocket")


def test_switching_engines_keeps_the_dice(fast: NativeBackend) -> None:
    sb.same_luck(7)
    first = sb.randn(3).tolist()
    sb.same_luck(7)
    engines.use_engine(fast)
    assert sb.randn(3).tolist() == first


# ---------------------------------------------------------------- squeezed tables in a brain


@pytest.mark.parametrize("engine", ["numpy", "native"])
def test_x_at_squeezed_learns_through_x(engine: str, fast: NativeBackend) -> None:
    if engine == "native":
        engines.use_engine(fast)
    table = _table(40, 5, 4)
    x = sb.randn(2, 3, 40, blame_me=True)
    y = x @ table
    assert y.shape == (2, 3, 5)
    assert np.allclose(y.data, x.data @ table.data, atol=1e-5)
    y.sum().find_who_to_blame()
    assert x.blame is not None
    assert np.allclose(x.blame, np.ones((2, 3, 5)) @ table.data.T, atol=1e-5)


def test_picking_rows_of_a_squeezed_table() -> None:
    table = _table(70, 6, 4)
    rows = sb.numbers([[0, 69], [33, 33]], dtype="int64")
    picked = table[rows]
    assert picked.shape == (2, 2, 6)
    assert np.array_equal(picked.data, table.data[rows.data])
    assert table[1].shape == (6,)
    assert squeeze_numbers(sb.randn(5, 3), 8)[sb.numbers([4], dtype="int64")].shape == (1, 3)
