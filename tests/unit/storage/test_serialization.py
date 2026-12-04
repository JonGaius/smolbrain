"""The .smol file format: safetensors, with a recipe and a fingerprint."""

import json
from pathlib import Path

import pytest

import smolbrain as sb
from smolbrain.storage import read_smol, write_smol


def test_numbers_and_words_come_back(tmp_path: Path) -> None:
    numbers = {
        "a": sb.numbers([[1.5, -2.0], [3.0, 4.25]]),
        "b": sb.numbers([1, 2, 3], dtype="int64"),
        "c": sb.numbers([0.5], dtype="float16"),
        "d": sb.numbers([True, False], dtype="bool"),
    }
    path = tmp_path / "x.smol"
    size = write_smol(path, numbers, {"hello": "wörld", "n": [1, 2]})
    assert size == path.stat().st_size
    found = read_smol(path)
    assert found.about == {"hello": "wörld", "n": [1, 2]}
    assert found.size == size
    for name, value in numbers.items():
        assert found.numbers[name].dtype == value.dtype
        assert found.numbers[name].tolist() == value.tolist()
    assert not list(tmp_path.glob("*.draft"))


def test_the_file_is_safetensors(tmp_path: Path) -> None:
    path = tmp_path / "x.smol"
    write_smol(path, {"w": sb.numbers([[1.0, 2.0, 3.0]])}, {})
    whole = path.read_bytes()
    length = int.from_bytes(whole[:8], "little")
    assert (8 + length) % 8 == 0
    description = json.loads(whole[8 : 8 + length])
    assert description["w"] == {"dtype": "F32", "shape": [1, 3], "data_offsets": [0, 12]}
    assert description["__metadata__"]["format"] == "smolbrain"
    assert len(whole) == 8 + length + 12


def test_a_missing_file_suggests_a_close_name(tmp_path: Path) -> None:
    write_smol(tmp_path / "digits.smol", {}, {})
    with pytest.raises(sb.NotFoundError, match=r'did you mean ".*digits\.smol"'):
        read_smol(tmp_path / "digts.smol")
    with pytest.raises(sb.NotFoundError, match="check the folder"):
        read_smol(tmp_path / "nothing" / "zzz.smol")


def test_a_missing_relative_file_says_where_it_looked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(sb.NotFoundError, match="looked for from the folder"):
        read_smol(Path("zzz.smol"))


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"short",
        b"\xff" * 8 + b"{}",
        (2).to_bytes(8, "little") + b"[]",
        (4).to_bytes(8, "little") + b"\xff\xfe{}",
    ],
)
def test_not_a_smol_file(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "photo.smol"
    path.write_bytes(content)
    with pytest.raises(sb.BadFileError, match=r"is not a \.smol file"):
        read_smol(path)


def test_a_damaged_file_is_noticed(tmp_path: Path) -> None:
    path = tmp_path / "x.smol"
    write_smol(path, {"w": sb.numbers([1.0, 2.0])}, {})
    whole = bytearray(path.read_bytes())
    whole[-1] ^= 0xFF
    path.write_bytes(bytes(whole))
    with pytest.raises(sb.BadFileError, match="damaged: its numbers don't match"):
        read_smol(path)


def test_a_description_that_lies_is_noticed(tmp_path: Path) -> None:
    text = json.dumps({"w": {"dtype": "F32", "shape": [5], "data_offsets": [0, 8]}}).encode()
    path = tmp_path / "x.smol"
    path.write_bytes(len(text).to_bytes(8, "little") + text + b"\x00" * 8)
    with pytest.raises(sb.BadFileError, match='description of "w"'):
        read_smol(path)


def test_numbers_of_an_unknown_kind_cant_be_written(tmp_path: Path) -> None:
    class Odd:
        dtype = "complex64"
        shape = (1,)
        data = None

    with pytest.raises(sb.BadFileError, match="complex64"):
        write_smol(tmp_path / "x.smol", {"z": Odd()}, {})  # type: ignore[dict-item]
