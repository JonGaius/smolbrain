"""Built-in datasets, downloaded from fake local files (the tests never use the internet)."""

import gzip
import hashlib
import struct
from pathlib import Path

import pytest

import smolbrain as sb
from smolbrain.data import datasets
from smolbrain.data.datasets import registry
from smolbrain.data.datasets.registry import RemoteFile, cache_folder, fetch


@pytest.fixture(autouse=True)
def private_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SMOLBRAIN_HOME", str(tmp_path / "cache"))
    return tmp_path


def remote(tmp_path: Path, name: str, content: bytes) -> RemoteFile:
    source = tmp_path / ("source-" + name)
    source.write_bytes(content)
    return RemoteFile(name, source.as_uri(), hashlib.sha256(content).hexdigest(), "1 KB")


def idx(shape: tuple[int, ...], values: bytes) -> bytes:
    header = bytes([0, 0, 8, len(shape)]) + struct.pack(f">{len(shape)}I", *shape)
    return gzip.compress(header + values)


def test_flowers_ship_with_smolbrain() -> None:
    flowers = sb.datasets.flowers()
    assert len(flowers) == 150
    assert flowers.choices == ["setosa", "versicolor", "virginica"]
    assert flowers.columns == ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def test_cache_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SMOLBRAIN_HOME")
    assert cache_folder() == Path.home() / ".cache" / "smolbrain"


def test_fetch_downloads_once_and_checks_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = remote(tmp_path, "thing.bin", b"hello")
    path = fetch(file, "things")
    assert path.read_bytes() == b"hello"
    assert "downloading things: thing.bin (1 KB), only the first time" in capsys.readouterr().out
    assert fetch(file, "things") == path
    assert capsys.readouterr().out == ""


def test_fetch_throws_away_a_wrong_file(tmp_path: Path) -> None:
    good = remote(tmp_path, "thing.bin", b"hello")
    bad = RemoteFile(good.name, good.url, "0" * 64, good.size)
    with pytest.raises(sb.BadDataError, match="thrown away"):
        fetch(bad, "things")
    assert not (cache_folder() / "thing.bin").exists()


def test_fetch_explains_a_failed_download(tmp_path: Path) -> None:
    missing = RemoteFile("nope.bin", (tmp_path / "nowhere").as_uri(), "0" * 64, "1 KB")
    with pytest.raises(sb.NotFoundError, match="check your internet connection"):
        fetch(missing, "things")


def test_digits_and_clothes_read_the_idx_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = remote(tmp_path, "i.gz", idx((2, 2, 2), bytes([0, 255, 255, 0, 0, 0, 0, 255])))
    answers = remote(tmp_path, "a.gz", idx((2,), bytes([7, 3])))
    files = {"images": images, "answers": answers, "test images": images, "test answers": answers}
    monkeypatch.setattr(datasets, "DIGITS", files)
    monkeypatch.setattr(datasets, "CLOTHES", files)
    digits = sb.datasets.digits()
    assert digits.inputs.tolist() == [[[0, 1], [1, 0]], [[0, 0], [0, 1]]]
    assert digits.answers.tolist() == [7, 3]
    assert digits.choices == 10
    assert len(sb.datasets.digits(test_set=True)) == 2
    clothes = sb.datasets.clothes()
    assert clothes.answer_text(clothes.answers.tolist()[0]) == "sneaker"


def test_houses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    table = (
        "longitude,total_bedrooms,median_house_value,ocean_proximity\n"
        "-122.2,129,452600,NEAR BAY\n-122.3,,358500,INLAND\n"
    )
    monkeypatch.setattr(datasets, "HOUSES", remote(tmp_path, "houses.csv", table.encode()))
    houses = sb.datasets.houses()
    assert houses.columns == ["longitude", "total_bedrooms"]
    assert houses.answer_name == "price"
    assert houses.answers.tolist() == pytest.approx([4.526, 3.585])


def test_registry_lists_real_files() -> None:
    assert registry.BUNDLED.name == "files"
    assert datasets.DIGITS["images"].url.startswith("https://")
