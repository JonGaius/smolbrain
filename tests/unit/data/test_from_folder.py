"""Images from folders (chapter 8): from_folder, and the PNG reader under it."""

import importlib
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

import smolbrain as sb
from smolbrain.data.images import Picture, read_image, resized, with_colors

# ---------------------------------------------------------------- writing PNGs for the tests


def _chunk(kind: bytes, body: bytes) -> bytes:
    check = zlib.crc32(kind + body)
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", check)


def _filtered(rows: list[bytes], step: int) -> bytes:
    """Each line with a different filter (0 to 4, in turn), like real PNG writers do."""
    out = bytearray()
    above = bytes(len(rows[0]))
    for r, row in enumerate(rows):
        how = r % 5
        line = bytearray()
        for i, value in enumerate(row):
            left = row[i - step] if i >= step else 0
            up = above[i]
            corner = above[i - step] if i >= step else 0
            guess = [0, left, up, (left + up) // 2, _paeth(left, up, corner)][how]
            line.append((value - guess) & 0xFF)
        out += bytes([how]) + line
        above = row
    return bytes(out)


def _paeth(left: int, up: int, corner: int) -> int:
    guess = left + up - corner
    a, b, c = abs(guess - left), abs(guess - up), abs(guess - corner)
    if a <= b and a <= c:
        return left
    return up if b <= c else corner


def write_png(
    path: Path,
    rows: list[bytes],
    *,
    width: int,
    kind: int = 0,
    depth: int = 8,
    palette: bytes = b"",
    interlaced: int = 0,
    step: int = 1,
) -> Path:
    header = struct.pack(">IIBBBBB", width, len(rows), depth, kind, 0, 0, interlaced)
    body = _chunk(b"IHDR", header)
    if palette:
        body += _chunk(b"PLTE", palette)
    body += _chunk(b"tEXt", b"Comment\x00made for a test")
    data = zlib.compress(_filtered(rows, step))
    body += _chunk(b"IDAT", data[:10]) + _chunk(b"IDAT", data[10:])  # split, like big files
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + body + _chunk(b"IEND", b""))
    return path


def gray(path: Path, pixels: list[list[int]]) -> Path:
    return write_png(path, [bytes(row) for row in pixels], width=len(pixels[0]))


# ---------------------------------------------------------------- reading PNGs


def test_reads_gray_pngs_with_every_filter(tmp_path: Path) -> None:
    pixels = [[(r * 37 + c * 11) % 256 for c in range(7)] for r in range(10)]
    picture = read_image(gray(tmp_path / "a.png", pixels))
    assert (picture.height, picture.width, picture.colors) == (10, 7, 1)
    assert list(picture.pixels) == [v for row in pixels for v in row]


def test_reads_colors_and_leaves_out_see_through(tmp_path: Path) -> None:
    rgba = [bytes([10, 20, 30, 255, 40, 50, 60, 0]), bytes([70, 80, 90, 9, 1, 2, 3, 4])]
    picture = read_image(write_png(tmp_path / "c.png", rgba, width=2, kind=6, step=4))
    assert picture.colors == 3
    assert list(picture.pixels) == [10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 3]
    rgb = [bytes([1, 2, 3, 4, 5, 6])]
    assert read_image(write_png(tmp_path / "d.png", rgb, width=2, kind=2, step=3)).colors == 3
    gray_alpha = [bytes([200, 255, 100, 0])]
    picture = read_image(write_png(tmp_path / "e.png", gray_alpha, width=2, kind=4, step=2))
    assert (picture.colors, list(picture.pixels)) == (1, [200, 100])


def test_reads_palettes_few_bits_and_sixteen_bits(tmp_path: Path) -> None:
    palette = bytes([0, 0, 0, 255, 0, 0, 0, 0, 255])
    rows = [bytes([0b00011000])]  # 2 bits per pixel: 0, 1, 2, 0
    picture = read_image(
        write_png(tmp_path / "p.png", rows, width=4, kind=3, depth=2, palette=palette)
    )
    assert list(picture.pixels) == [0, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 0]
    one_bit = read_image(write_png(tmp_path / "b.png", [bytes([0b10100000])], width=3, depth=1))
    assert list(one_bit.pixels) == [255, 0, 255]
    deep = read_image(write_png(tmp_path / "h.png", [bytes([0x12, 0x34, 0xAB, 0xCD])], width=2,
                                depth=16, step=2))  # fmt: skip
    assert list(deep.pixels) == [0x12, 0xAB]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"interlaced": 1}, "interlaced"),
        ({"kind": 5}, "kind I don't know"),
        ({"kind": 3}, "no list of colors"),
        ({"kind": 3, "palette": bytes(3)}, "isn't in its list"),
    ],
)
def test_explains_pngs_it_cant_read(tmp_path: Path, kwargs: dict[str, Any], message: str) -> None:
    path = write_png(tmp_path / "x.png", [bytes([1, 2])], width=2, **kwargs)
    with pytest.raises(sb.BadDataError, match=message):
        read_image(path)


def test_explains_files_that_arent_pngs(tmp_path: Path) -> None:
    (tmp_path / "fake.png").write_text("hello")
    with pytest.raises(sb.BadDataError, match="doesn't start like a PNG"):
        read_image(tmp_path / "fake.png")
    (tmp_path / "empty.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(sb.BadDataError, match="parts are missing"):
        read_image(tmp_path / "empty.png")
    header = _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
    broken = b"\x89PNG\r\n\x1a\n" + header + _chunk(b"IDAT", b"not squeezed pixels")
    (tmp_path / "broken.png").write_bytes(broken)
    with pytest.raises(sb.BadDataError, match="its pixels are damaged"):
        read_image(tmp_path / "broken.png")


def test_short_pixels_are_noticed(tmp_path: Path) -> None:
    path = write_png(tmp_path / "s.png", [bytes([1, 2])], width=2)
    raw = path.read_bytes()
    header = struct.pack(">IIBBBBB", 2, 5, 8, 0, 0, 0, 0)  # says 5 lines, has 1
    path.write_bytes(raw[:16] + header + struct.pack(">I", zlib.crc32(b"IHDR" + header)) + raw[33:])
    with pytest.raises(sb.BadDataError, match="fewer pixels"):
        read_image(path)


def test_other_kinds_need_pillow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "cat.jpg").write_bytes(b"\xff\xd8 not really")

    def no_pillow(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", no_pillow)
    with pytest.raises(sb.BadDataError, match="pip install pillow"):
        read_image(tmp_path / "cat.jpg")


def test_other_kinds_are_read_by_pillow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeImage:
        mode, height, width = "RGB", 1, 2

        def __enter__(self) -> "FakeImage":
            return self

        def __exit__(self, *problem: object) -> None:
            pass

        def convert(self, mode: str) -> "FakeImage":
            assert mode == "RGB"
            return self

        def tobytes(self) -> bytes:
            return bytes([1, 2, 3, 4, 5, 6])

    class FakePillow:
        @staticmethod
        def open(path: Path) -> FakeImage:
            if path.name == "bad.jpg":
                raise OSError("no")
            return FakeImage()

    monkeypatch.setattr(importlib, "import_module", lambda name: FakePillow)
    picture = read_image(tmp_path / "cat.jpg")
    assert (picture.height, picture.width, picture.colors) == (1, 2, 3)
    with pytest.raises(sb.BadDataError, match="Pillow doesn't understand"):
        read_image(tmp_path / "bad.jpg")


def test_resizing_and_colors() -> None:
    picture = Picture(2, 2, 1, bytes([0, 100, 200, 255]))
    assert list(resized(picture, 4, 4).pixels) == [
        0, 0, 100, 100, 0, 0, 100, 100, 200, 200, 255, 255, 200, 200, 255, 255,
    ]  # fmt: skip
    assert list(resized(picture, 1, 1).pixels) == [255]
    assert resized(picture, 2, 2) is picture
    assert list(with_colors(picture, 3).pixels)[:6] == [0, 0, 0, 100, 100, 100]
    red = Picture(1, 1, 3, bytes([255, 0, 0]))
    assert list(with_colors(red, 1).pixels) == [76]
    assert with_colors(red, 3) is red


# ---------------------------------------------------------------- from_folder


def _pets(root: Path) -> Path:
    gray(root / "pets" / "cat" / "1.png", [[0, 255], [255, 0]])
    gray(root / "pets" / "cat" / "2.png", [[255, 255], [0, 0]])
    gray(root / "pets" / "dog" / "1.png", [[0, 0], [0, 51]])
    (root / "pets" / "dog" / "notes.txt").write_text("not an image")
    (root / "pets" / "dog" / ".hidden.png").write_text("not even a png")
    (root / "pets" / ".cache").mkdir()
    return root / "pets"


def test_from_folder_names_the_answers_after_the_folders(tmp_path: Path) -> None:
    data = sb.from_folder(_pets(tmp_path))
    assert data.name == "pets"
    assert len(data) == 3
    assert data.inputs.shape == (3, 2, 2)
    assert data.choices == ["cat", "dog"]
    assert data.right_answers() == ["cat", "cat", "dog"]
    assert data.inputs.tolist()[2] == [[0.0, 0.0], [0.0, pytest.approx(0.2)]]
    assert data.example_words == "2 x 2 images"
    assert sb.ImageFolder is sb.from_folder


def test_from_folder_resizes_and_chooses_colors(tmp_path: Path) -> None:
    root = _pets(tmp_path)
    write_png(root / "dog" / "2.png", [bytes([255, 0, 0] * 4)] * 4, width=4, kind=2, step=3)
    with pytest.raises(sb.BadDataError, match=r"(?s)is 4 x 4, but .* is 2 x 2.*size=\(2, 2\)"):
        sb.from_folder(root)
    data = sb.from_folder(root, size=(3, 3), name="mixed")
    assert data.inputs.shape == (4, 3, 3, 3)
    assert data.name == "mixed"
    grayed = sb.from_folder(root, size=(2, 2), colors=1)
    assert grayed.inputs.shape == (4, 2, 2)
    with pytest.raises(sb.BadDataError, match="colors is 1"):
        sb.from_folder(root, colors=2)


def test_a_brain_learns_from_a_folder(tmp_path: Path) -> None:
    data = sb.from_folder(_pets(tmp_path))
    bro = sb.Brain("pets")
    bro.thinks_with(sb.pattern_finder(2, size=2), sb.flatten())
    bro.be_wrong_less(data, times=2, quiet=True)
    assert bro.output is not None
    assert str(bro.output) == "one of: cat, dog"


def test_from_folder_explains_what_is_wrong(tmp_path: Path) -> None:
    with pytest.raises(sb.NotFoundError, match='did you mean "pets"'):
        sb.from_folder(_pets(tmp_path).with_name("pet"))
    (tmp_path / "flat").mkdir()
    gray(tmp_path / "flat" / "1.png", [[1]])
    with pytest.raises(sb.NoDataError, match="no folders inside"):
        sb.from_folder(tmp_path / "flat")
    (tmp_path / "pets" / "bird").mkdir()
    with pytest.raises(sb.NoDataError, match="has no images"):
        sb.from_folder(tmp_path / "pets")


# ---------------------------------------------------------------- to_folder


def test_to_folder_and_back(tmp_path: Path) -> None:
    images = [[[0.0, 1.0], [0.5, 0.2]], [[1.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]
    data = sb.from_lists(images, ["b/c", "a", ".hidden"], name="tiny")
    folder = sb.to_folder(data, tmp_path / "tiny")
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.png")) == [
        "a/1.png", "b-c/0.png", "hidden/2.png",
    ]  # fmt: skip
    again = sb.from_folder(folder)
    assert again.right_answers() == ["a", "b-c", "hidden"]
    assert again.inputs.tolist()[1] == [
        [0.0, 1.0],
        [pytest.approx(0.5, abs=0.01), pytest.approx(0.2, abs=0.01)],
    ]
    assert sb.save_images is sb.to_folder


def test_to_folder_in_colors(tmp_path: Path) -> None:
    data = sb.Dataset(sb.ones(12, 2, 3, 3) * 2, sb.numbers([0] * 12), choices=["sky"])
    sb.to_folder(data, tmp_path / "sky")
    assert (tmp_path / "sky" / "sky" / "00.png").exists()
    again = sb.from_folder(tmp_path / "sky")
    assert again.inputs.shape == (12, 2, 3, 3)
    assert again.inputs.tolist()[0][0][0] == [1.0, 1.0, 1.0]  # 2 is too bright: it becomes 1


def test_to_folder_refuses(tmp_path: Path) -> None:
    with pytest.raises(sb.BadDataError, match="writes images"):
        sb.to_folder(sb.datasets.flowers(), tmp_path / "flowers")
    four = sb.Dataset(sb.ones(1, 2, 2, 4), sb.numbers([0]), choices=["x"])
    with pytest.raises(sb.BadDataError, match="writes images"):
        sb.to_folder(four, tmp_path / "four")
    gray(tmp_path / "full" / "x.png", [[1]])
    with pytest.raises(sb.BadDataError, match="won't write over them"):
        sb.to_folder(sb.from_lists([[[0.0]]], ["a"]), tmp_path / "full")
