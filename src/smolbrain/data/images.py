"""Reading image files: PNG on our own, other kinds with Pillow (if it's installed).

A PNG file is a list of *chunks*: a header (``IHDR``: the size, the kind of
pixels), the pixels themselves (``IDAT``, squeezed with zlib, which comes with
Python), and a few optional extras we can skip. Before squeezing, each line of
pixels was *filtered*: written as its difference with the line above or the
pixel to the left, which squeezes better. Reading means undoing both.

JPEG is much harder to read (it's a whole other kind of math), so for anything
that isn't a PNG, smolbrain asks Pillow, the image library most Python
programs use. ``pip install pillow`` if you need it.
"""

from __future__ import annotations

import importlib
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from smolbrain.errors import BadDataError

__all__ = ["IMAGE_KINDS", "Picture", "read_image", "resized", "with_colors", "write_png"]

#: The file endings looked at by ``from_folder``. PNG needs nothing else.
IMAGE_KINDS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")
_SIGNATURE = b"\x89PNG\r\n\x1a\n"
#: For each PNG color type: how many numbers per pixel.
_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


@dataclass
class Picture:
    """An image, as bytes: one per color of each pixel, line after line."""

    height: int
    width: int
    #: 1 for gray, 3 for red, green and blue.
    colors: int
    pixels: bytes


def read_image(path: Path) -> Picture:
    """Read one image file: a PNG by ourselves, anything else with Pillow."""
    if path.suffix.lower() == ".png":
        return _read_png(path)
    return _read_with_pillow(path)


def with_colors(picture: Picture, colors: int) -> Picture:
    """The same image in gray (``colors=1``) or in red, green and blue (``colors=3``)."""
    if picture.colors == colors:
        return picture
    p = picture.pixels
    if colors == 1:
        # Our eyes see green as brighter than red, and red as brighter than blue.
        gray = bytes(
            round(0.299 * p[i] + 0.587 * p[i + 1] + 0.114 * p[i + 2]) for i in range(0, len(p), 3)
        )
        return Picture(picture.height, picture.width, 1, gray)
    return Picture(picture.height, picture.width, 3, bytes(v for v in p for _ in range(3)))


def resized(picture: Picture, height: int, width: int) -> Picture:
    """The image stretched or squeezed to ``height`` x ``width``.

    Each new pixel copies the old pixel closest to it (*nearest neighbor*):
    simple, a bit blocky, good enough for small brains.
    """
    if (picture.height, picture.width) == (height, width):
        return picture
    c = picture.colors
    line = picture.width * c
    rows = [
        min(picture.height - 1, int((r + 0.5) * picture.height / height)) for r in range(height)
    ]
    cols = [min(picture.width - 1, int((k + 0.5) * picture.width / width)) for k in range(width)]
    starts = [col * c for col in cols]
    out = bytearray()
    for row in rows:
        old = picture.pixels[row * line : (row + 1) * line]
        for start in starts:
            out += old[start : start + c]
    return Picture(height, width, c, bytes(out))


# ---------------------------------------------------------------- PNG


def _read_png(path: Path) -> Picture:
    raw = path.read_bytes()
    if not raw.startswith(_SIGNATURE):
        _cannot_read(path, "it doesn't start like a PNG file")
    header, palette, squeezed = b"", b"", bytearray()
    at = len(_SIGNATURE)
    while at + 8 <= len(raw):
        length, kind = struct.unpack(">I4s", raw[at : at + 8])
        body = raw[at + 8 : at + 8 + length]
        if kind == b"IHDR":
            header = body
        elif kind == b"PLTE":
            palette = body
        elif kind == b"IDAT":
            squeezed += body
        elif kind == b"IEND":
            break
        at += 12 + length  # length, kind, body, and a 4-byte check (CRC) we don't need
    if len(header) != 13 or not squeezed:
        _cannot_read(path, "some of its parts are missing")
    width, height, depth, kind, _, _, interlaced = struct.unpack(">IIBBBBB", header)
    if kind not in _CHANNELS or depth not in (1, 2, 4, 8, 16):
        _cannot_read(path, f"its pixels are of a kind I don't know (type {kind}, {depth} bits)")
    if interlaced:
        _cannot_read(path, "it's interlaced (saved to appear little by little)")
    try:
        data = zlib.decompress(bytes(squeezed))
    except zlib.error:
        _cannot_read(path, "its pixels are damaged")

    channels = _CHANNELS[kind]
    line = (width * channels * depth + 7) // 8
    if len(data) < height * (line + 1):
        _cannot_read(path, "it has fewer pixels than it says")
    lines = _unfilter(data, height, line, max(1, channels * depth // 8))
    samples = [_samples(row, width * channels, depth) for row in lines]
    return _as_picture(height, width, kind, depth, samples, palette, path)


def _unfilter(data: bytes, height: int, line: int, step: int) -> list[bytearray]:
    """Undo the filter of each line: each byte was written as a difference."""
    lines: list[bytearray] = []
    above = bytearray(line)
    for r in range(height):
        start = r * (line + 1)
        how, row = data[start], bytearray(data[start + 1 : start + 1 + line])
        for i in range(line):
            left = row[i - step] if i >= step else 0
            up = above[i]
            if how == 1:  # Sub: difference with the pixel to the left
                row[i] = (row[i] + left) & 0xFF
            elif how == 2:  # Up: difference with the pixel above
                row[i] = (row[i] + up) & 0xFF
            elif how == 3:  # Average: difference with the average of both
                row[i] = (row[i] + (left + up) // 2) & 0xFF
            elif how == 4:  # Paeth: difference with whichever of three looks closest
                corner = above[i - step] if i >= step else 0
                row[i] = (row[i] + _paeth(left, up, corner)) & 0xFF
        lines.append(row)
        above = row
    return lines


def _paeth(left: int, up: int, corner: int) -> int:
    guess = left + up - corner
    to_left, to_up, to_corner = abs(guess - left), abs(guess - up), abs(guess - corner)
    if to_left <= to_up and to_left <= to_corner:
        return left
    return up if to_up <= to_corner else corner


def _samples(row: bytearray, count: int, depth: int) -> list[int]:
    """The numbers of one line, from 0 to 255 (or palette positions)."""
    if depth == 8:
        return list(row[:count])
    if depth == 16:
        return list(row[0 : 2 * count : 2])  # keep the most important byte of each
    per_byte = 8 // depth
    mask = (1 << depth) - 1
    values = [(byte >> (8 - depth * (k + 1))) & mask for byte in row for k in range(per_byte)][
        :count
    ]
    return values


def _as_picture(
    height: int,
    width: int,
    kind: int,
    depth: int,
    samples: list[list[int]],
    palette: bytes,
    path: Path,
) -> Picture:
    flat = [value for row in samples for value in row]
    if kind == 3:  # a palette: each pixel is the position of its color in a list
        if not palette:
            _cannot_read(path, "it has no list of colors")
        try:
            rgb = bytes(palette[3 * v + c] for v in flat for c in range(3))
        except IndexError:
            _cannot_read(path, "a pixel uses a color that isn't in its list")
        return Picture(height, width, 3, rgb)
    if kind == 0 and depth < 8:  # few shades of gray: stretch them to 0..255
        top = (1 << depth) - 1
        return Picture(height, width, 1, bytes(v * 255 // top for v in flat))
    channels = _CHANNELS[kind]
    colors = 1 if kind in (0, 4) else 3
    # Gray + see-through (4) and colors + see-through (6): the see-through part is left out.
    kept = bytes(v for i, v in enumerate(flat) if i % channels < colors)
    return Picture(height, width, colors, kept)


def _cannot_read(path: Path, why: str) -> Any:
    raise BadDataError(
        f'can\'t read the image "{path}": {why}.',
        try_this="open it in an image editor and save it again as PNG",
    )


def write_png(path: Path, picture: Picture) -> None:
    """Write an image as a PNG file: the header, the pixels squeezed with zlib, the end.

    Every line uses filter 0 ("none"): simpler, and the files are a bit bigger.
    """
    kind = 0 if picture.colors == 1 else 2
    header = struct.pack(">IIBBBBB", picture.width, picture.height, 8, kind, 0, 0, 0)
    line = picture.width * picture.colors
    rows = b"".join(
        b"\x00" + picture.pixels[r * line : (r + 1) * line] for r in range(picture.height)
    )
    path.write_bytes(
        _SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(rows))
        + _chunk(b"IEND", b"")
    )


def _chunk(kind: bytes, body: bytes) -> bytes:
    """One part of a PNG file: its length, its kind, itself, and a check (CRC)."""
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


# ---------------------------------------------------------------- other kinds


def _read_with_pillow(path: Path) -> Picture:
    try:
        pillow: Any = importlib.import_module("PIL.Image")
    except ImportError:
        raise BadDataError(
            f'"{path.name}" is a {path.suffix.lstrip(".").upper()} image: smolbrain reads PNG '
            "images by itself, but other kinds need Pillow.",
            try_this="pip install pillow, or save your images as PNG",
        ) from None
    try:
        with pillow.open(path) as image:
            gray = image.mode in ("1", "L", "LA", "I", "I;16", "F")
            image = image.convert("L" if gray else "RGB")
            return Picture(image.height, image.width, 1 if gray else 3, image.tobytes())
    except OSError:
        _cannot_read(path, "Pillow doesn't understand it either")
    raise AssertionError("unreachable")  # pragma: no cover
