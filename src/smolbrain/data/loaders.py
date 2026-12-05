"""Data and files: ``from_csv`` (tables), ``from_folder`` and ``to_folder`` (images).

Text (``from_text``) comes in chapter 11, with brains that talk.
"""

from __future__ import annotations

import csv
import difflib
from collections.abc import Sequence
from pathlib import Path

from smolbrain.backend import get_backend
from smolbrain.core import Numbers
from smolbrain.data.dataset import Dataset
from smolbrain.data.images import (
    IMAGE_KINDS,
    Picture,
    read_image,
    resized,
    with_colors,
    write_png,
)
from smolbrain.errors import BadDataError, NoDataError, NotFoundError

__all__ = ["ImageFolder", "from_csv", "from_folder", "read_csv", "save_images", "to_folder"]

MISSING = float("nan")


def from_csv(
    path: str | Path,
    *,
    answer: str,
    ignore: Sequence[str] = (),
    name: str | None = None,
) -> Dataset:
    """A dataset from a table in a CSV file: one example per line, one value per column.

    - ``answer``: the name of the column the brain must learn to give.
    - ``ignore``: columns to leave out.

    Empty cells become missing values. ``sb.make_it_fair(fill_missing=True)`` can
    fill them in. If the answer column holds words, they become choices.
    """
    file = Path(path)
    if not file.exists():
        close = difflib.get_close_matches(file.name, [p.name for p in file.parent.glob("*")], n=1)
        raise NotFoundError(
            f'no file "{file}".' + (f' did you mean "{close[0]}"?' if close else ""),
            try_this="check the name, and where Python is running from",
        )
    with file.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise NoDataError(
            f'"{file.name}" has no examples: a CSV needs a line of column names, then the data.',
            try_this="open it in a text editor to check",
        )

    header, lines = rows[0], rows[1:]
    _check_columns(header, [answer, *ignore], file.name)
    keep = [c for c, column in enumerate(header) if column != answer and column not in ignore]
    where = header.index(answer)

    inputs = [[_number(line, c, header, n) for c in keep] for n, line in enumerate(lines, 2)]
    raw_answers = [line[where].strip() for line in lines]
    dataset_name = name or file.stem
    columns = [header[c] for c in keep]

    if all(_is_number(value) for value in raw_answers):
        return Dataset(
            Numbers(inputs),
            Numbers([float(value) for value in raw_answers]),
            name=dataset_name,
            columns=columns,
            answer_name=answer,
            answers_are_numbers=True,
        )
    if "" in raw_answers:
        line = raw_answers.index("") + 2
        raise BadDataError(
            f'line {line} of "{file.name}" has no answer in "{answer}".',
            try_this="every example needs its answer: fill it in, or remove the line",
        )
    choices = sorted(set(raw_answers))
    return Dataset(
        Numbers(inputs),
        Numbers([choices.index(value) for value in raw_answers]),
        name=dataset_name,
        columns=columns,
        answer_name=answer,
        choices=choices,
    )


#: Serious alias of :func:`from_csv`.
read_csv = from_csv


def _check_columns(header: list[str], wanted: list[str], file: str) -> None:
    for column in wanted:
        if column not in header:
            close = difflib.get_close_matches(column, header, n=1)
            raise NotFoundError(
                f'"{file}" has no column "{column}".'
                + (f' did you mean "{close[0]}"?' if close else ""),
                try_this="the columns are: " + ", ".join(header),
            )


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _number(line: list[str], column: int, header: list[str], line_number: int) -> float:
    text = line[column].strip() if column < len(line) else ""
    if text == "":
        return MISSING
    if not _is_number(text):
        raise BadDataError(
            f'line {line_number}: column "{header[column]}" holds "{text}", which is not a number.',
            try_this=f'leave it out with ignore=["{header[column]}"]',
        )
    return float(text)


def from_folder(
    path: str | Path,
    *,
    size: tuple[int, int] | None = None,
    colors: int | None = None,
    name: str | None = None,
) -> Dataset:
    """A dataset of images, sorted in folders: the name of each folder is the answer.

    ::

        pets/
            cat/  1.png  2.png ...
            dog/  1.png  2.png ...

    ``sb.from_folder("pets")`` gives every image, with the answer "cat" or "dog".

    - ``size``: (height, width) to stretch every image to. Leave it out if they
      already all have the same size.
    - ``colors``: 1 for gray, 3 for colors. Leave it out: gray if every image is
      gray, colors otherwise.

    Pixels go from 0 (dark) to 1 (bright). PNG images are read by smolbrain
    itself; other kinds (JPEG...) need Pillow: ``pip install pillow``.
    """
    folder = Path(path)
    if not folder.is_dir():
        siblings = [p.name for p in folder.parent.glob("*") if p.is_dir()]
        close = difflib.get_close_matches(folder.name, siblings, n=1)
        raise NotFoundError(
            f'no folder "{folder}".' + (f' did you mean "{close[0]}"?' if close else ""),
            try_this="check the name, and where Python is running from",
        )
    if colors not in (None, 1, 3):
        raise BadDataError(
            f"colors is 1 (gray) or 3 (red, green, blue). got {colors!r}.",
            try_this="leave it out, and it's chosen from the images",
        )
    answers = sorted(p.name for p in folder.iterdir() if p.is_dir() and not _hidden(p))
    files = [
        (answer, file)
        for answer in answers
        for file in sorted((folder / answer).iterdir())
        if file.suffix.lower() in IMAGE_KINDS and not _hidden(file)
    ]
    _check_folders(folder, answers, files)

    pictures = [read_image(file) for _, file in files]
    height, width = size if size is not None else _same_size(pictures, files, folder)
    count = colors or (1 if all(p.colors == 1 for p in pictures) else 3)
    pixels = b"".join(
        resized(with_colors(picture, count), height, width).pixels for picture in pictures
    )
    shape = (len(files), height, width) + ((3,) if count == 3 else ())
    raw = get_backend().from_bytes(pixels, shape, "float32")
    images = Numbers(raw * (1 / 255), dtype="float32")  # not / 255: np.power varies
    return Dataset(
        images,
        Numbers([answers.index(answer) for answer, _ in files]),
        name=name or folder.name,
        choices=answers,
    )


#: Serious alias of :func:`from_folder` (as in torchvision).
ImageFolder = from_folder


def to_folder(data: Dataset, path: str | Path) -> Path:
    """Write the images of a dataset as PNG files, one folder per answer.

    The opposite of :func:`from_folder`: ``sb.from_folder(path)`` gives them back.
    Handy to look at your images in any image viewer, or to share them. Pixels
    are expected from 0 (dark) to 1 (bright). The folder must be new, or empty.
    """
    folder = Path(path)
    shape = data.inputs.shape[1:]
    if len(shape) not in (2, 3) or (len(shape) == 3 and shape[2] != 3):
        raise BadDataError(
            f"to_folder() writes images, but {data.name} holds examples of shape {shape}.",
            try_this="gray images (height, width), or colors (height, width, 3)",
        )
    if folder.exists() and any(folder.iterdir()):
        raise BadDataError(
            f'"{folder}" already has files in it: to_folder() won\'t write over them.',
            try_this="a new folder name",
        )
    height, width = shape[0], shape[1]
    colors = 3 if len(shape) == 3 else 1
    backend = get_backend()
    pixels = backend.to_python(backend.reshape(data.inputs.data, (len(data), -1)))
    answers = [data.answer_text(value) for value in data.answers.tolist()]
    digits = len(str(len(data) - 1))
    for position, (values, answer) in enumerate(zip(pixels, answers, strict=True)):
        where = folder / _safe_name(answer)
        where.mkdir(parents=True, exist_ok=True)
        raw = bytes(min(255, max(0, round(value * 255))) for value in values)
        write_png(where / f"{position:0{digits}d}.png", Picture(height, width, colors, raw))
    return folder


#: Serious alias of :func:`to_folder`.
save_images = to_folder


def _safe_name(answer: str) -> str:
    """An answer as a folder name: no slashes, nothing hidden."""
    name = answer.replace("/", "-").replace("\\", "-").strip()
    return name.lstrip(".") or "answer"


def _hidden(path: Path) -> bool:
    return path.name.startswith(".")


def _check_folders(folder: Path, answers: list[str], files: list[tuple[str, Path]]) -> None:
    if not answers:
        raise NoDataError(
            f'"{folder}" has no folders inside: the name of each folder is the answer.',
            try_this=f"put the images in one folder per answer: {folder.name}/cat/1.png, "
            f"{folder.name}/dog/1.png...",
        )
    empty = [answer for answer in answers if all(a != answer for a, _ in files)]
    if empty:
        raise NoDataError(
            f'the folder "{folder / empty[0]}" has no images.',
            try_this="add some, or remove the folder: each folder is an answer, and needs examples",
        )


def _same_size(
    pictures: list[Picture], files: list[tuple[str, Path]], folder: Path
) -> tuple[int, int]:
    first = pictures[0]
    for picture, (_, file) in zip(pictures, files, strict=True):
        if (picture.height, picture.width) != (first.height, first.width):
            raise BadDataError(
                f'"{file.relative_to(folder)}" is {picture.height} x {picture.width}, but '
                f'"{files[0][1].relative_to(folder)}" is {first.height} x {first.width}: '
                "a brain needs images of one size.",
                try_this=f"sb.from_folder(..., size=({first.height}, {first.width})) "
                "stretches them all to that size",
            )
    return first.height, first.width
