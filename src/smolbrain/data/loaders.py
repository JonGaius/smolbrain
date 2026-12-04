"""Loading data from files: ``from_csv``.

Images from folders (``from_folder``) come in chapter 8, with brains that see.
Text (``from_text``) comes in chapter 11, with brains that talk.
"""

from __future__ import annotations

import csv
import difflib
from collections.abc import Sequence
from pathlib import Path

from smolbrain.core import Numbers
from smolbrain.data.dataset import Dataset
from smolbrain.errors import BadDataError, NoDataError, NotFoundError

__all__ = ["from_csv", "read_csv"]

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
