"""``peek``: look at a few examples before giving them to a brain.

Most bugs in machine learning are in the data: the wrong column as the answer,
images upside down, prices in cents instead of dollars. A quick look catches them.
"""

from __future__ import annotations

from typing import Any

from smolbrain.data.dataset import Dataset

__all__ = ["head", "peek"]

#: From dark to bright: each pixel becomes one of these characters.
SHADES = " .:-=+*#%@"


def peek(data: Dataset, count: int = 5) -> None:
    """Print the first ``count`` examples, with their answers.

    Tables are printed as tables. Gray images are drawn with characters.
    """
    print(_peek(data, count))


#: Serious alias of :func:`peek`.
head = peek


def _peek(data: Dataset, count: int) -> str:
    count = min(count, len(data))
    title = (
        f"{data.name}: {len(data):,} examples of {data.example_words}, answers {data.answer_words}"
    )
    inputs: list[Any] = data.inputs.tolist()[:count]
    answers = [data.answer_text(value) for value in data.answers.tolist()[:count]]
    shape = data.inputs.shape[1:]
    if len(shape) == 1:
        body = _table(inputs, answers, data.columns, data.answer_name)
    elif len(shape) == 2:
        body = _drawings(inputs, answers)
    else:
        body = "\n".join(f"  example {i}: shape {shape}  ->  {answers[i]}" for i in range(count))
    return f"{title}\n\n{body}"


def _table(
    rows: list[list[float]], answers: list[str], columns: list[str] | None, answer_name: str | None
) -> str:
    header = columns or [f"column {i}" for i in range(len(rows[0]))]
    cells = [[_cell(value) for value in row] for row in rows]
    widths = [max(len(header[c]), *(len(row[c]) for row in cells)) for c in range(len(header))]
    answer_header = answer_name or "answer"

    def line(values: list[str], answer: str) -> str:
        padded = (f"{value:>{width}}" for value, width in zip(values, widths, strict=True))
        return "  " + "  ".join(padded) + f"  ->  {answer}"

    lines = [line(header, answer_header)]
    lines += [line(row, answer) for row, answer in zip(cells, answers, strict=True)]
    return "\n".join(lines)


def _cell(value: float) -> str:
    if value != value:  # NaN is the only number that isn't equal to itself
        return "?"
    return f"{value:g}"


def _drawings(images: list[list[list[float]]], answers: list[str], per_line: int = 4) -> str:
    """Images side by side. Two rows of pixels make one line of text, so they aren't too tall."""
    blocks = []
    for start in range(0, len(images), per_line):
        group = images[start : start + per_line]
        drawn = [_draw(image) for image in group]
        width = len(drawn[0][0])
        lines = ["   ".join(image[row] for image in drawn) for row in range(len(drawn[0]))]
        labels = "   ".join(
            f"-> {answer}".center(width) for answer in answers[start : start + per_line]
        )
        blocks.append("\n".join([*lines, labels]))
    return "\n\n".join(blocks)


def _draw(image: list[list[float]]) -> list[str]:
    low = min(min(row) for row in image)
    high = max(max(row) for row in image)
    span = (high - low) or 1.0
    lines = []
    for top in range(0, len(image), 2):
        pair = image[top : top + 2]
        line = ""
        for column in range(len(image[0])):
            brightness = max(row[column] for row in pair)
            line += SHADES[round((brightness - low) / span * (len(SHADES) - 1))]
        lines.append(line)
    return lines
