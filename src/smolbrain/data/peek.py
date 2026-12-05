"""``peek``: look at a few examples before giving them to a brain.

Most bugs in machine learning are in the data: the wrong column as the answer,
images upside down, prices in cents instead of dollars. A quick look catches them.
"""

from __future__ import annotations

from typing import Any

from smolbrain.data.dataset import Dataset
from smolbrain.data.text import Text, peek_text

__all__ = ["draw_image", "head", "peek", "side_by_side"]

#: From dark to bright: each pixel becomes one of these characters.
SHADES = " .:-=+*#%@"


def peek(data: Dataset | Text, count: int = 5) -> None:
    """Print the first ``count`` examples, with their answers.

    Tables are printed as tables. Gray images are drawn with characters. A text
    (``sb.from_text``) shows its first ``count`` lines.
    """
    print(peek_text(data, count) if isinstance(data, Text) else _peek(data, count))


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
    if data.vocabulary is not None:
        body = _sentences(inputs, answers, data.vocabulary)
    elif len(shape) == 1:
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


def _sentences(rows: list[list[float]], answers: list[str], vocabulary: list[str]) -> str:
    from smolbrain.data.text import to_words

    texts = [to_words(row, vocabulary) for row in rows]
    width = max(len(text) for text in texts)
    return "\n".join(
        f"  {text:<{width}}  ->  {answer}" for text, answer in zip(texts, answers, strict=True)
    )


def _cell(value: float) -> str:
    if value != value:  # NaN is the only number that isn't equal to itself
        return "?"
    return f"{value:g}"


def _drawings(images: list[list[list[float]]], answers: list[str]) -> str:
    return side_by_side([draw_image(image) for image in images], [[f"-> {a}"] for a in answers])


def side_by_side(drawings: list[list[str]], labels: list[list[str]], per_line: int = 4) -> str:
    """Drawings next to each other, a few per line, each with its lines of label below."""
    blocks = []
    for start in range(0, len(drawings), per_line):
        group = drawings[start : start + per_line]
        group_labels = labels[start : start + per_line]
        width = max(len(line) for drawing in group for line in drawing)
        height = max(len(drawing) for drawing in group)
        label_height = max(len(label) for label in group_labels)
        lines = [
            "   ".join(
                (drawing[row] if row < len(drawing) else "").ljust(width) for drawing in group
            ).rstrip()
            for row in range(height)
        ]
        lines += [
            "   ".join(
                (label[row] if row < len(label) else "").center(width) for label in group_labels
            ).rstrip()
            for row in range(label_height)
        ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def draw_image(image: list[list[float]]) -> list[str]:
    """A gray image as lines of characters, darkest to brightest: `` .:-=+*#%@``.

    Two rows of pixels make one line, because characters are about twice as tall
    as they are wide.
    """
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
