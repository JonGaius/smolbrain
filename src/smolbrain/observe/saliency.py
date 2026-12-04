"""``what_it_looks_at``: which parts of an example mattered for the answer.

The trick is the one from chapter 1. Ask the brain for its answer, then call
``find_who_to_blame()`` on the score of that answer: the *inputs* get blame too.
A number with a lot of blame is one where a small change would move the answer
a lot.

For images, that alone is noisy: blame lands on empty background too. So each
pixel's blame is multiplied by the pixel itself, and only what pushed *toward*
the answer is kept: the ink that made the brain say what it said. (The serious
names: a *saliency map*, here *gradient times input*.)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from smolbrain.backend import get_backend
from smolbrain.core import Numbers
from smolbrain.data.peek import draw_image, side_by_side
from smolbrain.layers import Layer

__all__ = ["blame_map", "draw_blame", "what_mattered"]


def blame_map(layer: Layer, x: Numbers, score: Callable[[Numbers], Numbers]) -> Numbers:
    """The blame of each input number for ``score(layer(x))``: positive if it pushed up."""
    example = Numbers(x.data, dtype=x.dtype, blame_me=True)
    score(layer(example)).find_who_to_blame()
    blame = example.blame
    layer.forget_blame()  # the brain's own numbers got blame too: clear it
    assert blame is not None
    return Numbers(blame, dtype=x.dtype)


def what_mattered(example: Numbers, blame: Numbers) -> Numbers:
    """How much each part of the example mattered, from 0 up.

    Images: blame times pixel, only where it pushed toward the answer. Columns:
    the size of the blame, whatever its sign.
    """
    if len(example.shape) == 2:
        pushed = blame.data * example.data
        return Numbers(get_backend().where(pushed > 0, pushed, 0 * pushed), dtype=example.dtype)
    return Numbers(abs(blame.data), dtype=example.dtype)


def draw_blame(example: Numbers, blame: Numbers, columns: Sequence[str] | None = None) -> str:
    """The example and what mattered: side by side for images, as bars for columns."""
    if len(example.shape) == 2:
        drawings = [draw_image(example.tolist()), draw_image(blame.tolist())]
        return side_by_side(drawings, [["the example"], ["what mattered"]])
    values: list[float] = blame.reshape(-1).tolist()
    names = list(columns) if columns else [f"column {i}" for i in range(len(values))]
    biggest = max(values) or 1.0
    side = max(len(name) for name in names)
    return "\n".join(
        f"  {name:>{side}}  {'#' * round(value / biggest * 30):<30}  {value / biggest:.0%}"
        for name, value in zip(names, values, strict=True)
    )
