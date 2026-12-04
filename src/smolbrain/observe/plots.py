"""``show_progress``: how wrong the brain was, round after round, as a chart.

The chart is drawn with characters, so it works everywhere, without installing
anything. ``picture=True`` opens a real chart window instead: that one needs
matplotlib (``pip install "smolbrain[plot]"``).
"""

from __future__ import annotations

import importlib
from typing import Any, Protocol

from smolbrain.errors import NoDataError, NotFoundError

__all__ = ["progress_chart", "progress_picture"]

#: With few rounds, at most this many characters between two rounds.
MAX_SPACING = 6


class History(Protocol):
    """What the charts need from :class:`smolbrain.History`: losses, round after round."""

    losses: list[float]
    check_losses: list[float]

    @property
    def rounds(self) -> int: ...


def progress_chart(history: History, *, height: int = 10, width: int = 60) -> str:
    """The losses of every round, as a chart made of characters.

    ``*`` is the loss on the learning data, ``o`` on the check data.
    """
    _needs_rounds(history)
    series = [("*", history.losses)]
    if history.check_losses:
        series.append(("o", history.check_losses))
    values = [v for _, losses in series for v in losses]
    top, bottom = max(values), min(values)
    span = (top - bottom) or 1.0
    rounds = history.rounds
    if rounds <= width:  # every round gets a column, spread out when there are few
        spacing = max(1, min(MAX_SPACING, (width - 1) // max(rounds - 1, 1)))
        columns = (rounds - 1) * spacing + 1
        placed = [(r * spacing, r) for r in range(rounds)]
    else:  # too many rounds: one column for several
        columns = width
        placed = [(c, round(c * (rounds - 1) / (columns - 1))) for c in range(columns)]

    grid = [[" "] * columns for _ in range(height)]
    for mark, losses in reversed(series):  # the learning data is drawn last, on top
        for column, index in placed:
            if index < len(losses):
                row = round((top - losses[index]) / span * (height - 1))
                grid[row][column] = mark

    top_label, bottom_label = f"{top:.3g}", f"{bottom:.3g}"
    side = max(len(top_label), len(bottom_label))
    lines = ["wrong by"]
    for row, cells in enumerate(grid):
        label = top_label if row == 0 else bottom_label if row == height - 1 else ""
        lines.append(f"{label:>{side}} |{''.join(cells).rstrip()}")
    lines.append(" " * side + " +" + "-" * columns)
    last = f"{rounds}".rjust(max(columns - 1, len(str(rounds)))) if rounds > 1 else ""
    lines.append(" " * (side + 2) + "1" + last + "  round")
    legend = "* learning data" + ("   o check data" if history.check_losses else "")
    lines += ["", legend]
    return "\n".join(lines)


def progress_picture(history: History) -> Any:
    """The same chart, in a matplotlib window. Returns the matplotlib figure."""
    _needs_rounds(history)
    try:
        pyplot = importlib.import_module("matplotlib.pyplot")
    except ImportError as error:
        raise NotFoundError(
            "a picture needs matplotlib, which isn't installed.",
            try_this='pip install "smolbrain[plot]", or bro.show_progress() for a text chart',
        ) from error
    figure, axes = pyplot.subplots()
    rounds = range(1, history.rounds + 1)
    axes.plot(rounds, history.losses, label="learning data")
    if history.check_losses:
        axes.plot(rounds[: len(history.check_losses)], history.check_losses, label="check data")
    axes.set_xlabel("round")
    axes.set_ylabel("wrong by")
    axes.legend()
    pyplot.show()
    return figure


def _needs_rounds(history: History) -> None:
    if not history.losses:
        raise NoDataError(
            "there is no progress to show: the brain hasn't learned anything yet.",
            try_this="bro.be_wrong_less(...) first",
        )
