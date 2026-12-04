"""``Proof``, ``HowSure``, ``Confusion``: how good a brain is, in plain words.

Dictionary, section 8.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["Confusion", "HowSure", "Proof", "prove_choices", "prove_numbers"]


@dataclass
class Proof:
    """What ``bro.prove_it()`` found, on examples the brain may never have seen."""

    #: How many examples were tested.
    examples: int
    #: The judge's verdict (the loss) on them.
    loss: float
    #: For choices: how many were exactly right.
    right: int | None = None
    #: For numbers: how far off the guesses were, on average.
    off_by: float | None = None
    #: What a brain that always gives the same answer would get. Better be beaten!
    lazy_answer: str = ""
    lazy_score: float = 0.0

    @property
    def score(self) -> float | None:
        """The share of right answers, from 0 to 1 (for choices). Also called *accuracy*."""
        return None if self.right is None else self.right / self.examples

    def __str__(self) -> str:
        if self.score is not None:
            return (
                f"right {self.right:,} times out of {self.examples:,}: {self.score:.1%}\n"
                f"(always answering {self.lazy_answer} would be right {self.lazy_score:.1%} "
                "of the time)"
            )
        return (
            f"off by {self.off_by:.4g} on average, on {self.examples:,} examples\n"
            f"(always answering the average, {self.lazy_answer}, would be off by "
            f"{self.lazy_score:.4g})"
        )

    def __repr__(self) -> str:
        if self.score is not None:
            return f"Proof(right {self.score:.1%} of {self.examples:,} examples)"
        return f"Proof(off by {self.off_by:.4g} on average, on {self.examples:,} examples)"


def prove_choices(guesses: Sequence[Any], right: Sequence[Any], loss: float) -> Proof:
    """Count the right guesses, and compare with always giving the most common answer."""
    hits = sum(_same(g, r) for g, r in zip(guesses, right, strict=True))
    common, times = Counter(_key(r) for r in right).most_common(1)[0]
    return Proof(
        examples=len(right),
        loss=loss,
        right=hits,
        lazy_answer=_said(common),
        lazy_score=times / len(right),
    )


def prove_numbers(guesses: Sequence[Any], right: Sequence[Any], loss: float) -> Proof:
    """The average distance between guesses and right answers, and the same for the average."""
    flat_guesses, flat_right = _flat(guesses), _flat(right)
    average = sum(flat_right) / len(flat_right)
    return Proof(
        examples=len(right),
        loss=loss,
        off_by=_average_distance(flat_guesses, flat_right),
        lazy_answer=f"{average:.4g}",
        lazy_score=_average_distance([average] * len(flat_right), flat_right),
    )


class HowSure(dict[Any, float]):
    """How sure the brain is of each answer, from 0 to 1. Prints as percentages."""

    def __repr__(self) -> str:
        """The most likely answers first. Answers below 0.1% are left out: see them all with
        ``dict(sure)``."""
        ranked = sorted(self.items(), key=lambda item: -item[1])
        shown = [f"{share:.1%} {_said(choice)}" for choice, share in ranked if share >= 0.001]
        hidden = len(ranked) - len(shown)
        more = f", and {hidden} other{'s' * (hidden != 1)} below 0.1%" if hidden else ""
        return ", ".join(shown or ["nothing above 0.1%"]) + more


class Confusion:
    """How often each right answer was taken for each guess. Its serious name: confusion matrix.

    ``counts[i][j]`` is how many times choice ``i`` was guessed as choice ``j``.
    """

    def __init__(self, choices: Sequence[Any], guesses: Sequence[Any], right: Sequence[Any]):
        self.choices = list(choices)
        where = {_key(choice): i for i, choice in enumerate(self.choices)}
        self.counts = [[0] * len(self.choices) for _ in self.choices]
        for guess, answer in zip(guesses, right, strict=True):
            self.counts[where[_key(answer)]][where[_key(guess)]] += 1

    def most_confused(self, count: int = 3) -> list[tuple[Any, Any, int]]:
        """The most common mistakes: (right answer, taken for, how many times)."""
        mistakes = [
            (self.choices[i], self.choices[j], times)
            for i, row in enumerate(self.counts)
            for j, times in enumerate(row)
            if i != j and times > 0
        ]
        return sorted(mistakes, key=lambda mistake: -mistake[2])[:count]

    def __str__(self) -> str:
        labels = [_said(choice)[:7] for choice in self.choices]
        width = max(
            5, *(len(label) for label in labels), *(len(str(n)) for r in self.counts for n in r)
        )
        side = max(len(label) for label in labels)
        lines = [
            " " * (side + 10) + "guessed",
            " " * (side + 9) + " ".join(f"{label:>{width}}" for label in labels),
        ]
        for i, (label, row) in enumerate(zip(labels, self.counts, strict=True)):
            start = "it was  " if i == 0 else " " * 8
            cells = " ".join(f"{n:>{width}}" if n else f"{'.':>{width}}" for n in row)
            lines.append(f"{start}{label:>{side}}  {cells}")
        mistakes = self.most_confused()
        if mistakes:
            lines += ["", "most confused:"]
            lines += [
                f"  {_said(was)} taken for {_said(taken)}: {times} time{'s' * (times != 1)}"
                for was, taken, times in mistakes
            ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Confusion({len(self.choices)} choices)"


# ---------------------------------------------------------------- helpers


def _key(value: Any) -> Hashable:
    """A value that can be counted: lists of names become tuples."""
    return tuple(value) if isinstance(value, list) else value


def _same(guess: Any, right: Any) -> bool:
    return bool(_key(guess) == _key(right))


def _said(value: Any) -> str:
    """An answer as it reads in a sentence."""
    if isinstance(value, tuple):
        return "[" + ", ".join(str(v) for v in value) + "]"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _flat(values: Sequence[Any]) -> list[float]:
    flat: list[float] = []
    for value in values:
        flat.extend(value if isinstance(value, list) else [value])
    return flat


def _average_distance(guesses: Sequence[float], right: Sequence[float]) -> float:
    return sum(abs(g - r) for g, r in zip(guesses, right, strict=True)) / len(right)
